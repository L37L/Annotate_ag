"""数据集已有标签导入（COCO / YOLO）。

流程分两段：
  1. parse：把外部标签解析成内部 `ParsedAnnotation`，并匹配到项目图片；
  2. run：class map → staging（隐藏 annotation + 暂存 RLE）→ 激活。

staging 期间 annotation.deleted_at 非空，现有查询/导出/质量扫描天然看不到；
激活是「先合并 mask、再单事务翻可见」。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from .. import db
from ..config import get_config
from ..utils import polygons as poly_utils
from ..utils import rle as rle_utils
from . import import_store, repository as repo, storage

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_SPLITS = {"train", "val", "test"}
# 常见 YOLO 类别文件名。class.txt 是单数，很多导出工具用它；
# 这些文件不能当标签文件解析，否则会被误计成“找不到对应图片的标签”。
_CLASS_FILE_NAMES = ("classes.txt", "class.txt", "names.txt", "obj.names")


class ImportDataError(ValueError):
    """标签内容/格式错误。"""


class ImportConflict(ValueError):
    """已有导入批次/对比占用。"""


class ImportLimitError(ValueError):
    """超过导入上限。"""


@dataclass
class ParsedAnnotation:
    image_id: int
    class_key: str
    class_name: str
    external_id: str
    bbox: tuple[float, float, float, float]
    polygon: list[list[float]] = field(default_factory=list)
    area: float = 0.0
    mask_rle: dict | None = None


@dataclass
class ParsedImage:
    image_id: int
    rel_path: str
    width: int
    height: int
    split: str = ""
    has_annotations: bool = False


@dataclass
class ParseResult:
    fmt: str
    images: dict[int, ParsedImage] = field(default_factory=dict)
    annotations: list[ParsedAnnotation] = field(default_factory=list)
    classes: dict[str, str] = field(default_factory=dict)  # key -> name（""=只有 ID，名称未知）
    class_counts: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    warnings: list[str] = field(default_factory=list)
    # 类别名来源。YOLO 的 class.txt 可能只是“全量类别里的一个子集”，
    # 行号并不等于源标注里的类别 ID；把可信度显式带出来，前端才能要求用户确认。
    class_names: list[str] = field(default_factory=list)
    class_names_path: str = ""
    class_names_mode: str = "none"   # none | explicit | plain | plain_1based | plain_untrusted
    class_names_note: str = ""


# class_9 / category_3 / label_0 这类占位名不应被当成真实类别写进项目。
_PLACEHOLDER_NAME_RE = re.compile(r"^(?:class|category|label|cls)[_\-\s]?\d+$", re.I)
_JUNK_HISTORY_NAMES = {"unused", "unknown", "none", "other", "未使用", "忽略"}


def _norm_class_name(value: Any) -> str:
    s = str(value or "").strip().casefold()
    return re.sub(r"[\s_\-/]+", " ", s)


def _is_placeholder_name(name: str) -> bool:
    s = str(name or "").strip()
    return not s or bool(_PLACEHOLDER_NAME_RE.match(s))


def _is_junk_class_name(name: str) -> bool:
    s = _norm_class_name(name)
    return not s or bool(_PLACEHOLDER_NAME_RE.match(s.strip())) or s in _JUNK_HISTORY_NAMES


@dataclass
class ClassNames:
    """类别名文件的解析结果。

    两种文件语义必须分开：
    - explicit：文件里写了 ID（`0: ship` / YAML/JSON 字典），可以精确对应；
    - plain：每行一个名称，通常按 0 起行号对应 ID，但要等看到标注里实际出现的
      ID 才能确认。有些数据集只给出部分名称（例如 9 个名称、标注 ID 却是
      1/9/10/32），这时按行号硬套会把 boat 标成 pontoon，必须停止自动命名。
    """

    path: str = ""
    mode: str = "none"
    names: list[str] = field(default_factory=list)
    by_id: dict[int, str] = field(default_factory=dict)
    note: str = ""

    def finalize(self, observed_ids: Sequence[int]) -> tuple[dict[int, str], str, str]:
        """结合标注里实际出现的 ID，返回 (id->name, 最终模式, 说明)。"""
        if self.mode == "explicit":
            return dict(self.by_id), "explicit", self.note
        if self.mode != "plain":
            return {}, "none", self.note

        obs = sorted({int(i) for i in observed_ids})
        total = len(self.names)
        if not obs:
            return {}, "plain", self.note
        if max(obs) < total:
            # 标准的 YOLO 写法：第 i 行就是类别 i。名称比 ID 多没关系（尾部可能没用上）。
            return {i: self.names[i] for i in range(total)}, "plain", self.note
        # 少数导出工具从 1 开始编号：只有当 0 没出现、且最大 ID 恰好等于名称数
        # 时才敢这样推断；否则就是“名称只是全量类别的一个子集”，绝不能猜。
        if 0 not in obs and max(obs) == total:
            return (
                {i: self.names[i - 1] for i in range(1, total + 1)},
                "plain_1based",
                "类别文件按 1 起行号对应源 ID（第 1 行 = ID 1）",
            )
        return {}, "plain_untrusted", (
            f"类别文件有 {total} 个名称，但标注里出现 ID {max(obs)}"
            f"（超出 0..{total - 1}）。这个文件不是按行号对应标注 ID，"
            "已停止自动命名。"
        )


# --------------------------------------------------------------------------- #
# 路径 / 格式
# --------------------------------------------------------------------------- #

def _norm(value: str) -> str:
    s = str(value).replace("\\", "/").strip()
    while s.startswith("./"):
        s = s[2:]
    return s.lstrip("/")


def _is_yolo_label_file(path: Path) -> bool:
    """判断一个 .txt 是否像 YOLO 标签（而不是点云/标定/类别文件）。

    真实融合数据集常见 `label_image/`（2D 框）和 `label_point/`（3D 点云）并存，
    两者都是 .txt；只能靠首行格式区分：YOLO 的类别 ID 是整数、坐标归一化到 0..1。
    """
    if path.suffix.lower() != ".txt" or path.name.lower() in _CLASS_FILE_NAMES:
        return False
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    for line in lines:
        text = line.strip()
        if not text:
            continue
        parts = text.split()
        if not parts or not re.fullmatch(r"\d+(?:\.0+)?", parts[0]):
            return False
        try:
            if len(parts) == 5:
                values = [float(v) for v in parts[1:5]]
            elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                values = [float(v) for v in parts[1:]]
            else:
                return False
        except ValueError:
            return False
        # 列结构和整数类别 ID 已经足以和点云/标定文件区分；这里只做宽松的
        # 数值合理性检查，允许少量越界框（解析阶段会裁剪）。
        if any(v < -1.0 or v > 2.0 for v in values):
            return False
        return True
    return False


def _dir_has_yolo_labels(directory: Path) -> bool:
    try:
        files = [
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() == ".txt"
            and f.name.lower() not in _CLASS_FILE_NAMES
        ]
    except OSError:
        return False
    return any(_is_yolo_label_file(f) for f in files[:20])


_LABEL_DIR_NAMES = ("labels", "label_image", "label_img", "labels_txt")


def _find_label_dir(path: Path) -> Path | None:
    """数据集根目录 → 其中的标签子目录（例如 test_data/label_image）。"""
    # 先看最常见的名字，命中就返回，避免在大目录里逐个扫描所有子目录。
    for name in _LABEL_DIR_NAMES:
        candidate = path / name
        if candidate.is_dir() and _dir_has_yolo_labels(candidate):
            return candidate
    try:
        children = [
            c for c in path.iterdir()
            if c.is_dir() and not c.name.startswith(".")
            and c.name.lower() not in _LABEL_DIR_NAMES
        ]
    except OSError:
        return None
    hits = [c for c in children if _dir_has_yolo_labels(c)]
    return hits[0] if len(hits) == 1 else None


def _is_images_dir(path: Path) -> bool:
    return path.name.lower() in {"images", "image", "imgs", "img"}


def _sibling_label_dir(images_dir: Path) -> Path | None:
    """项目 root_dir 往往直接指向 images/；去同级找最常见的标签目录。"""
    return _find_label_dir(images_dir.parent)


def detect_format(path: str | Path) -> str:
    p = Path(path).expanduser()
    if p.is_file():
        if p.suffix.lower() == ".json":
            return "coco"
        raise ImportDataError(f"只支持 .json 文件作为 COCO 导入：{p}")
    if not p.exists() or not p.is_dir():
        raise ImportDataError(f"导入路径不存在或不是目录：{p}")
    if (p / "annotations").is_dir():
        return "coco"
    if (p / "labels").is_dir() or p.name == "labels":
        return "yolo"
    if _is_images_dir(p):
        if _sibling_label_dir(p) is not None:
            return "yolo"
        raise ImportDataError(
            f"当前选的是图片目录 {p}，没有找到同级 labels/ 或 label_image/ 标签目录；"
            "请改选数据集根目录、标签目录，或 COCO JSON 文件"
        )
    if any(p.glob("*.json")):
        return "coco"
    if _dir_has_yolo_labels(p) or _find_label_dir(p) is not None:
        return "yolo"
    if any(p.glob("*.txt")):
        return "yolo"
    raise ImportDataError(
        "无法识别格式：COCO 需要 annotations/instances_*.json 或 .json 文件；"
        "YOLO 需要 labels/ 目录与 classes.txt / data.yaml"
    )


class _ImageMatcher:
    def __init__(self, rows: Sequence[dict[str, Any]]):
        self.by_rel: dict[str, dict[str, Any]] = {}
        self.by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            rel = _norm(r["rel_path"])
            self.by_rel[rel] = r
            p = Path(rel)
            self.by_stem[p.stem].append(r)
            self.by_base[p.name].append(r)

    def match(self, ref: str) -> tuple[dict[str, Any] | None, str]:
        norm = _norm(ref)
        candidates = [norm]
        for prefix in ("images/", "labels/"):
            if norm.startswith(prefix):
                candidates.append(norm[len(prefix):])
        for c in candidates:
            if c in self.by_rel:
                return self.by_rel[c], "rel_path"

        stem = Path(norm).stem
        hits = self.by_stem.get(stem, [])
        if len(hits) == 1:
            return hits[0], "stem"
        if len(hits) > 1:
            # 优先同一个后缀路径（如 train/a.jpg 对 labels/train/a.txt）
            for r in hits:
                rel = _norm(r["rel_path"])
                if norm.endswith(rel) or rel.endswith(norm):
                    return r, "suffix"
            return None, "ambiguous"

        hits = self.by_base.get(Path(norm).name, [])
        if len(hits) == 1:
            return hits[0], "basename"
        if len(hits) > 1:
            return None, "ambiguous"
        return None, "not_found"


def _add_image(result: ParseResult, row: dict[str, Any], split: str = "") -> ParsedImage:
    iid = int(row["id"])
    img = result.images.get(iid)
    if img is None:
        img = ParsedImage(
            image_id=iid, rel_path=str(row["rel_path"]),
            width=int(row.get("width") or 0), height=int(row.get("height") or 0),
            split=split or "",
        )
        result.images[iid] = img
    elif split and not img.split:
        img.split = split
    return img


# --------------------------------------------------------------------------- #
# COCO
# --------------------------------------------------------------------------- #

def _coco_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    ann_dir = path / "annotations"
    files = sorted(ann_dir.glob("instances_*.json")) if ann_dir.is_dir() else []
    if not files and ann_dir.is_dir():
        files = sorted(ann_dir.glob("*.json"))
    if not files:
        files = sorted(path.glob("*.json"))
    if not files:
        raise ImportDataError(f"目录里没有找到 COCO JSON：{path}")
    return files


def _split_from_name(name: str) -> str:
    m = re.search(r"instances_(train|val|test)", name, re.IGNORECASE)
    return m.group(1).lower() if m else ""


def _clip_bbox(bbox: Sequence[float], width: int, height: int) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    x1 = max(0.0, min(x1, width))
    x2 = max(0.0, min(x2, width))
    y1 = max(0.0, min(y1, height))
    y2 = max(0.0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _polygon_from_points(points: Sequence[float], width: int, height: int,
                         materialize: bool) -> list[list[float]]:
    if len(points) < 6:
        return []
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0], 0, max(0, width - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(0, height - 1))
    if len(pts) < 3:
        return []
    if materialize:
        pts = poly_utils.decimate_polygon(pts, 200)
    return [[float(x), float(y)] for x, y in pts]


def _parse_coco(path: Path, matcher: _ImageMatcher,
                materialize: bool) -> ParseResult:
    result = ParseResult(fmt="coco")
    seen_images: dict[str, int] = {}
    coco_to_image: dict[Any, int] = {}
    categories: dict[str, str] = {}

    for file in _coco_files(path):
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ImportDataError(f"读取 COCO JSON 失败：{file}: {exc}") from exc
        if not isinstance(data, dict) or "images" not in data:
            raise ImportDataError(f"不是 COCO 实例格式（缺少 images）：{file}")
        file_split = _split_from_name(file.name)

        for cat in data.get("categories", []) or []:
            cid = str(cat.get("id"))
            name = str(cat.get("name") or f"category_{cid}")
            categories.setdefault(cid, name)

        image_map: dict[Any, int] = {}
        for rec in data.get("images", []) or []:
            fname = str(rec.get("file_name") or "")
            if not fname:
                continue
            row, how = matcher.match(fname)
            if row is None:
                result.skipped[f"image_{how}"] += 1
                continue
            split = str(rec.get("split") or file_split or "")
            img = _add_image(result, row, split)
            image_map[rec.get("id")] = img.image_id
            coco_to_image[rec.get("id")] = img.image_id
            seen_images[fname] = img.image_id

        for idx, ann in enumerate(data.get("annotations", []) or []):
            if int(ann.get("iscrowd") or 0):
                result.skipped["iscrowd"] += 1
                continue
            coco_img = ann.get("image_id")
            image_id = image_map.get(coco_img) or coco_to_image.get(coco_img)
            if image_id is None:
                result.skipped["annotation_image_not_matched"] += 1
                continue
            img = result.images[image_id]
            cid = str(ann.get("category_id"))
            cname = categories.get(cid) or f"category_{cid}"
            key = f"coco:{cid}"
            result.classes.setdefault(key, cname)
            result.class_counts[key] += 1

            width, height = img.width, img.height
            polygon: list[list[float]] = []
            mask_rle: dict | None = None
            segm = ann.get("segmentation")
            if materialize and isinstance(segm, list) and segm:
                segments = [s for s in segm if isinstance(s, list) and len(s) >= 6]
                if len(segments) == 1:
                    polygon = _polygon_from_points(segments[0], width, height, True)
                elif len(segments) > 1:
                    acc = np.zeros((height, width), dtype=bool)
                    for seg in segments:
                        pts = np.asarray(seg, dtype=np.float64).reshape(-1, 2)
                        if len(pts) >= 3:
                            acc |= poly_utils.polygon_to_mask(pts, height, width)
                    if acc.any():
                        mask_rle = rle_utils.encode(acc)
                        polygon = poly_utils.mask_to_polygon(acc, level="none")
            elif materialize and isinstance(segm, dict) and segm.get("counts") is not None:
                try:
                    mask_rle = rle_utils.from_coco(segm)
                except Exception as exc:  # noqa: BLE001
                    result.skipped["bad_rle"] += 1
                    logger.warning("COCO RLE 解码失败 %s: %s", file.name, exc)
                    mask_rle = None
                if mask_rle is not None:
                    h, w = int(mask_rle["size"][0]), int(mask_rle["size"][1])
                    if (h, w) != (height, width):
                        result.skipped["rle_size_mismatch"] += 1
                        mask_rle = None
                    else:
                        mask = rle_utils.decode(mask_rle)
                        polygon = poly_utils.mask_to_polygon(mask, level="none")

            bbox: tuple[float, float, float, float] | None = None
            raw_bbox = ann.get("bbox")
            if isinstance(raw_bbox, list) and len(raw_bbox) >= 4:
                x, y, w, h = (float(v) for v in raw_bbox[:4])
                bbox = _clip_bbox((x, y, x + w, y + h), width, height)
            if bbox is None and polygon:
                px1, py1, px2, py2 = poly_utils.polygon_bbox(polygon)
                bbox = _clip_bbox((px1, py1, px2, py2), width, height)
            if bbox is None and mask_rle is not None:
                x, y, w, h = rle_utils.bbox(mask_rle)
                bbox = _clip_bbox((x, y, x + w, y + h), width, height)
            if bbox is None:
                result.skipped["degenerate_bbox"] += 1
                continue

            area = 0.0
            if mask_rle is not None:
                area = rle_utils.area(mask_rle)
            elif polygon:
                area = poly_utils.polygon_area(polygon)
            if area <= 0:
                area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])

            external_id = f"{file.stem}:{ann.get('id', idx)}"
            result.annotations.append(ParsedAnnotation(
                image_id=image_id, class_key=key, class_name=cname,
                external_id=str(external_id), bbox=bbox,
                polygon=polygon, area=area, mask_rle=mask_rle,
            ))
            result.images[image_id].has_annotations = True

    if not seen_images:
        result.warnings.append("COCO 中没有图片匹配到当前项目，请先索引对应文件夹")
    result.fmt = "coco"
    return result


# --------------------------------------------------------------------------- #
# YOLO
# --------------------------------------------------------------------------- #

def _yolo_dirs(path: Path) -> tuple[Path, Path, Path | None]:
    if path.is_file():
        raise ImportDataError("YOLO 导入需要目录，不是单个文件")
    if path.name == "labels":
        root, labels, images = path.parent, path, path.parent / "images"
    elif (path / "labels").is_dir():
        root, labels, images = path, path / "labels", path / "images"
    elif _is_images_dir(path):
        # 项目 root_dir 通常直接是 images/：自动去同级找 labels/、label_image/。
        child = _sibling_label_dir(path)
        if child is None:
            raise ImportDataError(
                f"当前选的是图片目录 {path}，没有找到同级 labels/ 或 label_image/ 标签目录；"
                "请改选数据集根目录或标签目录"
            )
        root, labels, images = path.parent, child, path
    else:
        child = _find_label_dir(path)
        if child is not None:
            # 数据集根目录：images/ 与 label_image/（或 labels/）平级。
            root, labels, images = path, child, path / "images"
        else:
            root, labels, images = path.parent, path, path.parent / "images"
    if not labels.is_dir():
        raise ImportDataError(f"找不到 YOLO labels 目录：{labels}")
    return root, labels, images if images.is_dir() else None


def _from_mapping(raw: Any, path: str) -> ClassNames | None:
    """把 YAML/JSON 的 names/list/dict 转成 ClassNames。"""
    if isinstance(raw, list):
        names = [str(v).strip() for v in raw if str(v).strip()]
        return ClassNames(path=path, mode="plain", names=names) if names else None
    if isinstance(raw, dict):
        by_id: dict[int, str] = {}
        for k, v in raw.items():
            try:
                cid = int(k)
            except (TypeError, ValueError):
                continue
            name = str(v).strip()
            if name:
                by_id[cid] = name
        if by_id:
            return ClassNames(
                path=path, mode="explicit", names=[by_id[k] for k in sorted(by_id)],
                by_id=by_id,
            )
    return None


def _read_names_file(path: Path) -> ClassNames:
    """读取类别文件（classes.txt / *.names / data.yaml / *.json）。

    带 ID 的写法（`0: ship` / YAML 字典 / JSON 字典）是精确映射；
    每行一个名称的写法只标记为 plain，最终是否按行号对应由标注 ID 决定。
    """
    try:
        p = storage.resolve_file(str(path))
    except (storage.PathNotAllowed, storage.PathNotFound) as exc:
        raise ImportDataError(f"类别文件不可用：{exc}") from exc

    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8-sig")) or {}
        except Exception as exc:  # noqa: BLE001
            raise ImportDataError(f"读取类别 YAML 失败：{p}: {exc}") from exc
        raw = data.get("names") if isinstance(data, dict) else None
        parsed = _from_mapping(raw, str(p))
        if parsed is None:
            raise ImportDataError(f"类别 YAML 缺少 names：{p}")
        return parsed

    if suffix == ".json":
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            raise ImportDataError(f"读取类别 JSON 失败：{p}: {exc}") from exc
        raw = data.get("names") if isinstance(data, dict) and "names" in data else data
        parsed = _from_mapping(raw, str(p))
        if parsed is None:
            raise ImportDataError(f"类别 JSON 缺少可用的 names：{p}")
        return parsed

    # 每行一个名称；也接受 `0: ship` / `0=ship` / `0 ship` 这种带 id 的写法。
    plain: list[str] = []
    indexed: dict[int, str] = {}
    for line in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        m = re.match(r"^(\d+)\s*(?::|=|\s)\s*(.+)$", text)
        if m:
            indexed[int(m.group(1))] = m.group(2).strip()
        else:
            plain.append(text)
    if indexed and plain:
        raise ImportDataError(
            f"类别文件混用了带 ID 和不带 ID 的行，无法判断对应关系：{p}"
        )
    if indexed:
        by_id = {k: v for k, v in indexed.items() if v}
        if not by_id:
            raise ImportDataError(f"类别文件是空的：{p}")
        return ClassNames(
            path=str(p), mode="explicit",
            names=[by_id[k] for k in sorted(by_id)], by_id=by_id,
        )
    if plain:
        return ClassNames(path=str(p), mode="plain", names=plain)
    raise ImportDataError(f"类别文件是空的：{p}")


def _yolo_classes(root: Path, labels: Path,
                  classes_path: str | Path | None = None) -> ClassNames:
    """查找并读取类别文件。

    显式指定时格式错误直接报错；自动发现时依次尝试常见文件名，单个文件不可用
    不会让整个导入失败，最后用 note 记录原因。没有类别文件也不阻断导入：
    ID 原样带到映射表，由用户确认语义。
    """
    if classes_path:
        return _read_names_file(Path(str(classes_path)))

    candidates: list[Path] = []
    for directory in (root, labels):
        candidates.extend(directory / n for n in _CLASS_FILE_NAMES)
        candidates.extend(directory / n for n in ("data.yaml", "data.yml"))
    seen: set[Path] = set()
    errors: list[str] = []
    for candidate in candidates:
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            parsed = _read_names_file(candidate)
        except ImportDataError as exc:
            errors.append(str(exc))
            continue
        if parsed.names:
            return parsed
    return ClassNames(note="；".join(errors[-2:]))


def _split_from_parts(parts: Sequence[str]) -> str:
    for part in parts:
        if part.lower() in _SPLITS:
            return part.lower()
    return ""


def _parse_yolo(path: Path, matcher: _ImageMatcher, materialize: bool,
                classes_path: str | Path | None = None) -> ParseResult:
    result = ParseResult(fmt="yolo-detect")
    root, labels_dir, images_dir = _yolo_dirs(path)
    class_names = _yolo_classes(root, labels_dir, classes_path)

    image_seen: set[int] = set()
    if images_dir is not None:
        for file in sorted(images_dir.rglob("*")):
            if not file.is_file() or file.suffix.lower() not in _IMAGE_EXTS:
                continue
            rel = file.relative_to(images_dir).as_posix()
            row, how = matcher.match(f"images/{rel}")
            if row is None:
                row, how = matcher.match(rel)
            if row is None:
                result.skipped[f"image_{how}"] += 1
                continue
            split = _split_from_parts(Path(rel).parts[:-1])
            _add_image(result, row, split)
            image_seen.add(int(row["id"]))
    else:
        result.warnings.append(
            "没有 images/ 目录，只能从 labels 文件推断；无标签的负样本图不会纳入对比"
        )

    label_files = sorted(labels_dir.rglob("*.txt"))
    if not label_files:
        result.warnings.append("labels 目录里没有 .txt 标签文件")
    for label_file in label_files:
        if label_file.name.lower() in _CLASS_FILE_NAMES:
            continue
        rel = label_file.relative_to(labels_dir).as_posix()
        row, how = matcher.match(f"images/{rel}")
        if row is None:
            row, how = matcher.match(rel)
        if row is None:
            result.skipped[f"label_image_{how}"] += 1
            continue
        img = _add_image(result, row, _split_from_parts(Path(rel).parts[:-1]))
        for lineno, line in enumerate(
            label_file.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                cid = int(float(parts[0]))
            except (ValueError, IndexError):
                result.skipped["invalid_class"] += 1
                continue
            # 先只记 ID；等所有标签读完、知道实际出现的 ID 范围后，
            # 再判断 class.txt 能不能按行号对应（见下方 finalize）。
            cname = ""
            key = f"yolo:{cid}"
            result.classes.setdefault(key, cname)
            result.class_counts[key] += 1
            external_id = f"{rel}#{lineno}"
            width, height = img.width, img.height

            if len(parts) == 5:
                try:
                    cx, cy, bw, bh = (float(v) for v in parts[1:5])
                except ValueError:
                    result.skipped["invalid_columns"] += 1
                    continue
                x1 = (cx - bw / 2) * width
                x2 = (cx + bw / 2) * width
                y1 = (cy - bh / 2) * height
                y2 = (cy + bh / 2) * height
                bbox = _clip_bbox((x1, y1, x2, y2), width, height)
                if bbox is None:
                    result.skipped["degenerate_bbox"] += 1
                    continue
                result.annotations.append(ParsedAnnotation(
                    image_id=img.image_id, class_key=key, class_name=cname,
                    external_id=external_id, bbox=bbox,
                    area=max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]),
                ))
                img.has_annotations = True
                continue

            if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                result.fmt = "yolo-segment"
                try:
                    coords = [float(v) for v in parts[1:]]
                except ValueError:
                    result.skipped["invalid_columns"] += 1
                    continue
                pixel = []
                for i in range(0, len(coords), 2):
                    pixel.append([
                        min(max(coords[i], 0.0), 1.0) * max(0, width - 1),
                        min(max(coords[i + 1], 0.0), 1.0) * max(0, height - 1),
                    ])
                polygon = _polygon_from_points(
                    [v for p in pixel for v in p], width, height, materialize
                )
                if len(polygon) < 3:
                    result.skipped["degenerate_polygon"] += 1
                    continue
                px1, py1, px2, py2 = poly_utils.polygon_bbox(polygon)
                bbox = _clip_bbox((px1, py1, px2, py2), width, height)
                if bbox is None:
                    result.skipped["degenerate_bbox"] += 1
                    continue
                result.annotations.append(ParsedAnnotation(
                    image_id=img.image_id, class_key=key, class_name=cname,
                    external_id=external_id, bbox=bbox,
                    polygon=polygon, area=poly_utils.polygon_area(polygon),
                ))
                img.has_annotations = True
                continue

            result.skipped["invalid_columns"] += 1

    # 类别名最终解析：只有明确了 ID 空间，才把名称贴到对应的源类别上。
    observed = [int(key.split(":", 1)[1]) for key in result.class_counts]
    resolved, names_mode, names_note = class_names.finalize(observed)
    result.class_names = list(class_names.names)
    result.class_names_path = class_names.path
    result.class_names_mode = names_mode
    result.class_names_note = names_note or class_names.note
    for key in result.classes:
        cid = int(key.split(":", 1)[1])
        result.classes[key] = resolved.get(cid, "")
    for ann in result.annotations:
        ann.class_name = resolved.get(int(ann.class_key.split(":", 1)[1]), "")

    if names_mode == "plain_untrusted":
        result.warnings.append(
            f"{names_note} 请在映射表里为每个源 ID 选择名称或项目类别。"
        )
    elif names_mode == "plain_1based":
        result.warnings.append(names_note)
    elif class_names.mode == "none":
        extra = f"（{class_names.note}）" if class_names.note else ""
        result.warnings.append(
            "没有找到 classes.txt / class.txt / data.yaml"
            f"{extra}：源类别只有 ID，请在映射表里选择项目类别或填写名称。"
        )
    elif names_mode == "explicit":
        missing = sorted(set(observed) - set(resolved))
        if missing:
            result.warnings.append(
                "类别文件写明了 ID，但没有覆盖源 ID "
                + "、".join(str(i) for i in missing)
                + "；这些类别请在映射表里确认名称或直接选择项目类别。"
            )

    if not image_seen and images_dir is None:
        for ann in result.annotations:
            result.images[ann.image_id].has_annotations = True
    return result


# --------------------------------------------------------------------------- #
# 预览 / 分类建议
# --------------------------------------------------------------------------- #

def _name_aliases(value: Any) -> set[str]:
    """类别名归一化：大小写、下划线/连字符、简单复数都视为同一个词。"""
    s = _norm_class_name(value)
    if not s:
        return set()
    out = {s}
    if len(s) > 3 and s.endswith("s") and not s.endswith("ss"):
        out.add(s[:-1])
    return out


def _suggest_class(project_classes: Sequence[dict[str, Any]], name: str) -> int | None:
    """按 中文名 / name_en / 同义词 做一次保守的语义匹配。

    只做「完全同名（忽略大小写和分隔符）」和简单复数，避免把 boat 猜成
    bridge 这种误对齐；猜不到的交给用户在映射表里确认。
    """
    targets = _name_aliases(name)
    if not targets:
        return None
    for c in project_classes:
        aliases: set[str] = set()
        for value in (c.get("name"), c.get("name_en"), *(c.get("synonyms_json") or [])):
            aliases |= _name_aliases(value)
        if targets & aliases:
            return int(c["id"])
    return None


def _history_class_suggestions(project_id: str,
                               keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    """从本项目历史导入批次里找「同一个源类别 key 上次映射到哪」。

    只作为建议：class_9 / unused 这类占位名不参与投票；同一个 key 有多次
    不同映射时取票数最多的，并把 conflict 标出来让前端提示用户确认。
    """
    wanted = set(keys)
    if not wanted:
        return {}
    rows = db.query_all(
        "SELECT id, class_map_json, stats_json FROM label_import "
        "WHERE project_id = ? ORDER BY created_at DESC LIMIT 20",
        (project_id,),
    )
    classes = {int(c["id"]): c for c in repo.list_classes(project_id)}
    by_name: dict[str, dict[str, Any]] = {}
    for c in classes.values():
        for value in (c.get("name"), c.get("name_en"), *(c.get("synonyms_json") or [])):
            n = _norm_class_name(value)
            if n:
                by_name.setdefault(n, c)

    # 老批次没有 source_names 统计：如果同一批次里「一个目标类别只对应一个源名称」，
    # 可以从 annotation.external_class 反推出源名称（多个源名称时不猜）。
    derived_names: dict[tuple[str, int], str] = {}
    import_ids = [str(row["id"]) for row in rows]
    if import_ids:
        marks = ",".join("?" for _ in import_ids)
        for rec in db.query_all(
            f"SELECT import_id, class_id, COUNT(DISTINCT external_class) AS n, "
            f"MIN(external_class) AS name FROM annotation "
            f"WHERE import_id IN ({marks}) GROUP BY import_id, class_id",
            tuple(import_ids),
        ):
            name = str(rec["name"] or "").strip()
            if rec["class_id"] is None or int(rec["n"] or 0) != 1:
                continue
            if name and not _is_placeholder_name(name):
                derived_names[(str(rec["import_id"]), int(rec["class_id"]))] = name

    votes: dict[str, Counter] = defaultdict(Counter)
    source_votes: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        batch_id = str(row["id"])
        try:
            cm = json.loads(row["class_map_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            cm = {}
        if isinstance(cm, dict):
            for key, entry in cm.items():
                if key not in wanted or not isinstance(entry, dict) or entry.get("skip"):
                    continue
                if entry.get("class_id") is not None:
                    try:
                        cid = int(entry["class_id"])
                    except (TypeError, ValueError):
                        continue
                    c = classes.get(cid)
                    if c is None or _is_junk_class_name(c["name"]):
                        continue
                    votes[key][f"id:{cid}"] += 1
                    derived = derived_names.get((batch_id, cid))
                    if derived:
                        source_votes[key][derived] += 1
                    continue
                new = entry.get("new")
                if not isinstance(new, dict):
                    continue
                name = str(new.get("name") or "").strip()
                if not name or _is_junk_class_name(name):
                    continue
                c = by_name.get(_norm_class_name(name))
                if c is not None:
                    votes[key][f"id:{int(c['id'])}"] += 1
                    derived = derived_names.get((batch_id, int(c["id"])))
                    if derived:
                        source_votes[key][derived] += 1
                else:
                    votes[key][f"new:{name}"] += 1
        # 上次导入时用户确认过的源名称：下次遇到同一 ID 直接带出来。
        try:
            stats = json.loads(row["stats_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            stats = {}
        names = stats.get("source_names") if isinstance(stats, dict) else None
        if isinstance(names, dict):
            for key, value in names.items():
                name = str(value or "").strip()
                if key in wanted and name and not _is_placeholder_name(name):
                    source_votes[key][name] += 1

    out: dict[str, dict[str, Any]] = {}
    for key in wanted:
        counter = votes.get(key)
        source = source_votes.get(key)
        if not counter and not source:
            continue
        entry: dict[str, Any] = {
            "votes": 0, "total": 0, "conflict": False,
            "class_id": None, "name": "",
        }
        if counter:
            token, top = counter.most_common(1)[0]
            entry["votes"] = int(top)
            entry["total"] = int(sum(counter.values()))
            entry["conflict"] = len(counter) > 1
            if token.startswith("id:"):
                cid = int(token[3:])
                c = classes.get(cid)
                if c is None:
                    continue
                entry["class_id"] = cid
                entry["name"] = c["name"]
            else:
                entry["name"] = token[4:]
                c = by_name.get(_norm_class_name(entry["name"]))
                if c is not None:
                    entry["class_id"] = int(c["id"])
                    entry["name"] = c["name"]
        entry["source_name"] = source.most_common(1)[0][0] if source else ""
        out[key] = entry
    return out


def _existing_import_summary(project_id: str) -> dict[str, Any] | None:
    active = import_store.get_active_import(project_id)
    if not active:
        return None
    return {
        "id": active["id"],
        "name": active.get("name", ""),
        "state": active["state"],
        "stats": active.get("stats_json") or {},
        "annotation_count": import_store.count_import_annotations(active["id"]),
        "image_count": len(import_store.list_import_images(active["id"])),
    }


def _check_limits(files: Sequence[Path]) -> None:
    cfg = get_config()
    max_mb = float(cfg.get("imports.max_file_mb", 512))
    total = 0
    for f in files:
        try:
            total += f.stat().st_size
        except OSError:
            continue
    if total > max_mb * 1024 * 1024:
        raise ImportLimitError(
            f"标签文件合计 {total / 1024 / 1024:.1f}MB，超过上限 {max_mb:.0f}MB；"
            "请拆分数据集或调大 configs/default.yaml 的 imports.max_file_mb"
        )


def _parse(project_id: str, path: Path, fmt: str, *,
           materialize: bool,
           classes_path: str | Path | None = None,
           extra_rows: Sequence[dict[str, Any]] | None = None) -> tuple[ParseResult, _ImageMatcher]:
    rows = repo.list_images(project_id, limit=1_000_000)
    if extra_rows:
        known_ids = {int(r["id"]) for r in rows}
        rows = list(rows) + [r for r in extra_rows if int(r["id"]) not in known_ids]
    if not rows:
        raise ImportDataError("项目里还没有图片，请先索引图片文件夹")
    matcher = _ImageMatcher(rows)
    if fmt == "coco":
        _check_limits(_coco_files(path))
        result = _parse_coco(path, matcher, materialize)
    else:
        root, labels_dir, _ = _yolo_dirs(path)
        files = [root / "classes.txt", root / "data.yaml", root / "data.yml",
                 labels_dir / "classes.txt", *labels_dir.rglob("*.txt")]
        _check_limits([f for f in files if f.is_file()])
        result = _parse_yolo(path, matcher, materialize, classes_path=classes_path)
    if not result.images:
        raise ImportDataError("没有任何图片匹配到当前项目，请检查路径与文件名")
    return result, matcher


def _exif_warnings(result: ParseResult, limit: int = 50) -> list[str]:
    """抽查前 N 张图，提示 EXIF orientation 可能导致坐标偏移。"""
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001
        return []
    bad = 0
    checked = 0
    for img in list(result.images.values())[:limit]:
        row = repo.get_image(img.image_id)
        if not row:
            continue
        checked += 1
        try:
            with Image.open(row["abs_path"]) as im:
                if int(im.getexif().get(274, 1) or 1) != 1:
                    bad += 1
        except Exception:  # noqa: BLE001
            continue
    if bad:
        return [
            f"抽查 {checked} 张图，发现 {bad} 张 EXIF orientation ≠ 1；"
            "若源标签基于未转正图片，坐标会整体偏移，请先确认来源"
        ]
    return []


def preview(project_id: str, path: str | Path, fmt: str = "auto",
            classes_path: str | Path | None = None,
            extra_rows: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    project = repo.get_project(project_id)
    if project is None:
        raise ImportDataError(f"项目不存在：{project_id}")
    p = storage.resolve_under_roots(path)
    actual = detect_format(p) if fmt in ("", "auto") else fmt
    if actual not in ("coco", "yolo", "yolo-detect", "yolo-segment"):
        raise ImportDataError(f"不支持的导入格式：{fmt}")
    base = "coco" if actual == "coco" else "yolo"
    result, _ = _parse(
        project_id, p, base, materialize=False, classes_path=classes_path,
        extra_rows=extra_rows,
    )
    classes = repo.list_classes(project_id)
    history = _history_class_suggestions(project_id, list(result.classes))
    untrusted = result.class_names_mode == "plain_untrusted"
    class_rows = []
    for key, name in result.classes.items():
        name = str(name or "")
        try:
            source_id: int | None = int(key.split(":", 1)[1])
        except (IndexError, ValueError):
            source_id = None
        suggested = _suggest_class(classes, name) if name else None
        suggested_source: str | None = "name" if suggested is not None else None
        hist = history.get(key)
        if suggested is None and hist is not None:
            if hist.get("class_id") is not None:
                suggested = int(hist["class_id"])
                suggested_source = "history"
        suggested_name = name
        if not suggested_name and hist is not None:
            suggested_name = str(hist.get("name") or "")

        if result.fmt == "coco":
            name_source = "coco" if name else "none"
        elif name and result.class_names_mode == "explicit":
            name_source = "explicit"
        elif name and result.class_names_mode in ("plain", "plain_1based"):
            name_source = "class_file"
        else:
            name_source = "none"
        class_rows.append({
            "key": key,
            "source_id": source_id,
            "name": name,
            "count": int(result.class_counts.get(key, 0)),
            "name_source": name_source,
            "name_trusted": bool(name) and not untrusted,
            # 类别文件对不上 ID 时，把文件里的名称作为候选项交给用户选，
            # 但绝不替用户按行号猜一个。
            "candidates": list(result.class_names) if untrusted else [],
            "suggested_class_id": suggested,
            "suggested_name": suggested_name,
            "suggested_source": suggested_source,
            "history": hist,
        })
    class_rows.sort(key=lambda r: (
        r["source_id"] is None, r["source_id"] or 0, r["name"], r["key"],
    ))
    suggestion_counts = {
        "matched": sum(1 for r in class_rows if r["suggested_class_id"] is not None),
        "new": sum(
            1 for r in class_rows
            if r["suggested_class_id"] is None and r["suggested_name"]
        ),
        "unresolved": sum(
            1 for r in class_rows
            if r["suggested_class_id"] is None and not r["suggested_name"]
        ),
    }
    annotations = len(result.annotations)
    max_annotations = int(get_config().get("imports.max_annotations", 100000))
    warnings = list(result.warnings)
    warnings.extend(_exif_warnings(result))
    if annotations > max_annotations:
        warnings.append(
            f"标注数 {annotations} 超过上限 {max_annotations}，导入会被拒绝"
        )
    splits = Counter(img.split or "" for img in result.images.values())
    with_ann = sum(1 for img in result.images.values() if img.has_annotations)
    return {
        "format": result.fmt,
        "path": str(p),
        "images_matched": len(result.images),
        "images_with_annotations": with_ann,
        "images_without_annotations": len(result.images) - with_ann,
        "annotations": annotations,
        "classes": class_rows,
        "classes_file": {
            "path": result.class_names_path,
            "mode": result.class_names_mode,
            "name_count": len(result.class_names),
            "note": result.class_names_note,
        },
        "mapping_suggestions": suggestion_counts,
        "splits": {k or "none": v for k, v in splits.items()},
        "skipped": dict(result.skipped),
        "warnings": warnings,
        "existing_import": _existing_import_summary(project_id),
        "max_annotations": max_annotations,
    }


# --------------------------------------------------------------------------- #
# 导入 / 激活
# --------------------------------------------------------------------------- #

def _resolve_classes(project_id: str, result: ParseResult,
                     class_map: dict[str, Any]) -> dict[str, int]:
    existing = {int(c["id"]): c for c in repo.list_classes(project_id)}
    mapping: dict[str, int] = {}
    for key, name in result.classes.items():
        entry = class_map.get(key) or {}
        if entry.get("skip"):
            continue
        if entry.get("class_id") is not None:
            cid = int(entry["class_id"])
            if cid not in existing:
                raise ImportDataError(f"类别 id={cid} 不属于项目 {project_id}")
            mapping[key] = cid
            continue
        if isinstance(entry.get("new"), dict):
            info = entry["new"]
            new_name = str(info.get("name") or "").strip()
            if not new_name and not _is_placeholder_name(name):
                # 源名称可信时允许前端只发 new:{}，用源名称建类。
                new_name = str(name or "").strip()
            if not new_name:
                raise ImportDataError(
                    f"源类别 {key} 还没有名称，无法新建类别；"
                    "请在映射表里选择项目类别，或填写真实的中文/英文类别名"
                )
            if _is_placeholder_name(new_name):
                raise ImportDataError(
                    f"源类别 {key} 的新类别名还是占位名「{new_name}」。"
                    "请选择项目里已有的类别，或填写真实类别名，"
                    "避免导入后与模型推理类别对不上。"
                )
            # 用户可能手填了项目里已有的英文名/同义词：先按语义找一次，
            # 找到就复用，避免出现「船 / boat」两条类别。
            matched = _suggest_class(list(existing.values()), new_name)
            if matched is not None:
                mapping[key] = matched
                continue
            cls = repo.find_or_create_class(
                project_id, name=new_name, name_en=str(info.get("name_en") or "")
            )
            mapping[key] = int(cls["id"])
            existing[int(cls["id"])] = cls
            continue
        # 没给映射：默认跳过，避免悄悄导入到错误类别
    return mapping


def _staging_rows(anns: Sequence[ParsedAnnotation], class_ids: dict[str, int],
                  import_id: str, deleted_at: float, fmt: str) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    masks: list[dict] = []
    for ann in anns:
        cid = class_ids.get(ann.class_key)
        if cid is None:
            continue
        mask_index = -1
        if ann.mask_rle is not None:
            mask_index = len(masks)
            masks.append(ann.mask_rle)
        x1, y1, x2, y2 = ann.bbox
        rows.append({
            "image_id": ann.image_id, "class_id": cid,
            "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
            "polygon_json": json.dumps(ann.polygon or [], ensure_ascii=False),
            "mask_index": mask_index, "area": float(ann.area),
            "score": 0.0, "clip_score": 0.0, "source": "imported",
            "model": "dataset-import",
            "prompt": f"{fmt}:{ann.class_name}",
            "import_id": import_id, "external_id": ann.external_id,
            "external_class": ann.class_name, "version": 1,
            "deleted_at": deleted_at, "created_at": deleted_at,
            "updated_at": deleted_at,
        })
    return rows, masks


def _recover_stale() -> None:
    ids = import_store.stale_pending_imports(db.now() - 600)
    for iid in ids:
        rec = import_store.get_import(iid)
        if not rec:
            continue
        image_ids = import_store.list_import_image_ids(iid)
        import_store.soft_delete_import_annotations(iid, only_unedited=False)
        import_store.purge_import_annotations(iid)
        import_store.delete_import_images(iid)
        import_store.mark_import_failed(iid, "导入中断（启动恢复）")
        _remove_staging(rec["project_id"], iid)
        import_store.recompute_image_statuses(image_ids)


def _remove_staging(project_id: str, import_id: str) -> None:
    try:
        shutil.rmtree(storage.import_staging_dir(project_id, import_id), ignore_errors=True)
    except Exception:  # noqa: BLE001
        logger.warning("清理导入暂存目录失败 project=%s import=%s", project_id, import_id)


def _apply_source_names(result: ParseResult,
                        source_names: dict[str, str] | None) -> dict[str, str]:
    """把用户在映射表里确认的源类别名写回解析结果。

    只影响 `external_class` / 新类别默认名，不改变类别 key 和标注几何。
    对 class.txt 与标注 ID 对不上的数据集，这是唯一可靠的语义来源。
    返回实际生效的映射，供批次 stats 记录、下次导入时作为建议。
    """
    if not source_names:
        return {}
    clean: dict[str, str] = {}
    for key, value in source_names.items():
        key = str(key)
        name = str(value or "").strip()
        if key in result.classes and name and not _is_placeholder_name(name):
            clean[key] = name
    if not clean:
        return {}
    result.classes.update(clean)
    for ann in result.annotations:
        if ann.class_key in clean:
            ann.class_name = clean[ann.class_key]
    return clean


def run_import(project_id: str, path: str | Path, *, fmt: str = "auto",
               class_map: dict[str, Any] | None = None,
               replace_existing: bool = True, name: str = "",
               classes_path: str | Path | None = None,
               source_names: dict[str, str] | None = None) -> dict[str, Any]:
    project = repo.get_project(project_id)
    if project is None:
        raise ImportDataError(f"项目不存在：{project_id}")
    _recover_stale()
    p = storage.resolve_under_roots(path)
    actual = detect_format(p) if fmt in ("", "auto") else fmt
    if actual not in ("coco", "yolo", "yolo-detect", "yolo-segment"):
        raise ImportDataError(f"不支持的导入格式：{fmt}")
    base = "coco" if actual == "coco" else "yolo"

    pending = import_store.get_pending_import(project_id)
    if pending:
        raise ImportConflict(f"项目已有正在进行的导入批次 {pending['id']}，请稍后再试")
    active = import_store.get_active_import(project_id)
    if active and not replace_existing:
        raise ImportConflict(
            f"项目已有 active 导入批次 {active['id']}；如需替换请显式勾选 replace_existing"
        )
    old_id = active["id"] if active else None
    if old_id:
        from . import comparison_store  # 避免循环导入

        if comparison_store.open_comparison_for_import(old_id):
            raise ImportConflict(
                "该导入批次还有未关闭的对比任务，请先关闭/删除对比再替换"
            )

    class_map = class_map or {}
    result, _ = _parse(
        project_id, p, base, materialize=True, classes_path=classes_path,
    )
    applied_source_names = _apply_source_names(result, source_names)
    max_annotations = int(get_config().get("imports.max_annotations", 100000))
    if len(result.annotations) > max_annotations:
        raise ImportLimitError(
            f"标注数 {len(result.annotations)} 超过上限 {max_annotations}；"
            "请拆分数据集或调大 configs/default.yaml 的 imports.max_annotations"
        )
    class_ids = _resolve_classes(project_id, result, class_map)
    # 导入会自动建类别；给重复的默认色补成可区分的颜色
    repo.normalize_class_colors(project_id)
    kept = [a for a in result.annotations if a.class_key in class_ids]
    skipped_class = len(result.annotations) - len(kept)
    if not kept:
        raise ImportDataError("没有可导入的标注（所有类别都被跳过或未映射）")

    matched_ids = [img.image_id for img in result.images.values()]
    preserved = import_store.edited_external_keys(matched_ids)
    if preserved:
        before = len(kept)
        kept = [a for a in kept if (a.image_id, a.external_id) not in preserved]
        preserved_count = before - len(kept)
    else:
        preserved_count = 0
    if not kept:
        raise ImportDataError("所有源标注都已被人工编辑保留，没有需要重新导入的内容")

    stats: dict[str, Any] = {
        "format": result.fmt,
        "images_matched": len(result.images),
        "annotations": len(kept),
        "skipped_class": skipped_class,
        "preserved_edits": preserved_count,
        "skipped": dict(result.skipped),
        "splits": dict(Counter(img.split or "" for img in result.images.values())),
        "replaced_import": old_id,
    }
    if applied_source_names:
        stats["source_names"] = applied_source_names
    batch = import_store.create_import(
        project_id,
        name=name or f"导入 {result.fmt} · {p.name}",
        fmt=result.fmt, source_path=str(p), class_map=class_map,
    )
    import_id = batch["id"]
    ts = db.now()
    activated = False

    try:
        by_image: dict[int, list[ParsedAnnotation]] = defaultdict(list)
        for ann in kept:
            by_image[ann.image_id].append(ann)
        for image_id, anns in by_image.items():
            rows, masks = _staging_rows(anns, class_ids, import_id, ts, result.fmt)
            if masks:
                storage.write_json_atomic(
                    storage.import_mask_file(project_id, import_id, image_id), masks
                )
            import_store.add_staging_annotations(rows)

        # 记录全部匹配图片（含零标注/负样本）
        flags = [
            (img.image_id, 1 if by_image.get(img.image_id) else 0)
            for img in result.images.values()
        ]
        import_store.add_import_images(import_id, flags)

        # 合并 staging mask 到主文件，记录 annotation_id -> 新 mask_index
        staging_rows = import_store.staging_annotations(import_id)
        rows_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in staging_rows:
            rows_by_image[int(row["image_id"])].append(row)
        mask_updates: list[tuple[int, int]] = []
        for image_id, rows in rows_by_image.items():
            with repo.locked_image(project_id, image_id):
                staging_path = storage.import_mask_file(project_id, import_id, image_id)
                if not staging_path.exists():
                    continue
                staging_masks = json.loads(staging_path.read_text(encoding="utf-8"))
                main_masks = repo.read_masks(project_id, image_id)
                mapping = {
                    old: len(main_masks) + old for old in range(len(staging_masks))
                }
                repo.write_masks(project_id, image_id, [*main_masks, *staging_masks])
                for row in rows:
                    old_idx = int(row.get("mask_index", -1))
                    if old_idx >= 0 and old_idx in mapping:
                        mask_updates.append((int(row["id"]), mapping[old_idx]))
                    elif old_idx >= 0:
                        mask_updates.append((int(row["id"]), -1))

        stats["images_with_annotations"] = sum(1 for v in flags if v[1])
        import_store.activate_import(
            import_id, mask_updates=mask_updates, old_import_id=old_id,
            image_flags=flags, stats=stats,
        )
        activated = True

        # split 只在为空时填充，不覆盖用户已有划分
        import_store.set_image_splits(
            [(img.image_id, img.split) for img in result.images.values()]
        )

        # 图片状态：导入图标记为 imported，但不降级 manual/verified
        statuses = import_store.image_statuses(
            [image_id for image_id, has in flags if has]
        )
        update_ids = [iid for iid, st in statuses.items()
                      if st not in ("manual", "verified", "imported")]
        import_store.set_image_statuses(update_ids, "imported")

        # 替换旧批次：清理旧图状态与孤儿 mask
        if old_id:
            old_ids = set(import_store.list_import_image_ids(old_id))
            new_ids = {image_id for image_id, _ in flags}
            old_only = sorted(old_ids - new_ids)
            if old_only:
                import_store.recompute_image_statuses(old_only)
            for image_id in old_ids:
                try:
                    repo.compact_masks_for_image(project_id, image_id)
                except Exception:  # noqa: BLE001
                    logger.warning("压缩旧导入 mask 失败 image=%s", image_id)

        _remove_staging(project_id, import_id)
        rec = import_store.get_import(import_id) or {}
        return {"import": rec, "stats": stats}
    except Exception as exc:
        logger.exception("导入失败 project=%s import=%s", project_id, import_id)
        if activated:
            # 激活已提交；后处理（split/status/压缩）失败不回滚正式标注，
            # 只记录错误并让用户看到警告。
            import_store.update_import(import_id, error=str(exc)[:2000])
            _remove_staging(project_id, import_id)
            rec = import_store.get_import(import_id) or {}
            return {"import": rec, "stats": stats, "warning": str(exc)}
        import_store.soft_delete_import_annotations(import_id, only_unedited=False)
        import_store.purge_import_annotations(import_id)
        import_store.delete_import_images(import_id)
        import_store.mark_import_failed(import_id, str(exc))
        _remove_staging(project_id, import_id)
        raise


def delete_import(project_id: str, import_id: str) -> dict[str, Any]:
    rec = import_store.get_import(import_id)
    if rec is None or rec["project_id"] != project_id:
        raise ImportDataError(f"导入批次不存在：{import_id}")
    if rec["state"] != "active":
        raise ImportConflict(f"只能删除 active 批次，当前状态 {rec['state']}")
    from . import comparison_store  # 避免循环导入

    if comparison_store.open_comparison_for_import(import_id):
        raise ImportConflict("该导入批次还有未关闭的对比任务，请先关闭/删除对比")
    image_ids = import_store.list_import_image_ids(import_id)
    removed = import_store.soft_delete_import_annotations(import_id, only_unedited=True)
    import_store.delete_import_images(import_id)
    import_store.mark_import_deleted(import_id)
    import_store.recompute_image_statuses(image_ids)
    for image_id in image_ids:
        try:
            repo.compact_masks_for_image(project_id, image_id)
        except Exception:  # noqa: BLE001
            logger.warning("删除批次后压缩 mask 失败 image=%s", image_id)
    return {"ok": True, "removed": removed, "images": len(image_ids)}
