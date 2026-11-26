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
    classes: dict[str, str] = field(default_factory=dict)  # key -> name
    class_counts: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 路径 / 格式
# --------------------------------------------------------------------------- #

def _norm(value: str) -> str:
    s = str(value).replace("\\", "/").strip()
    while s.startswith("./"):
        s = s[2:]
    return s.lstrip("/")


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
    if any(p.glob("*.json")):
        return "coco"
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
    else:
        root, labels, images = path.parent, path, path.parent / "images"
    if not labels.is_dir():
        raise ImportDataError(f"找不到 YOLO labels 目录：{labels}")
    return root, labels, images if images.is_dir() else None


def _read_names_file(path: Path) -> list[str]:
    """读取显式指定的类别文件（classes.txt / *.names / data.yaml）。"""
    try:
        p = storage.resolve_file(str(path))
    except (storage.PathNotAllowed, storage.PathNotFound) as exc:
        raise ImportDataError(f"类别文件不可用：{exc}") from exc

    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001
            raise ImportDataError(f"读取类别 YAML 失败：{p}: {exc}") from exc
        raw = data.get("names") if isinstance(data, dict) else None
        if isinstance(raw, list):
            return [str(v) for v in raw]
        if isinstance(raw, dict):
            return [str(raw[k]) for k in sorted(raw, key=lambda x: int(x))]
        raise ImportDataError(f"类别 YAML 缺少 names：{p}")

    # 每行一个名称；也接受 `0: ship` / `0=ship` / `0 ship` 这种带 id 的写法。
    plain: list[str] = []
    indexed: dict[int, str] = {}
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        m = re.match(r"^(\d+)\s*(?:[:=]|\s)\s*(.+)$", text)
        if m:
            indexed[int(m.group(1))] = m.group(2).strip()
        else:
            plain.append(text)
    if indexed:
        max_id = max(indexed)
        names = [indexed.get(i, f"class_{i}") for i in range(max_id + 1)]
        names.extend(plain)
        return [n for n in names if n]
    if plain:
        return plain
    raise ImportDataError(f"类别文件是空的：{p}")


def _yolo_classes(root: Path, labels: Path,
                  classes_path: str | Path | None = None) -> tuple[list[str], bool]:
    """返回 (names, missing)。

    missing=True 表示没有找到类别名文件。此时不再报错：直接用 class_<id>
    占位，交给下一步的类别映射表；很多 YOLO 导出只带 id，不强行要求 classes.txt。
    """
    if classes_path:
        names = _read_names_file(Path(str(classes_path)))
        return names, False

    names: list[str] = []
    for candidate in (
        *(root / n for n in _CLASS_FILE_NAMES),
        *(labels / n for n in _CLASS_FILE_NAMES),
    ):
        if candidate.is_file():
            names = [ln.strip() for ln in candidate.read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
            break
    if not names:
        for candidate in (root / "data.yaml", root / "data.yml"):
            if not candidate.is_file():
                continue
            try:
                data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            except Exception as exc:  # noqa: BLE001
                raise ImportDataError(f"读取 data.yaml 失败：{candidate}: {exc}") from exc
            raw = data.get("names") if isinstance(data, dict) else None
            if isinstance(raw, list):
                names = [str(v) for v in raw]
            elif isinstance(raw, dict):
                names = [str(raw[k]) for k in sorted(raw, key=lambda x: int(x))]
            if names:
                break
    return names, not names


def _split_from_parts(parts: Sequence[str]) -> str:
    for part in parts:
        if part.lower() in _SPLITS:
            return part.lower()
    return ""


def _parse_yolo(path: Path, matcher: _ImageMatcher, materialize: bool,
                classes_path: str | Path | None = None) -> ParseResult:
    result = ParseResult(fmt="yolo-detect")
    root, labels_dir, images_dir = _yolo_dirs(path)
    names, missing_names = _yolo_classes(root, labels_dir, classes_path)
    if missing_names:
        result.warnings.append(
            "没有找到 classes.txt / data.yaml：类别先用 class_<id> 占位；"
            "可以在“类别文件”里单独指定，或直接在映射表改成项目类别。"
        )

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
            cname = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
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

    if not image_seen and images_dir is None:
        for ann in result.annotations:
            result.images[ann.image_id].has_annotations = True
    return result


# --------------------------------------------------------------------------- #
# 预览 / 分类建议
# --------------------------------------------------------------------------- #

def _suggest_class(project_classes: Sequence[dict[str, Any]], name: str) -> int | None:
    target = name.strip().casefold()
    if not target:
        return None
    for c in project_classes:
        if str(c["name"]).strip().casefold() == target:
            return int(c["id"])
        if str(c.get("name_en") or "").strip().casefold() == target:
            return int(c["id"])
        if target in {str(s).strip().casefold() for s in (c.get("synonyms_json") or [])}:
            return int(c["id"])
    return None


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
           classes_path: str | Path | None = None) -> tuple[ParseResult, _ImageMatcher]:
    rows = repo.list_images(project_id, limit=1_000_000)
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
            classes_path: str | Path | None = None) -> dict[str, Any]:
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
    )
    classes = repo.list_classes(project_id)
    class_rows = []
    for key, name in result.classes.items():
        class_rows.append({
            "key": key,
            "name": name,
            "count": int(result.class_counts.get(key, 0)),
            "suggested_class_id": _suggest_class(classes, name),
        })
    class_rows.sort(key=lambda r: (-r["count"], r["name"]))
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
            new_name = str(info.get("name") or name).strip()
            if not new_name:
                raise ImportDataError(f"类别 {key} 的新名称不能为空")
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


def run_import(project_id: str, path: str | Path, *, fmt: str = "auto",
               class_map: dict[str, Any] | None = None,
               replace_existing: bool = True, name: str = "",
               classes_path: str | Path | None = None) -> dict[str, Any]:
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
