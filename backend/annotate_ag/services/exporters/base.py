"""导出器公共类型与调度。

导出的输入是一份「已经和数据库解耦」的快照（ExportImage / ExportAnnotation），
这样每种格式的 writer 都只关心格式本身，不碰 DB，也便于单元测试。
"""

from __future__ import annotations

import json
import logging
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .split import SplitOptions, class_distribution

logger = logging.getLogger(__name__)

# 支持的导出格式
FORMATS = ("yolo-detect", "yolo-segment", "coco", "voc", "labelme")


@dataclass
class ExportAnnotation:
    class_id: int
    bbox: tuple[float, float, float, float]        # 原图像素 xyxy
    polygon: list[list[float]] | None = None       # 原图像素点列
    rle: dict | None = None                        # 未压缩 COCO RLE
    score: float = 0.0
    source: str = "auto"
    area: float = 0.0


@dataclass
class ExportImage:
    image_id: int
    path: Path
    rel_path: str
    width: int
    height: int
    split: str = ""
    annotations: list[ExportAnnotation] = field(default_factory=list)


@dataclass
class ExportOptions:
    fmt: str = "yolo-detect"
    split: SplitOptions = field(default_factory=SplitOptions)
    image_mode: str = "copy"            # copy | symlink | none
    polygon_smooth: str = "medium"      # none | low | medium | high | ultra
    max_polygon_points: int = 200
    only_verified: bool = False         # 只导出人工确认过的（训练集质量）
    include_empty: bool = True          # 是否导出无标注的图（当背景负样本）
    clean: bool = True                  # 导出前清空目标目录
    # 可选的取消/超时检查：每张图写盘前后调用一次；抛异常即中止导出。
    # 只在进程内使用（Agent 工具），不参与任何序列化。
    should_stop: Callable[[], None] | None = None
    # 写入 dataset_stats.json 的附加元数据（项目归属、导出时间等），供历史查询用。
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.fmt not in FORMATS:
            raise ValueError(f"不支持的导出格式 {self.fmt!r}，可选：{FORMATS}")
        if self.image_mode not in ("copy", "symlink", "none"):
            raise ValueError(f"image_mode 必须是 copy/symlink/none，收到 {self.image_mode!r}")


@dataclass
class ExportResult:
    out_dir: str
    fmt: str
    counts: dict[str, int] = field(default_factory=dict)
    class_distribution: dict[str, dict[int, int]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    sample_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_dir": self.out_dir,
            "format": self.fmt,
            "counts": self.counts,
            "class_distribution": self.class_distribution,
            "warnings": self.warnings,
            "stats": self.stats,
            "sample_files": self.sample_files,
        }


def unique_stems(images: Sequence[ExportImage]) -> dict[int, str]:
    """给每张图一个在导出目标里唯一的文件名主干（不含扩展名）。

    项目允许不同子目录出现同名文件（`a/x.png` 与 `b/x.png`）。COCO/LabelMe
    这类把图片扁平放到导出目录（或按主干命名 JSON）的格式，直接用 `stem`
    会互相覆盖；冲突时追加 `image_id` 保证唯一。
    """
    used: set[str] = set()
    out: dict[int, str] = {}
    for img in images:
        stem = Path(img.rel_path).stem or "image"
        name = stem
        if name in used:
            name = f"{stem}_{img.image_id}"
        n = 2
        while name in used:
            name = f"{stem}_{img.image_id}_{n}"
            n += 1
        used.add(name)
        out[img.image_id] = name
    return out


@dataclass
class ExportContext:
    """writer 拿到的一切。"""

    out_dir: Path
    classes: list[dict[str, Any]]         # [{id, name, name_en, color}, ...] 顺序即类别顺序
    images: list[ExportImage]
    options: ExportOptions
    result: ExportResult

    # --- 共用工具 ---

    @property
    def class_name_by_id(self) -> dict[int, str]:
        return {int(c["id"]): str(c["name"]) for c in self.classes}

    def class_index(self, class_id: int) -> int:
        """YOLO 用的连续类别下标（0..N-1），与 classes 列表顺序一致。

        直接拿数据库 id 当 YOLO 类别号是错的——id 会因为删除类别而出现空洞，
        训练时就会出现越界的类别号。
        """
        for i, c in enumerate(self.classes):
            if int(c["id"]) == int(class_id):
                return i
        return -1

    def warn(self, msg: str) -> None:
        if msg not in self.result.warnings:
            self.result.warnings.append(msg)

    def place_image(self, img: ExportImage, dst: Path) -> bool:
        """按 image_mode 把原图放到目标位置。"""
        # 导出可能持续几分钟；每张图写盘前检查一次 deadline/取消。
        # 不杀线程，已写完的文件保持完整，未处理的图不再开始。
        if self.options.should_stop is not None:
            self.options.should_stop()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if self.options.image_mode == "none":
            return False
        try:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if self.options.image_mode == "symlink":
                dst.symlink_to(img.path)
            else:
                shutil.copy2(img.path, dst)
            return True
        except OSError as exc:
            self.warn(f"图片写入失败 {img.path.name}: {exc}")
            return False


class FormatWriter(ABC):
    """一种导出格式。"""

    fmt: str = ""
    #: 该格式是否使用 train/val/test 目录结构
    uses_splits: bool = True

    @abstractmethod
    def write(self, ctx: ExportContext) -> None:
        """把 ctx.images 写成目标格式，结果写进 ctx.result。"""

    # 有些格式会额外产出一份汇总文件（COCO 的 json），在这里返回路径
    def extra_files(self) -> list[str]:
        return []


# --------------------------------------------------------------------------- #
# 调度
# --------------------------------------------------------------------------- #

def export_dataset(
    *,
    out_dir: str | Path,
    classes: list[dict[str, Any]],
    images: list[ExportImage],
    options: ExportOptions,
) -> ExportResult:
    """导出入口。按 options.fmt 选 writer 并执行。"""
    options.validate()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if options.clean and out.exists():
        _clean_dir(out)

    result = ExportResult(out_dir=str(out), fmt=options.fmt)

    # 过滤：无标注的图与「仅导出已确认」
    kept: list[ExportImage] = []
    dropped_empty = 0
    dropped_unverified = 0
    for img in images:
        if options.should_stop is not None:
            options.should_stop()
        anns = list(img.annotations)
        if options.only_verified:
            anns = [a for a in anns if a.source in ("manual", "edited", "verified", "imported")]
            if not anns:
                dropped_unverified += 1
                continue
        if not anns and not options.include_empty:
            dropped_empty += 1
            continue
        kept.append(ExportImage(
            image_id=img.image_id, path=img.path, rel_path=img.rel_path,
            width=img.width, height=img.height, split=img.split, annotations=anns,
        ))

    if dropped_empty:
        result.warnings.append(f"跳过了 {dropped_empty} 张无标注的图片（include_empty=False）")
    if dropped_unverified:
        result.warnings.append(f"跳过了 {dropped_unverified} 张没有人工确认标注的图片")

    # 空类别表是个常见错误，但不该直接炸——很多格式仍可导出，只是没有类别
    if not classes:
        result.warnings.append("类别表为空：导出的数据集没有任何类别定义")

    ctx = ExportContext(
        out_dir=out, classes=list(classes), images=kept, options=options, result=result,
    )

    writer = get_writer(options.fmt)
    writer.write(ctx)

    # 通用产物：类别名清单 + 统计
    _write_classes_txt(ctx)
    result.class_distribution = class_distribution(
        [(img.image_id, [a.class_id for a in img.annotations]) for img in kept],
        {img.image_id: (img.split or "all") for img in kept},
    )
    result.counts = _count_summary(kept)
    _warn_empty_splits(ctx)

    _write_stats(ctx)
    result.sample_files = _sample_files(out)

    return result


def _warn_empty_splits(ctx: ExportContext) -> None:
    """某个 split 为空时明确告警。

    用户做 train/val/test 划分通常就是为了能验证；val 空掉意味着训练时无法评估。
    这类问题必须在报告里说清楚，而不是让人导完了才发现。
    （端到端测试实测出现过：6 张图按 0.7/0.15/0.15 分，val 被饿死成空集。）
    """
    if ctx.options.split.mode != "ratios":
        return
    ratios = ctx.options.split.ratios
    names = ("train", "val", "test")
    total = ctx.result.counts.get("images", 0)
    if total <= 0:
        return

    empty = [
        names[i] for i in range(3)
        if ratios[i] > 0 and ctx.result.counts.get(f"images_{names[i]}", 0) == 0
    ]
    if empty:
        ctx.result.warnings.append(
            f"{'、'.join(empty)} 集为空：可导出图片只有 {total} 张，"
            f"按当前比例分不出这几个子集。请增加数据量，或调整/关闭相应比例。"
        )


def _clean_dir(path: Path) -> None:
    """清空目录内容（保留目录本身）。

    只删除 path 的直接子项，且调用方保证 path 是我们自己创建的导出目录。
    """
    for child in path.iterdir():
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        except OSError as exc:  # noqa: PERF203
            logger.warning("清理导出目录时跳过 %s: %s", child, exc)


def _count_summary(images: Sequence[ExportImage]) -> dict[str, int]:
    counts: dict[str, int] = {"images": len(images), "annotations": 0}
    for img in images:
        counts["annotations"] += len(img.annotations)
        key = img.split or "all"
        counts[f"images_{key}"] = counts.get(f"images_{key}", 0) + 1
    return counts


def _write_classes_txt(ctx: ExportContext) -> None:
    """YOLO / 通用：类别清单，顺序即类别号。"""
    lines = [str(c["name"]) for c in ctx.classes]
    path = ctx.out_dir / "classes.txt"
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_stats(ctx: ExportContext) -> None:
    payload = {
        "format": ctx.options.fmt,
        "classes": [
            {"index": i, "id": c.get("id"), "name": c.get("name"),
             "name_en": c.get("name_en", "")}
            for i, c in enumerate(ctx.classes)
        ],
        "counts": ctx.result.counts,
        "class_distribution": ctx.result.class_distribution,
        "split": {
            "mode": ctx.options.split.mode,
            "seed": ctx.options.split.seed,
            "ratios": list(ctx.options.split.ratios),
            "stratified": ctx.options.split.stratified,
        },
        "polygon_smooth": ctx.options.polygon_smooth,
        "image_mode": ctx.options.image_mode,
        "only_verified": ctx.options.only_verified,
        "include_empty": ctx.options.include_empty,
        "warnings": ctx.result.warnings,
    }
    # 增量元数据：旧调用方不传 meta 时保持原有 stats 结构
    for key in ("project_id", "project_name", "output_name", "exported_at"):
        value = ctx.options.meta.get(key)
        if value:
            payload[key] = value
    (ctx.out_dir / "dataset_stats.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ctx.result.stats = payload


def _sample_files(root: Path, limit: int = 40) -> list[str]:
    """列出一小部分产物文件，前端用来展示「导出长什么样」。"""
    out: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "dataset_stats.json":
            out.append(str(p.relative_to(root)))
            if len(out) >= limit:
                break
    return out


_WRITERS: dict[str, type[FormatWriter]] = {}


def register(writer_cls: type[FormatWriter]) -> type[FormatWriter]:
    _WRITERS[writer_cls.fmt] = writer_cls
    return writer_cls


def get_writer(fmt: str) -> FormatWriter:
    if not _WRITERS:
        _load_writers()
    if fmt not in _WRITERS:
        raise ValueError(f"未注册的导出格式 {fmt!r}，已注册：{sorted(_WRITERS)}")
    return _WRITERS[fmt]()


def _load_writers() -> None:
    """延迟导入，避免循环引用。"""
    from . import coco, labelme, voc, yolo  # noqa: F401
