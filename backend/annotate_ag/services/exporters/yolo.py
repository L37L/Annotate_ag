"""YOLO 导出（detect / segment 两种子格式）。

移植自 Sam3-AN-main/exports/yolo_exporter.py，并修掉三个会真正造成问题的缺陷：
  1. **坐标未裁剪** —— 原实现直接 `x / img_width`，多边形顶点落在图像外时会产出
     >1 的归一化坐标，Ultralytics 直接抛错。这里统一走 `normalize_polygon`（含 clip）。
  2. **类别号用数据库 id** —— 原实现用类别在列表里的下标（尚可），但一旦类别被删除
     或重排就会与 classes.txt 不一致。这里统一用 `class_index()` 取连续下标。
  3. **退化多边形** —— 少于 3 个点或面积过小的多边形必须丢弃（YOLO-segment 会报错），
     原实现未做检查。
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ...utils import polygons as poly_utils
from ...utils import rle as rle_utils
from .base import ExportAnnotation, ExportContext, ExportImage, FormatWriter, register

# 多边形退化判定：归一化后面积小于该值即丢弃（约等于 2x2 像素）
_MIN_NORM_AREA = 1e-6


class _YoloCommon:
    """detect / segment 共用的写盘逻辑。"""

    def _write_yolo(self, ctx: ExportContext, *, segment: bool) -> None:
        opts = ctx.options
        splits = _splits_for(ctx)
        label_dir_names: list[str] = []

        root = ctx.out_dir
        for split in splits:
            img_dir = _images_dir(root, split)
            lbl_dir = _labels_dir(root, split)
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            label_dir_names.append(str(lbl_dir))

        written = 0
        degenerate = 0

        for img in ctx.images:
            split = img.split if img.split in splits else (splits[0] if splits else "")
            img_dir = _images_dir(root, split)
            lbl_dir = _labels_dir(root, split)

            # 图片名冲突：不同子目录可能有同名文件，用 image_id 前缀去重
            stem = Path(img.rel_path).stem
            suffix = Path(img.rel_path).suffix
            fname = f"{stem}{suffix}"
            if (img_dir / fname).exists():
                fname = f"{stem}_{img.image_id}{suffix}"

            ctx.place_image(img, img_dir / fname)

            lines, dropped = self._label_lines(img, ctx, segment=segment)
            degenerate += dropped
            # 即使没有标注也要写（可能为空）的标签文件：YOLO 用它区分
            # 「这张图是负样本」与「这张图漏标了」——缺文件会被当成后者
            (lbl_dir / f"{Path(fname).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            written += 1

        if degenerate:
            ctx.warn(f"{degenerate} 个多边形因点数不足或面积过小被丢弃（YOLO 要求至少 3 个点）")

        _write_data_yaml(ctx, splits)
        ctx.result.counts["images_written"] = written
        ctx.result.counts["labels_written"] = written

    def _label_lines(
        self, img: ExportImage, ctx: ExportContext, *, segment: bool
    ) -> tuple[list[str], int]:
        lines: list[str] = []
        dropped = 0
        w, h = img.width, img.height
        if w <= 0 or h <= 0:
            ctx.warn(f"图片尺寸非法（{w}x{h}），跳过其标签：{img.rel_path}")
            return [], 0

        for ann in img.annotations:
            idx = ctx.class_index(ann.class_id)
            if idx < 0:
                ctx.warn(f"标注引用了不存在的类别 id={ann.class_id}，已跳过")
                continue

            if segment:
                pts = self._polygon_for(ann, ctx)
                if pts is None:
                    dropped += 1
                    continue
                norm = poly_utils.normalize_polygon(
                    pts, w, h, max_points=ctx.options.max_polygon_points
                )
                if norm is None or _polygon_area_norm(norm) < _MIN_NORM_AREA:
                    dropped += 1
                    continue
                flat = " ".join(f"{v:.6f}" for p in norm for v in p)
                lines.append(f"{idx} {flat}")
            else:
                x1, y1, x2, y2 = _clip_bbox(ann.bbox, w, h)
                if x2 <= x1 or y2 <= y1:
                    ctx.warn(f"框退化已跳过：{img.rel_path}")
                    continue
                cx = (x1 + x2) / 2 / w
                cy = (y1 + y2) / 2 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                lines.append(
                    f"{idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                )
        return lines, dropped

    def _polygon_for(self, ann: ExportAnnotation, ctx: ExportContext) -> list | None:
        """取该标注可用于 YOLO-segment 的多边形。

        优先级：已有多边形 -> 从 mask RLE 反推 -> 用框退化成一个矩形。
        最后一档是有意为之：宁可给一个粗糙的矩形，也不要把整条标注丢掉。
        """
        pts = ann.polygon
        if pts is None and ann.rle is not None:
            try:
                mask = rle_utils.decode(ann.rle)
                pts = poly_utils.mask_to_polygon(mask, ctx.options.polygon_smooth)
            except Exception:  # noqa: BLE001
                pts = None

        if pts is not None and len(pts) > 0:
            try:
                pts = poly_utils.smooth_polygon(pts, ctx.options.polygon_smooth)
            except Exception:  # noqa: BLE001
                pass
            if pts and len(pts) >= 3:
                return pts
            # 明确给了 polygon 但少于 3 点：这是坏几何，丢掉并告警；
            # 不要静默用 bbox 顶替（只有 polygon 为空/None 才退化成矩形）。
            return None

        x1, y1, x2, y2 = ann.bbox
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _polygon_area_norm(norm_pts: list[list[float]]) -> float:
    if len(norm_pts) < 3:
        return 0.0
    x = [p[0] for p in norm_pts]
    y = [p[1] for p in norm_pts]
    return abs(sum(x[i] * y[i - 1] - y[i] * x[i - 1] for i in range(len(x)))) / 2


def _clip_bbox(bbox, w: int, h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    x1, x2 = sorted((max(0.0, min(x1, w)), max(0.0, min(x2, w))))
    y1, y2 = sorted((max(0.0, min(y1, h)), max(0.0, min(y2, h))))
    return x1, y1, x2, y2


def _splits_for(ctx: ExportContext) -> list[str]:
    """决定生成哪些 split 目录。

    split 模式为 none 时返回 [""]，即直接用 images/ 与 labels/（单文件夹布局）。
    """
    if ctx.options.split.mode == "none":
        return [""]
    present = {img.split for img in ctx.images if img.split}
    if not present:
        return [""]
    return [s for s in ("train", "val", "test") if s in present]


def _images_dir(root: Path, split: str) -> Path:
    return root / "images" / split if split else root / "images"


def _labels_dir(root: Path, split: str) -> Path:
    return root / "labels" / split if split else root / "labels"


def _write_data_yaml(ctx: ExportContext, splits: list[str]) -> None:
    names = {i: str(c["name"]) for i, c in enumerate(ctx.classes)}
    data: dict = {
        "path": str(ctx.out_dir.resolve()),
        "names": names,
        "nc": len(ctx.classes),
    }
    if splits == [""]:
        data["train"] = "images"
    else:
        for s in splits:
            data[s] = f"images/{s}"

    yaml_path = ctx.out_dir / "data.yaml"
    yaml_path.write_text(
        yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# 注册（必须放在 _YoloCommon 定义之后）
# --------------------------------------------------------------------------- #

@register
class YoloWriter(_YoloCommon, FormatWriter):
    """YOLO 检测格式：`class cx cy w h`（归一化）。"""

    fmt = "yolo-detect"

    def write(self, ctx: ExportContext) -> None:
        self._write_yolo(ctx, segment=False)


@register
class YoloSegmentWriter(_YoloCommon, FormatWriter):
    """YOLO 分割格式：`class x1 y1 x2 y2 ...`（归一化多边形）。"""

    fmt = "yolo-segment"

    def write(self, ctx: ExportContext) -> None:
        self._write_yolo(ctx, segment=True)
