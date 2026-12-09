"""COCO 导出。

要点（方案第十节列的「导出格式陷阱」）：
  - `area`：有分割时必须用 **mask 面积**，用框面积会让 COCO 评测的 mAP 失真；
  - `segmentation`：优先用 mask 的未压缩 RLE，退化到多边形；
  - `category_id`：用**连续且稳定**的 1-based 编号，不用数据库 id（会因删类别出现空洞，
    且与 categories 列表对不上时 pycocotools 会静默算错）；
  - 每个 split 单独产出一份 `instances_<split>.json`（COCO 的惯例），
    同时产出一份合并的 `instances_all.json` 方便整体查看。
"""

from __future__ import annotations

import json
from pathlib import Path

from ...utils import rle as rle_utils
from .base import (
    ExportAnnotation,
    ExportContext,
    ExportImage,
    FormatWriter,
    register,
    unique_stems,
)


@register
class CocoWriter(FormatWriter):
    fmt = "coco"
    uses_splits = True

    def write(self, ctx: ExportContext) -> None:
        splits = self._splits_for(ctx)
        file_names = self._place_images(ctx)

        for split in splits:
            subset = [img for img in ctx.images if (img.split or "") == split] \
                if split else list(ctx.images)
            if not subset:
                continue
            name = f"instances_{split}.json" if split else "instances.json"
            self._write_json(ctx, subset, ctx.out_dir / "annotations" / name,
                             split_name=split or "all", file_names=file_names)

        # 合并版：方便肉眼检查与快速统计
        self._write_json(ctx, list(ctx.images),
                         ctx.out_dir / "annotations" / "instances_all.json",
                         split_name="all", file_names=file_names)

    def _place_images(self, ctx: ExportContext) -> dict[int, str]:
        """按 image_mode 把图片放到 `images/`，返回 image_id -> file_name。

        不同子目录可能有同名文件，扁平导出前先用 unique_stems 去重，
        file_name 必须和实际落盘的文件一致，否则训练脚本会找不到图。
        """
        if ctx.options.image_mode == "none":
            return {img.image_id: img.rel_path for img in ctx.images}

        stems = unique_stems(ctx.images)
        img_dir = ctx.out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        names: dict[int, str] = {}
        for img in ctx.images:
            fname = f"{stems[img.image_id]}{Path(img.rel_path).suffix}"
            ctx.place_image(img, img_dir / fname)
            names[img.image_id] = f"images/{fname}"
        return names

    # ------------------------------------------------------------------ #

    def _splits_for(self, ctx: ExportContext) -> list[str]:
        if ctx.options.split.mode == "none":
            return [""]
        present = {img.split for img in ctx.images if img.split}
        return [s for s in ("train", "val", "test") if s in present] or [""]

    def _category_map(self, ctx: ExportContext) -> dict[int, int]:
        """数据库类别 id -> COCO category_id（从 1 开始的连续编号）。"""
        return {int(c["id"]): i + 1 for i, c in enumerate(ctx.classes)}

    def _write_json(self, ctx: ExportContext, images: list[ExportImage],
                    out_path: Path, *, split_name: str,
                    file_names: dict[int, str]) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cat_map = self._category_map(ctx)

        coco_images: list[dict] = []
        coco_anns: list[dict] = []
        ann_id = 1
        dropped = 0

        for img in images:
            # file_name 相对导出根目录：导出图片时指向 images/ 下实际文件，
            # 不导出图片时保留项目内的相对路径。
            file_name = file_names.get(img.image_id, img.rel_path)
            coco_images.append({
                "id": img.image_id,
                "file_name": file_name,
                "width": img.width,
                "height": img.height,
                "split": img.split or "all",
            })

            for ann in img.annotations:
                category_id = cat_map.get(int(ann.class_id))
                if category_id is None:
                    ctx.warn(f"标注引用了不存在的类别 id={ann.class_id}，已跳过")
                    continue

                rec = self._annotation_record(
                    img, ann, ann_id=ann_id, category_id=category_id, ctx=ctx
                )
                if rec is None:
                    dropped += 1
                    continue
                coco_anns.append(rec)
                ann_id += 1

        if dropped:
            ctx.warn(f"{dropped} 条标注因几何信息非法被丢弃")

        payload = {
            "info": {
                "description": f"Annotate_ag export ({split_name})",
                "version": "1.0",
                "year": 2026,
                "contributor": "Annotate_ag",
                # 注明来源，便于复现
                "source": "SAM3 + Annotate_ag",
            },
            "licenses": [],
            "images": coco_images,
            "annotations": coco_anns,
            "categories": [
                {"id": i + 1, "name": str(c["name"]), "supercategory": "object"}
                for i, c in enumerate(ctx.classes)
            ],
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        ctx.result.counts[f"coco_json_{split_name}"] = len(coco_anns)

    def _annotation_record(
        self, img: ExportImage, ann: ExportAnnotation, *, ann_id: int,
        category_id: int, ctx: ExportContext,
    ) -> dict | None:
        x1, y1, x2, y2 = (float(v) for v in ann.bbox[:4])
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)

        segmentation: list | dict | None = None
        area = 0.0

        # 优先用 mask：area 必须与 segmentation 一致，否则评测会失真
        if ann.rle is not None:
            try:
                segmentation = rle_utils.to_coco(ann.rle, compressed=False)
                area = rle_utils.area(ann.rle)
            except Exception:  # noqa: BLE001
                segmentation = None

        if segmentation is None and ann.polygon:
            pts = [[float(x), float(y)] for x, y in ann.polygon]
            if len(pts) >= 3:
                segmentation = [v for p in pts for v in p]
                area = _shoelace(pts)

        if segmentation is None:
            # 没有分割信息时退化成框（COCO 允许只有 bbox）
            segmentation = []
            area = w * h

        if w <= 0 or h <= 0:
            return None

        return {
            "id": ann_id,
            "image_id": img.image_id,
            "category_id": category_id,
            "bbox": [x1, y1, w, h],
            "area": float(area),
            "segmentation": segmentation,
            "iscrowd": 0,
            # 非标准字段：保留来源与置信度，便于复核时追溯（pycocotools 会忽略）
            "score": float(ann.score),
            "source": ann.source,
        }


def _shoelace(pts: list[list[float]]) -> float:
    n = len(pts)
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0
