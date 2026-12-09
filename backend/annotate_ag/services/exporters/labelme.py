"""LabelMe 导出：每张图一个 JSON。

LabelMe 的多边形是 `points` + `shape_type: "polygon"`。
为兼容旧版 LabelMe（<4.0 不认识 polygon 类型），低于 4.0 会读不了的场景
可把 `shape_type` 换成 `"polygon"` 以外的方式——这里保持标准写法。
"""

from __future__ import annotations

import json
from pathlib import Path

from .base import ExportContext, ExportImage, FormatWriter, register, unique_stems


@register
class LabelMeWriter(FormatWriter):
    fmt = "labelme"
    uses_splits = True

    def write(self, ctx: ExportContext) -> None:
        splits = self._splits_for(ctx)
        names = ctx.class_name_by_id
        # 同名图（a/x.png 与 b/x.png）不能压成同一个 x.json/x.png
        stems = unique_stems(ctx.images)

        for split in splits:
            subset = [i for i in ctx.images if (i.split or "") == split] if split else list(ctx.images)
            out_dir = ctx.out_dir / split if split else ctx.out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            for img in subset:
                stem = stems[img.image_id]
                image_path = self._place_image(img, ctx, out_dir, stem)
                payload = self._build(img, ctx, names, image_path)
                (out_dir / f"{stem}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        ctx.result.counts["json_written"] = len(ctx.images)

    def _place_image(self, img: ExportImage, ctx: ExportContext,
                     out_dir: Path, stem: str) -> str:
        """把图片放到 JSON 旁边，返回 JSON 里应写的 imagePath。

        image_mode 为 copy/symlink 时导出图片并指向它；为 none 时保持原图
        文件名（LabelMe 打开时需要用户自己找到原图）。
        """
        if ctx.options.image_mode == "none":
            return img.path.name
        fname = f"{stem}{Path(img.rel_path).suffix}"
        if ctx.place_image(img, out_dir / fname):
            return fname
        return img.path.name

    def _splits_for(self, ctx: ExportContext) -> list[str]:
        if ctx.options.split.mode == "none":
            return [""]
        present = {i.split for i in ctx.images if i.split}
        return [s for s in ("train", "val", "test") if s in present] or [""]

    def _build(self, img: ExportImage, ctx: ExportContext,
               names: dict[int, str], image_path: str) -> dict:
        shapes: list[dict] = []
        for ann in img.annotations:
            name = names.get(int(ann.class_id))
            if name is None:
                continue

            if ann.polygon and len(ann.polygon) >= 3:
                points = [[float(x), float(y)] for x, y in ann.polygon]
                shape_type = "polygon"
            else:
                x1, y1, x2, y2 = (float(v) for v in ann.bbox[:4])
                points = [[x1, y1], [x2, y2]]
                shape_type = "rectangle"

            shapes.append({
                "label": str(name),
                "points": points,
                "group_id": None,
                "shape_type": shape_type,
                "flags": {
                    "score": round(float(ann.score), 4),
                    "source": ann.source,
                },
            })

        return {
            "version": "5.5.0",
            "flags": {},
            "shapes": shapes,
            # 不内嵌图像数据：图片本来就随导出一起给出，内嵌会让 JSON 膨胀几十倍
            "imagePath": image_path,
            "imageData": None,
            "imageHeight": img.height,
            "imageWidth": img.width,
        }
