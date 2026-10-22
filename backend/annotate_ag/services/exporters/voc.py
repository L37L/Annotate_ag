"""Pascal VOC 导出：每张图一个 XML。

VOC 不支持分割（只有框），所以有 mask 的标注在这里只导出其外接框。
坐标是 **1-based 且包含边界**（xmin/ymin/xmax/ymax），这是 VOC 的历史约定，
写成 0-based 会让很多老训练框架少算一个像素。
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from .base import ExportContext, ExportImage, FormatWriter, register


@register
class VocWriter(FormatWriter):
    fmt = "voc"
    uses_splits = True

    def write(self, ctx: ExportContext) -> None:
        splits = self._splits_for(ctx)
        names = ctx.class_name_by_id

        for split in splits:
            subset = [i for i in ctx.images if (i.split or "") == split] if split else list(ctx.images)
            out_dir = ctx.out_dir / split if split else ctx.out_dir
            ann_dir = out_dir / "Annotations"
            img_dir = out_dir / "JPEGImages"
            ann_dir.mkdir(parents=True, exist_ok=True)
            img_dir.mkdir(parents=True, exist_ok=True)

            for img in subset:
                stem = Path(img.rel_path).stem
                ctx.place_image(img, img_dir / f"{stem}{Path(img.rel_path).suffix}")
                xml = self._build_xml(img, ctx, names)
                (ann_dir / f"{stem}.xml").write_bytes(
                    ET.tostring(xml, encoding="utf-8", xml_declaration=True)
                )

            self._write_splitset(ctx.out_dir, split, [Path(i.rel_path).stem for i in subset])

        ctx.result.counts["xml_written"] = len(ctx.images)

    def _splits_for(self, ctx: ExportContext) -> list[str]:
        if ctx.options.split.mode == "none":
            return [""]
        present = {i.split for i in ctx.images if i.split}
        return [s for s in ("train", "val", "test") if s in present] or [""]

    def _build_xml(self, img: ExportImage, ctx: ExportContext,
                   names: dict[int, str]) -> ET.Element:
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = img.path.parent.name
        ET.SubElement(root, "filename").text = img.path.name
        ET.SubElement(root, "path").text = str(img.path)

        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = "Annotate_ag"

        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(img.width)
        ET.SubElement(size, "height").text = str(img.height)
        ET.SubElement(size, "depth").text = "3"
        ET.SubElement(root, "segmented").text = "0"

        for ann in img.annotations:
            name = names.get(int(ann.class_id))
            if name is None:
                ctx.warn(f"标注引用了不存在的类别 id={ann.class_id}，已跳过")
                continue
            x1, y1, x2, y2 = (float(v) for v in ann.bbox[:4])
            # 裁剪到图像内并转成 1-based
            x1 = max(0.0, min(x1, img.width - 1))
            x2 = max(0.0, min(x2, img.width - 1))
            y1 = max(0.0, min(y1, img.height - 1))
            y2 = max(0.0, min(y2, img.height - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = str(name)
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            # 非标准但有用：置信度与来源，便于筛选
            ET.SubElement(obj, "score").text = f"{float(ann.score):.4f}"
            ET.SubElement(obj, "source").text = ann.source

            box = ET.SubElement(obj, "bndbox")
            ET.SubElement(box, "xmin").text = str(int(round(x1)) + 1)
            ET.SubElement(box, "ymin").text = str(int(round(y1)) + 1)
            ET.SubElement(box, "xmax").text = str(int(round(x2)) + 1)
            ET.SubElement(box, "ymax").text = str(int(round(y2)) + 1)

        return root

    def _write_splitset(self, root: Path, split: str, stems: list[str]) -> None:
        if not split:
            return
        sets_dir = root / "ImageSets" / "Main"
        sets_dir.mkdir(parents=True, exist_ok=True)
        (sets_dir / f"{split}.txt").write_text(
            "\n".join(stems) + ("\n" if stems else ""), encoding="utf-8"
        )
