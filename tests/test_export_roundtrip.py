"""从真实数据库快照导出并回读的端到端测试。

覆盖：活动标注过滤、polygon / bbox-only / mask-only、负样本图、类别连续下标、
YOLO detect/segment、COCO、VOC、LabelMe、split。
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from annotate_ag.api.exports import _build_snapshot
from annotate_ag.services import repository as repo
from annotate_ag.services.exporters import ExportOptions, export_dataset
from annotate_ag.services.exporters.split import SplitOptions, assign_splits
from annotate_ag.utils import rle


def _classes(pid: str) -> list[dict]:
    return repo.list_classes(pid)


def _read_all(root: Path, pattern: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for path in sorted(root.rglob(pattern)):
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(line.split())
    return rows


def test_export_snapshot_roundtrip(tmp_project_db, tmp_path):
    pid = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"]
    ship = repo.add_class(pid, "船", "ship")
    buoy = repo.add_class(pid, "浮标", "buoy")

    # image0：polygon 标注；image1：mask + bbox、无 polygon；
    # image2：一条已软删除标注 + 本身作为负样本。
    mask = np.zeros((120, 200), dtype=bool)
    mask[30:90, 50:130] = True
    repo.write_masks(pid, image_ids[1], [rle.encode(mask)])
    repo.add_annotation(
        image_ids[0], ship["id"], (50, 30, 130, 90),
        polygon=[[50, 30], [130, 30], [130, 90], [50, 90]],
        score=0.9, source="auto",
    )
    repo.add_annotation(
        image_ids[1], buoy["id"], (50, 30, 130, 90),
        polygon=None, mask_index=0, score=0.8, source="imported",
    )
    repo.add_annotation(
        image_ids[2], ship["id"], (0, 0, 10, 10),
        polygon=[[0, 0], [10, 0], [10, 10], [0, 10]],
        source="manual", deleted_at=1.0,
    )

    images, classes = _build_snapshot(pid)
    assert len(images) == 3
    assert len(images[0].annotations) == 1
    assert len(images[1].annotations) == 1
    assert len(images[2].annotations) == 0
    assert images[1].annotations[0].rle is not None
    class_names = [c["name"] for c in classes]
    assert class_names == ["船", "浮标"]

    # ---- YOLO detect ----
    yolo = tmp_path / "yolo-detect"
    export_dataset(
        out_dir=yolo, classes=classes, images=images,
        options=ExportOptions(
            fmt="yolo-detect", split=SplitOptions(mode="none"),
            image_mode="none",
        ),
    )
    rows = _read_all(yolo / "labels", "*.txt")
    assert len(rows) == 2
    assert sorted(int(r[0]) for r in rows) == [0, 1]
    for row in rows:
        vals = [float(v) for v in row[1:]]
        assert all(0.0 <= v <= 1.0 for v in vals)
    assert (yolo / "labels" / "2.txt").exists()
    assert (yolo / "labels" / "2.txt").read_text().strip() == ""

    # ---- YOLO segment：polygon 与 mask->polygon 都能写 ----
    seg = tmp_path / "yolo-seg"
    export_dataset(
        out_dir=seg, classes=classes, images=images,
        options=ExportOptions(
            fmt="yolo-segment", split=SplitOptions(mode="none"),
            image_mode="none", polygon_smooth="none",
        ),
    )
    seg_rows = _read_all(seg / "labels", "*.txt")
    assert len(seg_rows) == 2
    for row in seg_rows:
        coords = [float(v) for v in row[1:]]
        assert len(coords) >= 6 and len(coords) % 2 == 0
        assert all(0.0 <= v <= 1.0 for v in coords)
    assert (seg / "labels" / "2.txt").read_text().strip() == ""

    # ---- COCO ----
    coco = tmp_path / "coco"
    export_dataset(
        out_dir=coco, classes=classes, images=images,
        options=ExportOptions(
            fmt="coco", split=SplitOptions(mode="none"), image_mode="none",
        ),
    )
    coco_data = json.loads((coco / "annotations" / "instances.json").read_text())
    assert len(coco_data["images"]) == 3
    assert len(coco_data["annotations"]) == 2
    assert [c["id"] for c in coco_data["categories"]] == [1, 2]
    for ann in coco_data["annotations"]:
        assert ann["bbox"][2] > 0 and ann["bbox"][3] > 0
        assert ann["area"] > 0
    try:
        from pycocotools.coco import COCO

        loaded = COCO(str(coco / "annotations" / "instances.json"))
        assert len(loaded.getAnnIds()) == 2
    except ImportError:
        pass

    # ---- VOC ----
    voc = tmp_path / "voc"
    export_dataset(
        out_dir=voc, classes=classes, images=images,
        options=ExportOptions(
            fmt="voc", split=SplitOptions(mode="none"), image_mode="none",
        ),
    )
    xml = ET.parse(voc / "Annotations" / "0.xml").getroot()
    assert xml.find("size").find("width").text == "200"
    objects = xml.findall("object")
    assert len(objects) == 1
    assert objects[0].find("name").text == "船"
    box = objects[0].find("bndbox")
    assert int(box.find("xmin").text) == 51
    assert int(box.find("ymin").text) == 31

    # ---- LabelMe ----
    lm = tmp_path / "labelme"
    export_dataset(
        out_dir=lm, classes=classes, images=images,
        options=ExportOptions(
            fmt="labelme", split=SplitOptions(mode="none"), image_mode="none",
        ),
    )
    lm0 = json.loads((lm / "0.json").read_text())
    assert lm0["imageWidth"] == 200 and lm0["imageHeight"] == 120
    assert lm0["shapes"][0]["label"] == "船"
    assert lm0["shapes"][0]["shape_type"] == "polygon"
    assert lm0["imageData"] is None
    lm1 = json.loads((lm / "1.json").read_text())
    assert lm1["shapes"][0]["label"] == "浮标"

    # ---- 带 split 的导出：所有标签仍应全部写出 ----
    split_opts = SplitOptions(
        mode="ratios", ratios=(0.4, 0.3, 0.3), stratified=True,
    )
    split_result = assign_splits(
        [(img.image_id, [a.class_id for a in img.annotations]) for img in images],
        split_opts,
    )
    for img in images:
        img.split = split_result.assignment.get(img.image_id, "")
    split_out = tmp_path / "split"
    export_dataset(
        out_dir=split_out, classes=classes, images=images,
        options=ExportOptions(
            fmt="yolo-detect", split=split_opts, image_mode="none",
        ),
    )
    split_rows = _read_all(split_out / "labels", "*.txt")
    assert len(split_rows) == 2
    split_dirs = [p.name for p in split_out.glob("labels/*") if p.is_dir()]
    assert split_dirs, "ratios 模式应生成 split 子目录"


def test_preview_and_non_mask_formats_skip_mask_reads(tmp_project_db, monkeypatch):
    """预览只读元数据；yolo-detect/voc/labelme 不需要 RLE mask，避免大项目慢 IO。"""
    from annotate_ag.api import exports as exports_api

    ExportIn = exports_api.ExportIn

    pid = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"]
    ship = repo.add_class(pid, "船", "ship")
    mask = np.zeros((120, 200), dtype=bool)
    mask[30:90, 50:130] = True
    repo.write_masks(pid, image_ids[0], [rle.encode(mask)])
    repo.add_annotation(
        image_ids[0], ship["id"], (50, 30, 130, 90),
        polygon=None, mask_index=0, score=0.9, source="auto",
    )
    read_calls: list[int] = []
    original = repo.read_masks

    def spy(project_id: str, image_id: int):
        read_calls.append(int(image_id))
        return original(project_id, image_id)

    monkeypatch.setattr(repo, "read_masks", spy)

    preview = exports_api.build_export_preview(
        pid,
        ExportIn(export={"format": "yolo-detect", "split_mode": "none", "image_mode": "none"},
                 output_name="preview_only"),
    )
    assert preview["counts"] == {"images": 3, "annotations": 1}
    assert read_calls == [], "预览不应读取 mask 文件"

    detect = exports_api.execute_export(
        pid,
        ExportIn(export={"format": "yolo-detect", "split_mode": "none", "image_mode": "none"},
                 output_name="detect_no_mask"),
    )
    assert detect["counts"]["images"] == 3
    assert read_calls == [], "yolo-detect 导出不应读取 mask 文件"

    coco = exports_api.execute_export(
        pid,
        ExportIn(export={"format": "coco", "split_mode": "none", "image_mode": "none"},
                 output_name="coco_with_mask"),
    )
    assert coco["counts"]["images"] == 3
    assert read_calls == [int(image_ids[0])], "COCO 导出仍需读取 mask 以写 RLE/面积"
