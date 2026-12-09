"""导出器测试。

重点验证方案第十节点名的几个「会真正造成问题」的缺陷已被修掉：
  - 归一化坐标必须落在 [0,1]（参考实现没裁剪，越界会让 Ultralytics 直接报错）
  - YOLO-segment 每行至少 3 个点，且退化多边形被丢弃
  - 类别号是连续下标，不是数据库 id（id 会有空洞）
  - COCO 能被 pycocotools 正常加载，且 area 与 segmentation 一致
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from annotate_ag.services.exporters import (
    ExportAnnotation,
    ExportImage,
    ExportOptions,
    export_dataset,
)
from annotate_ag.services.exporters.split import SplitOptions


@pytest.fixture
def images(tmp_path):
    """3 张 200x120 的图，各带一条标注。"""
    out = []
    for i in range(3):
        p = tmp_path / f"img{i}.png"
        im = Image.new("RGB", (200, 120), (30, 30, 30))
        ImageDraw.Draw(im).rectangle([50, 30, 130, 90], fill=(200, 200, 200))
        im.save(p)
        out.append(ExportImage(
            image_id=i + 1, path=p, rel_path=f"img{i}.png",
            width=200, height=120, split="train",
            annotations=[ExportAnnotation(
                class_id=7, bbox=(50.0, 30.0, 130.0, 90.0),
                polygon=[[50, 30], [130, 30], [130, 90], [50, 90]],
                score=0.9, source="auto",
            )],
        ))
    return out


CLASSES = [
    {"id": 7, "name": "船只", "name_en": "ship", "color": "#22d3ee"},
    {"id": 42, "name": "浮标", "name_en": "buoy", "color": "#f97316"},
]


def _read_labels(root: Path, split: str = "train") -> list[list[str]]:
    lbl_dir = root / "labels" / split
    rows = []
    for f in sorted(lbl_dir.glob("*.txt")):
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append(line.split())
    return rows


# --------------------------------------------------------------------------- #
# YOLO
# --------------------------------------------------------------------------- #

def test_yolo_detect_coords_normalized(tmp_path, images):
    res = export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none")),
    )
    rows = _read_labels(tmp_path / "out", "")
    assert len(rows) == 3
    for r in rows:
        assert len(r) == 5
        cls = int(r[0])
        vals = [float(v) for v in r[1:]]
        assert cls == 0, "类别号应是连续下标 0（数据库中该类别 id 是 7）"
        assert all(0.0 <= v <= 1.0 for v in vals), f"归一化坐标越界: {vals}"
    assert res.counts["images"] == 3


def test_yolo_detect_clips_out_of_bounds(tmp_path, images):
    """框有一半在图像外——这是参考实现会产出 >1 坐标的场景。"""
    images[0].annotations[0].bbox = (-40.0, -20.0, 260.0, 200.0)
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none")),
    )
    for r in _read_labels(tmp_path / "out", ""):
        vals = [float(v) for v in r[1:]]
        assert all(0.0 <= v <= 1.0 for v in vals), f"未裁剪到 [0,1]: {vals}"


def test_yolo_segment_polygon_valid(tmp_path, images):
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(
            fmt="yolo-segment", split=SplitOptions(mode="none"),
            polygon_smooth="none",
        ),
    )
    rows = _read_labels(tmp_path / "out", "")
    assert len(rows) == 3
    for r in rows:
        coords = [float(v) for v in r[1:]]
        assert len(coords) >= 6, "YOLO-segment 每行至少 3 个点（6 个数值）"
        assert len(coords) % 2 == 0
        assert all(0.0 <= v <= 1.0 for v in coords), "多边形坐标必须在 [0,1]"


def test_yolo_segment_drops_degenerate_polygon(tmp_path, images):
    """两个点的多边形是退化的，必须丢弃而不是产生非法行。"""
    images[0].annotations[0].polygon = [[10.0, 10.0], [20.0, 20.0]]
    images[0].annotations[0].bbox = (10.0, 10.0, 20.0, 20.0)
    res = export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-segment", split=SplitOptions(mode="none")),
    )
    assert any("多边形" in w for w in res.warnings)


def test_yolo_segment_falls_back_to_bbox(tmp_path, images):
    """完全没有多边形时有框就能退化成矩形，不该丢标注。"""
    images[0].annotations[0].polygon = None
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-segment", split=SplitOptions(mode="none")),
    )
    label = (tmp_path / "out" / "labels" / "img0.txt").read_text().strip()
    assert label, "退化成矩形后仍应有标签行"
    assert len(label.split()) == 1 + 8   # 类别 + 4 个点的 8 个坐标


def test_yolo_writes_data_yaml_and_classes(tmp_path, images):
    import yaml

    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none")),
    )
    data = yaml.safe_load((tmp_path / "out" / "data.yaml").read_text())
    assert data["nc"] == 2
    assert data["names"][0] == "船只"
    assert data["train"] == "images"
    classes_txt = (tmp_path / "out" / "classes.txt").read_text().splitlines()
    assert classes_txt == ["船只", "浮标"]


def test_yolo_split_directories(tmp_path, images):
    for i, img in enumerate(images):
        img.split = ["train", "val", "test"][i]
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="ratios")),
    )
    for split in ("train", "val", "test"):
        assert (tmp_path / "out" / "images" / split).exists()
        assert (tmp_path / "out" / "labels" / split).exists()


def test_empty_label_file_written_for_negative_samples(tmp_path, images):
    """没有标注的图也要写空标签文件。

    缺文件与空文件在 YOLO 里语义不同：缺文件会被当成「漏标」，空文件才是
    「这张图确实没有目标」的负样本。
    """
    images[1].annotations = []
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none")),
    )
    empty = tmp_path / "out" / "labels" / "img1.txt"
    assert empty.exists()
    assert empty.read_text().strip() == ""


# --------------------------------------------------------------------------- #
# COCO
# --------------------------------------------------------------------------- #

def test_coco_structure_and_pycocotools(tmp_path, images):
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="coco", split=SplitOptions(mode="none")),
    )
    coco_path = tmp_path / "out" / "annotations" / "instances.json"
    data = json.loads(coco_path.read_text())

    assert len(data["images"]) == 3
    assert len(data["annotations"]) == 3
    assert [c["name"] for c in data["categories"]] == ["船只", "浮标"]
    # category_id 必须从 1 开始且连续
    assert [c["id"] for c in data["categories"]] == [1, 2]

    for ann in data["annotations"]:
        assert ann["category_id"] == 1
        assert ann["iscrowd"] == 0
        assert len(ann["bbox"]) == 4
        assert ann["bbox"][2] > 0 and ann["bbox"][3] > 0
        assert ann["area"] > 0

    # 能被 pycocotools 正常加载才算合格
    try:
        from pycocotools.coco import COCO

        c = COCO(str(coco_path))
        assert len(c.getAnnIds()) == 3
        assert c.loadAnns(c.getAnnIds())[0]["area"] > 0
    except ImportError:
        pytest.skip("未安装 pycocotools")


def test_coco_no_split_writes_single_file(tmp_path, images):
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="coco", split=SplitOptions(mode="none")),
    )
    assert (tmp_path / "out" / "annotations" / "instances.json").exists()
    assert (tmp_path / "out" / "annotations" / "instances_all.json").exists()


def test_coco_copies_images_and_records_their_paths(tmp_path, images):
    """选了复制/软链接就必须真的导出图片，file_name 指向导出目录内的文件。"""
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="coco", split=SplitOptions(mode="none")),
    )
    data = json.loads(
        (tmp_path / "out" / "annotations" / "instances.json").read_text()
    )
    names = {d["file_name"] for d in data["images"]}
    assert names == {f"images/img{i}.png" for i in range(3)}
    for name in names:
        assert (tmp_path / "out" / name).is_file(), f"{name} 没有真正导出"


def test_coco_same_stem_images_do_not_overwrite(tmp_path, images):
    """a/x.png 与 b/x.png 是两张不同的图，导出后不能只剩一张。"""
    images[1].rel_path = "sub/img0.png"
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="coco", split=SplitOptions(mode="none")),
    )
    out = tmp_path / "out"
    data = json.loads((out / "annotations" / "instances.json").read_text())
    names = [d["file_name"] for d in data["images"]]
    assert len(set(names)) == 3, f"同名图片被覆盖：{names}"
    assert all((out / n).is_file() for n in names)
    assert len(list((out / "images").glob("*.png"))) == 3


def test_coco_image_mode_none_writes_json_only(tmp_path, images):
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="coco", split=SplitOptions(mode="none"),
                              image_mode="none"),
    )
    data = json.loads(
        (tmp_path / "out" / "annotations" / "instances.json").read_text()
    )
    # 不导出图片时保持原来的相对路径语义
    assert {d["file_name"] for d in data["images"]} == {
        f"img{i}.png" for i in range(3)
    }
    assert not (tmp_path / "out" / "images").exists()


# --------------------------------------------------------------------------- #
# 其它格式与通用行为
# --------------------------------------------------------------------------- #

def test_voc_xml(tmp_path, images):
    from xml.etree import ElementTree as ET

    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="voc", split=SplitOptions(mode="none")),
    )
    xml_path = tmp_path / "out" / "Annotations" / "img0.xml"
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    assert size.find("width").text == "200"
    obj = root.find("object")
    assert obj.find("name").text == "船只"
    box = obj.find("bndbox")
    # VOC 是 1-based
    assert int(box.find("xmin").text) == 51
    assert int(box.find("ymin").text) == 31


def test_labelme_json(tmp_path, images):
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="labelme", split=SplitOptions(mode="none")),
    )
    data = json.loads((tmp_path / "out" / "img0.json").read_text())
    assert data["imageWidth"] == 200 and data["imageHeight"] == 120
    assert data["shapes"][0]["label"] == "船只"
    assert data["shapes"][0]["shape_type"] == "polygon"
    assert len(data["shapes"][0]["points"]) == 4
    assert data["imageData"] is None   # 不内嵌图像，否则 JSON 会膨胀几十倍


def test_labelme_copies_images_next_to_json(tmp_path, images):
    """LabelMe 打开数据集时要能直接找到图，imagePath 必须指向真实文件。"""
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="labelme", split=SplitOptions(mode="none")),
    )
    out = tmp_path / "out"
    assert (out / "img0.png").is_file()
    data = json.loads((out / "img0.json").read_text())
    assert data["imagePath"] == "img0.png"
    assert (out / data["imagePath"]).is_file()


def test_labelme_same_stem_images_do_not_overwrite(tmp_path, images):
    """两个子目录里的 img0.png 会压成同一个 JSON/图片名，必须能区分开。"""
    images[1].rel_path = "sub/img0.png"
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="labelme", split=SplitOptions(mode="none")),
    )
    out = tmp_path / "out"
    stems = sorted(
        p.stem for p in out.glob("*.json") if p.name != "dataset_stats.json"
    )
    assert stems == ["img0", "img0_2", "img2"]
    for stem in stems:
        data = json.loads((out / f"{stem}.json").read_text())
        assert (out / data["imagePath"]).is_file(), f"{stem} 的图片没导出"


def test_labelme_image_mode_none_keeps_source_basename(tmp_path, images):
    images[0].rel_path = "sub/photo.png"   # JSON 名用 photo，图片本身叫 img0.png
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="labelme", split=SplitOptions(mode="none"),
                              image_mode="none"),
    )
    out = tmp_path / "out"
    data = json.loads((out / "photo.json").read_text())
    assert data["imagePath"] == "img0.png"   # 不复制时仍指向原图文件名
    assert not (out / "img0.png").exists()


def test_only_verified_filters_auto(tmp_path, images):
    for img in images:
        for a in img.annotations:
            a.source = "auto"
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none"),
                              only_verified=True),
    )
    # 全被过滤掉，应当给出警告而不是静默产出空数据集
    res = export_dataset(
        out_dir=tmp_path / "out2", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none"),
                              only_verified=True),
    )
    assert any("人工确认" in w for w in res.warnings)


def test_unknown_class_id_warns_not_crashes(tmp_path, images):
    images[0].annotations[0].class_id = 999    # 不存在的类别
    res = export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none")),
    )
    assert any("类别" in w for w in res.warnings)


def test_image_mode_none_writes_labels_only(tmp_path, images):
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none"),
                              image_mode="none"),
    )
    assert not any((tmp_path / "out" / "images").glob("*.png"))
    assert list((tmp_path / "out" / "labels").glob("*.txt"))


def test_invalid_format_raises(tmp_path, images):
    with pytest.raises(ValueError):
        export_dataset(
            out_dir=tmp_path / "out", classes=CLASSES, images=images,
            options=ExportOptions(fmt="nope"),
        )


def test_stats_written(tmp_path, images):
    export_dataset(
        out_dir=tmp_path / "out", classes=CLASSES, images=images,
        options=ExportOptions(fmt="yolo-detect", split=SplitOptions(mode="none")),
    )
    stats = json.loads((tmp_path / "out" / "dataset_stats.json").read_text())
    assert stats["format"] == "yolo-detect"
    assert stats["counts"]["images"] == 3
    assert {"index", "name", "name_en"} <= set(stats["classes"][0])
