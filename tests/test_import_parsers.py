"""COCO / YOLO 标签解析：格式变体、跳过规则、mask 与负样本。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from annotate_ag.services import import_store, label_import
from annotate_ag.services import repository as repo
from annotate_ag.utils import rle


def _rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _coco_doc(annotations, categories=None, images=None):
    return {
        "images": images or [
            {"id": 1, "file_name": "0.png", "width": 200, "height": 120},
            {"id": 2, "file_name": "1.png", "width": 200, "height": 120},
            {"id": 3, "file_name": "2.png", "width": 200, "height": 120},
        ],
        "categories": categories or [{"id": 7, "name": "water"}],
        "annotations": annotations,
    }


def _write(tmp_path, doc, name="instances.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _by_path(project_id):
    return {r["rel_path"]: int(r["id"]) for r in repo.list_images(project_id, limit=10)}


def test_compressed_rle_roundtrip_with_pycocotools():
    mu = pytest.importorskip("pycocotools.mask")
    for seed in range(6):
        rng = np.random.default_rng(seed)
        mask = rng.random((23, 31)) > 0.55
        enc = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
        ours = rle.from_coco({"size": list(enc["size"]), "counts": enc["counts"]})
        assert (rle.decode(ours) == mask).all()


def test_compressed_rle_first_pixel_foreground():
    mu = pytest.importorskip("pycocotools.mask")
    mask = np.zeros((10, 12), dtype=np.uint8)
    mask[0, 0] = 1
    mask[3:7, 4:9] = 1
    enc = mu.encode(np.asfortranarray(mask))
    ours = rle.from_coco({"size": list(enc["size"]), "counts": enc["counts"]})
    assert (rle.decode(ours) == mask.astype(bool)).all()
    assert rle.area(ours) == float(mask.sum())


def test_coco_polygon_bbox_multi_segment_and_iscrowd(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    tmp_path = tmp_project_db["cfg"].root
    doc = _coco_doc(
        [
            # 单段 polygon：只存 polygon，不生成 mask
            {"id": 11, "image_id": 1, "category_id": 7,
             "bbox": [10, 10, 80, 40],
             "segmentation": [[10, 10, 90, 10, 90, 50, 10, 50]], "iscrowd": 0},
            # bbox-only：合法导入，polygon 为空
            {"id": 12, "image_id": 2, "category_id": 7,
             "bbox": [100, 20, 50, 30], "segmentation": [], "iscrowd": 0},
            # 多段 polygon：无法用单多边形表达，rasterize 后存 mask
            {"id": 13, "image_id": 3, "category_id": 7,
             "bbox": [10, 10, 90, 40],
             "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50],
                              [60, 10, 100, 10, 100, 50, 60, 50]], "iscrowd": 0},
            # iscrowd：默认跳过
            {"id": 14, "image_id": 1, "category_id": 7,
             "bbox": [10, 60, 20, 20], "segmentation": [], "iscrowd": 1},
            # 未映射的类别：预览可见，导入时计入 skipped_class
            {"id": 15, "image_id": 2, "category_id": 8,
             "bbox": [0, 0, 10, 10], "segmentation": [], "iscrowd": 0},
        ],
        categories=[{"id": 7, "name": "water"}, {"id": 8, "name": "ship"}],
    )
    path = _write(tmp_path, doc)

    preview = label_import.preview(project_id, str(path))
    assert preview["format"] == "coco"
    assert preview["images_matched"] == 3
    assert preview["annotations"] == 4          # 不含 iscrowd
    assert preview["skipped"]["iscrowd"] == 1
    assert {c["name"] for c in preview["classes"]} == {"water", "ship"}
    # 预览不写库
    for image_id in tmp_project_db["image_ids"]:
        assert repo.list_annotations(image_id) == []
    assert import_store.list_imports(project_id) == []

    res = label_import.run_import(
        project_id, str(path),
        class_map={"coco:7": {"new": {"name": "water", "name_en": "water"}}},
    )
    assert res["import"]["state"] == "active"
    assert res["stats"]["annotations"] == 3
    assert res["stats"]["skipped_class"] == 1

    by_path = _by_path(project_id)
    ann0 = repo.list_annotations(by_path["0.png"])
    assert len(ann0) == 1
    assert ann0[0]["source"] == "imported"
    assert ann0[0]["external_id"] == "instances:11"
    assert ann0[0]["external_class"] == "water"
    assert ann0[0]["mask_index"] == -1
    assert len(ann0[0]["polygon_json"]) == 4
    assert ann0[0]["bbox_x1"] == pytest.approx(10) and ann0[0]["bbox_x2"] == pytest.approx(90)

    ann1 = repo.list_annotations(by_path["1.png"])
    assert len(ann1) == 1                    # ship 被跳过
    assert ann1[0]["polygon_json"] == []
    assert ann1[0]["mask_index"] == -1
    assert ann1[0]["bbox_x1"] == pytest.approx(100)
    assert ann1[0]["bbox_y2"] == pytest.approx(50)

    ann2 = repo.list_annotations(by_path["2.png"])
    assert len(ann2) == 1
    assert ann2[0]["mask_index"] >= 0
    assert len(ann2[0]["polygon_json"]) >= 3
    masks = repo.read_masks(project_id, by_path["2.png"])
    assert len(masks) == 1
    # cv2.fillPoly 会把边界像素算进去，面积略大于矩形理论值
    assert rle.area(masks[int(ann2[0]["mask_index"])]) == pytest.approx(3200.0, abs=300.0)

    # 导入图状态：imported；图片批次包含全部 3 张
    rows = {r["id"]: r["status"] for r in repo.list_images(project_id, limit=10)}
    assert rows[by_path["0.png"]] == "imported"
    assert rows[by_path["2.png"]] == "imported"
    batch = import_store.list_import_images(res["import"]["id"])
    assert len(batch) == 3 and all(int(i["has_annotations"]) == 1 for i in batch)


def test_coco_uncompressed_rle_import_keeps_mask(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    tmp_path = tmp_project_db["cfg"].root
    mask = np.zeros((120, 200), dtype=bool)
    mask[20:80, 30:150] = True
    doc = _coco_doc(
        [{
            "id": 21, "image_id": 1, "category_id": 7,
            "bbox": [30, 20, 120, 60],
            "segmentation": {"size": [120, 200], "counts": rle.encode(mask)["counts"]},
            "iscrowd": 0,
        }],
        images=[{"id": 1, "file_name": "0.png", "width": 200, "height": 120}],
    )
    path = _write(tmp_path, doc)

    res = label_import.run_import(
        project_id, str(path),
        class_map={"coco:7": {"new": {"name": "water", "name_en": "water"}}},
    )
    assert res["import"]["state"] == "active"
    image_id = _by_path(project_id)["0.png"]
    ann = repo.list_annotations(image_id)[0]
    assert ann["mask_index"] >= 0
    assert ann["polygon_json"]                    # 从 mask 反推显示轮廓
    masks = repo.read_masks(project_id, image_id)
    restored = rle.decode(masks[int(ann["mask_index"])])
    assert (restored == mask).all()
    assert ann["area"] == pytest.approx(float(mask.sum()))


def test_yolo_detect_segment_split_and_invalid_lines(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    (root / "classes.txt").write_text("water\nship\n", encoding="utf-8")
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "val").mkdir(parents=True)
    (root / "labels" / "train" / "0.txt").write_text(
        "0 0.5 0.5 0.5 0.5\n"          # detect
        "0 0.1 0.1 0.2\n"              # 列数错误
        "x 0.1 0.1 0.2 0.2\n",         # 类别非法
        encoding="utf-8",
    )
    (root / "labels" / "train" / "1.txt").write_text(
        "1 0.5 0.5 0.25 0.25\n", encoding="utf-8"
    )
    (root / "labels" / "val" / "2.txt").write_text(
        "0 0.1 0.1 0.9 0.1 0.9 0.8 0.1 0.8\n", encoding="utf-8"
    )

    preview = label_import.preview(project_id, str(root))
    assert preview["format"] == "yolo-segment"
    assert preview["images_matched"] == 3
    assert preview["annotations"] == 3
    assert preview["skipped"]["invalid_columns"] == 1
    assert preview["skipped"]["invalid_class"] == 1
    assert preview["splits"] == {"train": 2, "val": 1}

    res = label_import.run_import(
        project_id, str(root),
        class_map={
            "yolo:0": {"new": {"name": "water", "name_en": "water"}},
            "yolo:1": {"new": {"name": "ship", "name_en": "ship"}},
        },
    )
    assert res["import"]["state"] == "active"
    assert res["stats"]["annotations"] == 3

    by_path = _by_path(project_id)
    detect = repo.list_annotations(by_path["0.png"])
    assert len(detect) == 1
    assert detect[0]["polygon_json"] == []
    assert detect[0]["bbox_x1"] == pytest.approx(50)
    assert detect[0]["bbox_x2"] == pytest.approx(150)
    assert detect[0]["bbox_y1"] == pytest.approx(30)
    assert detect[0]["bbox_y2"] == pytest.approx(90)
    assert detect[0]["external_class"] == "water"

    segment = repo.list_annotations(by_path["2.png"])
    assert len(segment) == 1
    assert len(segment[0]["polygon_json"]) >= 3
    assert segment[0]["mask_index"] == -1        # 多边形来源不生成 mask
    assert segment[0]["bbox_x1"] == pytest.approx(20, abs=1.5)

    rows = {r["rel_path"]: r for r in repo.list_images(project_id, limit=10)}
    assert rows["0.png"]["split"] == "train"
    assert rows["2.png"]["split"] == "val"


def test_yolo_without_class_file_uses_placeholders(tmp_project_db):
    """没有 classes.txt 时不阻断导入，用 class_<id> 占位交给映射表。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    preview = label_import.preview(project_id, str(root))
    assert preview["annotations"] == 1
    assert preview["classes"][0]["key"] == "yolo:1"
    assert preview["classes"][0]["name"] == "class_1"
    assert any("class_<id>" in w for w in preview["warnings"])

    res = label_import.run_import(
        project_id, str(root),
        class_map={"yolo:1": {"new": {"name": "boat", "name_en": "boat"}}},
    )
    assert res["import"]["state"] == "active"
    rows = repo.list_images(project_id, limit=10)
    anns = [a for r in rows for a in repo.list_annotations(r["id"])]
    assert len(anns) == 1
    boat = [c for c in repo.list_classes(project_id) if c["name"] == "boat"][0]
    assert int(anns[0]["class_id"]) == int(boat["id"])


def test_yolo_singular_class_txt_is_auto_detected(tmp_project_db):
    """class.txt（单数）也要识别，并且不能当成标签文件。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "class.txt").write_text("unused\nboat\n", encoding="utf-8")
    (labels / "0.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    preview = label_import.preview(project_id, str(root))
    assert preview["classes"][0]["name"] == "boat"
    assert not any("class_<id>" in w for w in preview["warnings"])
    assert "label_image_not_found" not in preview["skipped"]


def test_yolo_explicit_class_file_with_ids(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    classes = root / "my_classes.txt"
    classes.write_text("0: ship\n1: boat\n", encoding="utf-8")

    preview = label_import.preview(
        project_id, str(root), classes_path=str(classes),
    )
    assert preview["classes"][0]["key"] == "yolo:1"
    assert preview["classes"][0]["name"] == "boat"
    assert not any("class_<id>" in w for w in preview["warnings"])


def test_yolo_without_images_dir_warns_about_negatives(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "isolated" / "labels"   # 同级没有 images/，无法推断负样本
    labels.mkdir(parents=True)
    (labels / "classes.txt").write_text("water\n", encoding="utf-8")
    (labels / "0.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    preview = label_import.preview(project_id, str(labels))
    assert preview["images_matched"] == 1
    assert any("负样本" in w for w in preview["warnings"])
