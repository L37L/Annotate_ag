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


def test_yolo_without_class_file_leaves_name_for_mapping(tmp_project_db):
    """没有类别文件时不要编造 class_<id> 名称，交给映射表确认语义。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    preview = label_import.preview(project_id, str(root))
    assert preview["annotations"] == 1
    row = preview["classes"][0]
    assert row["key"] == "yolo:1"
    assert row["source_id"] == 1
    assert row["name"] == ""
    assert row["name_source"] == "none"
    assert row["suggested_class_id"] is None
    assert row["suggested_name"] == ""
    assert preview["classes_file"]["mode"] == "none"
    assert any("只有 ID" in w for w in preview["warnings"])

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


def test_yolo_partial_class_file_is_not_guessed_by_line_number(tmp_project_db):
    """class.txt 只有部分名称、标注 ID 是全局编号时，不能按行号硬套。

    真实例子：class.txt 有 9 行（boat/pontoon/buoy/pier/bridge/architecture/
    islands/shore/pillar），标注里却是 1/9/10/32。旧实现会把 ID 1 叫成
    pontoon、把 9/10/32 叫成 class_9，导入后和模型推理类别完全对不上。
    """
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "label_image"
    labels.mkdir()
    (labels / "class.txt").write_text(
        "boat\npontoon\nbuoy\npier\nbridge\narchitecture\nislands\nshore\npillar",
        encoding="utf-8",
    )
    (labels / "0.txt").write_text(
        "1 0.1 0.1 0.1 0.1\n"
        "9 0.3 0.3 0.1 0.1\n"
        "10 0.5 0.5 0.1 0.1\n"
        "32 0.7 0.7 0.1 0.1\n",
        encoding="utf-8",
    )

    # 真实数据集就是直接选 label_image/ 这一层（同级有 images/）。
    preview = label_import.preview(project_id, str(labels))
    rows = {r["source_id"]: r for r in preview["classes"]}
    assert sorted(rows) == [1, 9, 10, 32]
    assert all(r["name"] == "" for r in rows.values())
    assert all(r["name_trusted"] is False for r in rows.values())
    assert rows[32]["candidates"] == [
        "boat", "pontoon", "buoy", "pier", "bridge",
        "architecture", "islands", "shore", "pillar",
    ]
    assert preview["classes_file"]["mode"] == "plain_untrusted"
    assert preview["classes_file"]["path"].endswith("class.txt")
    assert preview["classes_file"]["name_count"] == 9
    assert any("ID 32" in w and "不是按行号" in w for w in preview["warnings"])


def test_yolo_explicit_ids_with_gaps(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text(
        "32 0.3 0.3 0.2 0.2\n7 0.7 0.7 0.2 0.2\n", encoding="utf-8",
    )
    classes = root / "my_classes.txt"
    classes.write_text(
        "1: boat\n9: pontoon\n10: buoy\n32: pillar\n", encoding="utf-8",
    )

    preview = label_import.preview(
        project_id, str(root), classes_path=str(classes),
    )
    rows = {r["source_id"]: r for r in preview["classes"]}
    assert rows[32]["key"] == "yolo:32"
    assert rows[32]["name"] == "pillar"
    assert rows[32]["name_source"] == "explicit"
    assert rows[32]["candidates"] == []
    assert preview["classes_file"]["mode"] == "explicit"
    # 文件里没有 ID 7：不要编名字，提示用户确认
    assert rows[7]["name"] == ""
    assert any("没有覆盖源 ID 7" in w for w in preview["warnings"])


def test_yolo_plain_class_file_1_based_when_max_id_equals_count(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (labels / "classes.txt").write_text("boat\nbuoy\n", encoding="utf-8")

    preview = label_import.preview(project_id, str(root))
    row = preview["classes"][0]
    assert row["source_id"] == 2
    assert row["name"] == "buoy"
    assert preview["classes_file"]["mode"] == "plain_1based"


def test_yolo_mixed_indexed_and_plain_class_file_is_rejected(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    classes = root / "bad_classes.txt"
    classes.write_text("0: boat\nbuoy\n", encoding="utf-8")

    with pytest.raises(label_import.ImportDataError, match="混用"):
        label_import.preview(project_id, str(root), classes_path=str(classes))


def test_import_rejects_placeholder_new_class_name(tmp_project_db):
    """class_9 这类占位名不能作为新类别写进项目。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text("9 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    with pytest.raises(label_import.ImportDataError, match="占位名"):
        label_import.run_import(
            project_id, str(root),
            class_map={"yolo:9": {"new": {"name": "class_9", "name_en": "class_9"}}},
        )


def test_import_uses_source_names_for_untrusted_class_file(tmp_project_db):
    """class.txt 对不上 ID 时，用户确认的源名称要写进 external_class。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "label_image"
    labels.mkdir()
    (labels / "class.txt").write_text("boat\npontoon\n", encoding="utf-8")
    (labels / "0.txt").write_text("9 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    res = label_import.run_import(
        project_id, str(labels),
        class_map={"yolo:9": {"new": {}}},
        source_names={"yolo:9": "pontoon"},
    )
    assert res["import"]["state"] == "active"
    image_id = _by_path(project_id)["0.png"]
    ann = repo.list_annotations(image_id)[0]
    assert ann["external_class"] == "pontoon"
    pontoon = [c for c in repo.list_classes(project_id) if c["name"] == "pontoon"][0]
    assert int(ann["class_id"]) == int(pontoon["id"])


def test_preview_reuses_previous_import_mapping_as_suggestion(tmp_project_db):
    """历史导入映射要作为建议带出来，同时过滤 class_9 这类占位名。"""
    project_id = tmp_project_db["project"]["id"]
    boat = repo.find_or_create_class(project_id, "船", "boat")
    pontoon = repo.find_or_create_class(project_id, "pontoon", "pontoon")
    from annotate_ag import db

    for class_map in (
        {"yolo:1": {"class_id": int(boat["id"])},
         "yolo:9": {"new": {"name": "pontoon", "name_en": "pontoon"}},
         "yolo:32": {"new": {"name": "class_32", "name_en": "class_32"}}},
        {"yolo:1": {"class_id": int(boat["id"])}},
        {"yolo:1": {"class_id": int(pontoon["id"])}},
    ):
        batch = import_store.create_import(
            project_id, name="旧导入", fmt="yolo-detect",
            source_path="/old/labels", class_map=class_map,
        )
        # 同一项目只允许一个 pending 批次；历史记录只需要保留映射。
        db.update("label_import", {"state": "replaced"}, "id = ?", (batch["id"],))

    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text(
        "1 0.1 0.1 0.1 0.1\n"
        "9 0.3 0.3 0.1 0.1\n"
        "32 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )

    preview = label_import.preview(project_id, str(root))
    rows = {r["source_id"]: r for r in preview["classes"]}
    assert rows[1]["suggested_class_id"] == int(boat["id"])
    assert rows[1]["suggested_source"] == "history"
    assert rows[1]["history"]["conflict"] is True
    assert rows[1]["history"]["votes"] == 2
    assert rows[9]["suggested_class_id"] == int(pontoon["id"])
    # class_32 是占位名，不应参与历史建议
    assert rows[32]["history"] is None
    assert rows[32]["suggested_class_id"] is None
    assert rows[32]["suggested_name"] == ""
    assert preview["mapping_suggestions"] == {
        "matched": 2, "new": 0, "unresolved": 1,
    }


def test_yolo_images_dir_finds_sibling_labels(tmp_project_db):
    """项目 root_dir 直接是 images/ 时，自动去同级找 labels/。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "class.txt").write_text("boat\n", encoding="utf-8")
    (labels / "0.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    preview = label_import.preview(project_id, str(tmp_project_db["images_dir"]))
    assert preview["format"].startswith("yolo")
    assert preview["images_matched"] == 3
    assert preview["classes"][0]["name"] == "boat"
    assert preview["classes_file"]["path"].endswith("labels/class.txt")


def test_yolo_images_dir_without_sibling_labels_raises(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    with pytest.raises(label_import.ImportDataError, match="图片目录"):
        label_import.preview(project_id, str(tmp_project_db["images_dir"]))


def test_yolo_dataset_root_with_label_image_subdir(tmp_project_db):
    """数据集根目录下 images/ 与 label_image/ 平级时，也能自动找到标签目录。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "label_image"
    labels.mkdir()
    (labels / "class.txt").write_text("unused\nboat\n", encoding="utf-8")
    (labels / "0.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    preview = label_import.preview(project_id, str(root))
    assert preview["format"].startswith("yolo")
    assert preview["images_matched"] == 3
    assert preview["classes"][0]["name"] == "boat"
    assert preview["classes_file"]["path"].endswith("label_image/class.txt")


def test_preview_reuses_previous_source_names(tmp_project_db):
    """上次导入填过的源类别名，下次预览同一 ID 时直接带出来。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "0.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    from annotate_ag import db

    batch = import_store.create_import(
        project_id, name="旧导入", fmt="yolo-detect",
        source_path="/old/labels", class_map={},
    )
    db.update(
        "label_import",
        {"stats_json": json.dumps({"source_names": {"yolo:1": "boat"}})},
        "id = ?", (batch["id"],),
    )

    preview = label_import.preview(project_id, str(root))
    row = preview["classes"][0]
    assert row["source_id"] == 1
    assert row["history"]["source_name"] == "boat"
    assert row["history"]["name"] == ""
    assert row["suggested_class_id"] is None


def test_preview_derives_source_name_from_previous_annotations(tmp_project_db):
    """老批次没有 source_names 统计时，从 external_class 反推唯一源名称。"""
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    labels.mkdir()
    (labels / "class.txt").write_text("boat\n", encoding="utf-8")
    (labels / "0.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    res = label_import.run_import(
        project_id, str(root),
        class_map={"yolo:0": {"new": {"name": "boat", "name_en": "boat"}}},
        source_names={"yolo:0": "ship"},
    )
    batch_id = res["import"]["id"]
    stats = dict(res["import"].get("stats_json") or {})
    assert stats["source_names"] == {"yolo:0": "ship"}
    stats.pop("source_names")

    from annotate_ag import db

    db.update(
        "label_import", {"stats_json": json.dumps(stats)}, "id = ?", (batch_id,),
    )

    preview = label_import.preview(project_id, str(root))
    row = preview["classes"][0]
    assert row["history"]["source_name"] == "ship"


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
