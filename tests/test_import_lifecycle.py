from __future__ import annotations

import json

import pytest

from annotate_ag.services import (
    comparison_store,
    import_store,
    label_import,
    storage,
)
from annotate_ag.services import repository as repo


def _coco(tmp_path, image_ids):
    data = {
        "images": [
            {"id": 1, "file_name": "0.png", "width": 200, "height": 120},
            {"id": 2, "file_name": "1.png", "width": 200, "height": 120},
            {"id": 3, "file_name": "2.png", "width": 200, "height": 120},
        ],
        "categories": [{"id": 7, "name": "water"}],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 7, "bbox": [10, 10, 80, 40],
             "segmentation": [[10, 10, 90, 10, 90, 50, 10, 50]], "iscrowd": 0},
            {"id": 12, "image_id": 2, "category_id": 7, "bbox": [100, 20, 50, 30],
             "segmentation": [], "iscrowd": 0},
        ],
    }
    path = tmp_path / "instances.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_coco_import_staging_and_reimport_preserves_edits(tmp_project_db):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    path = _coco(tmp_project_db["cfg"].root, tmp_project_db["image_ids"])

    preview = label_import.preview(project_id, str(path))
    assert preview["images_matched"] == 3
    assert preview["images_with_annotations"] == 2
    assert preview["images_without_annotations"] == 1
    assert preview["annotations"] == 2
    assert preview["splits"]["none"] == 3

    cmap = {"coco:7": {"new": {"name": "water", "name_en": "water"}}}
    res = label_import.run_import(project_id, str(path), class_map=cmap)
    assert res["import"]["state"] == "active"
    assert res["stats"]["annotations"] == 2
    import_id = res["import"]["id"]

    rows = repo.list_images(project_id, limit=10)
    total = sum(len(repo.list_annotations(r["id"])) for r in rows)
    assert total == 2
    batch_imgs = import_store.list_import_images(import_id)
    assert len(batch_imgs) == 3
    assert sum(int(i["has_annotations"]) for i in batch_imgs) == 2

    # 用户改一条导入标注，再重导入：被改的必须保留，且不产生重复
    first = repo.list_annotations(rows[0]["id"])[0]
    ok, err = repo.update_annotation(int(first["id"]), source="edited")
    assert ok, err
    cls_id = int(first["class_id"])
    res2 = label_import.run_import(
        project_id, str(path), class_map={"coco:7": {"class_id": cls_id}},
    )
    assert res2["stats"]["preserved_edits"] == 1
    assert res2["stats"]["replaced_import"] == import_id
    total2 = sum(len(repo.list_annotations(r["id"])) for r in rows)
    assert total2 == 2
    sources = sorted(
        a["source"] for r in rows for a in repo.list_annotations(r["id"])
    )
    assert sources == ["edited", "imported"]


def test_yolo_detect_and_segment(tmp_project_db):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    root = tmp_project_db["cfg"].root
    labels = root / "labels"
    (labels / "train").mkdir(parents=True)
    (labels / "val").mkdir(parents=True)
    (root / "classes.txt").write_text("water\n", encoding="utf-8")
    (labels / "train" / "0.txt").write_text(
        "0 0.1 0.1 0.9 0.1 0.9 0.8 0.1 0.8\n", encoding="utf-8"
    )
    (labels / "val" / "1.txt").write_text("0 0.5 0.5 0.4 0.3\n", encoding="utf-8")

    preview = label_import.preview(project_id, str(root))
    assert preview["format"] == "yolo-segment"
    assert preview["images_matched"] == 3
    assert preview["annotations"] == 2
    assert preview["images_without_annotations"] == 1

    res = label_import.run_import(
        project_id, str(root),
        class_map={"yolo:0": {"new": {"name": "water", "name_en": "water"}}},
    )
    assert res["import"]["state"] == "active"
    rows = repo.list_images(project_id, limit=10)
    assert sum(len(repo.list_annotations(r["id"])) for r in rows) == 2
    splits = {r["split"] for r in rows}
    assert "train" in splits and "val" in splits


def test_staging_is_invisible_and_failed_import_is_cleaned(
    tmp_project_db, monkeypatch
):
    project_id = tmp_project_db["project"]["id"]
    path = _coco(tmp_project_db["cfg"].root, tmp_project_db["image_ids"])
    cmap = {"coco:7": {"new": {"name": "water", "name_en": "water"}}}
    seen_at_activation: list[list[int]] = []

    def fake_activate(import_id, **kwargs):
        seen_at_activation.append([
            len(repo.list_annotations(i)) for i in tmp_project_db["image_ids"]
        ])
        raise RuntimeError("模拟激活失败")

    monkeypatch.setattr(import_store, "activate_import", fake_activate)
    with pytest.raises(RuntimeError):
        label_import.run_import(project_id, str(path), class_map=cmap)

    # 激活入口处 staging 行仍全部不可见
    assert seen_at_activation == [[0, 0, 0]]
    for image_id in tmp_project_db["image_ids"]:
        assert repo.list_annotations(image_id) == []
    imports = import_store.list_imports(project_id)
    assert len(imports) == 1 and imports[0]["state"] == "failed"
    staging = storage.project_dir(project_id) / "imports" / imports[0]["id"]
    assert not staging.exists()   # import_staging_dir 本身会 mkdir，这里看原始路径


def test_replace_existing_false_and_delete_batch(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    path = _coco(tmp_project_db["cfg"].root, tmp_project_db["image_ids"])
    cmap = {"coco:7": {"new": {"name": "water", "name_en": "water"}}}
    res = label_import.run_import(project_id, str(path), class_map=cmap)
    import_id = res["import"]["id"]

    with pytest.raises(label_import.ImportConflict):
        label_import.run_import(
            project_id, str(path), class_map=cmap, replace_existing=False,
        )

    # 用户改一条，删除批次时只删未编辑的 imported 行
    edited_id = None
    for image_id in tmp_project_db["image_ids"]:
        anns = repo.list_annotations(image_id)
        if anns:
            edited_id = int(anns[0]["id"])
            repo.update_annotation(edited_id, source="edited")
            break
    assert edited_id is not None

    out = label_import.delete_import(project_id, import_id)
    assert out["removed"] == 1
    remaining = [
        a for i in tmp_project_db["image_ids"] for a in repo.list_annotations(i)
    ]
    assert len(remaining) == 1
    assert int(remaining[0]["id"]) == edited_id and remaining[0]["source"] == "edited"
    assert import_store.get_import(import_id)["state"] == "deleted"

    statuses = {int(r["id"]): r["status"] for r in repo.list_images(project_id, limit=10)}
    assert statuses[int(remaining[0]["image_id"])] == "manual"
    assert sorted(statuses.values()).count("unlabeled") == 2


def test_open_comparison_blocks_replace_and_delete(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    path = _coco(tmp_project_db["cfg"].root, tmp_project_db["image_ids"])
    cmap = {"coco:7": {"new": {"name": "water", "name_en": "water"}}}
    res = label_import.run_import(project_id, str(path), class_map=cmap)
    import_id = res["import"]["id"]
    cls = [c for c in repo.list_classes(project_id) if c["name"] == "water"][0]

    comp = comparison_store.create_comparison(
        project_id, import_id=import_id, name="未关闭对比", scope="baseline",
        class_ids=[cls["id"]], match_iou=0.5, unchanged_iou=0.8,
    )
    with pytest.raises(label_import.ImportConflict):
        label_import.delete_import(project_id, import_id)
    with pytest.raises(label_import.ImportConflict):
        label_import.run_import(project_id, str(path), class_map=cmap)

    comparison_store.update_comparison(comp["id"], state="closed")
    assert label_import.delete_import(project_id, import_id)["ok"] is True
