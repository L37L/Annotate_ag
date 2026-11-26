from __future__ import annotations

from annotate_ag.services import comparison, comparison_store, repository as repo


def _rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def test_match_image_five_diff_types(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    repo = tmp_project_db["repo"]
    water = repo.find_or_create_class(project_id, "water", "water")
    ship = repo.find_or_create_class(project_id, "ship", "ship")

    specs = [
        ([10, 10, 90, 50], water["id"]),     # shifted -> modified
        ([120, 10, 180, 50], water["id"]),   # class changed
        ([10, 60, 60, 100], water["id"]),    # missing
        ([80, 60, 120, 100], water["id"]),   # unchanged
    ]
    for bbox, cid in specs:
        repo.add_annotation(
            image_id, int(cid), bbox, polygon=_rect(*bbox),
            area=float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
            source="imported", import_id="imp-test",
        )
    baseline = repo.list_annotations(image_id)

    candidates = [
        {"id": 1001, "class_id": int(water["id"]), "bbox_x1": 30, "bbox_y1": 10,
         "bbox_x2": 110, "bbox_y2": 50, "polygon_json": _rect(30, 10, 110, 50),
         "mask_index": -1, "area": 3200.0, "score": 0.9},
        {"id": 1002, "class_id": int(ship["id"]), "bbox_x1": 120, "bbox_y1": 10,
         "bbox_x2": 180, "bbox_y2": 50, "polygon_json": _rect(120, 10, 180, 50),
         "mask_index": -1, "area": 2400.0, "score": 0.8},
        {"id": 1003, "class_id": int(water["id"]), "bbox_x1": 120, "bbox_y1": 60,
         "bbox_x2": 170, "bbox_y2": 100, "polygon_json": _rect(120, 60, 170, 100),
         "mask_index": -1, "area": 2000.0, "score": 0.7},
        {"id": 1004, "class_id": int(water["id"]), "bbox_x1": 80, "bbox_y1": 60,
         "bbox_x2": 120, "bbox_y2": 100, "polygon_json": _rect(80, 60, 120, 100),
         "mask_index": -1, "area": 1600.0, "score": 0.95},
    ]
    items = comparison.match_image(
        project_id, image_id, baseline=baseline, candidates=candidates,
        baseline_masks=[], candidate_masks=[],
        match_iou=0.5, unchanged_iou=0.8,
    )
    types = sorted(i["diff_type"] for i in items)
    assert types == ["added", "class_changed", "missing", "modified", "unchanged"]


def _add_baseline(image_id, class_id, bbox, polygon=None, source="imported"):
    return repo.add_annotation(
        image_id, int(class_id), bbox, polygon=polygon,
        area=float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
        source=source,
    )


def _cand(cid, class_id, bbox, polygon=None):
    return {
        "id": cid, "class_id": int(class_id),
        "bbox_x1": bbox[0], "bbox_y1": bbox[1],
        "bbox_x2": bbox[2], "bbox_y2": bbox[3],
        "polygon_json": polygon or [], "mask_index": -1,
        "area": float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
        "score": 0.9,
    }


def _match(image_id, baseline, candidates, *, match_iou=0.5, unchanged_iou=0.8):
    return comparison.match_image(
        "ignored", image_id, baseline=baseline, candidates=candidates,
        baseline_masks=[], candidate_masks=[],
        match_iou=match_iou, unchanged_iou=unchanged_iou,
    )


def test_same_class_match_wins_before_cross_class(tmp_project_db):
    """一个候选同时压住两个 baseline 时，同类别先配，另一个成为 missing。"""
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    repo = tmp_project_db["repo"]
    water = repo.find_or_create_class(project_id, "water", "water")
    ship = repo.find_or_create_class(project_id, "ship", "ship")

    water_base = _add_baseline(image_id, water["id"], [10, 10, 90, 90])
    ship_base = _add_baseline(image_id, ship["id"], [20, 20, 100, 100])
    baseline = repo.list_annotations(image_id)

    items = _match(
        image_id, baseline,
        [_cand(1, water["id"], [10, 10, 90, 90])],
    )
    by_type = {i["diff_type"]: i for i in items}
    assert set(by_type) == {"unchanged", "missing"}
    assert by_type["unchanged"]["baseline_annotation_id"] == water_base
    assert by_type["missing"]["baseline_annotation_id"] == ship_base


def test_cross_class_second_pass_marks_class_changed(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    repo = tmp_project_db["repo"]
    water = repo.find_or_create_class(project_id, "water", "water")
    ship = repo.find_or_create_class(project_id, "ship", "ship")

    base_id = _add_baseline(image_id, water["id"], [10, 10, 90, 50])
    items = _match(
        image_id, repo.list_annotations(image_id),
        [_cand(1, ship["id"], [10, 10, 90, 50])],
    )
    assert len(items) == 1
    assert items[0]["diff_type"] == "class_changed"
    assert items[0]["baseline_annotation_id"] == base_id


def test_mask_decides_over_identical_boxes(tmp_project_db):
    """框完全重合但 polygon 不相交时，按 mask 判为 added + missing。"""
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    repo = tmp_project_db["repo"]
    water = repo.find_or_create_class(project_id, "water", "water")
    top = _rect(0, 0, 100, 50)
    bottom = _rect(0, 50, 100, 100)
    _add_baseline(image_id, water["id"], [0, 0, 100, 100], polygon=top)

    items = _match(
        image_id, repo.list_annotations(image_id),
        [_cand(1, water["id"], [0, 0, 100, 100], polygon=bottom)],
    )
    assert sorted(i["diff_type"] for i in items) == ["added", "missing"]
    assert all(i["iou"] == 0.0 for i in items)


def test_match_threshold_upper_and_lower(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    repo = tmp_project_db["repo"]
    water = repo.find_or_create_class(project_id, "water", "water")
    _add_baseline(image_id, water["id"], [0, 0, 100, 50])
    baseline = repo.list_annotations(image_id)

    # bbox IoU = 3000 / 5000 = 0.6 -> modified
    above = _match(image_id, baseline, [_cand(1, water["id"], [0, 0, 60, 50])])
    assert [i["diff_type"] for i in above] == ["modified"]

    # bbox IoU = 2000 / 5000 = 0.4 -> 不配对
    below = _match(image_id, baseline, [_cand(1, water["id"], [0, 0, 40, 50])])
    assert sorted(i["diff_type"] for i in below) == ["added", "missing"]


def test_empty_baseline_or_candidates(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    repo = tmp_project_db["repo"]
    water = repo.find_or_create_class(project_id, "water", "water")

    only_candidates = _match(
        image_id, [], [_cand(1, water["id"], [0, 0, 30, 30])],
    )
    assert [i["diff_type"] for i in only_candidates] == ["added"]

    _add_baseline(image_id, water["id"], [0, 0, 30, 30])
    only_baseline = _match(image_id, repo.list_annotations(image_id), [])
    assert [i["diff_type"] for i in only_baseline] == ["missing"]


def test_resolve_actions_update_annotations_and_review(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    repo = tmp_project_db["repo"]
    water = repo.find_or_create_class(project_id, "water", "water")
    task = repo.create_task(project_id, {"classes": [{"name": "water"}]}, image_ids=[image_id])
    comp = comparison_store.create_comparison(
        project_id, import_id=None, name="test", scope="all", class_ids=[water["id"]],
        match_iou=0.5, unchanged_iou=0.8,
    )
    comparison_store.update_comparison(comp["id"], task_id=task["id"], state="ready")

    baseline_id = repo.add_annotation(
        image_id, int(water["id"]), [10, 10, 90, 50], polygon=_rect(10, 10, 90, 50),
        area=3200, source="imported",
    )
    cand_id = comparison_store.add_candidates(comp["id"], image_id, [{
        "class_id": water["id"], "bbox": [30, 10, 110, 50],
        "polygon": _rect(30, 10, 110, 50), "mask_index": -1,
        "area": 3200, "score": 0.9,
    }])[0]
    cand = comparison_store.get_candidate(cand_id)
    item_id = comparison_store.add_item(comp["id"], image_id, {
        "diff_type": "modified", "iou": 0.6, "iou_kind": "polygon",
        "baseline_annotation_id": baseline_id, "baseline_class_id": water["id"],
        "baseline_bbox": [10, 10, 90, 50],
        "baseline_polygon": _rect(10, 10, 90, 50),
        "baseline_updated_at": repo.get_annotation(baseline_id)["updated_at"],
        "candidate_id": cand_id,
    })
    repo.upsert_review_item(
        image_id, task["id"], "数据集对比：修改 1", 0.55,
        {"kind": "comparison", "comparison_id": comp["id"], "pending_count": 1},
    )

    out = comparison.resolve_item(comp["id"], item_id, "adopt_new")
    assert out["state"] == "adopted"
    assert repo.get_annotation(baseline_id) is None
    active = repo.list_annotations(image_id)
    assert len(active) == 1 and active[0]["source"] == "edited"
    review = repo.list_review_items(project_id, state="fixed")
    assert len(review) == 1

    # missing -> delete_baseline
    missing_base = repo.add_annotation(
        image_id, int(water["id"]), [120, 60, 170, 100],
        polygon=_rect(120, 60, 170, 100), area=2000, source="imported",
    )
    missing_item = comparison_store.add_item(comp["id"], image_id, {
        "diff_type": "missing", "iou": 0.0, "iou_kind": "bbox",
        "baseline_annotation_id": missing_base, "baseline_class_id": water["id"],
        "baseline_bbox": [120, 60, 170, 100],
        "baseline_polygon": _rect(120, 60, 170, 100),
        "baseline_updated_at": repo.get_annotation(missing_base)["updated_at"],
        "candidate_id": None,
    })
    out2 = comparison.resolve_item(comp["id"], missing_item, "delete_baseline")
    assert out2["state"] == "deleted_baseline"
    assert repo.get_annotation(missing_base) is None
