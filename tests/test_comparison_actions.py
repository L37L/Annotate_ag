"""对比任务：结果落库、五种逐实例决策、复核收尾与迟到结果。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from annotate_ag.services import comparison, comparison_store, storage
from annotate_ag.services import repository as repo
from annotate_ag.utils import rle


def _rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _setup(tmp_project_db, image_index=0, state="ready"):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][image_index]
    water = repo.find_or_create_class(project_id, "water", "water")
    task = repo.create_task(
        project_id, {"classes": [{"name": "water", "name_en": "water"}]},
        image_ids=[image_id],
    )
    comp = comparison_store.create_comparison(
        project_id, import_id=None, name="单测对比", scope="all",
        class_ids=[water["id"]], match_iou=0.5, unchanged_iou=0.8,
    )
    comparison_store.update_comparison(
        comp["id"], task_id=task["id"], state=state
    )
    repo.update_task(task["id"], comparison_id=comp["id"])
    return project_id, image_id, water, task, comparison_store.get_comparison(comp["id"])


def _baseline(image_id, class_id, bbox, polygon=None, source="imported"):
    return repo.add_annotation(
        image_id, int(class_id), bbox, polygon=polygon,
        area=float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
        source=source,
    )


def _candidate(comp_id, image_id, class_id, bbox, polygon=None, score=0.9):
    return comparison_store.add_candidates(comp_id, image_id, [{
        "class_id": int(class_id), "bbox": list(bbox),
        "polygon": polygon, "mask_index": -1,
        "area": float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
        "score": score,
    }])[0]


def _item(comp_id, image_id, diff_type, baseline_id=None, candidate_id=None):
    base = repo.get_annotation(baseline_id) if baseline_id else None
    return comparison_store.add_item(comp_id, image_id, {
        "diff_type": diff_type, "iou": 0.6, "iou_kind": "polygon",
        "baseline_annotation_id": baseline_id,
        "baseline_class_id": base["class_id"] if base else None,
        "baseline_bbox": [base["bbox_x1"], base["bbox_y1"],
                          base["bbox_x2"], base["bbox_y2"]] if base else [],
        "baseline_polygon": base["polygon_json"] if base else [],
        "baseline_updated_at": base["updated_at"] if base else None,
        "candidate_id": candidate_id,
    })


def _review(image_id, task_id, comp_id, pending=1):
    return repo.upsert_review_item(
        image_id, task_id, "数据集对比：修改 1", 0.55,
        {"kind": "comparison", "comparison_id": comp_id,
         "diff_counts": {"modified": pending}, "pending_count": pending},
    )


def _prepare(tmp_project_db, diff_type, *, with_baseline=True, with_candidate=True):
    project_id, image_id, water, task, comp = _setup(tmp_project_db)
    bbox = [10, 10, 90, 50]
    baseline_id = _baseline(image_id, water["id"], bbox, _rect(*bbox)) if with_baseline else None
    candidate_id = (
        _candidate(comp["id"], image_id, water["id"], bbox, _rect(*bbox))
        if with_candidate else None
    )
    item_id = _item(comp["id"], image_id, diff_type, baseline_id, candidate_id)
    _review(image_id, task["id"], comp["id"])
    return {
        "project_id": project_id, "image_id": image_id, "water": water,
        "task": task, "comp": comp, "baseline_id": baseline_id,
        "candidate_id": candidate_id, "item_id": item_id,
    }


def _review_states(project_id):
    return {
        state: len(repo.list_review_items(project_id, state=state))
        for state in ("pending", "accepted", "fixed", "ignored")
    }


def test_keep_original_keeps_baseline_and_accepts_review(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    out = comparison.resolve_item(s["comp"]["id"], s["item_id"], "keep_original")
    assert out["state"] == "kept_original"
    assert out["pending"] == 0
    active = repo.list_annotations(s["image_id"])
    assert len(active) == 1 and int(active[0]["id"]) == s["baseline_id"]
    assert _review_states(s["project_id"])["accepted"] == 1


def test_keep_both_keeps_baseline_and_inserts_candidate(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    out = comparison.resolve_item(s["comp"]["id"], s["item_id"], "keep_both")
    assert out["state"] == "kept_both"
    active = repo.list_annotations(s["image_id"])
    assert len(active) == 2
    assert {a["source"] for a in active} == {"imported", "edited"}
    assert any(int(a["id"]) == s["baseline_id"] for a in active)
    assert _review_states(s["project_id"])["fixed"] == 1
    assert repo.get_image(s["image_id"])["status"] == "manual"


def test_adopt_new_on_added_inserts_annotation(tmp_project_db):
    s = _prepare(tmp_project_db, "added", with_baseline=False)
    out = comparison.resolve_item(s["comp"]["id"], s["item_id"], "adopt_new")
    assert out["state"] == "adopted"
    active = repo.list_annotations(s["image_id"])
    assert len(active) == 1 and active[0]["source"] == "edited"
    assert _review_states(s["project_id"])["fixed"] == 1


def test_ignore_added_removes_nothing(tmp_project_db):
    s = _prepare(tmp_project_db, "added", with_baseline=False)
    out = comparison.resolve_item(s["comp"]["id"], s["item_id"], "ignore")
    assert out["state"] == "ignored"
    assert repo.list_annotations(s["image_id"]) == []
    assert _review_states(s["project_id"])["accepted"] == 1


def test_delete_baseline_on_missing(tmp_project_db):
    s = _prepare(tmp_project_db, "missing", with_candidate=False)
    out = comparison.resolve_item(s["comp"]["id"], s["item_id"], "delete_baseline")
    assert out["state"] == "deleted_baseline"
    assert repo.list_annotations(s["image_id"]) == []
    assert _review_states(s["project_id"])["fixed"] == 1


def test_invalid_action_and_duplicate_resolve(tmp_project_db):
    s = _prepare(tmp_project_db, "added", with_baseline=False)
    with pytest.raises(comparison.ComparisonError):
        comparison.resolve_item(s["comp"]["id"], s["item_id"], "keep_original")
    assert comparison_store.get_item(s["item_id"])["state"] == "pending"

    comparison.resolve_item(s["comp"]["id"], s["item_id"], "ignore")
    with pytest.raises(comparison.ComparisonConflict):
        comparison.resolve_item(s["comp"]["id"], s["item_id"], "ignore")


def test_stale_baseline_can_still_adopt(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    repo.soft_delete_annotation(s["baseline_id"])
    with pytest.raises(comparison.ComparisonStale):
        comparison.resolve_item(s["comp"]["id"], s["item_id"], "keep_original")
    assert comparison_store.get_item(s["item_id"])["state"] == "pending"

    out = comparison.resolve_item(s["comp"]["id"], s["item_id"], "adopt_new")
    assert out["state"] == "adopted"
    active = repo.list_annotations(s["image_id"])
    assert len(active) == 1 and active[0]["source"] == "edited"
    assert _review_states(s["project_id"])["fixed"] == 1


def test_resolve_all_maps_added_to_ignored(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    added_id = _item(
        s["comp"]["id"], s["image_id"], "added",
        None, _candidate(s["comp"]["id"], s["image_id"], s["water"]["id"],
                         [120, 60, 180, 100], _rect(120, 60, 180, 100)),
    )
    out = comparison.resolve_all(s["comp"]["id"], s["image_id"], "keep_original")
    states = {r["item_id"]: r["state"] for r in out["results"]}
    assert states[s["item_id"]] == "kept_original"
    assert states[added_id] == "ignored"
    assert out["pending"] == 0
    assert len(repo.list_annotations(s["image_id"])) == 1
    assert _review_states(s["project_id"])["accepted"] == 1


def test_finalize_closes_pending_items(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    repo.update_task(s["task"]["id"], state="done")
    comp = comparison.finalize(s["comp"]["id"])
    assert comp["state"] == "closed"
    assert comp["stats"]["pending"] == 0
    assert comparison_store.get_item(s["item_id"])["state"] == "kept_original"
    assert _review_states(s["project_id"])["accepted"] == 1


def test_finalize_adopt_new_clears_candidates_but_keeps_items(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    repo.update_task(s["task"]["id"], state="done")
    comp = comparison.finalize(s["comp"]["id"], "adopt_new")
    assert comp["state"] == "closed"
    assert comp["stats"]["pending"] == 0
    assert comp["stats"]["by_state"].get("adopted") == 1
    item = comparison_store.get_item(s["item_id"])
    assert item["state"] == "adopted"
    # 差异记录保留、候选引用断开；候选行被清理
    assert item["candidate_id"] is None
    assert comparison_store.list_candidates(s["comp"]["id"], s["image_id"]) == []
    active = repo.list_annotations(s["image_id"])
    assert len(active) == 1 and active[0]["source"] == "edited"
    assert int(active[0]["id"]) != s["baseline_id"]
    assert _review_states(s["project_id"])["fixed"] == 1


def test_finalize_removes_comparison_mask_dir(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    mask_path = storage.comparison_mask_file(
        s["project_id"], s["comp"]["id"], s["image_id"],
    )
    storage.write_json_atomic(mask_path, [{"size": [120, 200], "counts": [24000]}])
    repo.update_task(s["task"]["id"], state="done")
    comparison.finalize(s["comp"]["id"])
    assert not mask_path.parent.parent.exists()


def test_finalize_adopt_new_keeps_missing_baseline(tmp_project_db):
    s = _prepare(tmp_project_db, "missing", with_candidate=False)
    repo.update_task(s["task"]["id"], state="done")
    comp = comparison.finalize(s["comp"]["id"], "adopt_new")
    assert comp["state"] == "closed"
    assert comparison_store.get_item(s["item_id"])["state"] == "kept_original"
    assert len(repo.list_annotations(s["image_id"])) == 1


def test_resolve_all_batches_multiple_adopts(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    comp_id, image_id, water = s["comp"]["id"], s["image_id"], s["water"]
    for box in ([120, 60, 180, 100], [200, 60, 260, 120]):
        cand_id = _candidate(comp_id, image_id, water["id"], box, _rect(*box))
        _item(comp_id, image_id, "added", None, cand_id)

    out = comparison.resolve_all(comp_id, image_id, "adopt_new")
    assert out["pending"] == 0
    assert {r["state"] for r in out["results"]} == {"adopted"}
    # 原 1 条修改 + 2 条新增，全部采用新
    active = repo.list_annotations(image_id)
    assert len(active) == 3
    assert all(a["source"] == "edited" for a in active)
    assert len(repo.read_masks(s["project_id"], image_id)) == 3
    assert _review_states(s["project_id"])["fixed"] == 1


def test_resolve_all_continues_after_stale_baseline(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    repo.soft_delete_annotation(s["baseline_id"])
    box = [120, 60, 180, 100]
    added_id = _item(
        s["comp"]["id"], s["image_id"], "added", None,
        _candidate(s["comp"]["id"], s["image_id"], s["water"]["id"], box, _rect(*box)),
    )
    out = comparison.resolve_all(s["comp"]["id"], s["image_id"], "keep_original")
    states = {r["item_id"]: r["state"] for r in out["results"]}
    assert states[s["item_id"]] == "failed"
    assert states[added_id] == "ignored"
    assert comparison_store.get_item(s["item_id"])["state"] == "pending"
    assert comparison_store.get_item(added_id)["state"] == "ignored"
    assert out["pending"] == 1


def test_process_result_writes_candidates_without_touching_annotations(tmp_project_db):
    project_id, image_id, water, task, comp = _setup(tmp_project_db, state="running")
    bbox = [10, 10, 90, 50]
    baseline_id = _baseline(image_id, water["id"], bbox, _rect(*bbox))

    mask = np.zeros((120, 200), dtype=bool)
    mask[10:50, 30:110] = True
    out = comparison.process_result(
        repo.get_task(task["id"]), image_id,
        detections=[{
            "bbox": [30, 10, 110, 50],
            "polygon": _rect(30, 10, 110, 50),
            "mask_index": 0, "score": 0.91, "area": float(mask.sum()),
            "class_name": "water", "label": "water",
        }],
        masks=[rle.encode(mask)],
    )
    assert out == {"candidates": 1, "items": 1, "pending": 1, "skipped_unknown": 0}

    active = repo.list_annotations(image_id)
    assert len(active) == 1 and int(active[0]["id"]) == baseline_id
    assert active[0]["source"] == "imported"
    items = comparison_store.list_items(comp["id"], image_id)
    assert [i["diff_type"] for i in items] == ["modified"]
    review = repo.list_review_items(project_id)
    assert len(review) == 1
    assert review[0]["signals_json"]["kind"] == "comparison"
    assert review[0]["signals_json"]["comparison_id"] == comp["id"]


def test_recompute_keeps_candidates_and_rebuilds_items(tmp_project_db):
    project_id, image_id, water, task, comp = _setup(tmp_project_db, state="running")
    bbox = [10, 10, 90, 50]
    _baseline(image_id, water["id"], bbox, _rect(*bbox))
    mask = np.zeros((120, 200), dtype=bool)
    mask[10:50, 30:110] = True
    comparison.process_result(
        repo.get_task(task["id"]), image_id,
        detections=[{
            "bbox": [30, 10, 110, 50], "polygon": _rect(30, 10, 110, 50),
            "mask_index": 0, "score": 0.9, "class_name": "water",
        }],
        masks=[rle.encode(mask)],
    )
    candidates_before = len(comparison_store.list_candidates(comp["id"], image_id))

    comparison.recompute(comp["id"])
    assert len(comparison_store.list_candidates(comp["id"], image_id)) == candidates_before == 1
    items = comparison_store.list_items(comp["id"], image_id)
    assert len(items) == 1 and items[0]["diff_type"] == "modified"
    assert items[0]["state"] == "pending"


def test_image_detail_returns_only_referenced_masks(tmp_project_db):
    """详情只回传当前差异用到的 mask，并把 mask_index 重映射到紧凑数组。"""
    project_id, image_id, water, task, comp = _setup(tmp_project_db)
    masks = [
        {"size": [120, 200], "counts": [10, 5, 100]},
        {"size": [120, 200], "counts": [0, 20, 50]},
        {"size": [120, 200], "counts": [1, 30, 80]},
    ]
    # baseline 用下标 2；候选也用下标 2，两个文件里都还有未引用的 0/1
    repo.write_masks(project_id, image_id, masks)
    base_id = repo.add_annotation(
        image_id, water["id"], [10, 10, 90, 50],
        polygon=_rect(10, 10, 90, 50), mask_index=2, source="imported",
    )
    candidate_id = comparison_store.add_candidates(comp["id"], image_id, [{
        "class_id": water["id"], "bbox": [10, 10, 90, 50],
        "polygon": _rect(10, 10, 90, 50), "mask_index": 2,
        "area": 3200.0, "score": 0.9,
    }])[0]
    _item(comp["id"], image_id, "modified", base_id, candidate_id)

    cand_path = storage.comparison_mask_file(project_id, comp["id"], image_id)
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    cand_path.write_text(json.dumps(masks), encoding="utf-8")

    detail = comparison.image_detail(comp["id"], image_id)
    assert detail["baseline_masks"] == [masks[2]]
    assert detail["candidate_masks"] == [masks[2]]
    assert detail["items"][0]["baseline"]["mask_index"] == 0
    assert detail["items"][0]["candidate"]["mask_index"] == 0


def test_cancel_retry_and_delete_guards(tmp_project_db):
    project_id, image_id, water, task, comp = _setup(tmp_project_db, state="running")

    with pytest.raises(comparison.ComparisonConflict):
        comparison.delete(comp["id"])            # 运行中不能直接删

    cancelled = comparison.cancel(comp["id"])
    assert cancelled["state"] == "cancelled"
    assert repo.get_task(task["id"])["state"] == "cancelled"

    retried = comparison.retry(comp["id"])       # 无决策，允许重跑
    assert retried["state"] == "running"
    assert repo.get_task(task["id"])["state"] == "running"

    bbox = [10, 10, 90, 50]
    base_id = _baseline(image_id, water["id"], bbox, _rect(*bbox))
    cand_id = _candidate(comp["id"], image_id, water["id"], bbox, _rect(*bbox))
    item_id = _item(comp["id"], image_id, "modified", base_id, cand_id)
    _review(image_id, task["id"], comp["id"])
    comparison.resolve_item(comp["id"], item_id, "keep_original")

    with pytest.raises(comparison.ComparisonConflict):
        comparison.retry(comp["id"])             # 已有决策不能重跑
    comparison.cancel(comp["id"])
    assert comparison.delete(comp["id"])["ok"] is True
    assert comparison_store.get_comparison(comp["id"]) is None


def test_late_result_after_decision_is_rejected_or_ignored(tmp_project_db):
    s = _prepare(tmp_project_db, "modified")
    comparison_store.update_comparison(s["comp"]["id"], state="running")
    comparison.resolve_item(s["comp"]["id"], s["item_id"], "keep_original")
    task = repo.get_task(s["task"]["id"])
    detections = [{
        "bbox": [10, 10, 90, 50], "polygon": _rect(10, 10, 90, 50),
        "mask_index": -1, "score": 0.5, "class_name": "water",
    }]
    # 任务仍在跑，但该图已有决策：重复回传被忽略，不覆盖结果
    out = comparison.process_result(task, s["image_id"], detections=detections, masks=[])
    assert out["duplicate"] is True
    assert len(comparison_store.list_candidates(s["comp"]["id"], s["image_id"])) == 1
    assert repo.list_annotations(s["image_id"])[0]["id"] == s["baseline_id"]

    # 对比收尾后，迟到回传直接 409（API 层）
    comparison_store.update_comparison(s["comp"]["id"], state="closed")
    with pytest.raises(comparison.ComparisonConflict):
        comparison.process_result(
            repo.get_task(s["task"]["id"]), s["image_id"],
            detections=detections, masks=[],
        )


def test_adopt_records_annotation_revision_and_feedback(tmp_project_db):
    from annotate_ag.services import annotation_history as history

    s = _prepare(tmp_project_db, "added", with_baseline=False)
    result = comparison.resolve_all(s["comp"]["id"], s["image_id"], "adopt_new")
    assert result["results"][0]["state"] == "adopted"

    revisions = history.list_revisions(
        s["project_id"], image_id=s["image_id"], operation="comparison_adopt",
    )
    assert len(revisions) == 1
    rev = revisions[0]
    assert rev["actor"] == "comparison"
    assert rev["task_id"] == s["task"]["id"]
    assert rev["meta_json"]["comparison_id"] == s["comp"]["id"]
    assert rev["diff_json"]["added_count"] == 1
    feedback = history.list_feedback(
        s["project_id"], image_id=s["image_id"], revision_id=rev["id"],
    )
    assert [(f["kind"], f["count"]) for f in feedback] == [("missed_detection", 1)]
