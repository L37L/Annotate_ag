"""阶段 0：标注修订历史、人工反馈与策略实验账本（图片链路）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from annotate_ag import db  # noqa: E402
from annotate_ag.api import annotations as annotations_api  # noqa: E402
from annotate_ag.api import review as review_api  # noqa: E402
from annotate_ag.services import annotation_history as history  # noqa: E402
from annotate_ag.services import repository as repo  # noqa: E402
from annotate_ag.services import tasks as task_service  # noqa: E402


def _auto_item(cid: int, bbox, *, poly=None, area=None, source="auto"):
    x1, y1, x2, y2 = bbox
    return {
        "class_id": cid, "bbox": list(bbox),
        "polygon": list(poly or []), "mask_index": -1,
        "area": float(area if area is not None else (x2 - x1) * (y2 - y1)),
        "score": 0.9, "clip_score": 0.0, "source": source,
        "model": "sam3", "prompt": "boat",
    }


def _manual_item(cid: int, bbox, *, poly=None, area=None):
    return _auto_item(cid, bbox, poly=poly, area=area, source="manual")


def test_image_manual_save_records_diff_and_feedback(tmp_project_db):
    pid = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    boat = int(repo.find_or_create_class(pid, "船", "boat")["id"])
    buoy = int(repo.find_or_create_class(pid, "浮标", "buoy")["id"])
    task = repo.create_task(
        pid,
        {"classes": [{"name": "船", "name_en": "boat"},
                     {"name": "浮标", "name_en": "buoy"}]},
        image_ids=[image_id],
    )
    autos = [
        _auto_item(boat, [10, 10, 50, 50]),        # unchanged
        _auto_item(boat, [100, 10, 140, 50]),      # removed -> false_positive
        _auto_item(boat, [200, 10, 240, 50]),      # class changed -> buoy
        _auto_item(boat, [10, 80, 40, 100]),       # bbox shifted -> box_adjust
        _auto_item(boat, [400, 10, 440, 50],
                   poly=[[400, 10], [440, 10], [440, 50], [400, 50]],
                   area=1600.0),                   # polygon changed -> boundary
    ]
    repo.persist_auto_annotations(
        image_id, [boat, buoy], autos, status="auto",
        revision_meta={"operation": "auto_annotate", "actor": "worker",
                       "task_id": task["id"]},
    )
    manual = [
        _manual_item(boat, [10, 10, 50, 50]),
        _manual_item(buoy, [200, 10, 240, 50]),
        _manual_item(boat, [12, 82, 44, 103]),
        _manual_item(boat, [400, 10, 440, 50],
                     poly=[[400, 10], [430, 10], [440, 50], [400, 50]],
                     area=1400.0),
        _manual_item(boat, [300, 10, 340, 50]),  # added -> missed_detection
    ]
    repo.replace_annotations(
        image_id, manual,
        revision_meta={
            "operation": "manual_save", "actor": "api",
            "reason_code": "review_fix", "note": "修正漏检和串类",
        },
    )

    revisions = history.list_revisions(pid, image_id=image_id)
    assert [r["operation"] for r in revisions] == ["manual_save", "auto_annotate"]
    manual_rev, auto_rev = revisions
    assert auto_rev["actor"] == "worker" and auto_rev["task_id"] == task["id"]
    assert manual_rev["actor"] == "api"
    # 人工保存后通过 job/review 关联到最近任务
    assert manual_rev["task_id"] == task["id"]
    assert manual_rev["reason_code"] == "review_fix"
    assert manual_rev["note"] == "修正漏检和串类"

    diff = manual_rev["diff_json"]
    assert diff["before_count"] == 5 and diff["after_count"] == 5
    assert diff["added_count"] == 1
    assert diff["removed_count"] == 1
    assert diff["class_changed_count"] == 1
    assert diff["box_changed_count"] == 1
    assert diff["boundary_changed_count"] == 1
    assert diff["unchanged_count"] == 1

    # 自动回写只记修订，不产生人工反馈；人工保存派生五类反馈
    feedback = history.list_feedback(pid, image_id=image_id)
    by_kind = {f["kind"]: f for f in feedback}
    assert set(by_kind) == {
        "missed_detection", "false_positive", "class_confusion",
        "boundary_adjust", "box_adjust",
    }
    assert all(f["count"] == 1 for f in feedback)
    assert all(f["revision_id"] == manual_rev["id"] for f in feedback)
    assert all(f["reason_code"] == "review_fix" for f in feedback)
    assert by_kind["class_confusion"]["from_class_id"] == boat
    assert by_kind["class_confusion"]["class_id"] == buoy

    summary = history.feedback_summary(pid, task_id=task["id"])
    assert summary["revisions_total"] == 2
    assert summary["feedback_total"] == 5
    assert summary["feedback_by_kind"]["missed_detection"] == 1
    assert summary["feedback_by_media_type"] == {"image": 5}
    assert summary["feedback_by_source"] == {"auto_diff": 5}


def test_patch_delete_restore_and_review_feedback(tmp_project_db):
    pid = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    boat = int(repo.find_or_create_class(pid, "船", "boat")["id"])
    task = repo.create_task(
        pid, {"classes": [{"name": "船", "name_en": "boat"}]},
        image_ids=[image_id],
    )
    task_id = task["id"]
    aid = repo.add_annotation(
        image_id, boat, [10, 10, 50, 50], polygon=[], area=1600.0,
        source="auto", model="sam3", prompt="boat",
    )

    ok, reason = repo.update_annotation(
        aid, bbox_x1=12, bbox_y1=12,
        revision_meta={"operation": "patch", "actor": "api",
                       "reason_code": "box_fix", "note": "框偏了"},
    )
    assert ok and reason == ""
    assert repo.soft_delete_annotation(
        aid, revision_meta={"operation": "delete", "actor": "api",
                            "note": "误检"},
    )
    assert repo.restore_annotation(
        aid, revision_meta={"operation": "restore", "actor": "api"},
    )

    revisions = history.list_revisions(pid, image_id=image_id)
    assert [r["operation"] for r in revisions] == ["restore", "delete", "patch"]
    assert revisions[2]["diff_json"]["box_changed_count"] == 1
    assert revisions[1]["diff_json"]["removed_count"] == 1
    assert revisions[0]["diff_json"]["added_count"] == 1
    assert revisions[2]["reason_code"] == "box_fix"
    kinds = [f["kind"] for f in history.list_feedback(pid, image_id=image_id)]
    assert kinds == ["missed_detection", "false_positive", "box_adjust"]

    # 复核结论写入反馈（不产生内容修订）
    rid = repo.upsert_review_item(
        image_id, task_id, "低置信", 0.8, {"low_conf": 2},
    )
    result = review_api.resolve_review(
        rid, review_api.ResolveIn(
            state="accepted", reason_code="looks_ok", note="人工看过",
        ),
    )
    assert result["state"] == "accepted"
    rid2 = repo.upsert_review_item(
        image_id, None, "零检出", 0.7, {"zero_suspicious": True},
    )
    review_api.resolve_review(
        rid2, review_api.ResolveIn(state="fixed", note="补充标注"),
    )
    fb = [
        f for f in history.list_feedback(pid, image_id=image_id)
        if f["source"] == "review"
    ]
    assert {f["kind"] for f in fb} == {"confirmed", "marked_fixed"}
    confirmed = next(f for f in fb if f["kind"] == "confirmed")
    assert confirmed["reason_code"] == "looks_ok"
    assert confirmed["task_id"] == task_id
    assert confirmed["review_id"] == rid
    assert confirmed["revision_id"] is None


def test_worker_auto_revision_has_no_feedback_and_discard_is_recorded(tmp_project_db):
    pid = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    boat = int(repo.find_or_create_class(pid, "船", "boat")["id"])
    task = repo.create_task(
        pid, {"classes": [{"name": "船", "name_en": "boat"}]},
        image_ids=[image_id],
    )
    repo.persist_auto_annotations(
        image_id, [boat], [_auto_item(boat, [10, 10, 50, 50])],
        status="auto",
        revision_meta={"operation": "auto_annotate", "actor": "worker",
                       "task_id": task["id"]},
    )
    assert history.list_feedback(pid, image_id=image_id) == []

    result = repo.discard_task_results(
        task["id"],
        revision_meta={"operation": "discard_task", "actor": "api"},
    )
    assert result["annotations"] == 1 and result["images"] == 1
    revisions = history.list_revisions(pid, image_id=image_id)
    assert [r["operation"] for r in revisions] == ["discard_task", "auto_annotate"]
    assert revisions[0]["actor"] == "api"
    assert revisions[0]["task_id"] == task["id"]
    assert revisions[0]["diff_json"]["removed_count"] == 1
    assert history.list_feedback(pid, image_id=image_id) == []
    assert repo.list_annotations(image_id) == []


def test_strategy_trial_ledger_tracks_spec_sample_and_feedback(tmp_project_db):
    pid = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    boat = int(repo.find_or_create_class(pid, "船", "boat")["id"])
    task = task_service.create_annotation_task(
        pid,
        {
            "intent": "annotate",
            "classes": [{
                "name": "船", "name_en": "boat",
                "synonyms_en": ["ship", "vessel"],
            }],
            "method": {
                "type": "text_prompt", "prompt": "boat",
                "confidence": 0.42, "tiling": {"enabled": True},
                "precision": "precise",
            },
            "images": {"source": ""},
        },
    )
    trial = history.get_strategy_trial(task["id"])
    assert trial is not None
    assert trial["media_type"] == "image"
    assert trial["intent"] == "annotate"
    assert trial["trial_kind"] == "task"
    assert trial["sample_json"]["count"] == 3
    assert len(trial["sample_json"]["image_ids_sha1"]) == 16
    strategy = trial["strategy_json"]
    assert strategy["method"]["confidence"] == 0.42
    assert strategy["method"]["tiling"]["enabled"] is True
    assert strategy["classes"][0]["synonyms_en"] == ["ship", "vessel"]

    # 任务完成 + 人工反馈后刷新账本
    db.execute("UPDATE job SET state = 'done' WHERE task_id = ?", (task["id"],))
    repo.update_task(task["id"], state="done", done=3, finished_at=db.now())
    repo.persist_auto_annotations(
        image_id, [boat], [_auto_item(boat, [10, 10, 50, 50])],
        status="auto",
        revision_meta={"task_id": task["id"]},
    )
    repo.replace_annotations(
        image_id, [_manual_item(boat, [10, 10, 50, 50]),
                   _manual_item(boat, [100, 100, 130, 130])],
        revision_meta={"task_id": task["id"]},
    )
    refreshed = history.sync_strategy_trial(task["id"])
    assert refreshed["state"] == "done" and refreshed["done"] == 3
    assert refreshed["revision_stats_json"]["revisions"]["auto_annotate"] == 1
    assert refreshed["feedback_stats_json"]["missed_detection"] == 1
    assert history.list_strategy_trials(pid)[0]["task_id"] == task["id"]

    # 报告脚本直接复用同一份数据
    import annotation_feedback_report as report

    rep = report.build_report(pid, trial_limit=5)
    assert rep["summary"]["feedback_total"] >= 1
    assert rep["metrics"]["corrections"] >= 1
    assert rep["trials"][0]["task_id"] == task["id"]
    assert report._parse_since("2026-12-26") is not None


def test_api_annotation_reason_fields_are_optional(tmp_project_db):
    # 只验证请求模型与端点参数兼容（不经过真实 HTTP）
    body = annotations_api.ReplaceIn(
        annotations=[], reason_code="manual_fix", note="说明",
    )
    assert body.reason_code == "manual_fix"
    patch = annotations_api.PatchIn(class_id=1, note="框修正")
    assert patch.note == "框修正"
    assert review_api.ResolveIn(state="ignored", reason_code="not_obj").reason_code == "not_obj"


def test_import_activation_records_project_revision(tmp_project_db):
    from annotate_ag.services import import_store

    pid = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    imp = import_store.create_import(
        pid, name="批次", fmt="coco", source_path="/tmp/labels.json", class_map={},
    )
    import_store.activate_import(
        imp["id"], mask_updates=[], old_import_id=None,
        image_flags=[(image_id, 0)], stats={"images": 1},
    )
    revs = history.list_revisions(pid, target_type="project")
    assert len(revs) == 1
    rev = revs[0]
    assert rev["operation"] == "import_activate"
    assert rev["actor"] == "import"
    assert rev["after_json"]["import_id"] == imp["id"]
    assert rev["diff_json"]["image_count"] == 1
