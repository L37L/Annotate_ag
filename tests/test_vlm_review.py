"""任务完成后的有预算 VLM 抽查：只写复核证据，不删/不补标注。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


class _FakeVision:
    def __init__(self, *, verdict="reject", confidence=0.9,
                 issues=None, available=True):
        self.verdict = verdict
        self.confidence = confidence
        self.issues = list(issues or [])
        self._available = available
        self.calls: list[dict] = []

    def available(self) -> bool:
        return self._available

    def verify(self, **kwargs):
        self.calls.append(kwargs)
        if not self._available:
            return {"available": False, "reason": "offline"}
        return {
            "available": True,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "reason": "fake verdict",
            "coverage_issues": self.issues,
        }


def _make_task(tmp_project_db, *, per_image):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    class_row = repo.find_or_create_class(project_id, "ship", "ship")
    spec = {
        "intent": "annotate",
        "project_id": project_id,
        "classes": [{"name": "ship", "name_en": "ship"}],
        "method": {"prompt": "ship", "confidence": 0.35},
        "verification": {
            "enabled": True, "level": "basic",
            "review": {
                "expected_absence_rate": 0.0,
                "small_box_px": 5.0,
                "score_gray_floor": 0.6,
                "probe_n": 12,
            },
        },
    }
    image_ids = tmp_project_db["image_ids"]
    task = repo.create_task(project_id, spec, image_ids=image_ids)
    repo.update_task(task["id"], state="done")
    for image_id, n in zip(image_ids, per_image):
        for _ in range(n):
            repo.add_annotation(
                image_id=image_id, class_id=class_row["id"],
                bbox=[10, 10, 60, 60], score=0.4, source="auto",
                prompt="ship",
            )
    return task, image_ids


def test_vlm_review_writes_evidence_without_deleting(tmp_project_db, monkeypatch):
    from annotate_ag.services import vlm_review

    fake = _FakeVision(verdict="reject", confidence=0.9)
    monkeypatch.setattr(vlm_review, "get_vision_client", lambda: fake)
    task, image_ids = _make_task(tmp_project_db, per_image=[25, 0, 0])
    repo = tmp_project_db["repo"]

    result = vlm_review.review_task_vlm(task["id"])
    assert result["available"] is True
    assert result["checked"] == 20  # 每任务预算
    assert result["zero_checked"] == 2  # 图 1/2 零检出
    assert result["review_upserts"] >= 1
    # verify 调用带上配置的 VLM 复核超时（覆盖首次加载/队列等待）
    assert all(call.get("timeout") == 300.0 for call in fake.calls)

    # 标注没有被删除
    assert len(repo.list_annotations(image_ids[0])) == 25
    items = repo.list_review_items(tmp_project_db["project"]["id"])
    assert len(items) == 3
    image0 = next(i for i in items if int(i["image_id"]) == image_ids[0])
    assert image0["signals_json"]["vlm_verdict"] == "reject"
    assert image0["signals_json"]["vlm_confidence"] == 0.9
    assert image0["score"] >= 0.85
    assert "VLM" in image0["reason"]


def test_vlm_review_accept_does_not_lower_existing_score(tmp_project_db, monkeypatch):
    from annotate_ag.services import vlm_review

    fake = _FakeVision(verdict="accept", confidence=0.9)
    monkeypatch.setattr(vlm_review, "get_vision_client", lambda: fake)
    task, image_ids = _make_task(tmp_project_db, per_image=[1, 0, 0])
    repo = tmp_project_db["repo"]
    rid = repo.upsert_review_item(
        image_id=image_ids[0], task_id=task["id"], reason="old", score=0.95,
        signals={},
    )

    vlm_review.review_task_vlm(task["id"], max_zero_images=0)
    item = repo.get_review_item(rid)
    assert item["score"] == 0.95
    assert item["signals_json"]["vlm_verdict"] == "accept"


def test_vlm_review_unavailable_does_not_touch_data(tmp_project_db, monkeypatch):
    from annotate_ag.services import vlm_review

    fake = _FakeVision(available=False)
    monkeypatch.setattr(vlm_review, "get_vision_client", lambda: fake)
    task, _ = _make_task(tmp_project_db, per_image=[1, 0, 0])
    repo = tmp_project_db["repo"]

    result = vlm_review.review_task_vlm(task["id"])
    assert result["available"] is False
    assert result["state"] == "skipped"
    assert repo.list_review_items(tmp_project_db["project"]["id"]) == []
    assert fake.calls == []


def test_vlm_review_zero_image_coverage_creates_item(tmp_project_db, monkeypatch):
    from annotate_ag.services import vlm_review

    fake = _FakeVision(verdict="reject", confidence=0.8, issues=["右岸漏标"])
    monkeypatch.setattr(vlm_review, "get_vision_client", lambda: fake)
    task, image_ids = _make_task(tmp_project_db, per_image=[1, 0, 0])
    repo = tmp_project_db["repo"]

    vlm_review.review_task_vlm(task["id"])
    items = repo.list_review_items(tmp_project_db["project"]["id"])
    zero_items = [i for i in items if int(i["image_id"]) != image_ids[0]]
    assert zero_items
    assert any("VLM 漏标" in i["reason"] for i in zero_items)
    assert any(i["signals_json"].get("vlm_full_image") for i in zero_items)


def test_vlm_review_is_idempotent_and_force_reruns(tmp_project_db, monkeypatch):
    from annotate_ag.services import vlm_review

    fake = _FakeVision()
    monkeypatch.setattr(vlm_review, "get_vision_client", lambda: fake)
    task, _ = _make_task(tmp_project_db, per_image=[1, 0, 0])

    first = vlm_review.review_task_vlm(task["id"])
    second = vlm_review.review_task_vlm(task["id"])
    assert first["checked"] == 1
    assert second.get("skipped") is True
    forced = vlm_review.review_task_vlm(task["id"], force=True)
    assert forced["checked"] == 1
    assert len(fake.calls) >= 2


def test_agent_tool_calls_vlm_review(tmp_project_db, monkeypatch):
    from annotate_ag.agent.tools import ToolContext, ToolRegistry
    from annotate_ag.services import vlm_review

    task, _ = _make_task(tmp_project_db, per_image=[1, 0, 0])
    monkeypatch.setattr(
        vlm_review, "review_task_vlm",
        lambda task_id, **kwargs: {
            "available": True, "task_id": task_id,
            "checked": 1, "zero_checked": 0, "review_upserts": 1,
        },
    )
    reg = ToolRegistry(ToolContext(
        project_id=tmp_project_db["project"]["id"],
    ))
    out = reg.execute("vlm_review_task", {"task_id": task["id"]})
    assert out["ok"] is True
    assert out["checked"] == 1
    assert out["review_upserts"] == 1


def test_tool_schemas_include_vlm_review():
    from annotate_ag.agent.tools import tool_schemas

    names = [s["function"]["name"] for s in tool_schemas()]
    assert "vlm_review_task" in names
    assert "probe_variants" in names
    for name in ("get_model_state", "get_training_status", "start_training",
                 "select_model", "rollback_model", "set_model_automation"):
        assert name in names
    assert "list_exports" in names
    for track_tool in ("list_tracks", "verify_tracks", "change_track_class", "delete_tracks", "restore_tracks"):
        assert track_tool in names
    assert len(names) == 38
