"""clip 补分与复核重算。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


class _FakeVision:
    def __init__(self, *, available: bool = True, score: float = 0.1):
        self._available = available
        self.score = score
        self.calls: list[list[dict]] = []

    def available(self) -> bool:
        return self._available

    def score_batch(self, items, **_kwargs):
        self.calls.append(list(items))
        if not self._available:
            return {"available": False, "error": "offline"}
        results = []
        for item in items:
            prompt = item["texts"][0]
            results.append({
                "scores": [
                    {"text": prompt, "score": self.score},
                    {"text": "background or other object", "score": 0.8},
                    {"text": "empty scene", "score": 0.7},
                ],
            })
        return {"available": True, "results": results}


def _make_task(tmp_project_db, *, per_image: int = 3):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    class_row = repo.find_or_create_class(project_id, "ship", "ship")
    spec = {
        "intent": "annotate",
        "project_id": project_id,
        "classes": [{"name": "ship", "name_en": "ship"}],
        "method": {"prompt": "ship", "confidence": 0.35},
    }
    image_ids = tmp_project_db["image_ids"]
    task = repo.create_task(project_id, spec, image_ids=image_ids)
    repo.update_task(task["id"], state="done")
    for image_id in image_ids:
        for _ in range(per_image):
            repo.add_annotation(
                image_id=image_id, class_id=class_row["id"],
                bbox=[10, 10, 60, 60], score=0.2, source="auto",
                prompt="ship",
            )
    return task, image_ids


def test_rescore_clip_updates_scores_and_review(tmp_project_db, monkeypatch):
    from annotate_ag.services import clip_review

    fake = _FakeVision(score=0.1)
    monkeypatch.setattr(clip_review, "get_vision_client", lambda: fake)
    task, image_ids = _make_task(tmp_project_db, per_image=3)

    result = clip_review.rescore_task_clip(task["id"])
    assert result["available"] is True
    assert result["scored"] == 9
    assert result["updated"] == 9
    assert result["review_upserts"] == 3
    assert result["clip_low_count"] == 9

    repo = tmp_project_db["repo"]
    anns = repo.list_annotations(image_ids[0])
    assert anns and all(a["clip_score"] == 0.1 for a in anns)
    items = repo.list_review_items(tmp_project_db["project"]["id"])
    assert len(items) == 3
    assert all("裁剪-概念相似度低" in i["reason"] for i in items)


def test_rescore_clip_does_not_reopen_handled_items(tmp_project_db, monkeypatch):
    from annotate_ag.services import clip_review

    fake = _FakeVision(score=0.1)
    monkeypatch.setattr(clip_review, "get_vision_client", lambda: fake)
    task, image_ids = _make_task(tmp_project_db, per_image=3)
    repo = tmp_project_db["repo"]
    rid = repo.upsert_review_item(
        image_id=image_ids[0], task_id=task["id"], reason="old", score=0.6,
        signals={},
    )
    repo.resolve_review_item(rid, "accepted")

    result = clip_review.rescore_task_clip(task["id"])
    assert result["available"] is True
    kept = repo.list_review_items(tmp_project_db["project"]["id"], state="accepted")
    assert [i["id"] for i in kept] == [rid]
    assert all(i["reason"] == "old" for i in kept)


def test_rescore_clip_limit_and_unavailable(tmp_project_db, monkeypatch):
    from annotate_ag.services import clip_review

    fake = _FakeVision(score=0.1)
    monkeypatch.setattr(clip_review, "get_vision_client", lambda: fake)
    task, _ = _make_task(tmp_project_db, per_image=2)

    limited = clip_review.rescore_task_clip(task["id"], limit=1)
    assert limited["scored"] == 1
    assert limited["truncated"] is True

    fake2 = _FakeVision(available=False)
    monkeypatch.setattr(clip_review, "get_vision_client", lambda: fake2)
    offline = clip_review.rescore_task_clip(task["id"])
    assert offline["available"] is False
