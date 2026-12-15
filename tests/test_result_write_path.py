"""结果落库合并：单事务批量写、mask 单次读写、类别映射去重、job/任务推进。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from annotate_ag import db
from annotate_ag.api import internal
from annotate_ag.services import repository as repo


def _spec(classes=("car",)) -> dict:
    return {
        "intent": "annotate",
        "classes": [{"name": c, "name_en": c} for c in classes],
        "method": {"type": "text_prompt", "prompt": classes[0]},
        "granularity": "mask+polygon",
        "verification": {"enabled": True, "level": "basic"},
    }


def _create_and_claim(tmp_project_db, *, classes=("car",), n_images=1,
                      worker_id="w1"):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"][:n_images]
    task = repo.create_task(
        project_id, _spec(classes), image_ids=image_ids,
    )
    job = repo.claim_job(worker_id)
    assert job is not None and job["task_id"] == task["id"]
    return project_id, task, job


def _det(**over):
    base = {
        "bbox": [10.0, 10.0, 50.0, 50.0],
        "polygon": [[10, 10], [50, 10], [50, 50]],
        "mask_index": -1,
        "area": 1600.0,
        "score": 0.9,
        "label": "car",
        "class_name": "car",
    }
    base.update(over)
    return base


def _rle():
    return {"size": [120, 200], "counts": [10, 20, 30, 40]}


def test_persist_auto_annotations_single_transaction_rollback(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    cls = repo.find_or_create_class(project_id, "car", "car")
    old_auto = repo.add_annotation(
        image_id, int(cls["id"]), [1, 1, 5, 5], polygon=[], source="auto",
    )
    manual = repo.add_annotation(
        image_id, int(cls["id"]), [2, 2, 6, 6], polygon=[], source="manual",
    )
    repo.set_image_status(image_id, "auto")

    valid = {
        "class_id": int(cls["id"]), "bbox": [10, 10, 20, 20], "polygon": [],
        "mask_index": -1, "area": 1.0, "score": 0.8, "clip_score": 0.0,
        "source": "auto", "model": "sam3", "prompt": "car",
    }
    broken = {"class_id": int(cls["id"]), "bbox": None}

    with pytest.raises((KeyError, TypeError, ValueError)):
        repo.persist_auto_annotations(
            image_id, [int(cls["id"])], [valid, broken], status="empty",
        )

    # 事务整体回滚：旧 auto 未被软删、新标注未写入、图状态未改
    anns = repo.list_annotations(image_id)
    assert {a["id"] for a in anns} == {old_auto, manual}
    assert repo.get_image(image_id)["status"] == "auto"

    written = repo.persist_auto_annotations(
        image_id, [int(cls["id"])], [valid], status="auto",
    )
    assert written == 1
    anns = repo.list_annotations(image_id)
    ids = {a["id"] for a in anns}
    assert old_auto not in ids
    assert manual in ids
    assert len(anns) == 2
    assert repo.get_image(image_id)["status"] == "auto"


def test_ensure_task_classes_creates_missing_only_and_normalizes_once(
    tmp_project_db, monkeypatch,
):
    project_id = tmp_project_db["project"]["id"]
    calls: list[str] = []
    monkeypatch.setattr(
        repo, "normalize_class_colors",
        lambda pid: calls.append(pid) or 0,
    )
    # ensure_task_classes 本身不调 normalize；返回是否需要修色
    rows1, pid1, pname1, need1 = repo.ensure_task_classes(
        project_id, [SimpleNamespace(name="car", name_en="car")],
    )
    assert need1 is True and pname1 == "car"
    assert len(rows1) == 1
    rows2, pid2, pname2, need2 = repo.ensure_task_classes(
        project_id, [SimpleNamespace(name="car", name_en="car")],
    )
    assert rows2 == rows1 and pid2 == pid1 and pname2 == "car"
    assert need2 is False
    # 同义词命中同一行
    repo.update_class(int(rows1["car"]), synonyms=["vehicle"])
    rows3, _, _, need3 = repo.ensure_task_classes(
        project_id, [SimpleNamespace(name="vehicle", name_en="vehicle")],
    )
    assert rows3["vehicle"] == rows1["car"]
    assert need3 is False
    assert calls == []


def test_submit_result_reads_and_writes_masks_once_and_persists(
    tmp_project_db, monkeypatch,
):
    project_id, task, job = _create_and_claim(tmp_project_db)
    image_id = int(job["image_id"])
    cls = repo.find_or_create_class(project_id, "car", "car")
    manual = repo.add_annotation(
        image_id, int(cls["id"]), [1, 1, 5, 5], polygon=[], source="manual",
    )
    old_auto = repo.add_annotation(
        image_id, int(cls["id"]), [1, 1, 6, 6], polygon=[], source="auto",
    )

    read_calls: list[int] = []
    write_calls: list[int] = []
    real_read = repo.read_masks
    real_write = repo.write_masks

    def spy_read(pid, iid):
        read_calls.append(int(iid))
        return real_read(pid, iid)

    def spy_write(pid, iid, masks):
        write_calls.append(int(iid))
        return real_write(pid, iid, masks)

    monkeypatch.setattr(repo, "read_masks", spy_read)
    monkeypatch.setattr(repo, "write_masks", spy_write)
    monkeypatch.setattr(
        "annotate_ag.services.vlm_review.maybe_schedule_vlm_review",
        lambda task_id: None,
    )
    normalize_calls: list[str] = []
    monkeypatch.setattr(
        repo, "normalize_class_colors",
        lambda pid: normalize_calls.append(pid) or 0,
    )

    body = internal.ResultIn(
        worker_id="w1", job_id=int(job["id"]), image_id=image_id,
        detections=[
            _det(mask_index=0),
            _det(class_name="unknown", label="unknown"),
        ],
        masks=[_rle()],
        timings={"total": 0.2},
    )
    resp = internal.submit_result(body)
    assert resp["ok"] is True
    assert resp["written"] == 2
    assert resp["class_counts"] == {"car": 2}
    assert read_calls == [image_id]
    assert write_calls == [image_id]
    assert normalize_calls == []  # 类别已存在，不重复修色

    assert len(real_read(project_id, image_id)) == 1
    anns = repo.list_annotations(image_id)
    ids = {a["id"] for a in anns}
    assert manual in ids and old_auto not in ids
    autos = [a for a in anns if a["source"] == "auto"]
    assert len(autos) == 2
    assert {a["mask_index"] for a in autos} == {0, -1}
    assert repo.get_image(image_id)["status"] == "auto"
    assert repo.jobs_for_task(task["id"])[0]["state"] == "done"


def test_submit_result_task_finishes_and_throttles_progress_events(
    tmp_project_db, monkeypatch,
):
    project_id, task, job1 = _create_and_claim(
        tmp_project_db, classes=("car", "person"), n_images=3,
    )
    monkeypatch.setattr(
        "annotate_ag.services.vlm_review.maybe_schedule_vlm_review",
        lambda task_id: None,
    )
    # 任务初始为 pending；claimed 后应为 running
    assert repo.get_task(task["id"])["state"] == "running"

    jobs = [job1]
    for _ in range(2):
        nxt = repo.claim_job("w1")
        assert nxt is not None
        jobs.append(nxt)
    results = []
    last_job = None
    for i, job in enumerate(jobs):
        last_job = job
        body = internal.ResultIn(
            worker_id="w1", job_id=int(job["id"]),
            image_id=int(job["image_id"]),
            detections=[_det(class_name="car")] if i < 2 else [],
            masks=[], timings={"total": 0.1},
        )
        results.append(internal.submit_result(body))

    assert repo.get_task(task["id"])["state"] == "done"
    progress = repo.task_progress(task["id"])
    assert progress["done"] == 3 and progress["failed"] == 0
    events = db.events_since(task["id"])
    kinds = [e["kind"] for e in events]
    # 前两张间隔 < 0.5s 只发一次 progress；完成事件不节流
    assert kinds.count("task_progress") == 1
    assert kinds.count("task_finished") == 1
    # 零检出的图状态为 empty
    assert results[-1]["written"] == 0
    assert last_job is not None
    zero_image = repo.get_image(int(last_job["image_id"]))
    assert zero_image["status"] == "empty"
    # 有检出的第一张图状态为 auto
    assert repo.get_image(int(job1["image_id"]))["status"] == "auto"


def test_submit_result_without_masks_skips_mask_reads(tmp_project_db, monkeypatch):
    project_id, task, job = _create_and_claim(tmp_project_db)
    image_id = int(job["image_id"])
    calls: list[int] = []
    monkeypatch.setattr(
        repo, "read_masks",
        lambda pid, iid: calls.append(int(iid)) or [],
    )
    monkeypatch.setattr(
        "annotate_ag.services.vlm_review.maybe_schedule_vlm_review",
        lambda task_id: None,
    )
    internal.submit_result(internal.ResultIn(
        worker_id="w1", job_id=int(job["id"]), image_id=image_id,
        detections=[_det()], masks=[], timings={"total": 0.1},
    ))
    assert calls == []


def test_release_job_returns_to_queue_and_decrements_attempts(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"][:2]
    task = repo.create_task(project_id, _spec(), image_ids=image_ids)
    job = repo.claim_job("w1")
    assert job["attempts"] == 1

    assert repo.release_job(job["id"], "other-worker") is False
    assert repo.jobs_for_task(task["id"], state="running")
    assert repo.release_job(job["id"], "w1") is True
    row = db.query_one("SELECT * FROM job WHERE id = ?", (job["id"],))
    assert row["state"] == "queued"
    assert row["worker_id"] == ""
    assert row["attempts"] == 0
    assert row["lease_until"] is None
    assert repo.release_job(job["id"], "w1") is False

    # 认领回来走 internal release 端点也幂等
    job2 = repo.claim_job("w1")
    assert job2["id"] == job["id"] and job2["attempts"] == 1
    out = internal.release(internal.ReleaseIn(worker_id="w1", job_id=job["id"]))
    assert out == {"ok": True, "released": True}
    out2 = internal.release(internal.ReleaseIn(worker_id="w1", job_id=job["id"]))
    assert out2["released"] is False


def test_complete_job_and_advance_does_not_overwrite_cancelled_task(
    tmp_project_db,
):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    task = repo.create_task(project_id, _spec(), image_ids=[image_id])
    job = repo.claim_job("w1")
    repo.update_task(task["id"], state="cancelled", finished_at=123.0)
    outcome = repo.complete_job_and_advance(
        job["id"], task["id"], {"written": 0}, state="done",
    )
    assert outcome["finished"] is False
    assert outcome["task_state"] == "cancelled"
    current = repo.get_task(task["id"])
    assert current["state"] == "cancelled"
    assert current["finished_at"] == 123.0
    assert current["done"] == 1
