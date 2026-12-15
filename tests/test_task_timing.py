"""任务级耗时聚合（repository.task_timing，不依赖 API / GPU）。"""

from __future__ import annotations

import pytest

from annotate_ag.services import repository as repo


def _timings(total: float) -> dict:
    return {
        "total": total,
        "decode_s": 0.1,
        "serialize_s": 0.2,
        "stages": {
            "load_s": 0.0, "encode_s": 1.0, "text_s": 0.3,
            "grounding_s": 0.4, "postprocess_s": 0.1,
            "nms_s": 0.05, "preprocess_s": 0.0,
        },
        "encode_calls": 1,
        "encode_hits": 1,
        "text_calls": 2,
        "text_hits": 1,
        "grounding_calls": 2,
    }


def test_task_timing_aggregates_jobs(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"][:2]
    task = repo.create_task(
        project_id, {"classes": [{"name": "water"}]}, image_ids=image_ids,
    )
    jobs = repo.jobs_for_task(task["id"])
    assert len(jobs) == 2
    repo.complete_job(jobs[0]["id"], {"written": 1, "timings": _timings(2.0)})
    # 旧任务格式：只有 total，没有阶段数据
    repo.complete_job(jobs[1]["id"], {"written": 0, "timings": {"total": 5.0}})
    repo.update_task(task["id"], started_at=100.0, finished_at=130.0)

    timing = repo.task_timing(task["id"])
    assert timing is not None
    assert timing["images"] == 2
    assert timing["missing"] == 0
    assert timing["engine_s"] == pytest.approx(7.0)
    assert timing["engine_per_image_s"] == pytest.approx(3.5)
    assert timing["p50_s"] == pytest.approx(2.0)
    assert timing["p90_s"] == pytest.approx(5.0)
    assert timing["wall_s"] == pytest.approx(30.0)
    assert timing["wall_per_image_s"] == pytest.approx(15.0)
    assert timing["overhead_per_image_s"] == pytest.approx(11.45)
    assert timing["stages"]["encode_s"] == pytest.approx(1.0)
    assert timing["stages"]["serialize_s"] == pytest.approx(0.2)
    assert timing["stages"]["decode_s"] == pytest.approx(0.1)
    assert timing["encode_cache_hit_rate"] == pytest.approx(1.0)
    assert timing["text_cache_hit_rate"] == pytest.approx(0.5)
    assert timing["grounding_calls_per_image"] == pytest.approx(1.0)
    # 分母 = 引擎 7.0 + decode 0.1（decode 在 timings.total 之外）
    assert timing["stage_share"]["encode_s"] == pytest.approx(1 / 7.1, abs=1e-4)


def test_task_timing_tolerates_missing_timings(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"][:2]
    task = repo.create_task(
        project_id, {"classes": [{"name": "water"}]}, image_ids=image_ids,
    )
    jobs = repo.jobs_for_task(task["id"])
    repo.complete_job(jobs[0]["id"], {"written": 1, "timings": _timings(4.0)})
    repo.complete_job(jobs[1]["id"], {"written": 1})  # 没有 timings

    timing = repo.task_timing(task["id"])
    assert timing["images"] == 1
    assert timing["missing"] == 1
    assert timing["engine_per_image_s"] == pytest.approx(4.0)
    # 任务还没收尾：墙钟为 None，不伪造
    assert timing["wall_s"] is None
    assert timing["wall_per_image_s"] is None
    assert timing["overhead_per_image_s"] is None
    assert timing["text_cache_hit_rate"] == pytest.approx(0.5)


def test_task_timing_unknown_task():
    assert repo.task_timing("does-not-exist") is None


def test_task_timing_aggregates_pipeline_overlap_fields(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"][:2]
    task = repo.create_task(
        project_id, {"classes": [{"name": "water"}]}, image_ids=image_ids,
    )
    jobs = repo.jobs_for_task(task["id"])
    timings = _timings(1.0)
    timings.update({
        "decode_prefetched": True,
        "decode_wait_s": 0.0,
        "serialize_wait_s": 0.01,
        "pipeline_overlap_s": 0.2,
    })
    repo.complete_job(jobs[0]["id"], {"written": 1, "timings": timings})
    timings2 = _timings(1.0)
    timings2.update({
        "decode_prefetched": False,
        "decode_wait_s": 0.3,
        "serialize_wait_s": 0.05,
        "pipeline_overlap_s": 0.4,
    })
    repo.complete_job(jobs[1]["id"], {"written": 1, "timings": timings2})
    repo.update_task(task["id"], started_at=100.0, finished_at=110.0)

    timing = repo.task_timing(task["id"])
    assert timing["decode_prefetched_rate"] == pytest.approx(0.5)
    assert timing["decode_wait_s"] == pytest.approx(0.3)
    assert timing["serialize_wait_s"] == pytest.approx(0.06)
    assert timing["serialize_wait_per_image_s"] == pytest.approx(0.03)
    assert timing["pipeline_overlap_s"] == pytest.approx(0.6)
    assert timing["pipeline_overlap_per_image_s"] == pytest.approx(0.3)
