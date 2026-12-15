"""job 认领顺序：同一张图跨任务的 job 必须连续（image-major）。

这是跨任务复用 backbone 编码的前提：只有同一张图的 job 相邻执行，
后一个任务才能命中前一个任务留在 job 缓存池里的特征。
"""

from __future__ import annotations

from annotate_ag.services import repository as repo


def _create_task(project_id: str, image_ids: list[int], name: str) -> str:
    task = repo.create_task(
        project_id,
        {
            "intent": "annotate",
            "project_id": project_id,
            "classes": [{"name": name, "name_en": name}],
            "method": {"type": "text_prompt", "prompt": name},
        },
        image_ids=image_ids,
    )
    return str(task["id"])


def test_claim_groups_same_image_across_tasks(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"]
    task_a = _create_task(project_id, image_ids, "car")
    task_b = _create_task(project_id, image_ids, "person")

    claimed = []
    for i in range(6):
        job = repo.claim_job(f"worker-{i}")
        assert job is not None
        claimed.append((int(job["image_id"]), str(job["task_id"])))

    # 同一张图的 A/B 任务相邻，而不是 A 跑完三张再轮到 B
    assert [image_id for image_id, _ in claimed] == [
        image_ids[0], image_ids[0],
        image_ids[1], image_ids[1],
        image_ids[2], image_ids[2],
    ]
    for idx, (image_id, _task_id) in enumerate(claimed):
        assert image_id == image_ids[idx // 2]
    for pos in range(1, len(claimed), 2):
        assert claimed[pos - 1][1] == task_a
        assert claimed[pos][1] == task_b
    assert repo.claim_job("worker-extra") is None


def test_claim_single_task_keeps_image_order(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"]
    _create_task(project_id, image_ids, "car")

    claimed = [int(repo.claim_job(f"worker-{i}")["image_id"])
               for i in range(len(image_ids))]
    assert claimed == image_ids
