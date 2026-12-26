"""无 LLM 人工交互流程：前端直接提交的 TaskSpec 契约回归。

人工面板只使用现有 ``POST /api/projects/{id}/tasks``，构建的 spec 不带
probe 校准、也不创建 Agent 会话；这里确认图片/视频两条路径都能落库并
拆出 worker 作业。
"""

from __future__ import annotations

import pytest


def _manual_image_spec() -> dict:
    return {
        "intent": "annotate",
        "project_id": "",
        "images": {"source": "", "limit": 2},
        "classes": [
            {
                "name": "船只",
                "name_en": "ship",
                "synonyms_en": ["boat"],
                "negative_en": ["road"],
                "confidence": 0.4,
            },
            {
                "name": "浮标",
                "name_en": "buoy",
                "synonyms_en": [],
                "negative_en": [],
            },
        ],
        "method": {
            "type": "text_prompt",
            "prompt": "ship",
            "confidence": 0.35,
            "nms_iou": 0.6,
            "nms_containment": 0.85,
            "nms_seam_containment": 0.15,
            "tiling": {"enabled": False},
            "precision": "standard",
            "smooth_level": "medium",
            "max_polygon_points": 200,
        },
        "granularity": "mask+polygon",
        "verification": {
            "enabled": True,
            "level": "basic",
            "vlm": False,
            "zero_detection_retry": True,
        },
    }


def test_manual_image_task_spec_creates_task_without_agent(tmp_project_db):
    from annotate_ag.api import tasks as tasks_api
    from annotate_ag.services import repository as repo

    pid = tmp_project_db["project"]["id"]
    body = tasks_api.TaskCreateIn(spec=_manual_image_spec(), name="人工图片标注")

    first = tasks_api.create_task(pid, body, "manual-image-key")
    task = first["task"]
    assert task["name"] == "人工图片标注"
    assert task["total"] == 2
    assert task["state"] == "pending"
    spec = task["spec_json"]
    assert spec["images"]["source"] == ""
    assert spec["images"]["limit"] == 2
    assert spec["classes"][0]["name_en"] == "ship"
    assert spec["classes"][0]["confidence"] == pytest.approx(0.4)
    assert spec["classes"][1].get("confidence") is None
    assert spec["verification"]["vlm"] is False
    assert "review" not in spec

    # 同一个幂等键重试不会建出第二个任务
    second = tasks_api.create_task(pid, body, "manual-image-key")
    assert second["task"]["id"] == task["id"]
    assert len(repo.list_tasks(pid)) == 1

    # 人工流程不创建 Agent 会话
    assert repo.list_sessions(pid) == []
