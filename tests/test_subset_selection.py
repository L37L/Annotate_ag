"""按范围选图：offset / tail / limit 直接建任务，不枚举 image_id。"""

from __future__ import annotations

from annotate_ag.schemas import TaskSpec
from annotate_ag.services import repository as repo
from annotate_ag.services import tasks as task_service


def _spec(images_dir, **images):
    return TaskSpec.model_validate({
        "project_id": "p",
        "classes": [{"name": "water"}],
        "images": {"source": str(images_dir), **images},
    })


def test_list_project_image_ids_head_and_tail(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    ids = sorted(tmp_project_db["image_ids"])
    assert len(ids) == 3

    assert repo.list_project_image_ids(project_id, offset=1, limit=2) == ids[1:]
    assert repo.list_project_image_ids(project_id, offset=1, limit=1) == [ids[1]]
    assert repo.list_project_image_ids(project_id, offset=9, limit=2) == []
    # tail：从末尾往前跳过 offset 张，再取 limit 张；结果仍按 id 升序
    assert repo.list_project_image_ids(project_id, tail=True, limit=2) == ids[1:]
    assert repo.list_project_image_ids(
        project_id, tail=True, offset=1, limit=1,
    ) == [ids[1]]
    assert repo.list_project_image_ids(project_id, tail=True, offset=9, limit=1) == []


def test_resolve_image_ids_supports_offset_and_tail(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    images_dir = tmp_project_db["images_dir"]
    ids = sorted(tmp_project_db["image_ids"])

    # 第 2 张（offset 从头算）
    assert task_service.resolve_image_ids(
        project_id, _spec(images_dir, offset=1, limit=1),
    ) == [ids[1]]
    # 后一半：3 张里的最后 2 张
    assert task_service.resolve_image_ids(
        project_id, _spec(images_dir, tail=True, limit=2),
    ) == ids[1:]
    # 跳过最后 1 张，再取 1 张（即中间那张）
    assert task_service.resolve_image_ids(
        project_id, _spec(images_dir, tail=True, offset=1, limit=1),
    ) == [ids[1]]


def test_task_spec_summary_includes_range_fields(tmp_project_db):
    summary = _spec(
        tmp_project_db["images_dir"], tail=True, offset=1, limit=2,
    ).summary()
    assert summary["tail"] is True
    assert summary["offset"] == 1
    assert summary["limit"] == 2


def test_create_task_tool_schema_exposes_range_fields():
    from annotate_ag.agent.tools import tool_schemas

    schemas = {s["function"]["name"]: s["function"] for s in tool_schemas()}
    props = schemas["create_task"]["parameters"]["properties"]
    assert "offset" in props and "tail" in props
    desc = schemas["list_annotations"]["description"]
    assert "不要用它翻页枚举图片" in desc
