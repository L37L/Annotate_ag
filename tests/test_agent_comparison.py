"""Agent 发起的标签对比任务：list_imports / create_comparison / 确认建任务。"""

from __future__ import annotations

from annotate_ag.agent.loop import AgentLoop
from annotate_ag.agent.tools import ToolContext, ToolRegistry
from annotate_ag.services import comparison_store, import_store
from annotate_ag.services import repository as repo
from annotate_ag.services import tasks as task_service


def _project_with_import(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    water = repo.find_or_create_class(project_id, "water", "water")
    batch = import_store.create_import(
        project_id, name="原标签", fmt="coco", source_path="/tmp/x.json", class_map={},
    )
    import_store.add_import_images(batch["id"], [(image_id, 1)])
    import_store.update_import(batch["id"], state="active")
    repo.add_annotation(
        image_id, int(water["id"]), [10, 10, 90, 50],
        polygon=[[10, 10], [90, 10], [90, 50], [10, 50]],
        source="imported", import_id=batch["id"],
    )
    return project_id, image_id, water, batch


def test_list_imports_and_comparison_plan(tmp_project_db):
    project_id, image_id, water, batch = _project_with_import(tmp_project_db)
    reg = ToolRegistry(ToolContext(project_id=project_id))

    listed = reg.execute("list_imports", {})
    assert listed["ok"] is True
    assert listed["active_import_id"] == batch["id"]
    assert listed["imports"][0]["classes"][0]["name"] == "water"
    assert listed["imports"][0]["classes"][0]["count"] == 1

    plan = reg.execute("create_comparison", {
        "class_names": ["water"], "prompt": "water", "scope": "baseline",
    })
    assert plan["ok"] is True, plan
    assert plan["needs_confirmation"] is True
    assert plan["action"] == "create_task"
    assert plan["comparison"]["import_id"] == batch["id"]
    assert plan["comparison"]["class_ids"] == [water["id"]]
    assert plan["preview"]["image_count"] == 1
    assert plan["preview"]["classes"] == ["water"]

    bad = reg.execute("create_comparison", {"class_names": ["不存在的类别"]})
    assert bad["ok"] is False
    assert "不在项目里" in bad["error"]


def test_agent_confirmation_creates_comparison_task(tmp_project_db):
    project_id, image_id, water, batch = _project_with_import(tmp_project_db)
    reg = ToolRegistry(ToolContext(project_id=project_id))
    plan = reg.execute("create_comparison", {"class_names": ["water"]})
    assert plan["ok"] is True, plan

    session = repo.create_session(project_id, "对比会话")
    loop = AgentLoop(session["id"])
    result = loop._resolve_create_task(
        True, plan["spec"], {"comparison": plan["comparison"]},
    )
    assert result["ok"] is True, result
    assert result["comparison_id"]
    assert result["task_id"]

    comp = comparison_store.get_comparison(result["comparison_id"])
    assert comp is not None
    assert comp["state"] == "running"
    assert comp["task_id"] == result["task_id"]
    task = repo.get_task(result["task_id"])
    assert task["comparison_id"] == comp["id"]
    assert task["total"] == 1

    summary = task_service.summarize(result["task_id"])
    assert summary["task_kind"] == "comparison"
    assert summary["comparison"]["id"] == comp["id"]
    assert summary["comparison"]["state"] == "running"


def test_class_colors_are_repaired(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    a = repo.add_class(project_id, "boat", "boat")
    b = repo.add_class(project_id, "pontoon", "pontoon")
    # 模拟旧导入：两个类别都是数据库默认色
    from annotate_ag import db

    db.update("class_label", {"color": "#22d3ee"}, "id = ?", (a["id"],))
    db.update("class_label", {"color": "#22d3ee"}, "id = ?", (b["id"],))
    changed = repo.normalize_class_colors(project_id)
    assert changed == 1
    colors = {c["color"] for c in repo.list_classes(project_id)}
    assert len(colors) == 2
