"""Agent 对话式导出：确认卡片、预览、确认执行、结果落库与历史查询。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from annotate_ag.agent import loop as loop_mod
from annotate_ag.agent.loop import AgentLoop, ConfirmConflict, LoopResult
from annotate_ag.agent.tools import ToolContext, ToolRegistry
from annotate_ag.api import exports as exports_api
from annotate_ag.services import repository as repo


def _seed(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"]
    ship = repo.add_class(project_id, "船", "ship")
    buoy = repo.add_class(project_id, "浮标", "buoy")
    repo.add_annotation(
        image_ids[0], int(ship["id"]), bbox=(50, 30, 130, 90),
        polygon=[[50, 30], [130, 30], [130, 90], [50, 90]],
        score=0.9, source="manual",
    )
    repo.add_annotation(
        image_ids[1], int(buoy["id"]), bbox=(60, 30, 140, 90),
        polygon=[[60, 30], [140, 30], [140, 90], [60, 90]],
        score=0.85, source="manual",
    )
    return project_id, ship, buoy, image_ids


def test_export_tool_returns_confirmation_preview_without_writing(tmp_project_db):
    project_id, ship, buoy, _ = _seed(tmp_project_db)
    cfg = tmp_project_db["cfg"]
    reg = ToolRegistry(ToolContext(project_id=project_id))

    card = reg.execute("export_dataset", {})

    assert card["ok"] is True, card
    assert card["needs_confirmation"] is True
    assert card["action"] == "export_dataset"
    spec = card["spec"]
    assert spec["export"] == {
        "format": "yolo-detect",
        "split_mode": "none",
        "ratios": [0.8, 0.1, 0.1],
        "quantities": None,
        "split_file": None,
        "seed": 42,
        "stratified": True,
        "image_mode": "symlink",
        "only_verified": False,
        "include_empty": True,
    }
    assert spec["output_name"] == "测试项目_yolo-detect"
    assert spec["class_names"] == {
        str(ship["id"]): "船",
        str(buoy["id"]): "浮标",
    }
    assert card["class_labels"] == [
        {"id": ship["id"], "name": "船", "name_en": "ship"},
        {"id": buoy["id"], "name": "浮标", "name_en": "buoy"},
    ]
    preview = card["export_preview"]
    assert preview["counts"] == {"images": 3, "annotations": 2}
    assert sum(preview["split_counts"].values()) == 3
    assert "classes" in preview and "tree" in preview
    assert card["output_dir"] == preview["out_dir"]
    assert card["output_name"] == spec["output_name"]
    # 确认前不得创建任何导出目录
    assert not Path(preview["out_dir"]).exists()
    assert not (cfg.data_root / "exports").exists()

    # 非默认参数进入 spec 与预览
    card2 = reg.execute("export_dataset", {
        "format": "coco",
        "split_mode": "ratios",
        "ratios": [0.6, 0.2, 0.2],
        "seed": 7,
        "stratified": False,
        "image_mode": "none",
        "only_verified": True,
        "include_empty": False,
        "output_name": "my coco",
        "class_names": {"船": "vessel"},
    })
    assert card2["ok"] is True, card2
    assert card2["spec"]["export"]["format"] == "coco"
    assert card2["spec"]["export"]["split_mode"] == "ratios"
    assert card2["spec"]["export"]["ratios"] == [0.6, 0.2, 0.2]
    assert card2["spec"]["export"]["image_mode"] == "none"
    assert card2["spec"]["export"]["only_verified"] is True
    assert card2["spec"]["export"]["include_empty"] is False
    assert card2["output_name"] == "my_coco"
    assert card2["spec"]["class_names"][str(ship["id"])] == "vessel"
    names = {
        n for counter in card2["export_preview"]["class_distribution"].values()
        for n in counter
    }
    assert "vessel" in names

    # 标签名也接受英文名/同义词键，并解析回项目 class_id
    by_en = reg.execute("export_dataset", {
        "class_names": {"ship": "vessel_en", "浮标": "buoy_out"},
    })
    assert by_en["ok"] is True, by_en
    assert by_en["spec"]["class_names"] == {
        str(ship["id"]): "vessel_en",
        str(buoy["id"]): "buoy_out",
    }


def test_export_tool_errors_are_actionable(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_ids = tmp_project_db["image_ids"]
    auto_cls = repo.add_class(project_id, "auto", "auto")
    repo.add_annotation(
        image_ids[0], int(auto_cls["id"]), bbox=(10, 10, 50, 50),
        score=0.5, source="auto",
    )
    reg = ToolRegistry(ToolContext(project_id=project_id))

    bad_id = reg.execute("export_dataset", {"class_names": {"999999": "x"}})
    assert bad_id["ok"] is False
    assert "不在当前项目" in bad_id["error"]

    bad_name = reg.execute("export_dataset", {"class_names": {"不存在的标签": "x"}})
    assert bad_name["ok"] is False
    assert "不在当前项目" in bad_name["error"]

    bad_ratios = reg.execute("export_dataset", {
        "split_mode": "ratios", "ratios": [1, 0],
    })
    assert bad_ratios["ok"] is False
    assert "ratios" in bad_ratios["error"]

    no_images = reg.execute("export_dataset", {
        "only_verified": True, "include_empty": False,
    })
    assert no_images["ok"] is False
    assert "没有可导出的图片" in no_images["error"]


def test_resolve_export_executes_edited_spec_and_matches_api(tmp_project_db):
    project_id, ship, buoy, _ = _seed(tmp_project_db)
    reg = ToolRegistry(ToolContext(project_id=project_id))
    card = reg.execute("export_dataset", {"output_name": "card_default"})
    assert card["ok"] is True, card
    base_export = card["spec"]["export"]
    edited = {
        "export": {
            **base_export,
            "format": "coco",
            "split_mode": "ratios",
            "ratios": [0.5, 0.25, 0.25],
            "only_verified": True,
            "include_empty": False,
            "image_mode": "none",
        },
        "output_name": "agent_edited",
        "class_names": {
            str(ship["id"]): "vessel",
            str(buoy["id"]): "buoy",
        },
    }
    session = repo.create_session(project_id, "导出会话")
    loop = AgentLoop(session["id"])
    result = loop._resolve_export_dataset(
        True, edited, {"action": "export_dataset", "spec": card["spec"]},
    )
    assert result["ok"] is True, result
    assert result["exported"] is True
    assert result["output_name"] == "agent_edited"
    out_dir = Path(result["out_dir"])
    assert out_dir.is_dir()
    assert out_dir == tmp_project_db["cfg"].data_root / "exports" / "agent_edited"
    assert result["counts"]["images"] == 2
    assert result["counts"]["annotations"] == 2
    assert not Path(card["export_preview"]["out_dir"]).exists()

    stats = json.loads((out_dir / "dataset_stats.json").read_text(encoding="utf-8"))
    assert stats["format"] == "coco"
    assert stats["project_id"] == project_id
    assert stats["project_name"] == "测试项目"
    assert stats["output_name"] == "agent_edited"
    assert stats["exported_at"]
    assert [c["name"] for c in stats["classes"]] == ["vessel", "buoy"]
    class_files = list((out_dir / "annotations").glob("instances_*.json"))
    assert class_files

    # 与直接走导出 API 的结果在关键统计上保持一致
    api_body = exports_api.ExportIn(
        export=exports_api.ExportSpec(**edited["export"]),
        output_name="api_same",
        class_names={int(k): v for k, v in edited["class_names"].items()},
    )
    direct = exports_api.execute_export(project_id, api_body)
    assert direct["counts"] == result["counts"]
    assert direct["counts_by_split"] == result["counts_by_split"]
    assert direct["class_distribution"] == result["class_distribution"]
    assert direct["warnings"] == result["warnings"]

    # 再次预览同名目录会提示覆盖
    again = reg.execute("export_dataset", {"format": "coco", "output_name": "agent_edited"})
    assert again["ok"] is True
    assert any("已存在" in w for w in again["export_preview"]["warnings"])


def test_confirm_export_persists_result_and_is_idempotent(tmp_project_db, monkeypatch):
    project_id, _, _, _ = _seed(tmp_project_db)
    reg = ToolRegistry(ToolContext(project_id=project_id))
    card = reg.execute("export_dataset", {"format": "yolo-detect", "output_name": "once"})
    assert card["ok"] is True, card
    session = repo.create_session(project_id, "导出确认")
    sid = session["id"]
    repo.update_session(
        sid, state="awaiting_confirm",
        pending={**card, "tool_call_id": "call_export", "tool_name": "export_dataset"},
    )
    monkeypatch.setattr(loop_mod.session_summary, "maybe_schedule", lambda *a, **k: None)
    loop = AgentLoop(sid)
    loop._recall = lambda q: []
    loop._remember = lambda *a, **k: None
    loop._run = lambda: LoopResult(reply="导出好了")

    out = loop.confirm(
        approved=True,
        spec={
            "export": {**card["spec"]["export"], "format": "yolo-detect"},
            "output_name": "once",
            "class_names": card["spec"]["class_names"],
        },
    )
    assert out.reply == "导出好了"
    tool_msgs = [
        m for m in repo.list_messages(sid, limit=100)
        if m["role"] == "tool" and m["name"] == "export_dataset"
    ]
    assert len(tool_msgs) == 1
    payload = json.loads(tool_msgs[0]["content"])
    assert payload["ok"] is True and payload["exported"] is True
    assert payload["out_dir"] == str(
        tmp_project_db["cfg"].data_root / "exports" / "once"
    )
    assert Path(payload["out_dir"]).is_dir()

    # 同一张卡片再次确认被拒绝，不会重复导出
    with pytest.raises(ConfirmConflict):
        loop.confirm(approved=True, spec=card["spec"])


def test_confirm_cancel_and_feedback_do_not_export(tmp_project_db, monkeypatch):
    project_id, _, _, _ = _seed(tmp_project_db)
    reg = ToolRegistry(ToolContext(project_id=project_id))
    card = reg.execute("export_dataset", {"output_name": "cancelled"})
    assert card["ok"] is True
    session = repo.create_session(project_id, "取消导出")
    sid = session["id"]
    monkeypatch.setattr(loop_mod.session_summary, "maybe_schedule", lambda *a, **k: None)
    loop = AgentLoop(sid)
    loop._recall = lambda q: []
    loop._remember = lambda *a, **k: None
    loop._run = lambda: LoopResult(reply="好的")

    # 直接取消
    repo.update_session(
        sid, state="awaiting_confirm",
        pending={**card, "tool_call_id": "call_cancel", "tool_name": "export_dataset"},
    )
    loop.confirm(approved=False)
    assert not Path(card["export_preview"]["out_dir"]).exists()

    # 「其他」反馈不执行导出，把 user_spec 回灌给模型
    repo.update_session(
        sid, state="awaiting_confirm",
        pending={**card, "tool_call_id": "call_feedback", "tool_name": "export_dataset"},
    )
    edited = {**card["spec"], "output_name": "should_not_exist"}
    loop.confirm(approved=False, spec=edited, answer="改成 coco 再导")
    msgs = repo.list_messages(sid, limit=100)
    tool_msg = [m for m in msgs if m["role"] == "tool" and m["name"] == "export_dataset"][-1]
    payload = json.loads(tool_msg["content"])
    assert payload["cancelled"] is True
    assert payload["user_feedback"] == "改成 coco 再导"
    assert payload["user_spec"]["output_name"] == "should_not_exist"
    assert not Path(card["export_preview"]["out_dir"]).exists()
    assert not (tmp_project_db["cfg"].data_root / "exports" / "should_not_exist").exists()


def test_list_exports_tool_and_api_filter_by_project(tmp_project_db):
    project_id, _, _, _ = _seed(tmp_project_db)
    reg = ToolRegistry(ToolContext(project_id=project_id))
    card = reg.execute("export_dataset", {"format": "yolo-detect", "output_name": "hist_one"})
    assert card["ok"] is True
    session = repo.create_session(project_id, "历史导出")
    loop = AgentLoop(session["id"])
    loop._resolve_export_dataset(
        True, card["spec"], {"action": "export_dataset", "spec": card["spec"]},
    )

    # 其他项目元数据与没有元数据的旧目录
    root = tmp_project_db["cfg"].data_root / "exports"
    other = root / "other_project_export"
    other.mkdir(parents=True)
    (other / "dataset_stats.json").write_text(
        json.dumps({"format": "voc", "project_id": "other", "counts": {"images": 1}}),
        encoding="utf-8",
    )
    legacy = root / "legacy_export"
    legacy.mkdir(parents=True)
    (legacy / "classes.txt").write_text("x\n", encoding="utf-8")

    listed = reg.execute("list_exports", {"limit": 5})
    assert listed["ok"] is True
    names = [e["name"] for e in listed["exports"]]
    assert names == ["hist_one"]
    row = listed["exports"][0]
    assert row["out_dir"] == str(root / "hist_one")
    assert row["format"] == "yolo-detect"
    assert row["counts"]["images"] == 3
    assert row["exported_at"]

    filtered = exports_api.list_exports(project_id=project_id, limit=10)
    assert [e["name"] for e in filtered["exports"]] == ["hist_one"]
    global_rows = exports_api.list_exports(limit=10)["exports"]
    names = [e["name"] for e in global_rows]
    assert "hist_one" in names and "legacy_export" in names and "other_project_export" in names
    legacy_row = next(e for e in global_rows if e["name"] == "legacy_export")
    assert legacy_row["name"] == "legacy_export"
    assert "format" not in legacy_row

    # 预览/导出路由本身仍正常（不依赖 test client）
    body = exports_api.ExportIn(export=exports_api.ExportSpec(format="voc"))
    preview = exports_api.preview_export(project_id, body)
    assert preview["counts"]["images"] == 3
    assert preview["output_name"]
    assert preview["out_dir"]


def test_agent_export_http_flow_from_message_to_result_history(tmp_project_db, monkeypatch):
    """对话提出导出 → 卡片预览/编辑 → 确认执行 → 结果落库 → 历史查询。"""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from annotate_ag.agent.llm import LLMResponse, ToolCall
    from annotate_ag.api import agent as agent_api

    project_id, ship, _, _ = _seed(tmp_project_db)

    class _Provider:
        def __init__(self, responses):
            self.responses = list(responses)

        def chat(self, messages, **kwargs):
            assert self.responses
            return self.responses.pop(0)

    provider = _Provider([
        LLMResponse(
            content="",
            tool_calls=[ToolCall(
                id="call_export_card",
                name="export_dataset",
                arguments={"format": "yolo-detect", "output_name": "http_card"},
            )],
            finish_reason="tool_calls",
        ),
        LLMResponse(content="导出完成。", finish_reason="stop"),
    ])

    def _make_loop(session_id, on_event=None):
        return AgentLoop(
            session_id, provider=provider, memory=None, on_event=on_event,
        )

    class _Cfg:
        def get(self, key, default=None):
            return {
                "agent.max_tokens": 0,
                "agent.max_tool_calls": 40,
                "agent.max_seconds": 0,
            }.get(key, default)

    monkeypatch.setattr(agent_api, "AgentLoop", _make_loop)
    monkeypatch.setattr(loop_mod, "get_config", lambda: _Cfg())
    monkeypatch.setattr(loop_mod, "get_memory_if_ready", lambda: None)
    monkeypatch.setattr(loop_mod.session_summary, "maybe_schedule", lambda *a, **k: None)

    app = FastAPI()
    app.include_router(agent_api.router, prefix="/api")
    app.include_router(exports_api.router, prefix="/api")
    client = TestClient(app)

    session = client.post(
        f"/api/projects/{project_id}/agent/sessions", json={"title": "导出"},
    ).json()["session"]
    sid = session["id"]
    first = client.post(
        f"/api/agent/sessions/{sid}/messages",
        json={"content": "帮我把数据集导出来"},
    )
    assert first.status_code == 200, first.text
    reply = first.json()
    assert reply["paused"] is True
    pending = reply["pending"]
    assert pending["action"] == "export_dataset"
    assert pending["export_preview"]["counts"] == {"images": 3, "annotations": 2}
    out_dir = Path(pending["export_preview"]["out_dir"])
    assert not out_dir.exists(), "确认卡片前不得写盘"

    # 卡片编辑参数后调用现有 preview 验证实时预览，再用新 spec 确认
    edited_export = {
        **pending["spec"]["export"],
        "format": "coco",
        "split_mode": "ratios",
        "ratios": [0.6, 0.2, 0.2],
        "image_mode": "none",
    }
    preview_res = client.post(
        f"/api/projects/{project_id}/export/preview",
        json={
            "export": edited_export,
            "output_name": "http_card_edited",
            "class_names": {str(ship["id"]): "vessel"},
        },
    )
    assert preview_res.status_code == 200, preview_res.text
    assert preview_res.json()["counts"]["images"] == 3
    assert not Path(preview_res.json()["out_dir"]).exists()

    confirm_body = {
        "approved": True,
        "spec": {
            "export": edited_export,
            "output_name": "http_card_edited",
            "class_names": {str(ship["id"]): "vessel"},
        },
        "idempotency_key": "http-card-key",
    }
    confirmed = client.post(
        f"/api/agent/sessions/{sid}/confirm", json=confirm_body,
    )
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["reply"] == "导出完成。"
    final_dir = tmp_project_db["cfg"].data_root / "exports" / "http_card_edited"
    assert final_dir.is_dir()
    assert not out_dir.exists()

    session_data = client.get(f"/api/agent/sessions/{sid}").json()
    tool_msgs = [
        m for m in session_data["messages"]
        if m["role"] == "tool" and m["name"] == "export_dataset"
    ]
    assert tool_msgs
    payload = json.loads(tool_msgs[-1]["content"])
    assert payload["ok"] is True and payload["exported"] is True
    assert Path(payload["out_dir"]) == final_dir
    assert payload["counts"]["images"] == 3

    replay = client.post(
        f"/api/agent/sessions/{sid}/confirm", json=confirm_body,
    )
    assert replay.status_code == 200
    assert replay.json() == confirmed.json()

    history = client.get("/api/exports", params={"project_id": project_id})
    assert history.status_code == 200
    rows = history.json()["exports"]
    assert [r["name"] for r in rows] == ["http_card_edited"]
    assert rows[0]["output_name"] == "http_card_edited"
    assert rows[0]["counts"]["images"] == 3


def test_export_http_routes_share_preview_execute_and_history(tmp_project_db):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    project_id, ship, _, _ = _seed(tmp_project_db)
    app = FastAPI()
    app.include_router(exports_api.router, prefix="/api")
    client = TestClient(app)
    body = {
        "export": {
            "format": "yolo-detect",
            "split_mode": "none",
            "ratios": [0.8, 0.1, 0.1],
            "seed": 42,
            "stratified": True,
            "image_mode": "none",
            "only_verified": False,
            "include_empty": True,
        },
        "output_name": "http_export",
        "class_names": {str(ship["id"]): "vessel"},
    }

    preview_res = client.post(
        f"/api/projects/{project_id}/export/preview", json=body,
    )
    assert preview_res.status_code == 200, preview_res.text
    preview = preview_res.json()
    assert preview["counts"] == {"images": 3, "annotations": 2}
    assert preview["output_name"] == "http_export"
    assert not Path(preview["out_dir"]).exists()

    run_res = client.post(
        f"/api/projects/{project_id}/export", json=body,
        headers={"Idempotency-Key": "http-export-1"},
    )
    assert run_res.status_code == 200, run_res.text
    result = run_res.json()
    assert result["counts"]["images"] == 3
    assert result["output_name"] == "http_export"
    assert (Path(result["out_dir"]) / "classes.txt").read_text(encoding="utf-8").splitlines()[0] == "vessel"
    replay = client.post(
        f"/api/projects/{project_id}/export", json=body,
        headers={"Idempotency-Key": "http-export-1"},
    )
    assert replay.json() == result

    listed = client.get("/api/exports", params={"project_id": project_id})
    assert listed.status_code == 200
    rows = listed.json()["exports"]
    assert [r["name"] for r in rows] == ["http_export"]
    assert rows[0]["project_id"] == project_id
    assert rows[0]["counts"]["images"] == 3
