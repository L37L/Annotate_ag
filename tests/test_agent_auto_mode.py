"""Agent 自动模式：内部动作自动批准、外部边界仍确认、后台任务完成自动续跑。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from annotate_ag import db
from annotate_ag.agent import loop as loop_mod
from annotate_ag.agent.llm import LLMResponse, ToolCall
from annotate_ag.agent.loop import AgentLoop, AUTO_APPROVE_ACTIONS
from annotate_ag.agent.tools import ToolContext, ToolRegistry
from annotate_ag.api import agent as agent_api
from annotate_ag.services import agent_auto


class _Cfg:
    def __init__(self, **values: Any) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class _Provider:
    """按顺序返回预设 LLMResponse 的假 provider，并记录调用时的消息。"""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages, **kwargs):
        self.calls += 1
        self.seen.append([dict(m) for m in messages])
        if not self.responses:
            raise AssertionError("unexpected extra LLM call")
        return self.responses.pop(0)


def _install_loop_cfg(monkeypatch) -> None:
    cfg = _Cfg(**{
        "agent.max_tokens": 0,
        "agent.max_tool_calls": 40,
        "agent.max_seconds": 0,
        "agent.tool_deadline_seconds": 0,
    })
    monkeypatch.setattr(loop_mod, "get_config", lambda: cfg)
    monkeypatch.setattr(loop_mod, "get_memory_if_ready", lambda: None)
    monkeypatch.setattr(loop_mod.session_summary, "maybe_schedule", lambda *a, **k: None)


def _create_task_card() -> dict[str, Any]:
    return {
        "ok": True,
        "needs_confirmation": True,
        "action": "create_task",
        "spec": {
            "classes": [{"name": "船", "name_en": "ship"}],
            "method": {"prompt": "ship"},
        },
        "preview": {"image_count": 3},
    }


def _assert_history_closed(repo, sid: str) -> None:
    messages = repo.list_messages(sid, limit=500)
    tool_ids = {m.get("tool_call_id") for m in messages if m["role"] == "tool"}
    for msg in messages:
        if msg["role"] != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            assert tc["id"] in tool_ids, f"悬空 tool_call: {tc['id']}"


def test_manual_mode_still_pauses_at_plan_card(tmp_project_db, monkeypatch):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _install_loop_cfg(monkeypatch)
    monkeypatch.setattr(
        ToolRegistry, "execute",
        lambda self, name, arguments: _create_task_card(),
    )
    provider = _Provider([
        LLMResponse(content="计划。", tool_calls=[ToolCall("c1", "create_task", {})]),
    ])
    session = repo.create_session(project_id, "手动", mode="manual")
    loop = AgentLoop(session["id"], provider=provider, memory=None)

    out = loop.send("标出船")

    assert out.paused is True
    assert out.pending and out.pending["action"] == "create_task"
    assert repo.get_session(session["id"])["state"] == "awaiting_confirm"
    assert provider.calls == 1


def test_auto_mode_tool_schemas_mark_internal_actions_auto():
    """自动模式工具定义不能继续暗示“等用户确认”，且不向模型暴露 ask_human。"""
    reg = ToolRegistry(ToolContext(
        project_id="p1", session_id="s1", session_mode="auto",
    ))
    schemas = {s["function"]["name"]: s["function"] for s in reg.schemas()}

    assert "ask_human" not in schemas
    create = schemas["create_task"]["description"]
    assert "自动模式" in create
    assert "不会立刻开工" not in create
    assert "不要等待用户确认" in create or "无需等待用户确认" in create
    assert "自动模式" in schemas["start_training"]["description"]
    assert "自动模式" in schemas["export_dataset"]["description"]

    manual = {
        s["function"]["name"]: s["function"]
        for s in ToolRegistry(ToolContext(
            project_id="p1", session_id="s1", session_mode="manual",
        )).schemas()
    }
    assert "ask_human" in manual
    assert "不会立刻开工" in manual["create_task"]["description"]


def test_auto_mode_text_confirmation_is_nudged_and_continues(
    tmp_project_db, monkeypatch,
):
    """模型只用文字问“是否建立全量任务”时，自动模式应追加提醒并继续执行。"""
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _install_loop_cfg(monkeypatch)
    real_execute = ToolRegistry.execute

    def fake_execute(self, name, arguments):
        if name == "create_task":
            return _create_task_card()
        return real_execute(self, name, arguments)

    monkeypatch.setattr(ToolRegistry, "execute", fake_execute)
    provider = _Provider([
        LLMResponse(content="探测完成。是否建立全量标注任务？"),
        LLMResponse(
            content="现在开始建全量任务。",
            tool_calls=[ToolCall("c1", "create_task", {"prompt": "ship"})],
        ),
    ])
    session = repo.create_session(project_id, "自动纠偏", mode="auto")
    sid = session["id"]
    loop = AgentLoop(sid, provider=provider, memory=None)

    out = loop.send("把船标出来")

    assert provider.calls == 2
    assert out.auto_wait and out.auto_wait["kind"] == "task"
    cur = repo.get_session(sid)
    assert cur["state"] == "waiting_task"
    messages = repo.list_messages(sid, limit=200)
    assert any(
        m["role"] == "system" and "自动模式提醒" in m["content"]
        for m in messages
    )
    assert any(
        "自动模式提醒" in str(m.get("content") or "")
        for m in provider.seen[1]
    )
    _assert_history_closed(repo, sid)


def test_auto_mode_create_task_waits_then_resumes_to_export_card(
    tmp_project_db, monkeypatch,
):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _install_loop_cfg(monkeypatch)
    real_execute = ToolRegistry.execute

    def fake_execute(self, name, arguments):
        if name == "create_task":
            return _create_task_card()
        return real_execute(self, name, arguments)

    monkeypatch.setattr(ToolRegistry, "execute", fake_execute)

    provider = _Provider([
        LLMResponse(
            content="计划：用 ship 标出全部船只。",
            tool_calls=[ToolCall("c1", "create_task", {"prompt": "ship"})],
        ),
        LLMResponse(
            content="任务完成，准备导出。",
            tool_calls=[ToolCall("c2", "export_dataset", {})],
        ),
        LLMResponse(content="导出完成。"),
    ])
    session = repo.create_session(project_id, "自动", mode="auto")
    sid = session["id"]
    loop = AgentLoop(sid, provider=provider, memory=None)

    out = loop.send("把船标出来并导出")

    assert out.paused is False
    assert out.auto_wait and out.auto_wait["kind"] == "task"
    assert provider.calls == 1, "进入后台等待后不应继续调用 LLM"
    cur = repo.get_session(sid)
    assert cur["state"] == "waiting_task"
    assert cur["mode"] == "auto"
    assert cur["auto_wait_json"]["kind"] == "task"
    task_id = cur["auto_wait_json"]["task_id"]
    assert cur["task_id"] == task_id
    assert "# 当前运行模式：自动模式" in provider.seen[0][0]["content"]

    messages = repo.list_messages(sid, limit=200)
    receipts = [m for m in messages if m["role"] == "system" and m["name"] == "auto"]
    assert receipts and "创建标注任务" in receipts[-1]["content"]
    assert "船" in receipts[-1]["content"]
    tool_msgs = [m for m in messages if m["role"] == "tool" and m["tool_call_id"] == "c1"]
    assert tool_msgs and json.loads(tool_msgs[-1]["content"])["task_id"] == task_id
    _assert_history_closed(repo, sid)

    # 任务仍在跑：续跑器不唤醒 LLM
    monkeypatch.setattr(loop_mod, "get_provider", lambda: provider)
    assert repo.get_task(task_id)["state"] == "pending"
    assert agent_auto.step() == 0
    assert provider.calls == 1

    # 任务结束后续跑：模型自动生成导出确认卡片并挂起等待人工确认
    repo.update_task(task_id, state="done", done=3)
    assert agent_auto.step() == 1
    assert provider.calls == 2
    cur = repo.get_session(sid)
    assert cur["state"] == "awaiting_confirm"
    pending = cur["pending_json"]
    assert pending and pending["action"] == "export_dataset"
    out_dir = Path(pending["export_preview"]["out_dir"])
    assert not out_dir.exists(), "导出确认卡片生成前/确认前不得写盘"
    messages = repo.list_messages(sid, limit=200)
    notices = [m for m in messages if m["role"] == "system" and "后台任务已结束" in m["content"]]
    assert notices

    # 用户在导出卡片上确认后才真正写盘；自动模式继续把最终回复说清楚
    loop2 = AgentLoop(sid, provider=provider, memory=None)
    final = loop2.confirm(approved=True, spec=pending["spec"])
    assert final.paused is False
    assert out_dir.is_dir()
    assert repo.get_session(sid)["state"] == "active"


def test_auto_mode_failed_task_notifies_root_cause_and_no_export(
    tmp_project_db, monkeypatch,
):
    """任务全部失败时自动续跑：通知必须带根因并要求分析建议，不能继续导出。"""
    from annotate_ag.services import media

    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _install_loop_cfg(monkeypatch)
    image_id = tmp_project_db["image_ids"][0]
    task = repo.create_task(
        project_id,
        {
            "intent": "annotate",
            "project_id": project_id,
            "images": {"image_ids": [image_id]},
            "classes": [{"name": "船", "name_en": "ship"}],
            "method": {"type": "text_prompt", "prompt": "ship"},
        },
        image_ids=[image_id],
    )
    task_id = str(task["id"])
    job = repo.jobs_for_task(task_id)[0]
    boom = "CUDA out of memory: Tried to allocate 20.44 GiB"
    repo.complete_job_and_advance(
        int(job["id"]), task_id, {}, state="failed", error=boom,
    )
    task_now = repo.get_task(task_id)
    assert task_now["state"] == "partial"
    assert task_now["error"] and boom in task_now["error"]
    summary = media.summarize_task(task_id)
    assert summary["all_failed"] is True
    assert summary["failure_reasons"]
    assert summary["job_errors"][0]["error"] == boom

    session = repo.create_session(project_id, "自动失败", mode="auto")
    sid = session["id"]
    repo.update_session(
        sid, state="waiting_task", task_id=task_id,
        auto_wait={"kind": "task", "id": task_id, "task_id": task_id,
                   "action": "create_task"},
    )
    provider = _Provider([
        LLMResponse(
            content=(
                "任务失败原因分析：显存不足（CUDA out of memory，尝试分配 20.44 GiB）。"
                "建议降低分析帧率/分辨率或缩短时间段，确认 GPU 空闲后重试失败任务。"
            ),
        ),
    ])
    monkeypatch.setattr(loop_mod, "get_provider", lambda: provider)

    assert agent_auto.step() == 1
    assert provider.calls == 1
    sent = json.dumps(provider.seen[0], ensure_ascii=False)
    assert boom in sent
    assert "不要调用 export_dataset" in sent
    assert "failure_reasons" in sent and "job_errors" in sent
    assert "随后调用 export_dataset 生成导出确认卡片" not in sent
    cur = repo.get_session(sid)
    assert cur["state"] == "active"
    assert cur["pending_json"] is None
    messages = repo.list_messages(sid, limit=200)
    assert any(
        m["role"] == "assistant" and "显存不足" in m["content"]
        for m in messages
    )
    assert not any(
        m["role"] == "system" and "随后调用 export_dataset 生成导出确认卡片" in m["content"]
        for m in messages
    )


def test_auto_mode_ask_human_rejected_and_internal_delete_executes(
    tmp_project_db, monkeypatch,
):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _install_loop_cfg(monkeypatch)
    cls = repo.add_class(project_id, "船", "ship")
    ann = repo.add_annotation(
        tmp_project_db["image_ids"][0], int(cls["id"]),
        bbox=(10, 10, 80, 60), score=0.9, source="auto",
    )
    aid = int(ann)

    def fake_execute(self, name, arguments):
        if name == "ask_human":
            return {"ok": True, "awaiting_human": True, "action": "ask_human",
                    "question": "要标什么？"}
        if name == "delete_annotations":
            return {
                "ok": True, "needs_confirmation": True,
                "action": "delete_annotations", "annotation_ids": [aid],
                "count": 1,
            }
        return {"ok": True}

    monkeypatch.setattr(ToolRegistry, "execute", fake_execute)
    provider = _Provider([
        LLMResponse(content="", tool_calls=[ToolCall("c1", "ask_human", {})]),
        LLMResponse(content="按默认方案执行。",
                    tool_calls=[ToolCall("c2", "delete_annotations", {})]),
        LLMResponse(content="已完成。"),
    ])
    session = repo.create_session(project_id, "自动", mode="auto")
    sid = session["id"]
    loop = AgentLoop(sid, provider=provider, memory=None)

    out = loop.send("清理可疑标注")

    assert out.paused is False
    assert provider.calls == 3
    cur = repo.get_session(sid)
    assert cur["state"] == "active" and cur["pending_json"] is None
    messages = repo.list_messages(sid, limit=200)
    ask_tool = [m for m in messages if m["role"] == "tool" and m["name"] == "ask_human"]
    assert ask_tool and "自动模式不能调用 ask_human" in ask_tool[-1]["content"]
    assert any(m["role"] == "system" and "删除标注" in m["content"] for m in messages)
    row = db.query_one("SELECT deleted_at FROM annotation WHERE id=?", (aid,))
    assert row is not None and row["deleted_at"]
    # 回执在下一轮模型上下文里可见
    assert any(
        "系统通知" in str(m.get("content") or "")
        and "自动模式已自动执行" in str(m.get("content") or "")
        for m in provider.seen[-1]
    )
    _assert_history_closed(repo, sid)


def test_auto_mode_dispatches_all_internal_actions_but_not_export(
    tmp_project_db, monkeypatch,
):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _install_loop_cfg(monkeypatch)
    tool_actions = {
        "delete_annotations": "delete_annotations",
        "delete_tracks": "delete_tracks",
        "start_training": "start_training",
        "select_model": "select_model",
        "rollback_model": "rollback_model",
        "set_model_automation": "set_model_automation",
    }

    def fake_execute(self, name, arguments):
        action = tool_actions.get(name)
        if action:
            return {"ok": True, "needs_confirmation": True, "action": action,
                    "annotation_ids": [], "track_ids": []}
        if name == "export_dataset":
            return {"ok": True, "needs_confirmation": True,
                    "action": "export_dataset", "spec": {"export": {
                        "format": "yolo-detect", "split_mode": "none",
                        "ratios": [0.8, 0.1, 0.1], "seed": 42,
                        "stratified": True, "image_mode": "symlink",
                        "only_verified": False, "include_empty": True,
                    }}}
        return {"ok": True}

    monkeypatch.setattr(ToolRegistry, "execute", fake_execute)
    called: list[str] = []

    def fake_pending(self, pending, *, approved=True, spec=None, answer=""):
        action = pending.get("action") or ""
        called.append(action)
        return {"ok": True, "note": f"executed {action}"}

    monkeypatch.setattr(AgentLoop, "_execute_pending", fake_pending)
    calls = [ToolCall(f"c{i}", name, {}) for i, name in enumerate(tool_actions)]
    calls.append(ToolCall("c_export", "export_dataset", {}))
    provider = _Provider([
        LLMResponse(content="执行内部动作。", tool_calls=calls),
        LLMResponse(content="等等导出确认。"),
    ])
    session = repo.create_session(project_id, "自动", mode="auto")
    sid = session["id"]
    loop = AgentLoop(sid, provider=provider, memory=None)

    out = loop.send("自动执行")

    assert set(called) == set(AUTO_APPROVE_ACTIONS) - {"create_task"}
    assert "export_dataset" not in called, "导出属于外部边界，绝不能自动执行"
    assert out.paused is True
    assert out.pending and out.pending["action"] == "export_dataset"
    assert repo.get_session(sid)["state"] == "awaiting_confirm"
    assert provider.calls == 1


def test_auto_mode_waiting_training_resumes_after_terminal_state(
    tmp_project_db, monkeypatch,
):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _install_loop_cfg(monkeypatch)
    monkeypatch.setattr(
        ToolRegistry, "execute",
        lambda self, name, arguments: {
            "ok": True, "needs_confirmation": True,
            "action": "start_training", "training": {"confirmed_images": 20},
        },
    )
    monkeypatch.setattr(
        AgentLoop, "_execute_pending",
        lambda self, pending, *, approved=True, spec=None, answer="": {
            "ok": True, "created": True, "run_id": 9,
            "note": "训练已提交入队",
        },
    )
    provider = _Provider([
        LLMResponse(content="准备训练。",
                    tool_calls=[ToolCall("c1", "start_training", {})]),
        LLMResponse(content="训练完成。"),
    ])
    session = repo.create_session(project_id, "自动", mode="auto")
    sid = session["id"]
    loop = AgentLoop(sid, provider=provider, memory=None)
    out = loop.send("训练模型")
    assert out.auto_wait and out.auto_wait["kind"] == "training"
    cur = repo.get_session(sid)
    assert cur["state"] == "waiting_training"
    assert cur["auto_wait_json"]["run_id"] == 9

    monkeypatch.setattr(loop_mod, "get_provider", lambda: provider)
    from annotate_ag.services import model_training

    monkeypatch.setattr(
        model_training, "get_run",
        lambda run_id: {"id": 9, "state": "running"},
    )
    assert agent_auto.step() == 0
    assert provider.calls == 1

    monkeypatch.setattr(
        model_training, "get_run",
        lambda run_id: {"id": 9, "state": "done", "gate_passed": 1,
                        "model_id": "m-9", "classes_json": ["船"],
                        "metrics_json": {"ap50": 0.82}},
    )
    assert agent_auto.step() == 1
    assert provider.calls == 2
    cur = repo.get_session(sid)
    assert cur["state"] == "active"
    messages = repo.list_messages(sid, limit=200)
    notice = next(
        m for m in messages
        if m["role"] == "system" and "后台训练已结束" in m["content"]
    )
    assert "船" in notice["content"] and "ap50" in notice["content"]


def test_mode_api_persists_and_cancel_waiting_session(tmp_project_db, monkeypatch):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _install_loop_cfg(monkeypatch)
    app = FastAPI()
    app.include_router(agent_api.router, prefix="/api")
    client = TestClient(app)

    created = client.post(f"/api/projects/{project_id}/agent/sessions", json={})
    assert created.status_code == 200
    session = created.json()["session"]
    assert session["mode"] == "manual"
    sid = session["id"]

    changed = client.put(f"/api/agent/sessions/{sid}/mode", json={"mode": "auto"})
    assert changed.status_code == 200
    assert changed.json()["session"]["mode"] == "auto"

    # 等待任务期间：拒绝新消息和切换模式，取消只停止自动续跑
    repo.update_session(
        sid, state="waiting_task",
        auto_wait={"kind": "task", "id": "t1", "task_id": "t1", "action": "create_task"},
    )
    assert client.post(
        f"/api/agent/sessions/{sid}/messages", json={"content": "再说一句"},
    ).status_code == 409
    assert client.put(
        f"/api/agent/sessions/{sid}/mode", json={"mode": "manual"},
    ).status_code == 409

    cancelled = client.post(f"/api/agent/sessions/{sid}/cancel")
    assert cancelled.status_code == 200
    cur = repo.get_session(sid)
    assert cur["state"] == "active" and cur["auto_wait_json"] is None
    messages = repo.list_messages(sid, limit=50)
    assert any(m["role"] == "system" and "自动模式已停止" in m["content"] for m in messages)


def test_auto_runner_recovers_interrupted_run_and_enforces_retry_cap(
    tmp_project_db, monkeypatch,
):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    sid = repo.create_session(project_id, "自动", mode="auto")["id"]
    repo.update_session(sid, state="auto_running")

    agent_auto._recover_interrupted()
    cur = repo.get_session(sid)
    assert cur["state"] == "auto_resume"
    assert cur["auto_wait_json"]["kind"] == "resume"

    # 连续两次恢复都中断：停下并提示用户，不再自动续跑
    repo.update_session(sid, state="auto_running")
    repo.append_message(sid, "system", content="恢复 1", name="auto_recovery")
    agent_auto._recover_interrupted()
    assert repo.get_session(sid)["state"] == "auto_resume"
    repo.update_session(sid, state="auto_running")
    repo.append_message(sid, "system", content="恢复 2", name="auto_recovery")
    agent_auto._recover_interrupted()
    cur = repo.get_session(sid)
    assert cur["state"] == "active"
    messages = repo.list_messages(sid, limit=50)
    assert any("连续中断" in m["content"] for m in messages if m["role"] == "system")
