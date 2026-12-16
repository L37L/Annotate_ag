"""待确认卡片上的探测拼图上下文：只给真正相关的卡片，且不跨轮串旧图。"""

from __future__ import annotations

import json

import pytest

from annotate_ag.agent import loop as loop_mod
from annotate_ag.agent.llm import LLMResponse, ToolCall
from annotate_ag.agent.loop import AgentLoop
from annotate_ag.agent.tools import ToolRegistry
from annotate_ag.api import agent as agent_api
from annotate_ag.services import repository as repo

OLD_SHEET = "/api/sheets/old_probe.jpg"
NEW_SHEET = "/api/sheets/new_probe.jpg"


class _Provider:
    def __init__(self, responses):
        self.responses = list(responses)

    def chat(self, messages, **kwargs):
        assert self.responses
        return self.responses.pop(0)


class _Cfg:
    def get(self, key, default=None):
        return {
            "agent.max_tokens": 0,
            "agent.max_tool_calls": 40,
            "agent.max_seconds": 0,
        }.get(key, default)


def _prepare(monkeypatch):
    monkeypatch.setattr(loop_mod, "get_config", lambda: _Cfg())
    monkeypatch.setattr(loop_mod, "get_memory_if_ready", lambda: None)
    monkeypatch.setattr(loop_mod.session_summary, "maybe_schedule", lambda *a, **k: None)


def _session_with_old_probe(tmp_project_db, *, prompt: str = "boat") -> str:
    sid = repo.create_session(
        tmp_project_db["project"]["id"], "旧探测上下文",
    )["id"]
    repo.append_message(
        sid, "tool",
        content=json.dumps({
            "ok": True,
            "prompt": prompt,
            "tiling": False,
            "sampled": 12,
            "contact_sheet_url": OLD_SHEET,
        }, ensure_ascii=False),
        tool_call_id="probe-old",
        name="probe_prompt",
    )
    return sid


def _tool_response(name: str, call_id: str = "call-1") -> _Provider:
    return _Provider([
        LLMResponse(
            content="请确认",
            tool_calls=[ToolCall(id=call_id, name=name, arguments={})],
            finish_reason="tool_calls",
        ),
    ])


def _run_pending(tmp_project_db, monkeypatch, tool_name: str, result: dict,
                 *, old_prompt: str = "boat", provider: _Provider | None = None):
    _prepare(monkeypatch)
    sid = _session_with_old_probe(tmp_project_db, prompt=old_prompt)
    monkeypatch.setattr(ToolRegistry, "execute",
                        lambda self, name, arguments: result)
    loop = AgentLoop(
        sid, provider=provider or _tool_response(tool_name), memory=None,
    )
    out = loop._run()
    return out, sid


def test_ask_human_does_not_inherit_old_probe_sheet(tmp_project_db, monkeypatch):
    out, _ = _run_pending(tmp_project_db, monkeypatch, "ask_human", {
        "ok": True,
        "action": "ask_human",
        "awaiting_human": True,
        "question": "导出格式和划分方式选哪种？",
        "options": ["yolo-detect，单文件夹（不划分）"],
    })
    assert out.paused is True
    pending = out.pending
    assert pending["action"] == "ask_human"
    assert "probe_sheet_url" not in pending
    assert "probe_stats" not in pending


@pytest.mark.parametrize("result", [
    {
        "ok": True,
        "needs_confirmation": True,
        "action": "export_dataset",
        "spec": {"export": {"format": "yolo-detect"}},
        "export_preview": {"counts": {"images": 3, "annotations": 2}},
    },
    {
        "ok": True,
        "needs_confirmation": True,
        "action": "delete_annotations",
        "annotation_ids": [1],
    },
])
def test_non_plan_cards_do_not_inherit_old_probe_sheet(
    tmp_project_db, monkeypatch, result,
):
    out, _ = _run_pending(
        tmp_project_db, monkeypatch, result["action"], result,
    )
    pending = out.pending
    assert pending["action"] == result["action"]
    assert "probe_sheet_url" not in pending
    assert "probe_stats" not in pending


def test_plan_card_still_restores_matching_probe_sheet(tmp_project_db, monkeypatch):
    result = {
        "ok": True,
        "needs_confirmation": True,
        "action": "create_task",
        "spec": {"method": {"prompt": "boat", "tiling": {"enabled": False}}},
    }
    out, _ = _run_pending(tmp_project_db, monkeypatch, "create_task", result)
    pending = out.pending
    assert pending["probe_sheet_url"] == OLD_SHEET
    assert pending["probe_stats"]["prompt"] == "boat"


def test_comparison_plan_does_not_inherit_old_probe_sheet(tmp_project_db, monkeypatch):
    result = {
        "ok": True,
        "needs_confirmation": True,
        "action": "create_task",
        "spec": {"method": {"prompt": "boat", "tiling": {"enabled": False}}},
        "comparison": {"import_id": "imp-1", "class_ids": [1]},
    }
    out, _ = _run_pending(tmp_project_db, monkeypatch, "create_task", result)
    pending = out.pending
    assert "probe_sheet_url" not in pending
    assert "probe_stats" not in pending


def test_ask_human_keeps_only_same_turn_probe_sheet(tmp_project_db, monkeypatch):
    _prepare(monkeypatch)
    sid = _session_with_old_probe(tmp_project_db, prompt="boat")
    results = {
        "probe_prompt": {
            "ok": True,
            "prompt": "car",
            "tiling": False,
            "sampled": 12,
            "contact_sheet_url": NEW_SHEET,
        },
        "ask_human": {
            "ok": True,
            "action": "ask_human",
            "awaiting_human": True,
            "question": "阈值档位选哪个？",
            "options": ["0.35（推荐）"],
        },
    }
    monkeypatch.setattr(ToolRegistry, "execute",
                        lambda self, name, arguments: results[name])
    provider = _Provider([
        LLMResponse(
            content="先探测",
            tool_calls=[ToolCall(
                id="call-probe", name="probe_prompt", arguments={"prompt": "car"},
            )],
            finish_reason="tool_calls",
        ),
        LLMResponse(
            content="请确认阈值",
            tool_calls=[ToolCall(
                id="call-ask", name="ask_human", arguments={},
            )],
            finish_reason="tool_calls",
        ),
    ])
    loop = AgentLoop(sid, provider=provider, memory=None)
    out = loop._run()
    pending = out.pending
    assert pending["action"] == "ask_human"
    assert pending["probe_sheet_url"] == NEW_SHEET
    assert pending["probe_stats"]["prompt"] == "car"


def test_legacy_pending_probe_fields_are_cleaned_for_client(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    old_pending = {
        "action": "ask_human",
        "awaiting_human": True,
        "question": "导出格式选哪种？",
        "probe_sheet_url": OLD_SHEET,
        "probe_stats": {"prompt": "boat"},
        "tool_call_id": "old-call",
    }
    sid = repo.create_session(project_id, "旧 pending")["id"]
    repo.update_session(
        sid, state="awaiting_confirm", pending=old_pending,
    )
    data = agent_api.get_session(sid)
    assert "probe_sheet_url" not in data["pending"]
    assert "probe_stats" not in data["pending"]
    assert "probe_sheet_url" not in data["session"]["pending_json"]

    # 新逻辑标记为同一轮探测的 ask_human 保留拼图，但不暴露内部标记
    fresh_pending = {
        **old_pending,
        "tool_call_id": "fresh-call",
        "probe_context": "same_turn",
    }
    repo.update_session(
        sid, state="awaiting_confirm", pending=fresh_pending,
    )
    data = agent_api.get_session(sid)
    assert data["pending"]["probe_sheet_url"] == OLD_SHEET
    assert "probe_context" not in data["pending"]

    # 导出/删除/对比卡片即使旧数据里带着拼图也清掉
    for action_pending in (
        {"action": "export_dataset", "probe_sheet_url": OLD_SHEET,
         "tool_call_id": "export-call"},
        {"action": "delete_annotations", "probe_sheet_url": OLD_SHEET,
         "tool_call_id": "delete-call"},
        {"action": "create_task", "comparison": {"import_id": "imp-1"},
         "probe_sheet_url": OLD_SHEET, "tool_call_id": "cmp-call"},
    ):
        repo.update_session(
            sid, state="awaiting_confirm", pending=action_pending,
        )
        assert "probe_sheet_url" not in agent_api.get_session(sid)["pending"]

    # 普通计划卡片仍保留探测拼图
    plan_pending = {
        "action": "create_task",
        "probe_sheet_url": OLD_SHEET,
        "probe_stats": {"prompt": "boat"},
        "tool_call_id": "plan-call",
    }
    repo.update_session(sid, state="awaiting_confirm", pending=plan_pending)
    assert agent_api.get_session(sid)["pending"]["probe_sheet_url"] == OLD_SHEET
