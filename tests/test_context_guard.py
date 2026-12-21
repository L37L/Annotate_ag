"""上下文窗口保护：仅在窗口不足时压缩，未触发时原样发送。"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from annotate_ag.agent.context import (
    COMPACTED_TOOL_CONTENT,
    estimate_messages_tokens,
    fit_context,
)
from annotate_ag.agent import loop as loop_mod
from annotate_ag.agent.loop import AgentLoop
from annotate_ag.services import repository as repo


class _Cfg:
    def __init__(self, **values: Any) -> None:
        self.values = {
            "agent.max_tokens": 0,
            "agent.max_tool_calls": 0,
            "agent.max_seconds": 0,
            "agent.context.compact_ratio": 0.85,
            "agent.context.output_reserve_tokens": 10,
            "agent.context.keep_recent_tool_results": 1,
            "agent.context.tool_result_max_chars": 4000,
            "agent.context.window_tokens": 0,
        }
        self.values.update(values)

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def _policy_cfg(**overrides):
    return _Cfg(**overrides)


def _provider(window: int, max_tokens: int = 0):
    return SimpleNamespace(context_window_tokens=window, max_tokens=max_tokens)


def _window_for_trigger(before: int, trigger: int, reserve: int = 10) -> int:
    """反推窗口大小，使 trigger < before 且 target 留出压缩余量。"""
    return max(100, int((trigger + reserve) / 0.85))


def test_fit_context_noop_when_window_has_room():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "好的"},
    ]
    cfg = _policy_cfg()
    out, info = fit_context(messages, [], _provider(100000), cfg=cfg)
    assert out is messages
    assert info is None


def test_fit_context_compacts_old_tool_results_and_preserves_pairs():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "查一下"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "list_annotations", "arguments": "{}"}},
            {"id": "c2", "type": "function",
             "function": {"name": "get_task_status", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "x" * 1200},
        {"role": "tool", "tool_call_id": "c2", "content": "y" * 1200},
        {"role": "assistant", "content": "完成"},
    ]
    before = estimate_messages_tokens(messages)
    # trigger 设在原始消息和只压缩旧工具结果之间
    trigger = int(before * 0.85)
    window = _window_for_trigger(before, trigger)
    cfg = _policy_cfg()
    out, info = fit_context(messages, [], _provider(window), cfg=cfg)

    assert info is not None
    assert info["before_tokens"] == before
    assert info["after_tokens"] < before
    assert info["compacted_tools"] >= 1
    # 原始消息不被修改（数据库历史仍完整）
    assert messages[3]["content"] == "x" * 1200
    # 旧的工具结果被替换为带工具名的占位符，tool_call_id/顺序保持不变
    assert out[3]["role"] == "tool" and out[3]["tool_call_id"] == "c1"
    assert "context_compacted" in out[3]["content"]
    assert "list_annotations" in out[3]["content"]
    # 最近一条工具结果保留原文
    assert out[4]["content"] == "y" * 1200
    # assistant tool_calls 完整保留
    assert [c["id"] for c in out[2]["tool_calls"]] == ["c1", "c2"]
    assert COMPACTED_TOOL_CONTENT  # 常量可导入且稳定


def test_fit_context_truncates_huge_recent_tool_result():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "查"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "list_annotations", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "z" * 3000},
    ]
    before = estimate_messages_tokens(messages)
    window = _window_for_trigger(before, int(before * 0.6))
    cfg = _policy_cfg(**{"agent.context.tool_result_max_chars": 100})
    out, info = fit_context(messages, [], _provider(window), cfg=cfg)

    assert info is not None
    assert info["truncated_tools"] == 1
    assert out[3]["tool_call_id"] == "c1"
    assert len(out[3]["content"]) < 250
    assert "截断" in out[3]["content"]
    assert messages[3]["content"] == "z" * 3000


def test_fit_context_drops_oldest_complete_user_turns():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "旧问题" + "甲" * 1500},
        {"role": "assistant", "content": "旧回答" + "乙" * 1500},
        {"role": "user", "content": "当前问题"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "get_model_state", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
    ]
    before = estimate_messages_tokens(messages)
    window = _window_for_trigger(before, int(before * 0.5))
    cfg = _policy_cfg(**{"agent.context.tool_result_max_chars": 4000})
    out, info = fit_context(messages, [], _provider(window), cfg=cfg)

    assert info is not None
    assert info["dropped_turns"] == 1
    assert out[0]["role"] == "system"
    assert out[1]["role"] == "user" and out[1]["content"] == "当前问题"
    assert all("旧问题" not in str(m.get("content") or "") for m in out)
    assert [m["role"] for m in out[2:]] == ["assistant", "tool"]
    assert out[2]["tool_calls"][0]["id"] == "c1"
    assert out[3]["tool_call_id"] == "c1"


class _Resp:
    def __init__(self, content: str = "完成") -> None:
        self.content = content
        self.tool_calls: list = []
        self.usage = {"prompt_tokens": 1, "completion_tokens": 1}
        self.has_tool_calls = False
        self.finish_reason = "stop"
        self.model = "fake"

    def to_message(self):
        return {"role": "assistant", "content": self.content}


class _CaptureProvider:
    def __init__(self, window: int) -> None:
        self.context_window_tokens = window
        self.max_tokens = 0
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages, **kwargs):
        self.seen.append([dict(m) for m in messages])
        return _Resp()


def test_agent_loop_only_compacts_when_window_insufficient(tmp_project_db, monkeypatch):
    project_id = tmp_project_db["project"]["id"]
    sid = repo.create_session(project_id, "上下文保护")["id"]
    repo.append_message(sid, "user", "旧问题" + "甲" * 4000)
    repo.append_message(sid, "assistant", "旧回答" + "乙" * 4000)
    repo.append_message(sid, "user", "现在继续")
    cfg = _Cfg(**{"agent.context.window_tokens": 0})
    monkeypatch.setattr(loop_mod, "get_config", lambda: cfg)

    provider = _CaptureProvider(window=24000)
    out = AgentLoop(sid, provider=provider, memory=None)._run()
    assert out.reply == "完成"
    sent = provider.seen[0]
    joined = "\n".join(str(m.get("content") or "") for m in sent)
    assert "现在继续" in joined
    assert "旧问题" not in joined, "窗口不足时旧轮次应被压缩丢弃"
    assert sent[0]["role"] == "system"

    # 窗口充足时不做任何裁剪，历史原文仍在
    provider2 = _CaptureProvider(window=200000)
    out2 = AgentLoop(sid, provider=provider2, memory=None)._run()
    assert out2.reply == "完成"
    joined2 = "\n".join(str(m.get("content") or "") for m in provider2.seen[0])
    assert "旧问题" in joined2
    assert "现在继续" in joined2
