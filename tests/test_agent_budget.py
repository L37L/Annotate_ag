"""Agent 单轮预算：token / 工具调用数 / 墙钟。"""

from __future__ import annotations

from typing import Any

from annotate_ag.agent import loop as loop_mod
from annotate_ag.agent.loop import AgentLoop


class _ToolCall:
    def __init__(self, call_id: str, name: str = "folder_stats") -> None:
        self.id = call_id
        self.name = name
        self.arguments: dict[str, Any] = {}


class _Resp:
    def __init__(self, content: str = "", tool_calls=None, usage=None) -> None:
        self.content = content
        self.tool_calls = list(tool_calls or [])
        self.usage = dict(usage or {})
        self.has_tool_calls = bool(self.tool_calls)
        self.finish_reason = "tool_calls" if self.tool_calls else "stop"
        self.model = "fake"

    def to_message(self) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": self.content,
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.name, "arguments": "{}"}}
                for tc in self.tool_calls
            ],
        }


class _Provider:
    def __init__(self, responses: list[_Resp], clock: list[float] | None = None,
                 advance: float = 0.0) -> None:
        self.responses = responses
        self.calls = 0
        self.clock = clock
        self.advance = advance

    def chat(self, messages, **kwargs):
        self.calls += 1
        if self.clock is not None:
            self.clock[0] += self.advance
        return self.responses.pop(0)


class _Cfg:
    def __init__(self, **values: Any) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def _new_agent(tmp_project_db, monkeypatch, provider, cfg: _Cfg) -> tuple[AgentLoop, str]:
    monkeypatch.setattr(loop_mod, "get_config", lambda: cfg)
    sid = tmp_project_db["repo"].create_session(
        tmp_project_db["project"]["id"], "预算测试",
    )["id"]
    return AgentLoop(sid, provider=provider, memory=None), sid


def _assert_history_closed(repo, sid: str) -> None:
    messages = repo.list_messages(sid, limit=200)
    tool_ids = {m.get("tool_call_id") for m in messages if m["role"] == "tool"}
    for m in messages:
        if m["role"] != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            assert tc["id"] in tool_ids, f"悬空 tool_call: {tc['id']}"


def test_token_budget_stops_before_next_tool_round(tmp_project_db, monkeypatch):
    repo = tmp_project_db["repo"]
    called: list[str] = []
    monkeypatch.setattr(
        "annotate_ag.agent.tools.ToolRegistry.execute",
        lambda self, name, arguments: called.append(name) or {"ok": True},
    )
    provider = _Provider([
        _Resp("先查一下。", [_ToolCall("c1")],
              {"prompt_tokens": 6, "completion_tokens": 5}),
    ])
    agent, sid = _new_agent(
        tmp_project_db, monkeypatch, provider,
        _Cfg(**{"agent.max_tokens": 10, "agent.max_tool_calls": 40,
                "agent.max_seconds": 900}),
    )

    out = agent._run()

    assert out.stop_reason == "tokens"
    assert "预算用尽" in out.reply
    assert called == [], "token 预算已超，不能再执行工具"
    _assert_history_closed(repo, sid)
    # 收尾反馈必须写入会话，刷新页面后仍能看到 Agent 的回复
    persisted = [
        m["content"] for m in repo.list_messages(sid, limit=200)
        if m["role"] == "assistant" and not m.get("tool_calls")
    ]
    assert sum("预算用尽" in c for c in persisted) == 1


def test_tool_call_budget_stops_and_fills_unexecuted(tmp_project_db, monkeypatch):
    repo = tmp_project_db["repo"]
    called: list[str] = []
    monkeypatch.setattr(
        "annotate_ag.agent.tools.ToolRegistry.execute",
        lambda self, name, arguments: called.append(name) or {"ok": True},
    )
    provider = _Provider([
        _Resp("查两个。", [_ToolCall("c1"), _ToolCall("c2")]),
        _Resp("继续。", [_ToolCall("c3")]),
    ])
    agent, sid = _new_agent(
        tmp_project_db, monkeypatch, provider,
        _Cfg(**{"agent.max_tool_calls": 1, "agent.max_tokens": 0,
                "agent.max_seconds": 0}),
    )

    out = agent._run()

    assert out.stop_reason == "tool_calls"
    assert "预算用尽" in out.reply
    assert called == ["folder_stats"], "超限后不应继续执行第二个工具"
    _assert_history_closed(repo, sid)
    tool_msgs = [m for m in repo.list_messages(sid, limit=200) if m["role"] == "tool"]
    assert {m["tool_call_id"] for m in tool_msgs} == {"c1", "c2"}


def test_wall_clock_budget_stops_mid_round(tmp_project_db, monkeypatch):
    repo = tmp_project_db["repo"]
    called: list[str] = []
    monkeypatch.setattr(
        "annotate_ag.agent.tools.ToolRegistry.execute",
        lambda self, name, arguments: called.append(name) or {"ok": True},
    )
    clock = [1000.0]
    monkeypatch.setattr(loop_mod.time, "monotonic", lambda: clock[0])
    provider = _Provider([
        _Resp("跑一个。", [_ToolCall("c1"), _ToolCall("c2")], {}),
    ], clock=clock, advance=10.0)
    agent, sid = _new_agent(
        tmp_project_db, monkeypatch, provider,
        _Cfg(**{"agent.max_seconds": 5, "agent.max_tokens": 0,
                "agent.max_tool_calls": 0}),
    )

    out = agent._run()

    assert out.stop_reason == "seconds"
    assert "预算用尽" in out.reply
    assert called == [], "模型思考已经耗尽墙钟，工具不应再执行"
    _assert_history_closed(repo, sid)
    tool_msgs = [m for m in repo.list_messages(sid, limit=200) if m["role"] == "tool"]
    assert {m["tool_call_id"] for m in tool_msgs} == {"c1", "c2"}


def test_pagination_loop_guard_stops_repeated_queries(tmp_project_db, monkeypatch):
    repo = tmp_project_db["repo"]
    called: list[dict[str, Any]] = []

    def fake_execute(self, name, arguments):
        called.append(dict(arguments))
        return {"ok": True, "items": []}

    monkeypatch.setattr("annotate_ag.agent.tools.ToolRegistry.execute", fake_execute)
    responses = []
    for i in range(4):
        tc = _ToolCall(f"c{i}", "list_annotations")
        tc.arguments = {
            "class_name": "船", "order_by": "id", "limit": 200, "offset": i * 200,
        }
        responses.append(_Resp("翻页查询标注。", [tc], {}))
    provider = _Provider(responses)
    agent, sid = _new_agent(
        tmp_project_db, monkeypatch, provider,
        _Cfg(**{"agent.max_tokens": 0, "agent.max_tool_calls": 40,
                "agent.max_seconds": 0}),
    )

    out = agent._run()

    assert out.stop_reason == "tool_loop"
    assert "翻页" in out.reply
    assert len(called) == 3, "同一查询最多执行 3 次翻页，第 4 次应被拦截"
    _assert_history_closed(repo, sid)
    tool_msgs = [m for m in repo.list_messages(sid, limit=200) if m["role"] == "tool"]
    assert len(tool_msgs) == 4
    assert "翻页次数过多" in tool_msgs[-1]["content"]


def test_no_usage_does_not_trigger_token_budget(tmp_project_db, monkeypatch):
    monkeypatch.setattr(
        "annotate_ag.agent.tools.ToolRegistry.execute",
        lambda self, name, arguments: {"ok": True},
    )
    provider = _Provider([
        _Resp("查。", [_ToolCall("c1")], {}),
        _Resp("完成。", [], {}),
    ])
    agent, sid = _new_agent(
        tmp_project_db, monkeypatch, provider,
        _Cfg(**{"agent.max_tokens": 1, "agent.max_tool_calls": 0,
                "agent.max_seconds": 0}),
    )

    out = agent._run()

    assert out.stop_reason == ""
    assert out.reply == "完成。"
    _assert_history_closed(tmp_project_db["repo"], sid)
    streamed = tmp_project_db["repo"].list_messages(sid, limit=200)
    assert sum(
        m["role"] == "assistant" and m["content"] == "完成。"
        for m in streamed
    ) == 1, "正常最终回复不应重复落库"
