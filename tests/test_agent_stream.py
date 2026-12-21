"""Agent 大模型流式输出（OpenAI 兼容流解析 + AgentLoop 事件 + SSE 端点）。"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from annotate_ag.agent import loop as loop_mod
from annotate_ag.agent.llm import (
    LLMError,
    LLMResponse,
    OpenAICompatProvider,
    ToolCall,
)
from annotate_ag.agent.loop import AgentLoop, LoopResult, acquire_session_guard
from annotate_ag.api import agent as agent_api
from annotate_ag.services import repository as repo


# --------------------------------------------------------------------------- #
# Provider 流式解析
# --------------------------------------------------------------------------- #


class _FakeStream:
    def __init__(self, chunks, error_after=None):
        self.chunks = list(chunks)
        self.error_after = error_after
        self.closed = False
        self.consumed = 0

    def __iter__(self):
        for i, chunk in enumerate(self.chunks):
            if self.error_after is not None and i == self.error_after:
                raise RuntimeError("stream broken")
            self.consumed += 1
            yield chunk

    def close(self):
        self.closed = True


class _FakeCompletions:
    def __init__(self, stream):
        self.stream = stream
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.stream, Exception):
            raise self.stream
        return self.stream


def _provider_with_stream(stream) -> tuple[OpenAICompatProvider, _FakeCompletions]:
    provider = OpenAICompatProvider(
        {
            "base_url": "http://127.0.0.1:9/v1",
            "model": "fake-model",
            "auth_required": False,
            "supports_json_mode": False,
        },
        name="fake",
    )
    completions = _FakeCompletions(stream)
    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return provider, completions


def _chunk(
    content: str | None = None,
    tool_calls=None,
    finish_reason: str | None = None,
    usage=None,
):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(
        choices=[choice],
        usage=usage,
        model="fake-model",
    )


def _tc(index: int, *, tc_id=None, name=None, arguments=None):
    fn = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(
        index=index,
        id=tc_id,
        function=fn if (name is not None or arguments is not None) else None,
    )


def test_provider_chat_stream_assembles_content_tool_calls_and_usage():
    stream = _FakeStream([
        _chunk("你"),
        _chunk("好"),
        _chunk(tool_calls=[_tc(0, tc_id="call_1", name="folder_stats", arguments="")]),
        _chunk(tool_calls=[_tc(0, arguments='{"path": "')]),
        _chunk(tool_calls=[_tc(0, arguments='a"}')]),
        _chunk(tool_calls=[_tc(1, tc_id="call_1", name="list_images", arguments="{}")]),
        _chunk(finish_reason="tool_calls"),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(
                prompt_tokens=11, completion_tokens=7,
                prompt_tokens_details=SimpleNamespace(cached_tokens=3),
            ),
            model="fake-model",
        ),
    ])
    provider, completions = _provider_with_stream(stream)
    deltas: list[str] = []

    resp = provider.chat_stream(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "folder_stats"}}],
        on_delta=deltas.append,
    )

    assert completions.kwargs["stream"] is True
    assert deltas == ["你", "好"]
    assert resp.content == "你好"
    assert resp.finish_reason == "tool_calls"
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].id == "call_1"
    assert resp.tool_calls[0].name == "folder_stats"
    assert resp.tool_calls[0].arguments == {"path": "a"}
    assert resp.tool_calls[1].name == "list_images"
    assert resp.usage == {
        "prompt_tokens": 11, "completion_tokens": 7, "cached_tokens": 3,
    }


def test_provider_chat_stream_cancel_closes_stream_early():
    stream = _FakeStream([
        _chunk("半"),
        _chunk("截"),
        _chunk("后续"),
    ])
    provider, _ = _provider_with_stream(stream)
    deltas: list[str] = []
    stop = {"flag": False}

    def on_delta(text: str) -> None:
        deltas.append(text)
        stop["flag"] = True

    resp = provider.chat_stream(
        [{"role": "user", "content": "hi"}],
        on_delta=on_delta,
        should_stop=lambda: stop["flag"],
    )

    assert resp.cancelled is True
    assert resp.finish_reason == "cancelled"
    assert stream.closed is True
    assert stream.consumed == 1
    assert deltas == ["半"]


def test_provider_chat_stream_errors_become_llm_error():
    provider, _ = _provider_with_stream(RuntimeError("boom"))
    with pytest.raises(LLMError):
        provider.chat_stream([{"role": "user", "content": "hi"}])

    stream = _FakeStream([_chunk("a"), _chunk("b")], error_after=1)
    provider, _ = _provider_with_stream(stream)
    with pytest.raises(LLMError):
        provider.chat_stream([{"role": "user", "content": "hi"}])
    assert stream.closed is True


# --------------------------------------------------------------------------- #
# AgentLoop 事件与取消
# --------------------------------------------------------------------------- #


class _StreamProvider:
    def __init__(self, responses: list[LLMResponse], deltas: list[str] | None = None):
        self.responses = list(responses)
        self.deltas = deltas or []
        self.chat_calls = 0
        self.stream_calls = 0

    def chat(self, messages, **kwargs):
        self.chat_calls += 1
        return self.responses.pop(0)

    def chat_stream(self, messages, **kwargs):
        self.stream_calls += 1
        on_delta = kwargs.get("on_delta")
        should_stop = kwargs.get("should_stop")
        resp = self.responses.pop(0)
        if resp.cancelled:
            if on_delta and resp.content:
                on_delta(resp.content)
            return resp
        pieces = self.deltas or [resp.content]
        for piece in pieces:
            if should_stop is not None and should_stop():
                return LLMResponse(content="", cancelled=True, finish_reason="cancelled")
            if on_delta and piece:
                on_delta(piece)
        return resp


class _Cfg:
    def __init__(self, **values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def _new_stream_agent(tmp_project_db, monkeypatch, provider, events):
    monkeypatch.setattr(
        loop_mod, "get_config",
        lambda: _Cfg(**{
            "agent.max_tokens": 0,
            "agent.max_tool_calls": 40,
            "agent.max_seconds": 0,
        }),
    )
    sid = repo.create_session(
        tmp_project_db["project"]["id"], "流式测试",
    )["id"]
    agent = AgentLoop(
        sid, provider=provider, memory=None,
        on_event=lambda kind, payload: events.append((kind, payload)),
    )
    return agent, sid


def test_agent_events_stream_text_without_tool_calls(tmp_project_db, monkeypatch):
    events: list[tuple[str, dict]] = []
    provider = _StreamProvider(
        [LLMResponse(content="你好世界", finish_reason="stop")],
        deltas=["你好", "世界"],
    )
    agent, sid = _new_stream_agent(tmp_project_db, monkeypatch, provider, events)

    out = agent._run()

    assert out.reply == "你好世界"
    assert [k for k, _ in events] == [
        "assistant_start", "delta", "delta", "assistant_done",
    ]
    assert "".join(p["text"] for k, p in events if k == "delta") == "你好世界"
    assert events[-1][1]["content"] == "你好世界"
    assert events[-1][1]["tool_calls"] == []
    messages = repo.list_messages(sid, limit=20)
    assert any(m["role"] == "assistant" and m["content"] == "你好世界" for m in messages)


def test_agent_events_include_tool_lifecycle(tmp_project_db, monkeypatch):
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "annotate_ag.agent.tools.ToolRegistry.execute",
        lambda self, name, arguments: {"ok": True, "result": name},
    )
    provider = _StreamProvider([
        LLMResponse(
            content="先查一下",
            tool_calls=[ToolCall(id="c1", name="folder_stats", arguments={})],
            finish_reason="tool_calls",
        ),
        LLMResponse(content="完成了", finish_reason="stop"),
    ])
    agent, sid = _new_stream_agent(tmp_project_db, monkeypatch, provider, events)

    out = agent._run()

    assert out.reply == "完成了"
    kinds = [k for k, _ in events]
    assert kinds == [
        "assistant_start", "delta", "assistant_done",
        "tool_start", "tool_result",
        "assistant_start", "delta", "assistant_done",
    ]
    assert [p["tool"] for k, p in events if k == "tool_start"] == ["folder_stats"]
    assert events[3][1] == {"tool": "folder_stats"}
    assert events[4][1] == {"tool": "folder_stats", "ok": True}
    tool_msgs = [m for m in repo.list_messages(sid, limit=20) if m["role"] == "tool"]
    assert len(tool_msgs) == 1 and tool_msgs[0]["tool_call_id"] == "c1"


def test_agent_cancelled_stream_does_not_persist_partial_reply(
    tmp_project_db, monkeypatch,
):
    events: list[tuple[str, dict]] = []
    provider = _StreamProvider([LLMResponse(content="半截内容", cancelled=True)])
    agent, sid = _new_stream_agent(tmp_project_db, monkeypatch, provider, events)

    out = agent._run()

    assert out.reply == "已停止。"
    assert [k for k, _ in events] == ["assistant_start", "delta"]
    assistant = [
        m["content"] for m in repo.list_messages(sid, limit=20)
        if m["role"] == "assistant"
    ]
    # 半截内容不落库，但「已停止。」收尾反馈要持久化到会话里
    assert assistant == ["已停止。"]
    assert all("半截内容" not in (c or "") for c in assistant)


# --------------------------------------------------------------------------- #
# SSE 端点
# --------------------------------------------------------------------------- #


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for frame in text.split("\n\n"):
        event = "message"
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            out.append((event, json.loads("\n".join(data_lines))))
    return out


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(agent_api.router, prefix="/api")
    return TestClient(app)


def test_stream_message_endpoint_emits_deltas_and_done(tmp_project_db, monkeypatch):
    sid = repo.create_session(tmp_project_db["project"]["id"], "SSE")["id"]
    calls: list[str] = []

    class FakeLoop:
        def __init__(self, session_id: str, on_event=None):
            assert session_id == sid
            self.on_event = on_event

        def send(self, content: str):
            calls.append(content)
            self.on_event("assistant_start", {"round": 0})
            self.on_event("delta", {"text": "你"})
            self.on_event("delta", {"text": "好"})
            repo.append_message(sid, "assistant", content="你好")
            self.on_event("assistant_done", {"content": "你好", "tool_calls": []})
            return LoopResult(reply="你好", usage={"completion_tokens": 2})

    monkeypatch.setattr(agent_api, "AgentLoop", FakeLoop)
    resp = _client().post(
        f"/api/agent/sessions/{sid}/messages/stream",
        json={"content": "打个招呼"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    events = _parse_sse(resp.text)
    kinds = [k for k, _ in events]
    assert kinds == [
        "assistant_start", "delta", "delta", "assistant_done", "done",
    ]
    assert "".join(d["text"] for k, d in events if k == "delta") == "你好"
    done = events[-1][1]
    assert done["reply"] == "你好"
    assert done["session"]["id"] == sid
    assert calls == ["打个招呼"]


def test_stream_endpoint_returns_409_when_session_busy(tmp_project_db, monkeypatch):
    sid = repo.create_session(tmp_project_db["project"]["id"], "忙")["id"]

    class FakeLoop:
        def __init__(self, session_id: str, on_event=None):
            pass

        def send(self, content: str):
            raise AssertionError("不应执行")

    monkeypatch.setattr(agent_api, "AgentLoop", FakeLoop)
    lease = acquire_session_guard(sid)
    try:
        resp = _client().post(
            f"/api/agent/sessions/{sid}/messages/stream",
            json={"content": "hi"},
        )
    finally:
        lease.release()
    assert resp.status_code == 409


def test_stale_pending_confirm_stream_idempotent_replay(tmp_project_db, monkeypatch):
    sid = repo.create_session(tmp_project_db["project"]["id"], "确认")["id"]
    repo.update_session(
        sid, state="awaiting_confirm",
        pending={"action": "create_task", "tool_call_id": "call_1", "spec": {}},
    )
    calls: list[dict] = []

    class FakeLoop:
        def __init__(self, session_id: str, on_event=None):
            self.on_event = on_event

        def confirm(self, **kwargs):
            calls.append(kwargs)
            self.on_event("assistant_start", {"round": 0})
            self.on_event("delta", {"text": "已创建"})
            self.on_event("assistant_done", {"content": "已创建", "tool_calls": []})
            return LoopResult(reply="已创建")

    monkeypatch.setattr(agent_api, "AgentLoop", FakeLoop)
    client = _client()
    body = {"approved": True, "idempotency_key": "card-stream-1"}
    first = client.post(f"/api/agent/sessions/{sid}/confirm/stream", json=body)
    assert first.status_code == 200
    first_events = _parse_sse(first.text)
    assert first_events[-1][0] == "done"
    assert first_events[-1][1]["reply"] == "已创建"

    second = client.post(f"/api/agent/sessions/{sid}/confirm/stream", json=body)
    assert second.status_code == 200
    second_events = _parse_sse(second.text)
    assert second_events == [("done", first_events[-1][1])]
    assert len(calls) == 1, "幂等重放不能再次执行确认动作"


def test_stream_heartbeat_and_legacy_json_endpoint(tmp_project_db, monkeypatch):
    sid = repo.create_session(tmp_project_db["project"]["id"], "心跳")["id"]

    class FakeLoop:
        def __init__(self, session_id: str, on_event=None):
            self.on_event = on_event

        def send(self, content: str):
            time.sleep(0.05)
            if self.on_event:
                self.on_event("delta", {"text": "ok"})
            return LoopResult(reply="ok")

    monkeypatch.setattr(agent_api, "AgentLoop", FakeLoop)
    monkeypatch.setattr(agent_api, "_SSE_HEARTBEAT_SECONDS", 0.01)
    client = _client()
    resp = client.post(
        f"/api/agent/sessions/{sid}/messages/stream", json={"content": "hi"},
    )
    assert ": ping" in resp.text

    legacy = client.post(
        f"/api/agent/sessions/{sid}/messages", json={"content": "hi"},
    )
    assert legacy.status_code == 200
    assert legacy.json()["reply"] == "ok"
    assert legacy.headers["content-type"].startswith("application/json")
