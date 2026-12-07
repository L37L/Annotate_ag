"""滚动会话摘要的离线测试。"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from annotate_ag.services import repository as repo
from annotate_ag.services import session_summary


class _StubConfig:
    def __init__(self, data: dict[str, Any]):
        self._data = data

    def get(self, dotted: str, default=None):
        cur: Any = self._data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def _config(**history) -> _StubConfig:
    values = {
        "summary_enabled": True,
        "summary_after_messages": 6,
        "summary_after_chars": 10**9,
        "summary_keep_recent": 4,
        "summary_max_input_chars": 12000,
        "summary_max_chars": 500,
        "summary_max_tokens": 100,
        "summary_min_interval_seconds": 0,
        "summary_provider": "",
    }
    values.update(history)
    return _StubConfig({"agent": {"history": values}})


class _Resp:
    def __init__(self, content: str):
        self.content = content
        self.tool_calls: list = []
        self.usage: dict = {}
        self.finish_reason = "stop"
        self.model = "fake"


class _FakeProvider:
    def __init__(self, reply: str = "会话摘要内容", exc: Exception | None = None):
        self.reply = reply
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if self.exc is not None:
            raise self.exc
        return _Resp(self.reply)


def _new_session(project_id: str | None = None) -> str:
    return repo.create_session(project_id, "摘要测试")["id"]


def _append_turns(session_id: str, turns: int) -> list[int]:
    ids: list[int] = []
    for i in range(turns):
        ids.append(repo.append_message(session_id, "user", f"用户问题 {i}"))
        ids.append(repo.append_message(session_id, "assistant", f"助手回答 {i}"))
    return ids


# --------------------------------------------------------------------------- #
# 仓储
# --------------------------------------------------------------------------- #

def test_list_messages_returns_recent_in_order(tmp_project_db):
    sid = _new_session(tmp_project_db["project"]["id"])
    for i in range(250):
        repo.append_message(sid, "user", f"m{i}")

    rows = repo.list_messages(sid, limit=200)
    assert len(rows) == 200
    assert rows[0]["content"] == "m50"
    assert rows[-1]["content"] == "m249"
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows)


def test_list_recent_messages_after(tmp_project_db):
    sid = _new_session()
    ids = [repo.append_message(sid, "user", f"m{i}") for i in range(10)]
    rows = repo.list_recent_messages_after(sid, ids[4], limit=3)
    assert [r["id"] for r in rows] == ids[7:10]


# --------------------------------------------------------------------------- #
# 切窗
# --------------------------------------------------------------------------- #

def test_window_starts_on_user_boundary_and_keeps_recent():
    rows = []
    for i in range(20):
        kind = i % 3
        role = ("user", "assistant", "tool")[kind]
        rows.append({
            "id": i + 1, "role": role, "content": f"c{i}",
            "tool_calls_json": [],
            "name": "probe_prompt" if role == "tool" else "",
        })

    window = session_summary._select_window(
        rows, keep_recent=5, max_input_chars=10000, existing_summary="",
    )
    assert window is not None
    start, end = window
    assert rows[end]["role"] == "user"
    assert end >= len(rows) - 5
    # end 是最近原文窗口的起点：它的前一条被摘要，后一条保留
    assert start < end


def test_window_falls_back_for_single_long_tool_turn():
    """一整段长工具循环只有开头一条 user 时，降低保留条数也要找到安全切点。"""
    rows = [{"id": 1, "role": "user", "content": "分批删除", "tool_calls_json": []}]
    for i in range(27):
        role = "assistant" if i % 2 == 0 else "tool"
        rows.append({
            "id": i + 2, "role": role, "content": f"step {i}",
            "tool_calls_json": [],
        })
    rows.append({"id": 29, "role": "user", "content": "继续", "tool_calls_json": []})
    rows.append({"id": 30, "role": "assistant", "content": "ok", "tool_calls_json": []})

    window = session_summary._select_window(
        rows, keep_recent=20, max_input_chars=10000, existing_summary="",
    )
    assert window is not None
    _, end = window
    assert end == 28  # 降级后切在「继续」这条 user 上，而不是 0
    assert rows[end]["role"] == "user"


def test_window_not_enough_messages():
    rows = [{"id": 1, "role": "user", "content": "hi", "tool_calls_json": []}]
    assert session_summary._select_window(
        rows, keep_recent=20, max_input_chars=10000, existing_summary="",
    ) is None


# --------------------------------------------------------------------------- #
# 摘要生成
# --------------------------------------------------------------------------- #

def test_summarize_writes_summary_and_cutoff(tmp_project_db, monkeypatch):
    sid = _new_session(tmp_project_db["project"]["id"])
    ids = _append_turns(sid, 10)  # 20 条
    monkeypatch.setattr(session_summary, "get_config", lambda: _config())

    provider = _FakeProvider("目标：标注船只；阈值 0.4。")
    assert session_summary.summarize_session(sid, provider=provider) is True

    session = repo.get_session(sid)
    assert session["summary_text"] == "目标：标注船只；阈值 0.4。"
    assert session["summary_upto_id"] > 0
    assert session["summary_updated_at"] > 0

    # 截止点之后的第一条必须是 user，且最近原文仍完整
    after = repo.list_messages_after(sid, session["summary_upto_id"])
    assert after
    assert after[0]["role"] == "user"
    assert ids[-1] > session["summary_upto_id"]

    sent = provider.calls[0]
    assert sent["temperature"] == 0
    assert "tools" not in sent
    prompt = sent["messages"][1]["content"]
    assert "用户问题" in prompt
    assert "已有摘要" in prompt


def test_summarize_merges_existing_summary(tmp_project_db, monkeypatch):
    sid = _new_session()
    _append_turns(sid, 10)
    repo.update_session_summary(sid, "旧摘要：用户偏好水域场景。", 7)
    monkeypatch.setattr(session_summary, "get_config", lambda: _config())

    provider = _FakeProvider("新摘要")
    assert session_summary.summarize_session(sid, provider=provider) is True
    prompt = provider.calls[0]["messages"][1]["content"]
    assert "旧摘要：用户偏好水域场景。" in prompt
    # 只从旧截止点之后取消息，不重复摘要旧内容
    assert "用户问题 0" not in prompt


def test_summarize_failure_keeps_old_summary(tmp_project_db, monkeypatch):
    sid = _new_session()
    _append_turns(sid, 10)
    repo.update_session_summary(sid, "旧摘要", 3)
    monkeypatch.setattr(session_summary, "get_config", lambda: _config())

    provider = _FakeProvider(exc=RuntimeError("boom"))
    assert session_summary.summarize_session(sid, provider=provider) is False
    session = repo.get_session(sid)
    assert session["summary_text"] == "旧摘要"
    assert session["summary_upto_id"] == 3


def test_summarize_empty_reply_keeps_old_summary(tmp_project_db, monkeypatch):
    sid = _new_session()
    _append_turns(sid, 10)
    repo.update_session_summary(sid, "旧摘要", 0)
    monkeypatch.setattr(session_summary, "get_config", lambda: _config())

    assert session_summary.summarize_session(
        sid, provider=_FakeProvider("   "),
    ) is False
    assert repo.get_session(sid)["summary_text"] == "旧摘要"


# --------------------------------------------------------------------------- #
# 调度
# --------------------------------------------------------------------------- #

def test_maybe_schedule_respects_threshold_and_interval(tmp_project_db, monkeypatch):
    sid = _new_session()
    _append_turns(sid, 2)  # 4 条 < 6
    monkeypatch.setattr(session_summary, "get_config", lambda: _config(
        summary_after_messages=6, summary_keep_recent=2,
        summary_min_interval_seconds=3600,
    ))
    monkeypatch.setattr(
        session_summary, "get_provider", lambda name=None: _FakeProvider(),
    )
    assert session_summary.maybe_schedule(sid, background=False) is False

    _append_turns(sid, 2)  # 8 条
    assert session_summary.maybe_schedule(sid, background=False) is True
    assert repo.get_session(sid)["summary_text"]

    # 限频期内即使消息继续增长也不再调用
    _append_turns(sid, 4)
    assert session_summary.maybe_schedule(sid, background=False) is False


def test_maybe_schedule_disabled(tmp_project_db, monkeypatch):
    sid = _new_session()
    _append_turns(sid, 10)
    monkeypatch.setattr(session_summary, "get_config", lambda: _config(
        summary_enabled=False,
    ))
    assert session_summary.maybe_schedule(sid, background=False) is False


def test_same_session_does_not_summarize_concurrently(tmp_project_db, monkeypatch):
    sid = _new_session()
    _append_turns(sid, 10)
    monkeypatch.setattr(session_summary, "get_config", lambda: _config(
        summary_after_messages=6, summary_keep_recent=2,
        summary_min_interval_seconds=0,
    ))
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def fake_summarize(session_id: str) -> bool:
        calls.append(session_id)
        started.set()
        release.wait(timeout=5)
        return True

    monkeypatch.setattr(session_summary, "summarize_session", fake_summarize)
    try:
        assert session_summary.maybe_schedule(sid) is True
        assert started.wait(timeout=5)
        # 第一个线程还在跑：第二个调度必须被拒绝
        assert session_summary.maybe_schedule(sid) is False
    finally:
        release.set()
        # 等后台线程清理标记
        for _ in range(100):
            if not session_summary._RUNNING:
                break
            threading.Event().wait(0.01)
        session_summary.reset_running()
    assert calls == [sid]


# --------------------------------------------------------------------------- #
# 注入
# --------------------------------------------------------------------------- #

def test_summary_injected_between_project_and_memory(tmp_project_db):
    from annotate_ag.agent.loop import AgentLoop
    from annotate_ag.services.memory import MemoryItem

    sid = _new_session(tmp_project_db["project"]["id"])
    repo.append_message(sid, "user", "你好")
    repo.update_session_summary(sid, "摘要：用户在标注船只。", 1)

    loop = AgentLoop(sid)
    loop._memory_hits = [MemoryItem(id="m1", text="用户偏好水域场景")]
    text = loop._system_with_context()

    assert "# 当前项目" in text
    assert "# 较早对话摘要" in text
    assert "# 长期记忆" in text
    assert text.index("# 当前项目") < text.index("# 较早对话摘要") < text.index("# 长期记忆")
    assert "摘要：用户在标注船只。" in text


def test_build_messages_skips_summarized_history(tmp_project_db):
    from annotate_ag.agent.loop import AgentLoop

    sid = _new_session(tmp_project_db["project"]["id"])
    ids = []
    for i in range(6):
        ids.append(repo.append_message(sid, "user", f"旧问题 {i}"))
        ids.append(repo.append_message(sid, "assistant", f"旧回答 {i}"))
    repo.update_session_summary(sid, "旧会话摘要", ids[7])
    repo.append_message(sid, "user", "新问题")
    repo.append_message(sid, "assistant", "新回答")

    loop = AgentLoop(sid)
    messages = loop._build_messages()

    assert messages[0]["role"] == "system"
    assert "旧会话摘要" in messages[0]["content"]
    joined = json.dumps(messages, ensure_ascii=False)
    assert "旧问题 0" not in joined
    assert "新问题" in joined
    assert "新回答" in joined


def test_build_messages_keeps_tool_pair_after_cutoff(tmp_project_db):
    """摘要截止点落在 user 边界：后续 tool_call/tool 结果必须成对保留。"""
    from annotate_ag.agent.loop import AgentLoop

    sid = _new_session(tmp_project_db["project"]["id"])
    repo.append_message(sid, "user", "旧问题")
    old_reply = repo.append_message(sid, "assistant", "旧回答")
    # 正常摘要的截止点是一条 user 消息之前，即上一条 assistant 的 id
    repo.update_session_summary(sid, "旧摘要", old_reply)
    repo.append_message(sid, "user", "探测一下")
    repo.append_message(
        sid, "assistant", "",
        tool_calls=[{
            "id": "c1", "type": "function",
            "function": {"name": "probe_prompt", "arguments": "{}"},
        }],
    )
    repo.append_message(
        sid, "tool", json.dumps({"ok": True, "total": 3}),
        tool_call_id="c1", name="probe_prompt",
    )

    messages = AgentLoop(sid)._build_messages()
    roles = [m["role"] for m in messages]
    assert roles[1:] == ["user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["id"] == "c1"
    assert messages[3]["tool_call_id"] == "c1"
