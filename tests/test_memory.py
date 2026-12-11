"""Mem0 长期记忆适配层的离线测试。

不依赖真实 mem0（没装时也能跑）：Mem0 的返回值归一化、配置生成、
降级行为、以及 AgentLoop 的召回/写入调用都用假后端验证。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from annotate_ag.services.memory import (
    BaseMemory,
    Mem0Memory,
    MemoryItem,
    NullMemory,
    build_mem0_config,
    build_memory,
    format_memory_context,
    _normalize_items,
)


class _StubConfig:
    """最小 Config 替身：只实现 get() 与 data_root。"""

    def __init__(self, data: dict, data_root: Path | None = None):
        self._data = data
        self.data_root = data_root or Path("/tmp/annotate_ag_test_data")

    def get(self, dotted: str, default=None):
        cur = self._data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


# --------------------------------------------------------------------------- #
# 返回归一化
# --------------------------------------------------------------------------- #

def test_normalize_items_supports_common_shapes():
    assert [i.text for i in _normalize_items(["a", "b"])] == ["a", "b"]

    payload = {"results": [
        {"id": "1", "memory": "water=1", "score": 0.9, "metadata": {"k": "v"}},
        {"id": "2", "text": "prefer english prompts"},
    ]}
    items = _normalize_items(payload)
    assert [i.id for i in items] == ["1", "2"]
    assert items[0].text == "water=1" and items[0].score == 0.9
    assert items[0].metadata == {"k": "v"}

    # 空文本/非 dict 行被丢弃
    assert _normalize_items({"results": [{"id": "x"}, None, 42]}) == []


def test_normalize_items_unknown_payload_is_empty():
    assert _normalize_items(None) == []
    assert _normalize_items({"foo": "bar"}) == []


# --------------------------------------------------------------------------- #
# 降级与配置
# --------------------------------------------------------------------------- #

def test_null_memory_is_noop():
    mem = NullMemory("mem0 未安装")
    assert mem.available is False
    assert mem.add("x", user_id="u") == []
    assert mem.search("x", user_id="u") == []
    assert mem.get_all(user_id="u") == []
    assert mem.delete("1", user_id="u") is False
    assert mem.reset(user_id="u") is False


def test_build_memory_disabled_returns_null():
    cfg = _StubConfig({"memory": {"enabled": False}})
    mem = build_memory(cfg)
    assert isinstance(mem, NullMemory)
    assert mem.available is False
    assert "memory.enabled=false" in mem.reason


def test_build_mem0_config_resolves_paths_and_llm():
    cfg = _StubConfig(
        {
            "memory": {
                "enabled": True,
                "user_id": "annotate_ag",
                "history_db_path": "memory/history.db",
                "vector_store": {
                    "provider": "qdrant",
                    "config": {"path": "memory/qdrant"},
                },
                "embedder": {"provider": "huggingface",
                             "config": {"model": "BAAI/bge-small-zh-v1.5"}},
            },
            "llm": {"providers": {"deepseek": {
                "model": "deepseek-chat",
                "api_key": "sk-test",
                "base_url": "https://api.deepseek.com",
            }}},
        },
        data_root=Path("/data/root"),
    )

    config, user = build_mem0_config(cfg)

    assert user == "annotate_ag"
    assert config["vector_store"]["provider"] == "qdrant"
    assert config["vector_store"]["config"]["path"] == "/data/root/memory/qdrant"
    assert config["vector_store"]["config"]["collection_name"] == "annotate_ag"
    assert config["history_db_path"] == "/data/root/memory/history.db"
    assert config["llm"]["provider"] == "openai"
    assert config["llm"]["config"]["api_key"] == "sk-test"
    assert config["llm"]["config"]["openai_base_url"] == "https://api.deepseek.com"
    assert config["embedder"]["config"]["model"] == "BAAI/bge-small-zh-v1.5"


# --------------------------------------------------------------------------- #
# 提示词拼接
# --------------------------------------------------------------------------- #

def test_format_memory_context_is_empty_without_items():
    assert format_memory_context([]) == ""


def _mem0_with_fake(fake):
    import threading

    mem = object.__new__(Mem0Memory)
    mem.default_user = "u"
    mem._lock = threading.RLock()
    mem._memory = fake
    return mem


def test_mem0_adapter_uses_filters_api_on_v2():
    """Mem0 2.x：search/get_all 必须走 filters + top_k，不能传 user_id/limit。"""
    calls = []

    class Fake:
        def search(self, query, *, top_k=20, filters=None, **kwargs):
            calls.append(("search", query, top_k, filters))
            return {"results": [{"id": "1", "memory": "water=1", "score": 0.9}]}

        def get_all(self, *, filters=None, top_k=20, **kwargs):
            calls.append(("get_all", top_k, filters))
            return {"results": [{"id": "1", "memory": "water=1"}]}

    mem = _mem0_with_fake(Fake())
    items = mem.search("water", user_id="u1", limit=3)
    assert [i.text for i in items] == ["water=1"]
    assert calls[0] == ("search", "water", 3, {"user_id": "u1"})

    mem.get_all(user_id="u1", limit=4)
    assert calls[1] == ("get_all", 4, {"user_id": "u1"})


def test_mem0_adapter_reset_never_calls_global_reset():
    """reset 只能逐条删当前用户；Mem0 的 reset() 会清空所有项目。"""

    class Fake:
        def __init__(self):
            self.deleted = []

        def get_all(self, *, filters=None, top_k=20, **kwargs):
            if self.deleted:
                return {"results": []}
            return {"results": [{"id": "1", "memory": "a"},
                                {"id": "2", "memory": "b"}]}

        def delete(self, memory_id):
            self.deleted.append(memory_id)

        def reset(self):  # 绝不能被调用
            raise AssertionError("global reset() must not be called")

    fake = Fake()
    mem = _mem0_with_fake(fake)
    assert mem.reset(user_id="u1") is True
    assert sorted(fake.deleted) == ["1", "2"]


def test_format_memory_context_dedupes_blank_and_caps_length():
    text = format_memory_context([
        MemoryItem(text="water 在 test2 里是 1"),
        MemoryItem(text="   "),
        MemoryItem(text="用户偏好英文提示词"),
    ])
    assert "长期记忆" in text
    assert text.count("- ") == 2

    long = format_memory_context(
        [MemoryItem(text="x" * 100)] * 50, max_chars=250,
    )
    assert len(long) < 600


# --------------------------------------------------------------------------- #
# AgentLoop 集成（用假后端，不碰真实 Mem0）
# --------------------------------------------------------------------------- #

class _FakeMemory(BaseMemory):
    name = "fake"
    available = True

    def __init__(self):
        self.searches: list[tuple[str, str, int]] = []
        self.adds: list[dict] = []

    def search(self, query, *, user_id, limit=5):
        self.searches.append((query, user_id, limit))
        return [MemoryItem(id="1", text="test2 官方标注 water=1")]

    def add(self, messages, *, user_id, metadata=None, infer=None):
        self.adds.append({
            "messages": messages, "user_id": user_id,
            "metadata": metadata, "infer": infer,
        })
        return []


def test_agent_loop_recalls_and_remembers(monkeypatch):
    pytest.importorskip("pydantic")
    pytest.importorskip("httpx")

    from annotate_ag.agent import loop as loop_module
    from annotate_ag.services import memory as memory_module

    cfg = _StubConfig({
        "memory": {
            "enabled": True, "user_id": "annotate_ag", "top_k": 3,
            "infer": True, "background": False,
        },
    })
    monkeypatch.setattr(loop_module, "get_config", lambda: cfg)
    monkeypatch.setattr(memory_module, "get_config", lambda: cfg)

    fake = _FakeMemory()
    agent = object.__new__(loop_module.AgentLoop)
    agent.session_id = "s1"
    agent.project_id = "p1"
    agent.session = {}
    agent.memory = fake
    agent._memory_hits = []

    hits = agent._recall("test2 的水怎么标")
    assert hits and hits[0].text == "test2 官方标注 water=1"
    assert fake.searches == [("test2 的水怎么标", "annotate_ag:p1", 3)]

    agent._remember("把 test2 的水标出来", "好的，提示词用 water")
    assert len(fake.adds) == 1
    added = fake.adds[0]
    assert added["user_id"] == "annotate_ag:p1"
    assert added["infer"] is True
    assert added["metadata"]["project_id"] == "p1"
    assert added["messages"][0]["content"] == "把 test2 的水标出来"

    # 记忆会被拼进系统提示词
    agent._memory_hits = hits
    prompt = agent._system_with_context()
    assert "长期记忆" in prompt
    assert "test2 官方标注 water=1" in prompt


def test_agent_loop_degrades_when_memory_unavailable(monkeypatch):
    pytest.importorskip("pydantic")
    pytest.importorskip("httpx")

    from annotate_ag.agent import loop as loop_module

    agent = object.__new__(loop_module.AgentLoop)
    agent.session_id = "s1"
    agent.project_id = "p1"
    agent.session = {}
    agent.memory = NullMemory("not installed")
    agent._memory_hits = []

    assert agent._recall("anything") == []
    agent._remember("u", "a")  # 不应抛异常
