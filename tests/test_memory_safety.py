"""记忆的两个安全点：失败回合不写、删除前校验项目归属。"""

from __future__ import annotations

import threading

from annotate_ag.services.memory import BaseMemory, Mem0Memory


def _mem0_with_fake(fake) -> Mem0Memory:
    mem = object.__new__(Mem0Memory)
    mem.default_user = "u"
    mem._lock = threading.RLock()
    mem._memory = fake
    return mem


class _FakeMem0:
    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.by_user = {
            "annotate_ag:a": [{"id": "mem-a", "memory": "A 项目的事实"}],
            "annotate_ag:b": [{"id": "mem-b", "memory": "B 项目的事实"}],
        }

    def get_all(self, *, filters=None, top_k=20, **kwargs):
        uid = (filters or {}).get("user_id", "")
        return {"results": self.by_user.get(uid, [])[:top_k]}

    def delete(self, memory_id):
        self.deleted.append(memory_id)


def test_mem0_delete_rejects_memory_from_other_project():
    fake = _FakeMem0()
    mem = _mem0_with_fake(fake)

    # A 项目不能删 B 项目的记忆 id
    assert mem.delete("mem-b", user_id="annotate_ag:a") is False
    assert fake.deleted == []

    # 自己项目的可以删
    assert mem.delete("mem-a", user_id="annotate_ag:a") is True
    assert fake.deleted == ["mem-a"]


class _RecordingMemory(BaseMemory):
    name = "recording"
    available = True

    def __init__(self) -> None:
        self.added: list[dict] = []

    def add(self, messages, *, user_id, metadata=None, infer=None):
        self.added.append({
            "messages": messages, "user_id": user_id,
            "metadata": metadata, "infer": infer,
        })
        return []


def test_remember_skips_error_rounds(tmp_project_db, monkeypatch):
    from annotate_ag.agent import loop as loop_mod
    from annotate_ag.agent.loop import AgentLoop

    class _Cfg:
        def get(self, key, default=None):
            return {
                "memory.background": False,
                "memory.infer": False,
            }.get(key, default)

    monkeypatch.setattr(loop_mod, "get_config", lambda: _Cfg())

    sid = tmp_project_db["repo"].create_session(
        tmp_project_db["project"]["id"], "记忆安全",
    )["id"]
    memory = _RecordingMemory()
    agent = AgentLoop(sid, provider=None, memory=memory)

    # 模型失败：即使回复文案被写成了失败提示，也不进入长期记忆
    agent._remember("问题", "（模型调用失败：timeout）", error="timeout")
    agent._remember("问题", "（模型调用失败：timeout）")
    assert memory.added == []

    agent._remember("问题", "正常回复")
    assert len(memory.added) == 1
    assert str(memory.added[0]["user_id"]).endswith(tmp_project_db["project"]["id"])
