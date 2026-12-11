"""可靠性回归：确认幂等、job 尝试上限、Agent 工具消息中断修复。

这三个问题都不会在日常流程里稳定复现，但一旦发生就是「任务建了两遍」、
「毒任务永远重派」、「重启后模型收到非法历史直接 400」。
"""

from __future__ import annotations

import json


def _make_task(repo, project_id: str, image_id: int) -> str:
    task = repo.create_task(
        project_id,
        {
            "intent": "annotate",
            "project_id": project_id,
            "images": {"image_ids": [image_id]},
            "classes": [{"name": "船只", "name_en": "ship"}],
            "method": {"type": "text_prompt", "prompt": "ship"},
        },
        image_ids=[image_id],
    )
    return str(task["id"])


# --------------------------------------------------------------------------- #
# 确认卡片的幂等
# --------------------------------------------------------------------------- #

def test_idempotency_key_replays_first_response(tmp_project_db):
    from annotate_ag.services import idempotency

    key = "agent_confirm:s1:call_1"
    assert idempotency.begin(key, "agent_confirm") == ("new", None)
    # 同一个键在完成前再次出现：说明另一个请求正在执行
    assert idempotency.begin(key, "agent_confirm") == ("running", None)

    idempotency.finish(key, {"reply": "任务已创建", "task_id": "t1"})
    assert idempotency.begin(key, "agent_confirm") == (
        "done", {"reply": "任务已创建", "task_id": "t1"},
    )

    # 失败/没有执行时应删除占位，允许用户重试
    failed = "agent_confirm:s1:call_2"
    idempotency.begin(failed, "agent_confirm")
    idempotency.abort(failed)
    assert idempotency.begin(failed, "agent_confirm") == ("new", None)


def test_idempotency_stale_running_recovered(tmp_project_db):
    """占坑后进程崩溃：超过 agent.confirm_stale_seconds 的 running 可以被重新占坑。"""
    from annotate_ag import db
    from annotate_ag.services import idempotency

    key = "agent_confirm:s1:stale"
    assert idempotency.begin(key, "agent_confirm") == ("new", None)
    # 没过期：仍然视为另一个请求正在执行
    assert idempotency.begin(key, "agent_confirm") == ("running", None)

    # 模拟 begin 后进程被 kill -9：updated_at 停在很久以前
    db.update(
        "idempotency_key", {"updated_at": db.now() - 1000},
        "key = ?", (key,),
    )
    assert idempotency.begin(key, "agent_confirm") == ("new", None)
    # 回收后这次占坑是活的，重试仍返回 running
    assert idempotency.begin(key, "agent_confirm") == ("running", None)

    # 完成后照常重放
    idempotency.finish(key, {"ok": True})
    assert idempotency.begin(key, "agent_confirm") == ("done", {"ok": True})


def test_idempotency_fresh_running_not_recovered(tmp_project_db):
    from annotate_ag import db
    from annotate_ag.services import idempotency

    key = "agent_confirm:s1:fresh"
    assert idempotency.begin(key, "agent_confirm") == ("new", None)
    db.update(
        "idempotency_key", {"updated_at": db.now() - 10},
        "key = ?", (key,),
    )
    assert idempotency.begin(key, "agent_confirm") == ("running", None)


def test_confirm_endpoint_replays_without_executing_twice(tmp_project_db, monkeypatch):
    """同一张卡片超时重试：第二次直接返回第一次的响应，不再执行。"""
    from annotate_ag.agent.loop import LoopResult
    from annotate_ag.api import agent as agent_api

    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    sid = repo.create_session(project_id, "重试确认")["id"]
    repo.update_session(
        sid, state="awaiting_confirm",
        pending={"action": "create_task", "tool_call_id": "call_retry", "spec": {}},
    )

    calls: list[dict] = []

    class FakeLoop:
        def __init__(self, session_id: str):
            assert session_id == sid

        def confirm(self, **kwargs):
            calls.append(kwargs)
            return LoopResult(reply="任务已创建", tool_trace=[{"tool": "create_task"}])

    monkeypatch.setattr(agent_api, "AgentLoop", FakeLoop)
    body = agent_api.ConfirmIn(approved=True, idempotency_key="card-1")

    first = agent_api.confirm(sid, body)
    second = agent_api.confirm(sid, body)

    assert len(calls) == 1, "重试不能再次执行确认动作"
    assert second["reply"] == first["reply"] == "任务已创建"


def test_task_and_export_endpoints_replay(tmp_project_db, monkeypatch):
    """直连接口同样支持 Idempotency-Key：重试不会建第二个任务/重复导出。"""
    from annotate_ag.api import exports as exports_api
    from annotate_ag.api import tasks as tasks_api

    project_id = tmp_project_db["project"]["id"]

    task_calls: list[dict] = []

    def fake_create(project_id_, spec, **kwargs):
        task_calls.append({"project_id": project_id_, **kwargs})
        return {"id": "fake-task", "name": "x", "total": 0, "state": "pending"}

    monkeypatch.setattr(tasks_api.task_service, "create_annotation_task", fake_create)
    tbody = tasks_api.TaskCreateIn(spec={})
    first = tasks_api.create_task(project_id, tbody, "submit-1")
    second = tasks_api.create_task(project_id, tbody, "submit-1")
    assert len(task_calls) == 1
    assert second == first

    export_calls: list[str] = []

    def fake_export(project_id_, body):
        export_calls.append(project_id_)
        return {"out_dir": "/tmp/fake-export", "counts": {"images": 0}}

    monkeypatch.setattr(exports_api, "_run_export", fake_export)
    ebody = exports_api.ExportIn()
    first_export = exports_api.run_export(project_id, ebody, "export-1")
    second_export = exports_api.run_export(project_id, ebody, "export-1")
    assert len(export_calls) == 1
    assert second_export == first_export


def test_session_guard_is_exclusive():
    from annotate_ag.agent.loop import AgentBusy, session_guard

    with session_guard("lock-test"):
        try:
            with session_guard("lock-test"):
                raise AssertionError("第二个并发请求不应该进入")
        except AgentBusy:
            pass
    # 释放后可以再次进入
    with session_guard("lock-test"):
        pass


def test_claim_pending_is_atomic(tmp_project_db):
    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    sid = repo.create_session(project_id, "并发确认")["id"]
    repo.update_session(
        sid, state="awaiting_confirm",
        pending={"action": "create_task", "tool_call_id": "call_1", "spec": {}},
    )

    first = repo.claim_pending(sid)
    second = repo.claim_pending(sid)

    assert first and first["tool_call_id"] == "call_1"
    assert second is None, "第二个并发确认必须拿不到 pending"
    session = repo.get_session(sid)
    assert session["state"] == "active"
    assert session["pending_json"] is None


# --------------------------------------------------------------------------- #
# job 最大尝试次数
# --------------------------------------------------------------------------- #

def test_claim_job_stops_after_max_attempts(tmp_project_db):
    from annotate_ag import db

    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    task_id = _make_task(repo, project_id, tmp_project_db["image_ids"][0])

    first = repo.claim_job("worker-1", lease_seconds=-1, max_attempts=2)
    assert first is not None and first["attempts"] == 1
    # 模拟 worker 崩溃：租约过期但结果没有回传
    db.execute("UPDATE job SET lease_until = ? WHERE id = ?", (db.now() - 1, first["id"]))

    second = repo.claim_job("worker-2", lease_seconds=-1, max_attempts=2)
    assert second is not None and second["attempts"] == 2
    db.execute("UPDATE job SET lease_until = ? WHERE id = ?", (db.now() - 1, second["id"]))

    # 第三次：达到上限，不再重派，作业标 failed，任务收尾为 partial
    assert repo.claim_job("worker-3", lease_seconds=-1, max_attempts=2) is None
    job = repo.jobs_for_task(task_id)[0]
    assert job["state"] == "failed"
    assert "最大尝试次数" in job["error"]
    assert repo.get_task(task_id)["state"] == "partial"

    # 用户显式重试：attempts 归零、任务回到 running，作业可以重新被认领
    from annotate_ag.services import tasks as task_service

    assert task_service.retry_failed(task_id)["requeued"] == 1
    again = repo.claim_job("worker-4", lease_seconds=-1, max_attempts=2)
    assert again is not None and again["attempts"] == 1


def test_claim_job_limit_zero_means_unlimited(tmp_project_db):
    from annotate_ag import db

    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    _make_task(repo, project_id, tmp_project_db["image_ids"][0])

    job = repo.claim_job("worker-1", lease_seconds=-1, max_attempts=0)
    assert job is not None
    for _ in range(4):
        db.execute("UPDATE job SET lease_until = ? WHERE id = ?", (db.now() - 1, job["id"]))
        again = repo.claim_job("worker-2", lease_seconds=-1, max_attempts=0)
        assert again is not None and again["id"] == job["id"]
        job = again
    assert job["attempts"] == 5


# --------------------------------------------------------------------------- #
# Agent 历史里悬空的 tool_call
# --------------------------------------------------------------------------- #

def _append_tool_call(repo, sid: str, call_id: str, name: str = "folder_stats") -> None:
    repo.append_message(
        sid, "assistant", "我查一下。",
        tool_calls=[{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        }],
    )


def _tool_messages(repo, sid: str) -> list[dict]:
    return [m for m in repo.list_messages(sid) if m["role"] == "tool"]


def test_dangling_tool_call_is_repaired_once(tmp_project_db):
    from annotate_ag.agent.loop import AgentLoop

    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    sid = repo.create_session(project_id, "中断修复")["id"]

    repo.append_message(sid, "user", "标一下船")
    _append_tool_call(repo, sid, "call_x")
    # 模拟进程在「工具执行」和「结果落库」之间退出：没有 tool 消息

    loop = AgentLoop(sid)
    messages = loop._build_messages()

    assistant_at = next(
        i for i, m in enumerate(messages) if m.get("tool_calls")
    )
    repaired = messages[assistant_at + 1]
    assert repaired["role"] == "tool"
    assert repaired["tool_call_id"] == "call_x"
    payload = json.loads(repaired["content"])
    assert payload["interrupted"] is True
    assert payload["ok"] is False
    assert "不要假设它成功" in payload["error"]

    # 修复消息要落库，重启后仍然合法；再次组装不能重复补
    assert len(_tool_messages(repo, sid)) == 1
    loop._build_messages()
    assert len(_tool_messages(repo, sid)) == 1

    # 正常闭合的历史不会被重复输出
    sid2 = repo.create_session(project_id, "正常历史")["id"]
    repo.append_message(sid2, "user", "标一下船")
    _append_tool_call(repo, sid2, "call_ok")
    repo.append_message(sid2, "tool", '{"ok": true}', tool_call_id="call_ok",
                        name="folder_stats")
    built = AgentLoop(sid2)._build_messages()
    tool_rows = [m for m in built if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_rows] == ["call_ok"]
    assert len(_tool_messages(repo, sid2)) == 1


def test_pending_tool_call_is_not_repaired(tmp_project_db):
    """等待用户确认的 tool_call 是合法状态，不能伪造结果绕开确认卡片。"""
    from annotate_ag.agent.loop import AgentLoop

    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    sid = repo.create_session(project_id, "等待确认")["id"]

    repo.append_message(sid, "user", "标一下船")
    _append_tool_call(repo, sid, "call_pending", name="create_task")
    repo.update_session(
        sid, state="awaiting_confirm",
        pending={
            "action": "create_task",
            "tool_call_id": "call_pending",
            "needs_confirmation": True,
            "spec": {},
        },
    )

    messages = AgentLoop(sid)._build_messages()
    assert all(
        not (m["role"] == "tool" and m["tool_call_id"] == "call_pending")
        for m in messages
    )
    assert _tool_messages(repo, sid) == []
