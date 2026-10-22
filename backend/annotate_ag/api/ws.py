"""WebSocket：任务进度推送。

实现方式是**轮询事件表**而不是进程内广播：
  - 标注任务跑几十分钟，用户可能中途刷新页面或断网重连；
  - 事件都在 SQLite 里，客户端带上 `after_id` 就能把断线期间漏掉的进度补齐，
    而进程内广播做不到这一点（断线期间的事件就丢了）。
轮询间隔 0.5 秒，对本地 SQLite 是一次极轻的查询。
"""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .. import db
from ..services import repository as repo

logger = logging.getLogger(__name__)
router = APIRouter()

_POLL_INTERVAL = 0.5


@router.websocket("/ws/tasks/{task_id}")
async def task_progress_ws(websocket: WebSocket, task_id: str) -> None:
    await websocket.accept()
    after_id = 0
    try:
        raw = websocket.query_params.get("after_id")
        if raw and str(raw).isdigit():
            after_id = int(raw)
    except Exception:  # noqa: BLE001
        after_id = 0

    try:
        # 先推一次当前状态，前端不必等第一个事件就能渲染
        await websocket.send_json({"kind": "snapshot", "payload": _snapshot(task_id)})

        while True:
            events = db.events_since(task_id, after_id=after_id, limit=200)
            for ev in events:
                after_id = max(after_id, int(ev["id"]))
                await websocket.send_json({
                    "kind": ev["kind"], "payload": ev["payload_json"],
                    "id": ev["id"], "ts": ev["created_at"],
                })
            if not events:
                # 没有新事件时也定期推一次快照，避免前端进度条长时间不动
                await websocket.send_json({"kind": "snapshot", "payload": _snapshot(task_id)})
            await asyncio.sleep(_POLL_INTERVAL)
    except WebSocketDisconnect:
        logger.debug("WS 断开 task=%s after_id=%s", task_id, after_id)
    except Exception as exc:  # noqa: BLE001
        logger.debug("WS 异常关闭 task=%s: %s", task_id, exc)
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001
            pass


@router.websocket("/ws/sessions/{session_id}")
async def session_ws(websocket: WebSocket, session_id: str) -> None:
    """Agent 对话的事件流（工具调用、确认请求、任务进度）。"""
    await websocket.accept()
    after_id = 0
    try:
        raw = websocket.query_params.get("after_id")
        if raw and str(raw).isdigit():
            after_id = int(raw)
    except Exception:  # noqa: BLE001
        after_id = 0

    try:
        while True:
            events = db.session_events_since(session_id, after_id=after_id, limit=200)
            for ev in events:
                after_id = max(after_id, int(ev["id"]))
                await websocket.send_json({
                    "kind": ev["kind"], "payload": ev["payload_json"],
                    "id": ev["id"], "ts": ev["created_at"],
                })
            await asyncio.sleep(_POLL_INTERVAL)
    except WebSocketDisconnect:
        logger.debug("会话 WS 断开 session=%s", session_id)
    except Exception as exc:  # noqa: BLE001
        logger.debug("会话 WS 异常关闭 session=%s: %s", session_id, exc)


def _snapshot(task_id: str) -> dict:
    task = repo.get_task(task_id)
    if task is None:
        return {"task_id": task_id, "missing": True}
    progress = repo.task_progress(task_id)
    total = progress["total"] or 0
    done = progress["done"] + progress["failed"]
    return {
        "task_id": task_id,
        "state": task["state"],
        "name": task.get("name", ""),
        **progress,
        "percent": round(done / total * 100, 1) if total else 0.0,
        "error": task.get("error", ""),
    }


@router.get("/api/tasks/{task_id}/events")
def task_events(task_id: str, after_id: int = 0, limit: int = 500) -> dict:
    """HTTP 版事件查询：WebSocket 不可用时（部分代理会掐断 WS）的兜底。"""
    return {
        "events": db.events_since(task_id, after_id=after_id, limit=limit),
        "snapshot": _snapshot(task_id),
    }


@router.get("/api/debug/ws-echo")
def ws_echo() -> dict:
    """给前端做连通性自检用。"""
    return {"ok": True, "hint": "WebSocket 端点：/ws/tasks/{task_id}"}
