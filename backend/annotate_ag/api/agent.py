"""Agent 对话接口。

会话状态在库里，所以 API 重启不会丢对话；一次 `send` 可能跑好几轮工具调用
（分钟级），因此这里是同步端点——FastAPI 会把同步端点丢到线程池，不阻塞事件循环。
真正的流式推送由 `/ws/sessions/{id}` 负责（工具调用与挂起事件都会通过它广播）。
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..agent.loop import (
    AgentBusy,
    AgentLoop,
    ConfirmConflict,
    request_cancel,
    session_guard,
)
from ..agent.llm import LLMError, get_provider
from ..services import idempotency
from ..services import repository as repo

logger = logging.getLogger(__name__)
router = APIRouter()


class SessionIn(BaseModel):
    title: str = ""


class MessageIn(BaseModel):
    content: str = Field(min_length=1, description="用户消息")


class ConfirmIn(BaseModel):
    approved: bool = True
    # 用户可以在确认卡片上直接改参数（提示词、阈值、张数）
    spec: dict[str, Any] | None = None
    # 对 ask_human 的回答
    answer: str = ""
    # 幂等键：同一张确认卡片超时重试时带同一个值；不传则用 pending 的
    # tool_call_id 兜底（同一张卡片天然稳定）。
    idempotency_key: str = ""


@router.post("/projects/{project_id}/agent/sessions")
def create_session(project_id: str, body: SessionIn | None = None) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    session = repo.create_session(project_id=project_id,
                                 title=(body.title if body else "") or "新对话")
    return {"session": session}


@router.get("/projects/{project_id}/agent/sessions")
def list_sessions(project_id: str, limit: int = 30) -> dict:
    return {"sessions": repo.list_sessions(project_id, limit=limit)}


@router.get("/agent/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    session = repo.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "session": session,
        "messages": repo.list_messages(session_id),
        # 前端据此决定要不要弹确认卡片
        "pending": session.get("pending_json"),
    }


@router.post("/agent/warmup")
def agent_warmup() -> dict:
    """后台预热 SAM3 / VLM / Mem0。

    前端打开 Agent 面板时调用；接口立即返回，加载进度写日志，不阻塞对话。
    重复调用是安全的：同一时刻只跑一个预热线程。
    """
    from ..services.warmup import warm_async, warm_status

    warm_async()
    return {"ok": True, **warm_status()}


@router.get("/agent/health")
def agent_health() -> dict:
    """Agent 依赖的外部服务状态，前端启动时探一次。

    没有配置 key 时明确告诉用户「Agent 不可用」，但**不要**影响纯标注流程——
    Phase 1 的手动标注完全不依赖 DeepSeek。
    """
    try:
        provider = get_provider()
        info = provider.health()
        auth_ok = bool(info.get("has_key")) or not bool(
            info.get("auth_required", True)
        )
        configured = bool(info.get("configured", bool(
            info.get("base_url") and info.get("model")
        )))

        probe = {}
        if hasattr(provider, "probe"):
            try:
                probe = provider.probe(timeout = 2.0)
            except Exception as exc:
                probe = {"reachable": False, "reachable_error": str(exc)}

        result = {"available": configured and auth_ok, **info, **probe}
        if not result["available"]:
            if not configured:
                result["error"] = (
                    f"provider {info.get('provider') or ''} 缺少 base_url 或 model"
                )
            else:
                result["error"] = (
                    f"provider {info.get('provider') or ''} 需要 API key；"
                    "请在 .env 设置对应密钥，或对本地服务使用"
                    "api_key: EMPTY + auth_required: false"
                )
    except LLMError as exc:
        result = {"available": False, "error": str(exc)}

    # 视觉服务状态：前端/Agent 面板据此提示「视觉工具是否可用」
    try:
        from ..services.vision import get_vision_client

        result["vision"] = get_vision_client().health()
    except Exception as exc:  # noqa: BLE001 - 视觉不可用不影响文本 Agent
        result["vision"] = {"available": False, "reason": str(exc)}
    return result


@router.post("/agent/sessions/{session_id}/cancel")
def cancel_session(session_id: str) -> dict:
    """请求停止当前会话正在跑的这一轮。

    取消信号在「工具轮次之间」和 probe 的逐图循环里生效；已经发出的 LLM
    请求通常无法中断，会等它返回后再停。不会删除已经产生的消息。
    """
    if repo.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    request_cancel(session_id)
    return {"ok": True, "message": "已请求停止；当前步骤结束后生效"}


# --------------------------------------------------------------------------- #
# 长期记忆（Mem0）
# --------------------------------------------------------------------------- #

@router.get("/projects/{project_id}/agent/memories")
def list_agent_memories(project_id: str, query: str = "", limit: int = 20) -> dict:
    """查看/检索本项目的长期记忆（调试与验收用）。"""
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    from dataclasses import asdict

    from ..services.memory import get_memory, memory_user_id

    memory = get_memory()
    user_id = memory_user_id(project_id)
    limit = max(1, min(int(limit), 200))
    if query.strip():
        items = memory.search(query, user_id=user_id, limit=limit)
    else:
        items = memory.get_all(user_id=user_id, limit=limit)
    return {
        "available": memory.available,
        "backend": memory.name,
        "reason": memory.reason,
        "user_id": user_id,
        "memories": [asdict(item) for item in items],
    }


@router.delete("/projects/{project_id}/agent/memories/{memory_id}")
def delete_agent_memory(project_id: str, memory_id: str) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    from ..services.memory import get_memory, memory_user_id

    memory = get_memory()
    if not memory.available:
        return {"ok": False, "error": memory.reason or "长期记忆不可用"}
    # 只允许删当前项目的记忆：memory_id 是全局 id，不能凭 id 跨项目删除。
    return {"ok": memory.delete(memory_id, user_id=memory_user_id(project_id))}


@router.delete("/projects/{project_id}/agent/memories")
def reset_agent_memories(project_id: str) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    from ..services.memory import get_memory, memory_user_id

    memory = get_memory()
    if not memory.available:
        return {"ok": False, "error": memory.reason or "长期记忆不可用"}
    return {"ok": memory.reset(user_id=memory_user_id(project_id))}


@router.post("/agent/sessions/{session_id}/messages")
def send_message(session_id: str, body: MessageIn) -> dict:
    """发一条消息，跑到 Agent 停下（说完 或 挂起等确认）。"""
    if repo.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    try:
        loop = AgentLoop(session_id)
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        with session_guard(session_id):
            result = loop.send(body.content)
    except AgentBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if result.error:
        # 模型调用失败：把错误如实返回，前端展示给用户
        logger.warning("会话 %s 出错：%s", session_id, result.error)
    return _result_payload(session_id, result)


def _confirm_key(session_id: str, body: ConfirmIn, pending: dict) -> str:
    """确认请求的幂等键。

    优先用前端带来的键（同一张卡片重试时保持不变）；没带就用 pending 的
    tool_call_id——它由模型生成、每张卡片唯一，且重试前后都不变。
    """
    raw = (body.idempotency_key or "").strip() or str(
        (pending or {}).get("tool_call_id") or ""
    )
    return f"agent_confirm:{session_id}:{raw}" if raw else ""


@router.post("/agent/sessions/{session_id}/confirm")
def confirm(session_id: str, body: ConfirmIn) -> dict:
    """用户对挂起的请求作出回应（确认计划卡片 / 回答提问）。

    重试语义：同一个幂等键完成后再次请求，直接返回第一次的响应；
    正在执行时返回 409。真正执行前会原子取走 pending，因此即使两个
    请求用了不同的键，也只有第一个会执行（不会建两个任务）。
    """
    session = repo.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    pending = session.get("pending_json") or {}
    key = _confirm_key(session_id, body, pending)
    owned = False
    if key:
        status, stored = idempotency.begin(key, "agent_confirm")
        if status == "done":
            return stored
        if status == "running":
            raise HTTPException(
                status_code=409,
                detail="这次确认正在处理中，请稍候刷新会话。",
            )
        owned = True

    if session.get("state") != "awaiting_confirm":
        if owned:
            idempotency.abort(key)
        raise HTTPException(
            status_code=409,
            detail=f"当前会话没有待确认的事项（状态：{session.get('state')}）",
        )

    try:
        loop = AgentLoop(session_id)
    except LLMError as exc:
        if owned:
            idempotency.abort(key)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        with session_guard(session_id):
            result = loop.confirm(
                approved=body.approved, spec=body.spec, answer=body.answer,
            )
    except (AgentBusy, ConfirmConflict) as exc:
        if owned:
            idempotency.abort(key)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception:
        if owned:
            idempotency.abort(key)
        raise

    payload = _result_payload(session_id, result)
    if key:
        try:
            idempotency.finish(key, payload)
        except Exception:  # noqa: BLE001 - 记录失败不该让已完成的确认变成 500
            logger.exception("保存确认幂等记录失败 key=%s", key)
    return payload


def _result_payload(session_id: str, result) -> dict:
    """统一返回结构，并把最新的会话状态带上，前端不必再查一次。"""
    return {
        "reply": result.reply,
        "paused": result.paused,
        "pending": result.pending,
        "tool_trace": result.tool_trace,
        "usage": result.usage,
        "error": result.error,
        "stop_reason": getattr(result, "stop_reason", ""),
        "session": repo.get_session(session_id),
    }
