"""Agent 依赖模型的预热。

首次会话最大的固定开销不是 LLM，而是模型冷加载：SAM3 约 60~70 秒，
Qwen3-VL 4B 约 60~70 秒，Mem0 的 embedding 首次构建也要几秒。API 启动和
前端打开 Agent 面板时都在后台触发一次预热，用户真正发消息时权重已经在显存里。

约束：
  - 预热是**尽力而为**：worker / vision 没起、GPU 没空闲时只记日志，不影响 API；
  - 同一时刻只跑一个预热线程，避免重复加载；
  - SAM3 和 VLM 串行加载，避免两路同时按空闲显存选卡导致超卖。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

from ..config import get_config

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_THREAD: threading.Thread | None = None
_STATE: dict[str, Any] = {
    "started_at": 0.0,
    "finished_at": 0.0,
    "success": None,
    "detail": "",
}
# 前端每次挂载都会调用；短时间内重复调用直接复用上一次结果。
_MIN_INTERVAL_SECONDS = 20.0


def warm_status() -> dict[str, Any]:
    """返回预热状态，供接口/排障使用。"""
    with _LOCK:
        running = bool(_THREAD and _THREAD.is_alive())
        state = dict(_STATE)
    state["running"] = running
    return state


def warm_async(*, force: bool = False) -> dict[str, Any]:
    """在后台线程里预热；立即返回，不阻塞请求。"""
    global _THREAD
    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return {"started": False, "running": True, "detail": "already warming"}
        now = time.monotonic()
        last = max(
            float(_STATE.get("finished_at") or 0),
            float(_STATE.get("started_at") or 0),
        )
        if not force and now - last < _MIN_INTERVAL_SECONDS:
            return {"started": False, "running": False, "detail": "warmed recently"}
        _STATE.update({
            "started_at": now,
            "finished_at": 0.0,
            "success": None,
            "detail": "",
        })
        _THREAD = threading.Thread(
            target=_warm, name="agent-model-warmup", daemon=True,
        )
        _THREAD.start()
        return {"started": True, "running": True, "detail": "warming"}


def _warm() -> None:
    logger.info("Agent 模型预热开始")
    cfg = get_config()
    ok = True
    notes: list[str] = []

    # Mem0 的 embedding 只在第一次 recall 时构建；先建好就不会卡住首条消息。
    try:
        from .memory import get_memory

        memory = get_memory()
        notes.append(f"memory={'on' if memory.available else 'off'}")
    except Exception as exc:  # noqa: BLE001 - 记忆预热失败不影响主流程
        notes.append(f"memory failed: {exc}")

    logger.info("Agent 预热：Mem0 初始化已尝试")
    worker_base = str(
        cfg.get("worker.internal_base", "http://127.0.0.1:9101")
    ).rstrip("/")
    logger.info("Agent 预热：加载 SAM3…")
    try:
        data = _post_with_retry(
            f"{worker_base}/load", {"name": "sam3"}, timeout=300.0, wait=90.0,
        )
        notes.append(f"sam3 {data.get('seconds', '?')}s")
    except Exception as exc:  # noqa: BLE001 - worker 没起/显存不足都只记日志
        ok = False
        notes.append(f"sam3 failed: {exc}")

    logger.info("Agent 预热：准备加载 VLM…")
    if bool(cfg.get("vision.enabled", True)) and bool(
        cfg.get("vision.vlm.enabled", True)
    ):
        vision_base = str(
            cfg.get("vision.service.base_url", "http://127.0.0.1:9102")
        ).rstrip("/")
        try:
            data = _post_with_retry(
                f"{vision_base}/warmup", {}, timeout=300.0, wait=120.0,
            )
            notes.append(f"vlm {data.get('seconds', '?')}s")
        except Exception as exc:  # noqa: BLE001
            ok = False
            notes.append(f"vlm failed: {exc}")

    detail = "; ".join(notes)
    with _LOCK:
        _STATE.update({
            "finished_at": time.monotonic(),
            "success": ok,
            "detail": detail,
        })
    logger.info("Agent 模型预热结束：%s", detail)


def _post_with_retry(
    url: str, payload: dict[str, Any], *, timeout: float, wait: float,
) -> dict[str, Any]:
    """POST 一次；连接失败时在 ``wait`` 秒内重试，服务起来后自动继续。"""
    deadline = time.monotonic() + max(0.0, wait)
    while True:
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, json=payload)
                if response.status_code >= 500:
                    raise RuntimeError(
                        f"HTTP {response.status_code}: {response.text[:160]}"
                    )
                response.raise_for_status()
                return response.json()
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"服务不可达：{exc}") from exc
            time.sleep(1.5)
