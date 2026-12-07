"""滚动会话摘要。

长会话的历史如果整段塞给模型，本地 4B 模型的 65k 上下文很快会被几十万
字符的工具 JSON 占满，回答变慢甚至 400。这里把「较早的对话」异步压缩成
一段事实性摘要，最近若干条消息仍保留原文；更早的原始消息继续留在数据库里
（可审计），Mem0 继续负责跨会话的长期事实。

设计要点：
  1. **不阻塞回复**：每轮结束后只做一次轻量判断，满足阈值才起后台线程。
  2. **按 user 消息边界切分**：绝不把 assistant 的 tool_call 和 tool 结果拆开。
  3. **只压缩最近一段旧历史**：超长会话不会一次性把 50 万字符都送给模型；
     更早的尾巴由 Mem0 的长期事实覆盖。
  4. **失败保留旧摘要**：下轮再试，现有 ``_trim_history`` 仍是最后防线。
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any

from ..agent.llm import LLMProvider, get_provider
from ..config import get_config
from . import repository as repo

logger = logging.getLogger(__name__)

#: 同一会话同时只允许一个摘要任务。API 是单进程，内存集合足够。
_RUNNING: set[str] = set()
_RUNNING_LOCK = threading.Lock()

#: 单条消息送进摘要器前的截断长度（字符）。工具结果通常最大。
_MESSAGE_CLIP = 1500
_TOOL_ARGS_CLIP = 300

_SUMMARY_SYSTEM = """你是视觉标注系统的会话压缩器。请把较早的对话合并成一段事实性摘要，供后续对话继续使用。

要求：
- 只写对话中明确出现的信息，不推测、不编造。
- 保留：用户目标与偏好、项目/目录/类别、提示词与阈值、任务 id 与状态、探测结论（检出数/分数/零检出）、已执行的修改、未决问题和下一步。
- 省略寒暄、重复解释和完整的工具 JSON。
- 用中文条目式输出，不超过 {max_chars} 字。
- 直接输出摘要正文，不要加「摘要：」前缀或代码块围栏。"""


def _cfg_value(key: str, default: Any) -> Any:
    return get_config().get(key, default)


def _history_cfg(key: str, default: Any) -> Any:
    return _cfg_value(f"agent.history.{key}", default)


def _clip(text: Any, limit: int) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[:limit] + f"…（截断 {len(value) - limit} 字）"


def _format_tool_calls(calls: Any) -> str:
    if not isinstance(calls, list):
        return ""
    parts: list[str] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        name = str(fn.get("name") or "?")
        args = fn.get("arguments")
        if not isinstance(args, str):
            try:
                args = json.dumps(args, ensure_ascii=False)
            except (TypeError, ValueError):
                args = str(args)
        parts.append(f"{name}({_clip(args, _TOOL_ARGS_CLIP)})")
    return "；".join(parts)


def _format_message(message: dict[str, Any]) -> str:
    """把一条消息压成摘要器可读的一行/两行文本。"""
    role = str(message.get("role") or "?")
    content = _clip(message.get("content") or "", _MESSAGE_CLIP)
    if role == "assistant":
        line = content or "（无文本）"
        calls = _format_tool_calls(message.get("tool_calls_json"))
        if calls:
            line += f"\n  [调用工具] {calls}"
        return f"[assistant] {line}"
    if role == "tool":
        name = str(message.get("name") or "tool")
        return f"[tool {name}] {content}"
    if role == "user":
        return f"[user] {content}"
    return f"[{role}] {content}"


def _clean_summary(text: str) -> str:
    value = (text or "").strip()
    # 有些模型会套 ```markdown 围栏
    if value.startswith("```"):
        value = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", value)
        value = re.sub(r"\s*```$", "", value).strip()
    for prefix in ("摘要：", "摘要:"):
        if value.startswith(prefix):
            value = value[len(prefix):].strip()
    return value


def _select_window(
    rows: list[dict[str, Any]], keep_recent: int, max_input_chars: int,
    existing_summary: str,
) -> tuple[int, int] | None:
    """选出「要摘要的旧消息区间」[start, end)。

    返回 None 表示没有可摘要内容（消息不够、或旧消息为空）。
    区间末尾 ``end`` 一定落在一条 user 消息上（即最近原文窗口的起点），
    保证 tool_call/tool 结果不会被切成两半。
    """
    total = len(rows)
    if total <= keep_recent:
        return None

    user_indices = [i for i, m in enumerate(rows) if m.get("role") == "user"]
    if not user_indices:
        return None

    def choose_end(keep: int) -> int:
        target = total - keep
        candidates = [i for i in user_indices if i <= target]
        return candidates[-1] if candidates else user_indices[0]

    # 最近原文至少保留 keep_recent 条：优先选「不超过 total-keep 的最后一个
    # user 边界」。这样最近窗口从用户消息开始，且不会少于 keep_recent 太多。
    end = choose_end(keep_recent)
    if end <= 0:
        # 一整段很长的工具循环里可能只有开头一条 user 消息（例如分批删除
        # 780 条标注，中间全是 assistant/tool）。此时固定保留 20 条会永远
        # 找不到切点，历史继续膨胀。逐步降低保留条数，但仍以 user 边界切分，
        # 保证 tool_call/tool 结果不被拆开。
        for keep in (keep_recent // 2, max(4, keep_recent // 4), 2):
            candidate = choose_end(keep)
            if candidate > 0:
                logger.debug(
                    "摘要窗口降级：keep_recent %d -> %d（消息 %d 条）",
                    keep_recent, keep, total,
                )
                end = candidate
                break
    if end <= 0:
        return None

    rendered = [_format_message(m) for m in rows]
    # 给系统提示词、已有摘要和格式说明留余量
    budget = max(1000, max_input_chars - len(existing_summary) - 800)

    start = end
    used = 0
    for i in range(end - 1, -1, -1):
        size = len(rendered[i]) + 1
        if used + size > budget and start < end:
            break
        used += size
        start = i
        if used >= budget:
            break
    if start >= end:
        return None
    return start, end


def summarize_session(
    session_id: str,
    *,
    provider: LLMProvider | None = None,
    rows: list[dict[str, Any]] | None = None,
) -> bool:
    """同步执行一次摘要。返回是否写入了新摘要。

    供 ``maybe_schedule`` 的后台线程调用；测试可直接调用并注入假 provider。
    """
    session = repo.get_session(session_id)
    if session is None:
        return False
    upto_id = int(session.get("summary_upto_id") or 0)
    existing = str(session.get("summary_text") or "").strip()

    if rows is None:
        rows = repo.list_messages_after(session_id, upto_id, limit=2000)
    if not rows:
        return False

    keep_recent = int(_history_cfg("summary_keep_recent", 20))
    max_input_chars = int(_history_cfg("summary_max_input_chars", 24000))
    max_chars = int(_history_cfg("summary_max_chars", 1200))
    window = _select_window(rows, keep_recent, max_input_chars, existing)
    if window is None:
        return False
    start, end = window
    chunk = rows[start:end]
    cutoff_id = int(rows[end - 1]["id"])
    if cutoff_id <= upto_id:
        return False

    rendered = "\n".join(_format_message(m) for m in chunk)
    user_prompt = (
        f"已有摘要（可能为空）：\n{existing or '（无）'}\n\n"
        f"需要合并的较早对话：\n{rendered}\n\n"
        "请输出合并后的摘要。"
    )
    messages = [
        {"role": "system",
         "content": _SUMMARY_SYSTEM.format(max_chars=max_chars)},
        {"role": "user", "content": user_prompt},
    ]

    try:
        llm = provider or get_provider(
            str(_history_cfg("summary_provider", "") or "") or None
        )
        resp = llm.chat(
            messages,
            max_tokens=int(_history_cfg("summary_max_tokens", 800)),
            temperature=0,
        )
    except Exception as exc:  # noqa: BLE001 - 摘要失败不能影响对话
        logger.warning("会话 %s 摘要生成失败（保留旧摘要）：%s",
                       session_id, exc)
        return False

    summary = _clean_summary(resp.content)
    if not summary:
        logger.warning("会话 %s 摘要为空（保留旧摘要）", session_id)
        return False
    if len(summary) > max_chars:
        summary = summary[:max_chars].rstrip() + "…"

    repo.update_session_summary(session_id, summary, cutoff_id)
    logger.info(
        "会话 %s 摘要已更新：压缩 %d 条消息（id<=%d），摘要 %d 字，跳过更早的 %d 条",
        session_id, len(chunk), cutoff_id, len(summary), start,
    )
    return True


def _should_summarize(session_id: str, session: dict[str, Any]) -> bool:
    """轻量判断：未摘要消息是否达到条数/字符阈值。"""
    upto_id = int(session.get("summary_upto_id") or 0)
    after_messages = int(_history_cfg("summary_after_messages", 24))
    after_chars = int(_history_cfg("summary_after_chars", 30000))

    count = repo.count_messages_after(session_id, upto_id)
    if count <= 0:
        return False
    # 未摘要消息还没超过「保留最近原文」的窗口，没必要摘要
    keep_recent = int(_history_cfg("summary_keep_recent", 20))
    if count <= keep_recent:
        return False
    # 条数没到也可能字符数早就超了（几十 KB 的工具 JSON）。
    # 用 SQL 聚合，避免每轮把大消息读进内存。
    chars = repo.message_chars_after(session_id, upto_id)
    return count >= after_messages or chars >= after_chars


def maybe_schedule(session_id: str, *, background: bool = True) -> bool:
    """一轮对话结束后调用：满足条件就在后台生成摘要。

    返回是否真正调度/执行了摘要。重复调用、未达阈值、限频期内都返回 False。
    """
    if not bool(_history_cfg("summary_enabled", True)):
        return False

    session = repo.get_session(session_id)
    if session is None:
        return False

    min_interval = float(_history_cfg("summary_min_interval_seconds", 30))
    last = float(session.get("summary_updated_at") or 0)
    if last > 0 and time.time() - last < min_interval:
        return False

    if not _should_summarize(session_id, session):
        return False

    with _RUNNING_LOCK:
        if session_id in _RUNNING:
            return False
        _RUNNING.add(session_id)

    def work() -> None:
        try:
            summarize_session(session_id)
        except Exception:  # noqa: BLE001 - 后台线程不能把异常抛给解释器
            logger.warning("会话 %s 摘要任务异常（忽略）", session_id,
                           exc_info=True)
        finally:
            with _RUNNING_LOCK:
                _RUNNING.discard(session_id)

    if background:
        threading.Thread(
            target=work, name=f"session-summary-{session_id}", daemon=True,
        ).start()
        return True

    work()
    return True


def reset_running() -> None:
    """测试用：清掉并发标记。"""
    with _RUNNING_LOCK:
        _RUNNING.clear()
