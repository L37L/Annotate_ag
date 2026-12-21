"""调用 LLM 前的上下文窗口保护。

默认不做任何裁剪：每次调用前只做一次轻量 token 估算，只有估算输入
（system + tools + messages）接近模型上下文窗口、剩余空间不足以支持
本轮继续工作时才压缩。压缩顺序：

1. 较早的工具结果替换为短占位符（tool_call_id/role 保持不变）；
2. 最近工具结果仍然过长时按字符上限截断；
3. 仍不足时按完整 user 轮次从旧到新删除历史；
4. 始终保留 system 提示词、当前用户轮次和成对的 tool_call/tool_result。

原始消息仍完整保存在数据库里，这里只影响本次请求发送给模型的内容。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

COMPACTED_TOOL_CONTENT = json.dumps({
    "context_compacted": True,
    "note": "较早的工具结果已从当前请求上下文移除；需要细节时请重新调用对应工具。",
}, ensure_ascii=False, separators=(",", ":"))

# 目标压缩水位相对触发线的比例。避免刚好压到阈值边缘，导致下一次工具调用
# 立刻又触发压缩；留出一段余量后，上下文会在若干轮内自然增长再触发。
_TARGET_RATIO = 0.75


@dataclass(frozen=True)
class ContextPolicy:
    window_tokens: int
    trigger_tokens: int
    target_tokens: int
    keep_recent_tool_results: int
    tool_result_max_chars: int


def estimate_text_tokens(text: str) -> int:
    """轻量估算文本 token 数。

    不依赖特定 tokenizer：中日韩字符约 1 token/字，其余字符（英文/JSON/标点）
    按约 3 字符/token 估算。略偏保守（宁可早一点触发压缩，也不要请求超窗）。
    """
    if not text:
        return 0
    wide = 0
    for ch in text:
        code = ord(ch)
        if (
            0x2E80 <= code <= 0x9FFF
            or 0xAC00 <= code <= 0xD7AF
            or 0xF900 <= code <= 0xFAFF
            or 0xFE30 <= code <= 0xFE4F
            or 0xFF00 <= code <= 0xFFEF
            or 0x3000 <= code <= 0x303F
        ):
            wide += 1
    narrow = len(text) - wide
    return max(1, int(wide + narrow / 3.0 + 0.999))


def estimate_message_tokens(message: dict[str, Any]) -> int:
    """估算单条消息 token：正文 + tool_calls 参数 + 少量消息框架开销。"""
    total = 4
    content = message.get("content")
    if isinstance(content, str) and content:
        total += estimate_text_tokens(content)
    calls = message.get("tool_calls")
    if calls:
        try:
            total += estimate_text_tokens(json.dumps(calls, ensure_ascii=False))
        except (TypeError, ValueError):
            total += estimate_text_tokens(str(calls))
    if message.get("tool_call_id"):
        total += 2
    return total


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def estimate_tools_tokens(tools: Any) -> int:
    if not tools:
        return 0
    try:
        raw = json.dumps(tools, ensure_ascii=False)
    except (TypeError, ValueError):
        raw = str(tools)
    # 工具定义 JSON 以英文字段/标点为主
    return estimate_text_tokens(raw)


def context_policy(provider: Any, cfg: Any = None) -> ContextPolicy | None:
    """从 provider + agent.context 配置计算触发/目标水位。窗口未配置则禁用。"""
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    window = int(
        getattr(provider, "context_window_tokens", 0)
        or cfg.get("agent.context.window_tokens", 0)
        or 0
    )
    if window <= 0:
        return None
    try:
        ratio = float(cfg.get("agent.context.compact_ratio", 0.85) or 0.85)
    except (TypeError, ValueError):
        ratio = 0.85
    ratio = max(0.1, min(0.99, ratio))
    try:
        reserve = int(cfg.get("agent.context.output_reserve_tokens", 4096) or 0)
    except (TypeError, ValueError):
        reserve = 4096
    provider_output = int(getattr(provider, "max_tokens", 0) or 0)
    reserve = max(0, reserve, provider_output)
    trigger = max(1, int(window * ratio) - reserve)
    target = max(1, int(trigger * _TARGET_RATIO))
    try:
        keep_tools = int(cfg.get("agent.context.keep_recent_tool_results", 2))
    except (TypeError, ValueError):
        keep_tools = 2
    try:
        tool_chars = int(cfg.get("agent.context.tool_result_max_chars", 4000))
    except (TypeError, ValueError):
        tool_chars = 4000
    return ContextPolicy(
        window_tokens=window,
        trigger_tokens=trigger,
        target_tokens=target,
        keep_recent_tool_results=max(0, keep_tools),
        tool_result_max_chars=max(0, tool_chars),
    )


def _tool_error_text(messages: list[dict[str, Any]]) -> dict[str, str]:
    """建立 tool_call_id -> 工具名，用于占位符里提示可重新调用哪个工具。"""
    out: dict[str, str] = {}
    for message in messages:
        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            call_id = str(call.get("id") or "")
            fn = call.get("function") or {}
            if call_id and isinstance(fn, dict):
                out[call_id] = str(fn.get("name") or "")
    return out


def _compacted_tool_placeholder(tool_name: str = "") -> str:
    if not tool_name:
        return COMPACTED_TOOL_CONTENT
    return json.dumps({
        "context_compacted": True,
        "tool": tool_name,
        "note": ("该较早工具结果已从当前请求上下文移除；需要细节时请重新调用"
                 f" `{tool_name}`。"),
    }, ensure_ascii=False, separators=(",", ":"))


def _truncate_tool_content(content: str, max_chars: int) -> str:
    if max_chars <= 0 or len(content) <= max_chars:
        return content
    return (
        content[:max_chars]
        + f"\n…[工具结果过长，已截断；原长 {len(content)} 字符]"
    )


def fit_context(
    messages: list[dict[str, Any]],
    tools: Any,
    provider: Any,
    *,
    cfg: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """仅在上下文接近窗口上限时压缩；返回 (messages, info)。

    未触发时原样返回同一个 ``messages`` 对象，不做任何拷贝或修改。
    """
    policy = context_policy(provider, cfg)
    if policy is None or not messages:
        return messages, None
    tools_tokens = estimate_tools_tokens(tools)
    before = estimate_messages_tokens(messages) + tools_tokens
    if before <= policy.trigger_tokens:
        return messages, None

    def total(msgs: list[dict[str, Any]]) -> int:
        return estimate_messages_tokens(msgs) + tools_tokens

    names_by_call = _tool_error_text(messages)
    out: list[dict[str, Any]] = list(messages)
    compacted_tools = 0
    truncated_tools = 0
    dropped_turns = 0

    # 1) 较早工具结果替换成短占位符（保留 tool_call_id 与消息顺序）
    tool_positions = [
        i for i, m in enumerate(out) if m.get("role") == "tool"
    ]
    keep_recent = policy.keep_recent_tool_results
    old_positions = (
        tool_positions[:-keep_recent] if keep_recent > 0 else tool_positions
    )
    for idx in old_positions:
        msg = out[idx]
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        placeholder = _compacted_tool_placeholder(
            names_by_call.get(str(msg.get("tool_call_id") or ""), "")
        )
        if content == placeholder:
            continue
        copy = dict(msg)
        copy["content"] = placeholder
        out[idx] = copy
        compacted_tools += 1
    if total(out) <= policy.target_tokens:
        return out, {
            "window_tokens": policy.window_tokens,
            "trigger_tokens": policy.trigger_tokens,
            "target_tokens": policy.target_tokens,
            "before_tokens": before,
            "after_tokens": total(out),
            "compacted_tools": compacted_tools,
            "truncated_tools": truncated_tools,
            "dropped_turns": dropped_turns,
        }

    # 2) 仍然超窗：截断最近/剩余的超长工具结果
    if policy.tool_result_max_chars > 0:
        for idx, msg in enumerate(out):
            if msg.get("role") != "tool":
                continue
            content = msg.get("content")
            if not isinstance(content, str) or len(content) <= policy.tool_result_max_chars:
                continue
            copy = dict(msg)
            copy["content"] = _truncate_tool_content(
                content, policy.tool_result_max_chars,
            )
            out[idx] = copy
            truncated_tools += 1
    if total(out) <= policy.target_tokens:
        return out, {
            "window_tokens": policy.window_tokens,
            "trigger_tokens": policy.trigger_tokens,
            "target_tokens": policy.target_tokens,
            "before_tokens": before,
            "after_tokens": total(out),
            "compacted_tools": compacted_tools,
            "truncated_tools": truncated_tools,
            "dropped_turns": dropped_turns,
        }

    # 3) 仍超窗：按完整 user 轮次丢弃最旧的历史（绝不拆 tool_call/tool_result）
    while total(out) > policy.target_tokens:
        system_end = 0
        while system_end < len(out) and out[system_end].get("role") == "system":
            system_end += 1
        user_positions = [
            i for i in range(system_end, len(out))
            if out[i].get("role") == "user"
        ]
        if len(user_positions) <= 1:
            break
        # 删除 system 之后到第二个 user 之前的内容（一个完整旧轮次）
        out = out[:system_end] + out[user_positions[1]:]
        dropped_turns += 1

    info = {
        "window_tokens": policy.window_tokens,
        "trigger_tokens": policy.trigger_tokens,
        "target_tokens": policy.target_tokens,
        "before_tokens": before,
        "after_tokens": total(out),
        "compacted_tools": compacted_tools,
        "truncated_tools": truncated_tools,
        "dropped_turns": dropped_turns,
    }
    return out, info
