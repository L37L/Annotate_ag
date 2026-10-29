"""Agent 编排循环（自研，不依赖 LangGraph / LangChain 之类的框架）。

为什么自研：本项目的 LLM 只在三个固定点介入（规划、探测评述、汇报），
逐图判定全是确定性代码。这种「确定性为主」的场景引入重型框架只增加抽象层
和版本风险，不带来收益。核心循环也就百来行。

三个要点：

1. **LLM 不进逐图热循环**。它看到的是工具返回的统计数字，永远不是图片。
2. **有副作用的动作必须经人工确认**。`create_task` 返回的是待确认的卡片，
   会话进入 `awaiting_confirm` 并停下，等前端 POST 确认后才真正建任务。
3. **会话状态落库**（agent_session / agent_message），支持断点续与回溯，
   API 重启也不会丢对话。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import db
from ..config import get_config
from ..services import repository as repo
from .llm import LLMError, LLMProvider, get_provider
from .tools import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

#: 单轮对话里最多允许几轮工具调用，防止模型陷入死循环
MAX_TOOL_ROUNDS = 12

_SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system.md"
_SYSTEM_PROMPT_CACHE: str | None = None


def system_prompt() -> str:
    """读取并缓存系统提示词。"""
    global _SYSTEM_PROMPT_CACHE
    if _SYSTEM_PROMPT_CACHE is None:
        _SYSTEM_PROMPT_CACHE = _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    return _SYSTEM_PROMPT_CACHE


@dataclass
class LoopResult:
    """一次 Agent 交互的结果。"""

    reply: str = ""
    paused: bool = False                 # 是否因等待人工而挂起
    pending: dict[str, Any] | None = None  # 待确认的内容（计划卡片 / 提问）
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    error: str = ""


class AgentLoop:
    """一个会话的编排器。"""

    def __init__(self, session_id: str, provider: LLMProvider | None = None):
        self.session_id = session_id
        session = repo.get_session(session_id)
        if session is None:
            raise ValueError(f"会话不存在：{session_id}")
        self.session = session
        self.project_id = session.get("project_id") or ""
        self.provider = provider

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #

    def send(self, user_message: str) -> LoopResult:
        """用户发一句话，跑到 Agent 停下（要么说完、要么挂起等确认）。"""
        repo.append_message(self.session_id, "user", user_message)
        repo.update_session(self.session_id, state="active", pending=None)
        return self._run()

    def confirm(self, *, approved: bool = True, spec: dict | None = None,
                answer: str = "") -> LoopResult:
        """用户对挂起的请求作出回应，继续对话。

        Args:
            approved: 对「计划卡片」是否同意。**默认 True**——因为对
                `ask_human` 类挂起来说「批准」这个概念不适用，调用方只需给 answer。
                计划卡片场景前端会显式传 approved。
            spec: 用户编辑后的 spec（前端允许改提示词/阈值/张数）
            answer: 对 ask_human 的回答
        """
        # 重新读一次会话：挂起状态是在 `_run()` 里写进库的，
        # 而 self.session 是构造时（可能是好几轮之前）读的快照。
        # 缓存这份状态会让「复用同一个 loop 实例」静默读到空的 pending，
        # 进而不认识待确认的动作。每次都从库里取最省心。
        self.session = repo.get_session(self.session_id) or self.session
        pending = self.session.get("pending_json") or {}
        action = pending.get("action")
        # 容错：万一某个工具忘了带 action，但有 awaiting_human 标记，
        # 就按提问处理——总比把用户的回答丢掉、回一句「未知动作」要好。
        if not action and pending.get("awaiting_human"):
            action = "ask_human"

        if action == "create_task":
            result = self._resolve_create_task(approved, spec or pending.get("spec") or {})
        elif action == "ask_human":
            result = {"ok": True, "answer": answer or ("用户未作答" if not answer else answer)}
        else:
            result = {"ok": False, "error": f"未知的待确认动作：{action!r}"}

        # 把工具结果补回去：模型需要一个 tool 角色消息来闭合那次 tool_call
        call_id = pending.get("tool_call_id", "")
        repo.append_message(self.session_id, "tool",
                            content=json.dumps(result, ensure_ascii=False),
                            tool_call_id=call_id, name=action or "confirm")
        repo.update_session(self.session_id, state="active", pending=None)
        return self._run()

    # ------------------------------------------------------------------ #
    # 核心循环
    # ------------------------------------------------------------------ #

    def _run(self) -> LoopResult:
        provider = self.provider or get_provider()
        ctx = ToolContext(
            project_id=self.project_id,
            session_id=self.session_id,
            draft_spec=self.session.get("spec_json") or {},
        )
        registry = ToolRegistry(ctx)
        tools = registry.schemas()

        out = LoopResult()
        messages = self._build_messages()
        # 记住最近一次探测生成的拼图。它只存在于工具结果里（给模型的是数字、
        # 给人看的是拼图），而确认卡片必须把它带出去——「让人扫一眼拼图判断
        # 提示词对不对」正是这套设计里模型看不见图时的补偿机制。
        probe_sheet: str | None = None
        probe_stats: dict[str, Any] | None = None

        for round_index in range(MAX_TOOL_ROUNDS):
            try:
                resp = provider.chat(messages, tools=tools)
            except LLMError as exc:
                out.error = str(exc)
                out.reply = f"（模型调用失败：{exc}）"
                logger.warning("会话 %s 模型调用失败：%s", self.session_id, exc)
                break

            out.usage = _merge_usage(out.usage, resp.usage)

            # 记录 assistant 消息（含工具调用），保证下次能原样重放
            repo.append_message(
                self.session_id, "assistant", content=resp.content,
                tool_calls=[{
                    "id": tc.id, "type": "function",
                    "function": {"name": tc.name,
                                 "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                } for tc in resp.tool_calls],
                usage=resp.usage,
            )
            messages.append(resp.to_message())

            if not resp.has_tool_calls:
                out.reply = resp.content
                break

            # 顺序执行工具（不假设模型支持并行工具调用，顺序最稳）
            paused = False
            for tc in resp.tool_calls:
                result = registry.execute(tc.name, tc.arguments)
                out.tool_trace.append({"tool": tc.name, "arguments": tc.arguments,
                                       "result_ok": result.get("ok", True)})

                # 探测结果里带拼图/统计，留给确认卡片展示给人看
                if isinstance(result, dict) and result.get("contact_sheet_url"):
                    probe_sheet = str(result["contact_sheet_url"])
                    probe_stats = result

                # 工具要求人工介入 → 落库 + 挂起
                if result.get("needs_confirmation") or result.get("awaiting_human"):
                    # 探测和建任务常常不在同一轮：Agent 探完先问用户「框对不对」，
                    # 用户下一条消息才触发 create_task。此时本轮局部变量是空的，
                    # 要从已落库的工具消息里找回最近一次探测，否则确认卡片没有拼图。
                    sheet_url, sheet_stats = probe_sheet, probe_stats
                    if sheet_url is None or sheet_stats is None:
                        spec = result.get("spec") or {}
                        want_prompt = str(
                            (spec.get("method") or {}).get("prompt") or ""
                        )
                        found_url, found_stats = self._latest_probe(want_prompt)
                        if sheet_url is None:
                            sheet_url = found_url
                        if sheet_stats is None:
                            sheet_stats = found_stats
                    pending = {
                        **result,
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        # 让确认卡片能显示探测拼图与统计（模型看不到，人能看到）
                        "probe_sheet_url": sheet_url,
                        "probe_stats": sheet_stats,
                    }
                    repo.update_session(
                        self.session_id, state="awaiting_confirm", pending=pending
                    )
                    out.paused = True
                    out.pending = pending
                    out.reply = resp.content or ""
                    db.emit_event("agent_paused", pending, session_id=self.session_id)
                    paused = True
                    break

                repo.append_message(
                    self.session_id, "tool",
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=tc.id, name=tc.name,
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })
                db.emit_event("agent_tool", {"tool": tc.name, "ok": result.get("ok", True)},
                              session_id=self.session_id)

            if paused:
                break
        else:
            out.reply = "（工具调用轮次已达上限，先停下来。请把需求拆得更具体一些。）"

        if not out.reply:
            out.reply = out.error or "（没有产生回复）"
        repo.update_session(self.session_id, state=(
            "awaiting_confirm" if out.paused else "active"
        ))
        db.emit_event("agent_message", {"reply": out.reply, "paused": out.paused},
                      session_id=self.session_id)
        return out

    # ------------------------------------------------------------------ #
    # 确认后的执行
    # ------------------------------------------------------------------ #

    def _resolve_create_task(self, approved: bool, spec: dict) -> dict[str, Any]:
        """用户点了确认（或拒绝）之后，真正建任务。"""
        if not approved:
            return {"ok": True, "cancelled": True,
                    "note": "用户取消了这次标注任务。可以询问他想调整什么。"}

        from ..schemas import TaskSpec
        from ..services import tasks as task_service

        try:
            validated = TaskSpec.model_validate({**spec, "project_id": self.project_id})
            task = task_service.create_annotation_task(
                self.project_id, validated, name="Agent 创建的任务"
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("确认后建任务失败")
            return {"ok": False, "error": f"创建任务失败：{exc}"}

        # 记住已确认的 spec，后续工具（导出等）要用到
        repo.update_session(self.session_id, spec=spec, task_id=task["id"])
        db.emit_event("task_created", {"task_id": task["id"], "total": task["total"]},
                      task_id=task["id"], session_id=self.session_id)

        return {
            "ok": True,
            "task_id": task["id"],
            "total": task["total"],
            "note": "任务已创建，worker 会自动认领执行。用 get_task_status 查看进度。",
        }

    # ------------------------------------------------------------------ #
    # 消息组装
    # ------------------------------------------------------------------ #

    def _latest_probe(self, prompt: str = "") -> tuple[str | None, dict[str, Any] | None]:
        """从已落库的工具消息里找回最近一次探测结果。

        `probe_sheet` / `probe_stats` 只是 `_run()` 的局部变量，只在
        「探测 + create_task 同一轮」时有值。而 Agent 更常见的流程是：先探测，
        再用文字问用户「框对不对」，用户下一条消息才触发建任务——这时本轮
        变量为空，确认卡片就丢了拼图。工具消息本来就落库了，直接按时间倒序
        找最近一次 probe_prompt 即可。

        `prompt` 非空时只认同一个提示词的探测，避免会话中途换目标后把旧拼图
        贴到新计划上；找不到匹配的就返回空，让卡片保持无图也不误导。
        """
        rows = db.query_all(
            "SELECT content FROM agent_message "
            "WHERE session_id = ? AND role = 'tool' AND name = 'probe_prompt' "
            "ORDER BY id DESC LIMIT 20",
            (self.session_id,),
        )
        for row in rows:
            try:
                payload = json.loads(row["content"] or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            url = payload.get("contact_sheet_url")
            if not (isinstance(url, str) and url):
                continue
            if prompt and str(payload.get("prompt") or "") != prompt:
                continue
            return url, payload
        return None, None

    def _build_messages(self) -> list[dict[str, Any]]:
        """把库里的对话还原成 OpenAI 兼容消息。

        顺序固定：系统提示词在最前（**必须稳定**，这是 DeepSeek 上下文缓存命中的前提），
        之后才是历史消息。系统提示词里绝不能塞时间戳、随机 id、未排序的 JSON。
        """
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_with_context()}
        ]
        for m in repo.list_messages(self.session_id, limit=200):
            role = m["role"]
            if role == "user":
                messages.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m["content"] or ""}
                if m.get("tool_calls_json"):
                    msg["tool_calls"] = m["tool_calls_json"]
                messages.append(msg)
            elif role == "tool":
                messages.append({
                    "role": "tool",
                    "tool_call_id": m.get("tool_call_id", ""),
                    "content": m["content"],
                })
        return messages

    def _system_with_context(self) -> str:
        """系统提示词 + 项目上下文。

        上下文放在系统提示词的**末尾**：它对同一个会话是常量，所以前缀依然稳定；
        但把项目状态（已索引多少张、有哪些类别）告诉模型，能显著减少无谓的探查调用。
        """
        parts = [system_prompt()]
        try:
            project = repo.get_project(self.project_id) if self.project_id else None
            if project:
                counts = repo.image_status_counts(self.project_id)
                classes = repo.list_classes(self.project_id)
                ctx_lines = [
                    "",
                    "# 当前项目",
                    f"- 项目名：{project['name']}",
                    f"- 图片目录：{project.get('root_dir') or '（未设置，可让用户指定）'}",
                    f"- 已索引图片：{sum(counts.values())} 张（{counts}）",
                    "- 已有类别：" + (
                        "、".join(f"{c['name']}({c.get('name_en') or ''})" for c in classes)
                        if classes else "（无）"
                    ),
                ]
                parts.append("\n".join(ctx_lines))
        except Exception as exc:  # noqa: BLE001 - 上下文取不到不该让对话失败
            logger.debug("组装项目上下文失败：%s", exc)
        return "\n".join(parts)


def _merge_usage(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = out.get(k, 0) + int(v or 0)
    return out


def create_session(project_id: str, title: str = "") -> dict[str, Any]:
    return repo.create_session(project_id=project_id, title=title or "新对话")
