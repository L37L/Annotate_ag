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

import contextlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import db
from ..config import get_config
from ..services import repository as repo
from ..services import session_summary
from ..services.memory import (
    BaseMemory,
    MemoryItem,
    format_memory_context,
    get_memory_if_ready,
    memory_user_id,
)
from .context import fit_context
from .llm import LLMError, LLMProvider, get_provider
from .tools import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

#: 单轮对话里最多允许几轮工具调用，防止模型陷入死循环
MAX_TOOL_ROUNDS = 12

#: 翻页类只读工具的同一查询（忽略 offset/limit）最多执行次数。
#: 超过说明模型在翻页枚举，而单页可能几十 KB，继续下去只会空转并耗尽预算。
MAX_PAGINATION_CALLS = 3
_PAGINATION_TOOLS = {"list_annotations", "list_zero_detection_images"}

#: 自动模式下可以自动批准并执行的内部动作（外部边界动作永远不在此列）。
AUTO_APPROVE_ACTIONS = frozenset({
    "create_task",
    "delete_annotations",
    "delete_tracks",
    "start_training",
    "select_model",
    "rollback_model",
    "set_model_automation",
})

#: 自动模式仍必须由用户确认的外部边界动作（导出写盘、导入/外部文件读写等）。
EXTERNAL_CONFIRM_ACTIONS = frozenset({"export_dataset"})

#: 自动模式下注入系统提示词末尾的上下文块（静态提示词保持稳定，方便前缀缓存）。
_AUTO_MODE_CONTEXT = """
# 当前运行模式：自动模式

本轮会话由用户开启了自动模式。以下规则优先于前面要求“等待用户确认”的说明：

- 系统会自动批准并执行项目内部动作（建任务、软删除标注/轨道、训练、模型切换/回滚、
  自动化设置等），**不要**停下来等用户点确认卡片，也不要在回复里要求用户再确认内部动作。
- 自动模式不能调用 `ask_human` 向用户提问；请基于用户指令、项目状态和探测结果自行选择
  合理默认值并继续。确实无法继续时，直接结束并说明原因。
- 在调用 `create_task` 等昂贵动作前，先用一段简洁文字给出计划（类别、阈值、范围、是否分块），
  随即调用工具执行。
- 用户已给出类别和范围时，探测完成后直接调用 `create_task`：未指定分批范围就不传
  `limit`/`offset`/`tail`（即全量），**禁止**只输出文字询问“是否建立全量标注任务”“是否开始/
  继续/请确认”而结束本轮；系统会自动批准创建并等待后台完成。类别不明确或阈值有多档时也由你
  自行采用合理默认值/推荐值继续，不要向用户提问。
- 建任务或提交训练后，系统会自动等待后台完成并在完成后发来系统通知；**不要**自己反复轮询
  `get_task_status` / `get_training_status`。
- 收到标注任务完成通知后，先检查状态与结果：任务成功完成（或部分失败但已有可用结果且符合需求）
  时调用 `export_dataset` 生成导出确认卡片；任务失败/取消（尤其是所有作业都失败、`all_failed=true`）
  时禁止调用 `export_dataset`，也不要只输出正常流程的结果卡片或笼统说失败：必须根据
  `error`/`failure_reasons`/`job_errors` 分析最可能的原因，并给出具体可执行的排查、修复和重试建议。
  导出属于外部边界，仍会挂起等待用户点击确认；在用户确认前不得声称已经导出，也不要重复生成导出卡片。
- 若用户要求「微调模型后重新标注」：先检查训练条件并调用 `start_training`；收到**训练完成**
  通知后先用 `get_training_status`/`get_model_state` 检查各类别闸门与当前模型绑定（需要切换时
  可调用 `select_model`，系统会自动批准），再按用户要求的范围为重新标注调用
  `probe_prompt`（如有需要）和 `create_task`；等重新标注任务完成通知后再生成导出确认卡片。
  **不要在训练刚结束时直接导出旧标注，也不要跳过重新标注。**
- 任务或训练失败/部分失败时如实汇报，并优先分析失败原因（结合 error/failure_reasons/job_errors/日志线索）
  给出下一步建议；不要重复创建相同的任务或训练。
"""

_AUTO_NOTICE_PREFIX = "【系统通知】"

#: 自动模式下模型以纯文字反问确认时，最多自动纠偏继续几次（防止坏循环）。
MAX_AUTO_NUDGES = 2
_AUTO_CONFIRM_PATTERNS = (
    "请确认", "确认一下", "请回复", "等你确认", "等您确认", "等待确认",
    "是否确认", "是否建立", "要不要建立", "是否创建", "要不要创建", "是否新建", "要不要新建",
    "是否开始", "要不要开始", "是否启动", "要不要启动", "是否提交", "要不要提交",
    "是否执行", "要不要执行", "是否运行", "要不要运行", "是否导出", "要不要导出",
    "是否删除", "要不要删除", "是否切换", "要不要切换", "是否回滚", "要不要回滚",
    "确定建立", "确定创建", "确定开始", "确认建立", "确认创建", "确认开始",
    "需要我建", "要我建", "需要我创建", "要我创建",
)


def _auto_confirmation_question(text: str) -> bool:
    """识别模型「是否建立全量标注任务？」这类纯文字反问。

    自动模式下这种回复不会触发 needs_confirmation 工具的自动批准，只会让会话
    停在 active 等用户回话；因此需要识别出来并自动追加提示让模型继续。
    """
    t = str(text or "").strip()
    if not t or len(t) > 1200:
        return False
    if any(pattern in t for pattern in _AUTO_CONFIRM_PATTERNS):
        return True
    if any(p in t for p in (
        "要不要我", "需要我帮", "要我帮", "是否需要", "是否要",
        "需不需要", "能不能", "能否开始", "能否创建",
    )):
        return any(v in t for v in (
            "建立", "创建", "新建", "开始", "启动", "执行", "运行",
            "提交", "导出", "删除", "切换", "回滚",
        ))
    return False


def _system_notice_message(content: str) -> dict[str, Any]:
    """把持久化的 system 通知转成模型可接受的 user 消息（兼容本地模板）。"""
    text = str(content or "")
    if not text.startswith(_AUTO_NOTICE_PREFIX):
        text = _AUTO_NOTICE_PREFIX + text
    return {"role": "user", "content": text}


def _pagination_signature(name: str, arguments: dict[str, Any] | None) -> str:
    payload = {
        k: v for k, v in (arguments or {}).items()
        if k not in {"offset", "limit"} and v not in (None, "", [])
    }
    try:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        raw = str(payload)
    return f"{name}:{raw}"

_SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system.md"
_SYSTEM_PROMPT_CACHE: str | None = None

# 会话取消信号。API 是单进程，内存事件足够；worker/工具会在轮次之间和
# 探测循环里检查它。LLM 调用本身通常无法中断，只能等它返回。
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_CANCEL_LOCK = threading.Lock()


def _cancel_event(session_id: str) -> threading.Event:
    with _CANCEL_LOCK:
        ev = _CANCEL_EVENTS.get(session_id)
        if ev is None:
            ev = threading.Event()
            _CANCEL_EVENTS[session_id] = ev
        return ev


class AgentBusy(RuntimeError):
    """同一会话已有 Agent 循环在跑。"""


#: 每个会话一把非阻塞锁。一轮 Agent 可能跑几十秒，期间用户可能重复点发送/
#: 确认；两个循环同时写同一份消息历史会交错出非法上下文。API 是单进程，
#: 进程内锁足够；多进程部署需要换成数据库租约。
_SESSION_LOCKS: dict[str, threading.Lock] = {}
_SESSION_LOCKS_GUARD = threading.Lock()


def _session_lock(session_id: str) -> threading.Lock:
    with _SESSION_LOCKS_GUARD:
        lock = _SESSION_LOCKS.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _SESSION_LOCKS[session_id] = lock
        return lock


@contextlib.contextmanager
def session_guard(session_id: str):
    """同一会话同一时刻只允许一个 Agent 循环。

    非阻塞：正在跑的时候直接让调用方回 409，而不是排队——用户看到
    “正在执行”比请求卡住几十秒更清楚。
    """
    lock = _session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise AgentBusy("这一轮还在执行中，请稍候再试。")
    try:
        yield
    finally:
        lock.release()


def acquire_session_guard(session_id: str) -> threading.Lock:
    """非阻塞取得会话锁并返回锁对象；调用方负责 finally release()。

    给 SSE 流式端点使用：必须在返回 StreamingResponse 之前拿到锁，
    这样同一会话正在执行时能直接返回 HTTP 409，而不是先开一条流再报错。
    """
    lock = _session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise AgentBusy("这一轮还在执行中，请稍候再试。")
    return lock


def request_cancel(session_id: str) -> None:
    _cancel_event(session_id).set()


def clear_cancel(session_id: str) -> None:
    with _CANCEL_LOCK:
        ev = _CANCEL_EVENTS.get(session_id)
    if ev is not None:
        ev.clear()


def system_prompt() -> str:
    """读取并缓存系统提示词。"""
    global _SYSTEM_PROMPT_CACHE
    if _SYSTEM_PROMPT_CACHE is None:
        _SYSTEM_PROMPT_CACHE = _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    return _SYSTEM_PROMPT_CACHE


_VIDEO_SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "video.md"
_VIDEO_SYSTEM_PROMPT_CACHE: str | None = None


def video_system_prompt() -> str:
    """读取并缓存视频项目系统提示词。"""
    global _VIDEO_SYSTEM_PROMPT_CACHE
    if _VIDEO_SYSTEM_PROMPT_CACHE is None:
        _VIDEO_SYSTEM_PROMPT_CACHE = _VIDEO_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    return _VIDEO_SYSTEM_PROMPT_CACHE


@dataclass
class LoopResult:
    """一次 Agent 交互的结果。"""

    reply: str = ""
    paused: bool = False                 # 是否因等待人工而挂起
    pending: dict[str, Any] | None = None  # 待确认的内容（计划卡片 / 提问）
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    error: str = ""
    # 预算耗尽时的原因：tokens / tool_calls / seconds；正常结束为空
    stop_reason: str = ""
    # 自动模式进入后台等待时的目标（task/training）；否则为 None
    auto_wait: dict[str, Any] | None = None


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    """兼容 sqlite3.Row（没有 .get）与测试里的 dict。"""
    try:
        value = row[key]
    except (KeyError, IndexError, TypeError):
        return default
    return value if value is not None else default


class ConfirmConflict(RuntimeError):
    """确认卡片已经被处理过，或另一个请求正在处理它。

    API 层把它翻译成 409：前端收到后应刷新会话，而不是重复执行。
    """


class AgentLoop:
    """一个会话的编排器。"""

    def __init__(self, session_id: str, provider: LLMProvider | None = None,
                 memory: BaseMemory | None = None,
                 on_event=None):
        self.session_id = session_id
        # 流式事件回调（SSE 端点注入）；同步端点不传，行为与以前一致
        self.on_event = on_event
        session = repo.get_session(session_id)
        if session is None:
            raise ValueError(f"会话不存在：{session_id}")
        self.session = session
        self.project_id = session.get("project_id") or ""
        self.provider = provider
        # 长期记忆后端（Mem0）。注入式便于测试；默认走进程单例。
        self.memory = memory
        self._memory_hits: list[MemoryItem] = []

    def _emit(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        """向流式订阅者发事件；任何回调异常都不能影响 Agent 主流程。"""
        if self.on_event is None:
            return
        try:
            self.on_event(kind, payload or {})
        except Exception:  # noqa: BLE001
            logger.debug("Agent 事件回调异常（忽略）", exc_info=True)

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #

    def send(self, user_message: str) -> LoopResult:
        """用户发一句话，跑到 Agent 停下（要么说完、要么挂起等确认）。"""
        repo.append_message(self.session_id, "user", user_message)
        repo.update_session(self.session_id, state="active", pending=None, auto_wait=None)
        clear_cancel(self.session_id)
        # 先召回长期记忆再跑：它会被拼进系统提示词
        self._memory_hits = self._recall(user_message)
        result = self._run()
        self._remember(user_message, result.reply, error=result.error)
        # 旧消息异步压缩，不阻塞回复；失败也只是下轮再试。
        session_summary.maybe_schedule(self.session_id)
        return result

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
        # 原子地取走 pending：确认请求可能超时重试、也可能被并发提交。
        # 只有第一个请求能拿到内容，后面的直接拒绝——否则「确认建任务」
        # 并发两次会建出两个任务。状态清空也在这一步完成，等真正执行
        # 有副作用的动作时，会话已经不在 awaiting_confirm 了。
        pending = repo.claim_pending(self.session_id)
        if pending is None:
            self.session = repo.get_session(self.session_id) or self.session
            raise ConfirmConflict(
                "这次确认已经处理过，或正在另一处处理中。请刷新会话查看最新状态。"
            )
        self.session = repo.get_session(self.session_id) or self.session
        action = pending.get("action")
        # 容错：万一某个工具忘了带 action，但有 awaiting_human 标记，
        # 就按提问处理——总比把用户的回答丢掉、回一句「未知动作」要好。
        if not action and pending.get("awaiting_human"):
            action = "ask_human"

        feedback = (answer or "").strip()

        # 确认卡片上的「其他」：用户没有点确认，而是补充了自己的意见。
        # 这不能当成批准执行（否则会在用户想改参数时直接建任务/删除），
        # 把意见回灌给模型，让它调整方案后重新出卡片。
        if feedback and action != "ask_human":
            result = {
                "ok": True,
                "cancelled": True,
                "user_feedback": feedback,
                "note": (
                    "用户没有确认这个动作，而是提出了补充意见。"
                    "请按意见调整方案（必要时重新 probe 或重新查看模型状态）；"
                    "如果要建任务、删除标注、导出或修改模型/训练，必须重新生成确认卡片，"
                    "不要声称已经执行。"
                ),
            }
            # 卡片上改过的提示词/阈值/张数也一并交给模型，避免用户改完再放弃。
            if spec:
                result["user_spec"] = spec
        else:
            result = self._execute_pending(
                pending, approved=approved, spec=spec, answer=answer,
            )

        # 把工具结果补回去：模型需要一个 tool 角色消息来闭合那次 tool_call
        call_id = pending.get("tool_call_id", "")
        repo.append_message(self.session_id, "tool",
                            content=json.dumps(result, ensure_ascii=False),
                            tool_call_id=call_id, name=action or "confirm")
        # 自由回答/意见也在界面上显示成用户消息，刷新后不会丢；
        # 放在 tool 消息之后，保持 OpenAI 工具调用链完整。
        if feedback:
            repo.append_message(self.session_id, "user", feedback)
        repo.update_session(self.session_id, state="active", pending=None, auto_wait=None)
        clear_cancel(self.session_id)

        # 确认/回答也是一次用户输入，同样参与记忆召回与写入
        if answer:
            memory_query = answer
        elif approved:
            memory_query = self._confirm_memory_text(pending, spec)
        else:
            memory_query = "用户拒绝了这次标注计划"
        self._memory_hits = self._recall(memory_query)
        result = self._run()
        self._remember(memory_query, result.reply, error=result.error)
        session_summary.maybe_schedule(self.session_id)
        return result

    def _execute_pending(self, pending: dict[str, Any], *, approved: bool = True,
                         spec: dict | None = None, answer: str = "") -> dict[str, Any]:
        """执行一次待确认动作的分派（人工确认与自动模式共用）。"""
        action = pending.get("action")
        if not action and pending.get("awaiting_human"):
            action = "ask_human"
        eff_spec = spec if spec is not None else {}
        if action == "create_task":
            return self._resolve_create_task(
                approved, eff_spec or pending.get("spec") or {}, pending,
            )
        if action == "delete_annotations":
            return self._resolve_delete_annotations(approved, pending)
        if action == "delete_tracks":
            return self._resolve_delete_tracks(approved, pending)
        if action == "export_dataset":
            return self._resolve_export_dataset(approved, eff_spec, pending)
        if action == "start_training":
            return self._resolve_start_training(approved, pending)
        if action == "select_model":
            return self._resolve_select_model(approved, pending)
        if action == "rollback_model":
            return self._resolve_rollback_model(approved, pending)
        if action == "set_model_automation":
            return self._resolve_set_model_automation(approved, pending)
        if action == "ask_human":
            return {"ok": True, "answer": answer or "用户未作答"}
        return {"ok": False, "error": f"未知的待确认动作：{action!r}"}

    @staticmethod
    def _auto_wait_from_result(action: str,
                               result: dict[str, Any]) -> dict[str, Any] | None:
        """自动模式执行工具后若产生异步任务/训练，返回等待目标。"""
        if not isinstance(result, dict) or not result.get("ok"):
            return None
        if action == "create_task":
            task_id = str(result.get("task_id") or "").strip()
            if task_id:
                return {
                    "kind": "task", "id": task_id, "action": action,
                    "task_id": task_id, "created_at": db.now(),
                }
        if action == "start_training":
            run_id = result.get("run_id")
            if result.get("created") and run_id is not None:
                try:
                    rid = int(run_id)
                except (TypeError, ValueError):
                    rid = None
                if rid is not None:
                    return {
                        "kind": "training", "id": rid, "action": action,
                        "run_id": rid, "created_at": db.now(),
                    }
        return None

    @staticmethod
    def _auto_receipt_text(action: str, card: dict[str, Any],
                           result: dict[str, Any]) -> str:
        """生成用户可见/模型可见的自动执行回执摘要。"""
        labels = {
            "create_task": "创建标注任务",
            "delete_annotations": "删除标注",
            "delete_tracks": "删除视频轨道",
            "start_training": "提交模型训练",
            "select_model": "切换模型",
            "rollback_model": "回滚模型",
            "set_model_automation": "修改模型自动化设置",
        }
        label = labels.get(action, action or "内部动作")
        details: list[str] = []
        spec = (card or {}).get("spec") or {}
        if action == "create_task":
            classes = spec.get("classes") or []
            names = [
                str(c.get("name") or "").strip()
                for c in classes
                if isinstance(c, dict) and str(c.get("name") or "").strip()
            ]
            if not names:
                prompt = str((spec.get("method") or {}).get("prompt") or "").strip()
                if prompt:
                    names = [prompt]
            if names:
                details.append("类别：" + "、".join(names))
            preview = (card or {}).get("preview") or {}
            count = preview.get("image_count")
            if count is None:
                count = preview.get("video_count")
            if count is not None:
                details.append(f"范围：{count}")
            if result.get("total") is not None:
                details.append(f"作业数：{result.get('total')}")
            if result.get("task_id"):
                details.append(f"task_id={result.get('task_id')}")
        elif action == "delete_annotations":
            ids = result.get("annotation_ids") or card.get("annotation_ids") or []
            details.append(f"已删除 {result.get('deleted', len(ids))} 条")
        elif action == "delete_tracks":
            ids = result.get("track_ids") or card.get("track_ids") or []
            details.append(f"已删除 {result.get('deleted', len(ids))} 条")
        elif action == "start_training" and result.get("run_id") is not None:
            details.append(f"run_id={result.get('run_id')}")
        elif action in ("select_model", "rollback_model") and result.get("model_id"):
            details.append(f"模型={result.get('model_id')}")
        if result.get("ok"):
            outcome = "已自动批准并执行"
            note = str(result.get("note") or "").strip()
            if note and action == "create_task":
                outcome = "已自动批准并创建任务"
        else:
            outcome = "执行失败：" + str(result.get("error") or "未知错误")
        text = f"自动模式已自动执行「{label}」"
        if details:
            text += "（" + "；".join(details) + "）"
        return f"{text}：{outcome}。"

    def continue_auto(self, notification: str = "", *, source: str = "auto") -> LoopResult:
        """自动模式收到后台任务完成通知后继续执行（调用方需持有会话锁）。"""
        text = str(notification or "").strip()
        if text:
            repo.append_message(self.session_id, "system", content=text, name=source)
        repo.update_session(self.session_id, state="auto_running",
                            pending=None, auto_wait=None)
        # 不强制清除取消信号：若用户在等待期间点了停止，_run 会立即看到并停下
        self.session = repo.get_session(self.session_id) or self.session
        self._memory_hits = []
        result = self._run()
        session_summary.maybe_schedule(self.session_id)
        return result

    @staticmethod
    def _confirm_memory_text(pending: dict, spec: dict | None) -> str:
        action = pending.get("action")
        if action == "delete_annotations":
            ids = pending.get("annotation_ids") or []
            return f"用户确认删除 {len(ids)} 条标注：{ids[:20]}"
        if action == "export_dataset":
            effective = spec or pending.get("spec") or {}
            try:
                text = json.dumps(effective, ensure_ascii=False)
            except (TypeError, ValueError):
                text = str(effective)
            return f"用户确认导出数据集：{text[:800]}"
        if action == "start_training":
            tr = pending.get("training") or {}
            unit = str(tr.get("confirmed_unit") or "张")
            count = tr.get("confirmed_frames", tr.get("confirmed_images"))
            return (f"用户确认提交项目模型训练：覆盖类别 {tr.get('covered_classes')}，"
                    f"已确认 {count} {unit}")
        if action == "select_model":
            return f"用户确认切换模型到 {pending.get('model_id')}"
        if action == "rollback_model":
            return "用户确认将项目模型回滚到基座"
        if action == "set_model_automation":
            changes = (pending.get("automation") or {}).get("changes") or []
            return f"用户确认调整模型自动化：{changes}"
        if pending.get("comparison"):
            comp = pending["comparison"]
            return (
                "用户确认了标签对比任务："
                f"导入批次 {comp.get('import_id')}，类别 {comp.get('class_ids')}"
            )
        effective = spec or pending.get("spec") or {}
        try:
            text = json.dumps(effective, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(effective)
        return f"用户确认了标注计划：{text[:800]}"

    # ------------------------------------------------------------------ #
    # 长期记忆（Mem0）
    # ------------------------------------------------------------------ #

    @property
    def _memory_user_id(self) -> str:
        return memory_user_id(self.project_id)

    def _memory_backend(self) -> BaseMemory | None:
        """只取已经初始化好的记忆后端；预热未完成时返回 None。

        以前这里直接 ``get_memory()``，会在首次消息上阻塞 ~30 秒等 Mem0
        加载 embedding——这是「第一次 Agent 会话特别慢」的隐藏原因之一。
        """
        if self.memory is None:
            self.memory = get_memory_if_ready()
        return self.memory

    def _recall(self, query: str) -> list[MemoryItem]:
        """按当前输入召回长期记忆。失败一律降级为空，不影响主流程。"""
        if not query or not query.strip():
            return []
        try:
            memory = self._memory_backend()
            if memory is None or not memory.available:
                return []
            limit = int(get_config().get("memory.top_k", 5))
            return memory.search(query, user_id=self._memory_user_id, limit=limit)
        except Exception:  # noqa: BLE001
            logger.warning("长期记忆召回失败（忽略）", exc_info=True)
            return []

    def _remember(self, user_text: str, assistant_text: str, *,
                  error: str = "") -> None:
        """把本轮对话写入 Mem0（默认后台线程，不拖慢回复）。

        模型调用失败的那一轮不写记忆：错误文案不是可复用的事实，
        写进去只会污染后续召回。
        """
        if error:
            return
        if not user_text.strip() or not assistant_text.strip():
            return
        if assistant_text.startswith(("（没有产生回复）", "（模型调用失败：")):
            return
        try:
            memory = self._memory_backend()
            if memory is None or not memory.available:
                return
        except Exception:  # noqa: BLE001
            return

        messages = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        metadata = {
            "project_id": self.project_id,
            "session_id": self.session_id,
        }
        task_id = (self.session or {}).get("task_id")
        if task_id:
            metadata["task_id"] = task_id
        infer = bool(get_config().get("memory.infer", True))
        user_id = self._memory_user_id

        def work() -> None:
            try:
                memory.add(messages, user_id=user_id, metadata=metadata, infer=infer)
            except Exception:  # noqa: BLE001
                logger.warning("长期记忆写入失败（忽略）", exc_info=True)

        if bool(get_config().get("memory.background", True)):
            threading.Thread(
                target=work, name=f"mem0-add-{self.session_id}", daemon=True,
            ).start()
        else:
            work()

    # ------------------------------------------------------------------ #
    # 核心循环
    # ------------------------------------------------------------------ #

    def _run(self) -> LoopResult:
        provider = self.provider or get_provider()
        cancel = _cancel_event(self.session_id)
        self.session = repo.get_session(self.session_id) or self.session
        session_mode = str(self.session.get("mode") or "manual").strip().lower()
        ctx = ToolContext(
            project_id=self.project_id,
            session_id=self.session_id,
            draft_spec=self.session.get("spec_json") or {},
            cancel_event=cancel,
            session_mode=session_mode,
        )
        # 探测与建任务常常不在同一轮；从已落库的工具消息恢复 probe 统计，
        # 否则 create_task 拿不到复核校准值（校准必须来自本任务的 probe）。
        self._restore_probe_cache(ctx)
        registry = ToolRegistry(ctx)
        tools = registry.schemas()

        out = LoopResult()
        messages = self._build_messages()
        max_tokens, max_tool_calls, max_seconds = _budget_limits()
        started = time.monotonic()
        tool_calls_used = 0
        pagination_counts: dict[str, int] = {}
        # 记住最近一次探测生成的拼图。它只存在于工具结果里（给模型的是数字、
        # 给人看的是拼图），而确认卡片必须把它带出去——「让人扫一眼拼图判断
        # 提示词对不对」正是这套设计里模型看不见图时的补偿机制。
        probe_sheet: str | None = None
        probe_stats: dict[str, Any] | None = None
        # 最终回复是否已经作为 assistant 消息落库。正常无工具回复会先落库；
        # 预算/失败/中断产生的收尾文案必须在循环结束后补写，否则前端刷新
        # 会话时只能看到一串工具结果，看不到 Agent 的反馈。
        final_reply_persisted = False
        # 自动模式进入后台等待（任务/训练）时设置；循环结束按此更新会话状态。
        auto_wait_state = ""
        auto_wait_payload: dict[str, Any] | None = None
        auto_nudges = 0

        for round_index in range(MAX_TOOL_ROUNDS):
            if cancel.is_set():
                out.reply = "已停止。"
                break
            if max_seconds and time.monotonic() - started >= max_seconds:
                out.stop_reason = "seconds"
                out.reply = _budget_reply("墙钟时间")
                break
            # 只在上下文窗口不足时压缩；未接近窗口上限时原样发送。
            fitted, compact_info = fit_context(
                messages, tools, provider, cfg=get_config(),
            )
            if compact_info is not None:
                if compact_info["after_tokens"] < compact_info["before_tokens"]:
                    logger.info(
                        "上下文窗口不足，已压缩 session=%s tokens=%s→%s "
                        "(window=%s trigger=%s target=%s tools=%s→%s "
                        "truncated_tools=%s dropped_turns=%s)",
                        self.session_id,
                        compact_info["before_tokens"],
                        compact_info["after_tokens"],
                        compact_info["window_tokens"],
                        compact_info["trigger_tokens"],
                        compact_info["target_tokens"],
                        compact_info["compacted_tools"],
                        compact_info["truncated_tools"],
                        compact_info["dropped_turns"],
                    )
                messages = fitted
            self._emit("assistant_start", {"round": round_index})
            try:
                if self.on_event is not None and hasattr(provider, "chat_stream"):
                    resp = provider.chat_stream(
                        messages,
                        tools=tools,
                        on_delta=lambda text: self._emit("delta", {"text": text}),
                        should_stop=cancel.is_set,
                    )
                else:
                    resp = provider.chat(messages, tools=tools)
            except LLMError as exc:
                out.error = str(exc)
                out.reply = f"（模型调用失败：{exc}）"
                logger.warning("会话 %s 模型调用失败：%s", self.session_id, exc)
                break

            # 取消请求可能在模型思考/流式生成期间到达：拿到（或中止）回复后不再执行工具
            if cancel.is_set() or getattr(resp, "cancelled", False):
                out.reply = "已停止。"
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
            self._emit("assistant_done", {
                "content": resp.content,
                "tool_calls": [tc.name for tc in resp.tool_calls],
            })

            if not resp.has_tool_calls:
                # 自动模式下模型有时仍会在文字里反问「是否建立全量任务？」；
                # 纯文字反问不会触发 needs_confirmation 自动批准，会直接让会话停下。
                # 有限次数内自动追加系统提醒，让模型按自动模式直接调用工具继续。
                if (
                    session_mode == "auto"
                    and auto_nudges < MAX_AUTO_NUDGES
                    and not (max_tokens and _usage_tokens(out.usage) >= max_tokens)
                    and _auto_confirmation_question(resp.content)
                ):
                    auto_nudges += 1
                    note = (
                        "自动模式提醒：刚才的回复是在向用户询问确认，但自动模式不能停下来"
                        "等用户确认。请根据用户原始指令和已有探测结果直接继续：需要建标注任务/"
                        "训练/模型操作时立即调用对应工具（系统会自动批准并执行）；需要导出时"
                        "调用 export_dataset 生成导出确认卡片；只有确实无法继续时才说明原因并结束。"
                    )
                    repo.append_message(
                        self.session_id, "system", content=note, name="auto",
                    )
                    messages.append(_system_notice_message(note))
                    self._emit("auto_nudge", {"attempt": auto_nudges})
                    continue
                out.reply = resp.content
                final_reply_persisted = bool(resp.content)
                break

            # 模型已经给出最终回复时不受 token 预算影响；只有还要继续调工具才拦截，
            # 否则用户会看不到已经生成好的答案。
            if max_tokens and _usage_tokens(out.usage) >= max_tokens:
                _fill_unexecuted(
                    self.session_id, messages, resp.tool_calls, set(),
                    BUDGET_TOOL_ERROR["tokens"],
                )
                out.stop_reason = "tokens"
                out.reply = _budget_reply("token 用量")
                break

            # 顺序执行工具（不假设模型支持并行工具调用，顺序最稳）
            paused = False
            budget_stopped = False
            executed: set[str] = set()
            round_notices: list[str] = []
            for tc in resp.tool_calls:
                if cancel.is_set():
                    break
                if max_tool_calls and tool_calls_used >= max_tool_calls:
                    _fill_unexecuted(
                        self.session_id, messages, resp.tool_calls, executed,
                        BUDGET_TOOL_ERROR["tool_calls"],
                    )
                    out.stop_reason = "tool_calls"
                    out.reply = _budget_reply("工具调用次数")
                    budget_stopped = True
                    break
                if max_seconds and time.monotonic() - started >= max_seconds:
                    _fill_unexecuted(
                        self.session_id, messages, resp.tool_calls, executed,
                        BUDGET_TOOL_ERROR["seconds"],
                    )
                    out.stop_reason = "seconds"
                    out.reply = _budget_reply("墙钟时间")
                    budget_stopped = True
                    break
                if tc.name in _PAGINATION_TOOLS:
                    sig = _pagination_signature(tc.name, tc.arguments)
                    used = pagination_counts.get(sig, 0)
                    if used >= MAX_PAGINATION_CALLS:
                        _fill_unexecuted(
                            self.session_id, messages, resp.tool_calls, executed,
                            "同一查询翻页次数过多，该工具未执行；"
                            "重标部分图片请直接用 create_task 的 offset/tail/limit",
                        )
                        out.stop_reason = "tool_loop"
                        out.reply = (
                            "同一查询连续翻页多次，已停止本轮操作以避免空转和预算耗尽。"
                            "如果要处理部分图片（例如后一半、最后 N 张），"
                            "请直接说明范围，我会用 offset/tail 创建任务。"
                        )
                        logger.info(
                            "工具翻页循环保护触发 session=%s tool=%s used=%s sig=%s",
                            self.session_id, tc.name, used, sig,
                        )
                        budget_stopped = True
                        break
                    pagination_counts[sig] = used + 1
                self._emit("tool_start", {"tool": tc.name})
                result = registry.execute(tc.name, tc.arguments)
                tool_calls_used += 1
                executed.add(tc.id)
                out.tool_trace.append({"tool": tc.name, "arguments": tc.arguments,
                                       "result_ok": result.get("ok", True)})

                # 探测结果里带拼图/统计，留给确认卡片展示给人看
                if isinstance(result, dict) and result.get("contact_sheet_url"):
                    probe_sheet = str(result["contact_sheet_url"])
                    probe_stats = result

                # 自动模式：内部动作自动批准执行；外部边界动作仍走下面的挂起。
                if (session_mode == "auto" and isinstance(result, dict)
                        and (result.get("needs_confirmation")
                             or result.get("awaiting_human"))):
                    auto_action = str(
                        result.get("action")
                        or ("ask_human" if result.get("awaiting_human") else "")
                    )
                    if auto_action == "ask_human":
                        denied = {
                            "ok": False,
                            "auto_mode": True,
                            "error": (
                                "自动模式不能调用 ask_human 等待用户选择。"
                                "请基于已有信息和探测结果自行选择合理默认值并继续；"
                                "确实无法继续时直接结束并说明缺少的信息。"
                            ),
                            "hint": "不要再次调用 ask_human；直接给出默认方案或结束本轮。",
                        }
                        repo.append_message(
                            self.session_id, "tool",
                            content=json.dumps(denied, ensure_ascii=False),
                            tool_call_id=tc.id, name=tc.name,
                        )
                        messages.append({
                            "role": "tool", "tool_call_id": tc.id,
                            "content": json.dumps(denied, ensure_ascii=False),
                        })
                        db.emit_event(
                            "agent_tool",
                            {"tool": tc.name, "ok": False, "auto_denied": "ask_human"},
                            session_id=self.session_id,
                        )
                        self._emit("tool_result", {
                            "tool": tc.name, "ok": False, "auto_skipped": "ask_human",
                        })
                        continue
                    elif auto_action in AUTO_APPROVE_ACTIONS:
                        if cancel.is_set():
                            stopped = {
                                "ok": False,
                                "cancelled": True,
                                "error": "用户已停止本次操作，内部动作未执行",
                            }
                            repo.append_message(
                                self.session_id, "tool",
                                content=json.dumps(stopped, ensure_ascii=False),
                                tool_call_id=tc.id, name=tc.name,
                            )
                            messages.append({
                                "role": "tool", "tool_call_id": tc.id,
                                "content": json.dumps(stopped, ensure_ascii=False),
                            })
                            self._emit("tool_result", {
                                "tool": tc.name, "ok": False, "cancelled": True,
                            })
                            continue
                        card = result
                        try:
                            resolved = self._execute_pending(
                                card, approved=True, spec=card.get("spec") or {},
                            )
                        except Exception as exc:  # noqa: BLE001 - 自动动作异常应回灌给模型
                            logger.exception("自动模式执行动作失败 action=%s", auto_action)
                            resolved = {"ok": False, "error": f"自动执行失败：{exc}"}
                        if not isinstance(resolved, dict):
                            resolved = {"ok": True, "result": resolved}
                        repo.append_message(
                            self.session_id, "tool",
                            content=json.dumps(resolved, ensure_ascii=False),
                            tool_call_id=tc.id, name=tc.name,
                        )
                        messages.append({
                            "role": "tool", "tool_call_id": tc.id,
                            "content": json.dumps(resolved, ensure_ascii=False),
                        })
                        receipt = self._auto_receipt_text(auto_action, card, resolved)
                        round_notices.append(receipt)
                        db.emit_event(
                            "agent_tool",
                            {"tool": tc.name, "ok": bool(resolved.get("ok", True))},
                            session_id=self.session_id,
                        )
                        db.emit_event(
                            "agent_auto_approved",
                            {"action": auto_action, "receipt": receipt,
                             "ok": bool(resolved.get("ok", True))},
                            session_id=self.session_id,
                        )
                        self._emit("tool_result", {
                            "tool": tc.name, "ok": bool(resolved.get("ok", True)),
                            "auto_approved": True,
                        })
                        self._emit("auto_approved", {
                            "action": auto_action, "receipt": receipt,
                            "ok": bool(resolved.get("ok", True)),
                        })
                        wait = self._auto_wait_from_result(auto_action, resolved)
                        if wait is not None:
                            if cancel.is_set():
                                # 执行期间用户点了停止：后台任务已创建，但不进入
                                # 自动等待/续跑，避免停止请求被 clear_cancel 吞掉。
                                label = (
                                    "训练任务" if wait.get("kind") == "training"
                                    else "后台任务"
                                )
                                round_notices.append(
                                    f"自动模式已停止：{label}已启动并继续在后台运行，"
                                    "可在进度中查看或单独取消。"
                                )
                                break
                            auto_wait_payload = wait
                            auto_wait_state = (
                                "waiting_training" if wait.get("kind") == "training"
                                else "waiting_task"
                            )
                            out.auto_wait = wait
                            out.reply = resp.content or "自动模式：已执行，等待后台任务完成后继续。"
                            _fill_unexecuted(
                                self.session_id, messages, resp.tool_calls, executed,
                                "自动模式已进入等待状态，该工具未执行",
                            )
                            break
                        continue
                    # 其余（export_dataset/未知动作）保持原有挂起逻辑

                # 工具要求人工介入 → 落库 + 挂起
                if result.get("needs_confirmation") or result.get("awaiting_human"):
                    action = str(
                        result.get("action")
                        or ("ask_human" if result.get("awaiting_human") else "")
                    )
                    sheet_url: str | None = None
                    sheet_stats: dict[str, Any] | None = None
                    if action == "create_task" and not result.get("comparison"):
                        # 探测和建任务常常不在同一轮：Agent 探完先问用户「框对不对」，
                        # 用户下一条消息才触发 create_task。此时本轮局部变量是空的，
                        # 要从已落库的工具消息里找回匹配 prompt/tiling 的探测，否则
                        # 确认卡片没有拼图。对比任务不展示探测拼图，也不回查旧探测。
                        spec = result.get("spec") or {}
                        want_prompt = str(
                            (spec.get("method") or {}).get("prompt") or ""
                        )
                        want_tiling = bool(
                            ((spec.get("method") or {}).get("tiling") or {}).get("enabled")
                        )
                        sheet_url, sheet_stats = probe_sheet, probe_stats
                        # 同一轮里探测过别的提示词时，也不能把不匹配的拼图带进来
                        if sheet_stats is not None:
                            local_prompt = str(sheet_stats.get("prompt") or "")
                            local_tiling = (
                                bool(sheet_stats.get("tiling"))
                                if "tiling" in sheet_stats else want_tiling
                            )
                            if ((want_prompt and local_prompt != want_prompt)
                                    or local_tiling != want_tiling):
                                sheet_url, sheet_stats = None, None
                        if sheet_url is None or sheet_stats is None:
                            sheet_url, sheet_stats = self._latest_probe(
                                want_prompt, tiling=want_tiling,
                            )
                    elif action == "ask_human":
                        # 仅展示本轮刚刚探测的拼图；绝不在用户下一轮提问时回查
                        # 历史探测，避免导出格式/类别等无关问题带上旧拼图。
                        sheet_url, sheet_stats = probe_sheet, probe_stats
                    pending = {
                        **result,
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                    }
                    if sheet_url is not None or sheet_stats is not None:
                        # 让确认卡片能显示探测拼图与统计（模型看不到，人能看到）
                        pending["probe_sheet_url"] = sheet_url
                        pending["probe_stats"] = sheet_stats
                        pending["probe_context"] = (
                            "same_turn" if action == "ask_human" else "plan"
                        )
                    repo.update_session(
                        self.session_id, state="awaiting_confirm", pending=pending
                    )
                    out.paused = True
                    out.pending = pending
                    out.reply = resp.content or ""
                    db.emit_event("agent_paused", pending, session_id=self.session_id)
                    self._emit("tool_result", {
                        "tool": tc.name, "ok": bool(result.get("ok", True)),
                        "paused": True,
                    })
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
                self._emit("tool_result", {
                    "tool": tc.name, "ok": bool(result.get("ok", True)),
                })

            # 系统回执必须排在同一批 tool 结果之后，保持 OpenAI 工具调用链合法
            for notice in round_notices:
                repo.append_message(
                    self.session_id, "system", content=notice, name="auto",
                )
                messages.append(_system_notice_message(notice))

            if auto_wait_state:
                # 已进入后台等待态：工具调用链已全部闭合，等续跑器唤醒
                break

            if budget_stopped:
                # 已由上面的预算分支补齐未执行的 tool_call 并写好停止原因
                break

            if cancel.is_set() and not paused:
                # 补齐未执行的 tool_call，保证下次发给模型的历史是完整的
                _fill_unexecuted(
                    self.session_id, messages, resp.tool_calls, executed,
                    "用户已停止本次操作",
                )
                out.reply = "已停止。"
                break

            if paused:
                break
        else:
            out.reply = "（工具调用轮次已达上限，先停下来。请把需求拆得更具体一些。）"

        if not out.reply:
            out.reply = out.error or "（没有产生回复）"
        if not out.paused and not auto_wait_state and out.reply and not final_reply_persisted:
            repo.append_message(
                self.session_id, "assistant", content=out.reply,
            )
        if auto_wait_state:
            repo.update_session(
                self.session_id, state=auto_wait_state, pending=None,
                auto_wait=auto_wait_payload,
            )
            try:
                from ..services import agent_auto

                agent_auto.wake()
            except Exception:  # noqa: BLE001 - 续跑器唤醒失败由轮询兜底
                logger.debug("唤醒 Agent 自动续跑器失败（忽略）", exc_info=True)
        else:
            repo.update_session(self.session_id, state=(
                "awaiting_confirm" if out.paused else "active"
            ), auto_wait=None)
        db.emit_event("agent_message", {"reply": out.reply, "paused": out.paused,
                                        "waiting": bool(auto_wait_state)},
                      session_id=self.session_id)
        clear_cancel(self.session_id)
        return out

    # ------------------------------------------------------------------ #
    # 确认后的执行
    # ------------------------------------------------------------------ #

    def _resolve_create_task(self, approved: bool, spec: dict,
                             pending: dict[str, Any] | None = None) -> dict[str, Any]:
        """用户点了确认（或拒绝）之后，真正建任务。

        pending.comparison 非空时创建的是「导入标签 vs 新推理」对比任务；
        对用户来说流程完全一样，差异只在结果进入复核队列逐实例处理。
        """
        if not approved:
            return {"ok": True, "cancelled": True,
                    "note": "用户取消了这次任务。可以询问他想调整什么。"}

        from ..schemas import TaskSpec
        from ..services import tasks as task_service

        project = repo.get_project(self.project_id) or {}
        is_video = str(project.get("media_type") or "image") == "video"
        comparison_args = (pending or {}).get("comparison") or None
        try:
            if is_video:
                if comparison_args:
                    raise ValueError("视频项目不支持标签对比任务")
                from ..services import media as media_service
                from ..video_schemas import VideoTaskSpec

                payload = {**spec, "project_id": self.project_id}
                if not payload.get("video_ids"):
                    video = media_service.project_video(self.project_id)
                    if video is None:
                        raise ValueError("项目里还没有视频")
                    payload["video_ids"] = [int(video["id"])]
                validated_video = VideoTaskSpec.model_validate(payload)
                task = media_service.create_task_for_project(
                    self.project_id, validated_video, name="Agent 创建的任务",
                )
                task_id = task["id"]
                total = int(task.get("total") or 1)
                comparison_id = None
            else:
                validated = TaskSpec.model_validate({**spec, "project_id": self.project_id})
                if comparison_args:
                    from ..services import comparison as comparison_service

                    comp = comparison_service.create_comparison(
                        self.project_id,
                        import_id=comparison_args.get("import_id"),
                        name=str(comparison_args.get("name") or ""),
                        scope=str(comparison_args.get("scope") or "baseline"),
                        class_ids=[int(c) for c in comparison_args.get("class_ids") or []],
                        spec=validated,
                        match_iou=float(comparison_args.get("match_iou", 0.5)),
                        unchanged_iou=float(comparison_args.get("unchanged_iou", 0.8)),
                    )
                    task_id = str(comp.get("task_id") or "")
                    total = int(db.query_scalar(
                        "SELECT COUNT(*) FROM job WHERE task_id = ?", (task_id,), default=0,
                    ))
                    comparison_id = comp.get("id")
                else:
                    task = task_service.create_annotation_task(
                        self.project_id, validated, name="Agent 创建的任务"
                    )
                    task_id = task["id"]
                    total = int(task["total"])
                    comparison_id = None
        except Exception as exc:  # noqa: BLE001
            logger.exception("确认后建任务失败")
            return {"ok": False, "error": f"创建任务失败：{exc}"}

        # 记住已确认的 spec，后续工具（导出等）要用到
        repo.update_session(self.session_id, spec=spec, task_id=task_id)
        db.emit_event(
            "task_created",
            {"task_id": task_id, "total": total,
             "media_type": "video" if is_video else "image"},
            task_id=task_id, session_id=self.session_id,
        )

        if comparison_id:
            return {
                "ok": True,
                "task_id": task_id,
                "comparison_id": comparison_id,
                "total": total,
                "note": "对比任务已创建，worker 会自动认领。结果只写候选，不覆盖原标注；"
                        "跑完后请让用户打开**复核队列**逐实例处理差异。"
                        "没有独立的“对比复核”入口。",
            }
        if is_video:
            return {
                "ok": True,
                "media_type": "video",
                "task_id": task_id,
                "total": total,
                "note": "视频任务已创建，视频 worker 会自动认领执行。"
                        "用 get_task_status 查看进度；跑完后可汇报轨道/帧统计或清理轨道。",
            }
        return {
            "ok": True,
            "task_id": task_id,
            "total": total,
            "note": "任务已创建，worker 会自动认领执行。用 get_task_status 查看进度。",
        }

    def _resolve_export_dataset(self, approved: bool, spec: dict,
                                pending: dict[str, Any]) -> dict[str, Any]:
        """用户确认导出卡片后，复用导出 API 的共享核心执行导出。"""
        if not approved:
            return {"ok": True, "cancelled": True, "exported": False,
                    "note": "用户取消了这次导出。不要声称已经导出。"}
        project = repo.get_project(self.project_id) or {}
        if str(project.get("media_type") or "image") == "video":
            return self._resolve_video_export_dataset(approved, spec, pending)

        from ..api.exports import ExportIn, execute_export
        from ..schemas import ExportSpec

        source: dict[str, Any] = {}
        pending_spec = pending.get("spec")
        if isinstance(pending_spec, dict):
            source.update(pending_spec)
        if isinstance(spec, dict):
            # 只接受卡片范围内的字段；project_id 始终取当前会话，避免越权
            for key in ("export", "output_name", "class_names"):
                if key in spec:
                    source[key] = spec[key]

        export_raw = source.get("export")
        if not isinstance(export_raw, dict):
            return {"ok": False, "exported": False,
                    "error": "导出确认卡片缺少导出的 export 配置"}
        try:
            export_spec = ExportSpec.model_validate(export_raw)
            if export_spec.split_mode not in ("none", "ratios"):
                raise ValueError("Agent 导出卡片只支持 split_mode=none/ratios")
            raw_names = source.get("class_names") or {}
            if not isinstance(raw_names, dict):
                raise ValueError("class_names 必须是 {class_id: 导出名}")
            known_ids = {int(c["id"]) for c in repo.list_classes(self.project_id)}
            class_names: dict[int, str] = {}
            for raw_id, raw_name in raw_names.items():
                cid = int(raw_id)
                if cid not in known_ids:
                    raise ValueError(f"类别 id {cid} 不在当前项目里")
                name = str(raw_name or "").strip()
                if name:
                    class_names[cid] = name
            body = ExportIn(
                export=export_spec,
                output_name=str(source.get("output_name") or ""),
                class_names=class_names,
            )
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "exported": False,
                    "error": f"导出参数不合法：{exc}"}

        cancel = _cancel_event(self.session_id)
        if cancel.is_set():
            return {"ok": True, "cancelled": True, "exported": False,
                    "note": "用户已停止本次操作，没有执行导出。"}

        def stop_check() -> None:
            if cancel.is_set():
                raise RuntimeError("用户已停止本次导出")

        try:
            payload = execute_export(self.project_id, body, should_stop=stop_check)
        except Exception as exc:  # noqa: BLE001
            detail = getattr(exc, "detail", None) or str(exc)
            if cancel.is_set():
                return {
                    "ok": True, "cancelled": True, "exported": False,
                    "note": "用户已停止本次导出；已写入的部分文件可能保留在导出目录中，"
                            "请用 list_exports 或查看导出页确认。",
                }
            logger.exception("确认后导出失败")
            return {"ok": False, "exported": False,
                    "error": f"导出失败：{detail}",
                    "note": "导出未完成；请检查输出目录与参数后再试。"}

        result = dict(payload)
        result.update({
            "ok": True,
            "exported": True,
            "project_id": self.project_id,
            "out_dir": payload.get("out_dir") or "",
            "output_name": payload.get("output_name") or body.output_name,
            "note": "导出完成。产物在 data/exports 下。",
        })
        db.emit_event(
            "export_completed",
            {"out_dir": result.get("out_dir"), "format": result.get("format"),
             "counts": result.get("counts") or {}},
            session_id=self.session_id,
        )
        return result

    def _resolve_video_export_dataset(self, approved: bool, spec: dict,
                                      pending: dict[str, Any]) -> dict[str, Any]:
        """视频导出确认后的执行；复用视频导出服务，固定单视频不划分。"""
        from ..services import media as media_service
        from ..services import video_export
        from ..video_schemas import VideoExportIn, VideoExportSpec

        source: dict[str, Any] = {}
        pending_spec = pending.get("spec")
        if isinstance(pending_spec, dict):
            source.update(pending_spec)
        if isinstance(spec, dict):
            for key in ("export", "output_name", "class_names", "video_ids"):
                if key in spec:
                    source[key] = spec[key]
        export_raw = source.get("export")
        if not isinstance(export_raw, dict):
            return {"ok": False, "exported": False,
                    "error": "导出确认卡片缺少导出的 export 配置"}
        try:
            export_spec = VideoExportSpec.model_validate(export_raw)
            raw_names = source.get("class_names") or {}
            if not isinstance(raw_names, dict):
                raise ValueError("class_names 必须是 {class_id: 导出名}")
            known_ids = {int(c["id"]) for c in repo.list_classes(self.project_id)}
            class_names: dict[int, str] = {}
            for raw_id, raw_name in raw_names.items():
                cid = int(raw_id)
                if cid not in known_ids:
                    raise ValueError(f"类别 id {cid} 不在当前项目里")
                name = str(raw_name or "").strip()
                if name:
                    class_names[cid] = name
            video_ids = source.get("video_ids")
            if isinstance(video_ids, list) and video_ids:
                video_ids = [int(v) for v in video_ids][:1]
            else:
                video = media_service.project_video(self.project_id)
                if video is None:
                    raise ValueError("项目里还没有视频")
                video_ids = [int(video["id"])]
            body = VideoExportIn(
                export=export_spec,
                output_name=str(source.get("output_name") or ""),
                video_ids=video_ids,
                class_names=class_names,
            )
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "exported": False,
                    "error": f"视频导出参数不合法：{exc}"}

        cancel = _cancel_event(self.session_id)
        if cancel.is_set():
            return {"ok": True, "cancelled": True, "exported": False,
                    "note": "用户已停止本次操作，没有执行导出。"}

        def stop_check() -> None:
            if cancel.is_set():
                raise RuntimeError("用户已停止本次导出")

        try:
            payload = video_export.execute_video_export(
                self.project_id, body, should_stop=stop_check,
            )
        except Exception as exc:  # noqa: BLE001
            detail = getattr(exc, "detail", None) or str(exc)
            if cancel.is_set():
                return {
                    "ok": True, "cancelled": True, "exported": False,
                    "note": "用户已停止本次导出；已写入的部分文件可能保留在导出目录中，"
                            "请用 list_exports 确认。",
                }
            logger.exception("确认后视频导出失败")
            return {"ok": False, "exported": False,
                    "error": f"视频导出失败：{detail}",
                    "note": "导出未完成；请检查输出目录与参数后再试。"}

        result = dict(payload)
        result.update({
            "ok": True,
            "exported": True,
            "media_type": "video",
            "export_kind": export_spec.kind,
            "project_id": self.project_id,
            "out_dir": payload.get("out_dir") or "",
            "output_name": payload.get("output_name") or body.output_name,
            "note": "视频导出完成。产物在 data/exports 下。",
        })
        db.emit_event(
            "export_completed",
            {"out_dir": result.get("out_dir"), "format": result.get("format"),
             "media_type": "video", "export_kind": export_spec.kind,
             "counts": result.get("counts") or {}},
            session_id=self.session_id,
        )
        return result

    def _resolve_delete_tracks(self, approved: bool,
                               pending: dict[str, Any]) -> dict[str, Any]:
        """用户确认后软删除当前项目内视频轨道。"""
        if not approved:
            return {"ok": True, "cancelled": True,
                    "note": "用户取消了这次轨道删除。不要声称已经删除。"}
        from ..services import video_store

        ids = [int(i) for i in (pending.get("track_ids") or [])]
        if not ids:
            return {"ok": False, "error": "待删除轨道列表为空"}
        project = repo.get_project(self.project_id) or {}
        if str(project.get("media_type") or "image") != "video":
            return {"ok": False, "error": "当前项目不是视频项目"}
        deleted: list[int] = []
        for tid in ids:
            track = video_store.get_track(tid)
            if track is None:
                continue
            video = video_store.get_video(int(track["video_id"]))
            if video is None or str(video.get("project_id")) != self.project_id:
                continue
            if video_store.soft_delete_track(
                tid, revision_meta={"operation": "agent_delete", "actor": "agent"},
            ):
                deleted.append(tid)
                db.emit_event("video_track_deleted", {
                    "video_id": int(video["id"]), "track_id": tid,
                })
        return {
            "ok": True,
            "deleted": len(deleted),
            "track_ids": deleted,
            "note": "已软删除（可恢复）。建议用 list_tracks 重新统计并汇报剩余数量。",
        }

    def _resolve_delete_annotations(self, approved: bool,
                                    pending: dict[str, Any]) -> dict[str, Any]:
        """用户确认后真正软删除标注。只允许删当前项目的标注。"""
        if not approved:
            return {"ok": True, "cancelled": True,
                    "note": "用户取消了这次删除。不要声称已经删除。"}

        ids = [int(i) for i in (pending.get("annotation_ids") or [])]
        if not ids:
            return {"ok": False, "error": "待删除列表为空"}

        deleted: list[int] = []
        for aid in ids:
            ann = repo.get_annotation(aid)
            if ann is None or ann.get("project_id") != self.project_id:
                continue
            if repo.soft_delete_annotation(
                aid, revision_meta={"operation": "agent_delete", "actor": "agent"},
            ):
                deleted.append(aid)

        return {
            "ok": True,
            "deleted": len(deleted),
            "annotation_ids": deleted,
            "note": (
                "已软删除（可恢复）。"
                "建议用 list_annotations / analyze_annotations 重新统计并向用户汇报。"
            ),
        }

    def _resolve_start_training(self, approved: bool,
                                pending: dict[str, Any]) -> dict[str, Any]:
        if not approved:
            return {"ok": True, "cancelled": True,
                    "note": "用户取消了这次模型训练。不要声称已提交训练。"}
        from ..services import model_training as training_mod

        try:
            res = training_mod.request_run(self.project_id, trigger="manual")
        except Exception as exc:  # noqa: BLE001
            logger.exception("确认后提交训练失败")
            return {"ok": False, "error": f"提交训练失败：{exc}"}
        if res.get("created"):
            run = res.get("run") or {}
            return {
                "ok": True,
                "confirmed": True,
                "created": True,
                "run_id": run.get("id"),
                "state": run.get("state"),
                "note": ("用户已在确认卡片上点击确认，项目多类模型训练任务已提交入队，"
                         "runner 会异步执行。created=true 表示已经创建成功；"
                         "直接告诉用户训练已提交及当前状态，不要再声称“需要确认后才会入队”"
                         "或让用户再次确认。进度也可在工作台训练进度面板查看；"
                         "需要细节时用 get_training_status 查看各类闸门结果。"
                         "训练不会自动重跑已有标注。"),
            }
        run = res.get("run") or {}
        return {
            "ok": False,
            "created": False,
            "run_id": run.get("id"),
            "state": run.get("state"),
            "error": res.get("reason") or "未能创建训练任务",
            "note": "训练任务没有新建；请把原因告诉用户。",
        }

    def _resolve_select_model(self, approved: bool,
                              pending: dict[str, Any]) -> dict[str, Any]:
        if not approved:
            return {"ok": True, "cancelled": True,
                    "note": "用户取消了模型切换。不要声称已切换。"}
        from ..api import models as models_api
        from ..services import model_registry as mr

        model_id = str(pending.get("model_id") or "")
        reason = str(pending.get("reason") or "Agent 选择模型")
        try:
            result = models_api._select_model(
                self.project_id, model_id, reason, source="agent",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("确认后切换模型失败")
            return {"ok": False, "error": f"切换模型失败：{exc}"}
        try:
            artifacts = mr.list_artifacts()
            prov = models_api._artifact_provenance(self.project_id, model_id, artifacts)
            label = prov.get("label") or model_id
        except Exception:  # noqa: BLE001
            label = model_id
        return {
            "ok": True,
            "confirmed": True,
            "model_id": model_id,
            "model_label": label,
            "classes": result.get("classes") or [],
            "note": (f"用户已确认；已为项目切换模型：{label}（{model_id}）。"
                     f"绑定类别：{'、'.join(result.get('classes') or []) or '—'}。"
                     "后续新建/补跑任务会使用当前绑定模型。"),
        }

    def _resolve_rollback_model(self, approved: bool,
                                pending: dict[str, Any]) -> dict[str, Any]:
        if not approved:
            return {"ok": True, "cancelled": True,
                    "note": "用户取消了回滚。不要声称已回滚。"}
        from ..api import models as models_api
        from ..services import model_registry as mr

        reason = str(pending.get("reason") or "Agent 回滚基座")
        try:
            result = models_api._select_model(
                self.project_id, mr.BASE_MODEL_ID, reason, source="agent_rollback",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("确认后回滚模型失败")
            return {"ok": False, "error": f"回滚基座失败：{exc}"}
        return {
            "ok": True,
            "confirmed": True,
            "model_id": mr.BASE_MODEL_ID,
            "classes": result.get("classes") or [],
            "note": "用户已确认；项目已回滚到 SAM3 基座模型（所有类别）。",
        }

    def _resolve_set_model_automation(self, approved: bool,
                                      pending: dict[str, Any]) -> dict[str, Any]:
        if not approved:
            return {"ok": True, "cancelled": True,
                    "note": "用户取消了自动化设置修改。不要声称已生效。"}
        from ..services import model_router as router_mod
        from ..services import model_training as training_mod

        changes = (pending.get("automation") or {}).get("changes") or []
        applied: list[dict[str, Any]] = []
        try:
            for change in changes:
                scope = str(change.get("scope") or "")
                key = str(change.get("key") or "")
                to = bool(change.get("to"))
                if scope == "project" and key == "auto_route":
                    router_mod.set_project_auto_route(self.project_id, to)
                elif scope == "project" and key == "auto_train":
                    training_mod.set_project_auto_train(self.project_id, to)
                elif scope == "global" and key == "auto_route":
                    router_mod.set_setting("auto_route", to)
                elif scope == "global" and key == "auto_train":
                    training_mod.set_global_auto_train(to)
                else:
                    raise ValueError(f"未知自动化设置：{scope}/{key}")
                applied.append(change)
        except Exception as exc:  # noqa: BLE001
            logger.exception("确认后修改模型自动化失败")
            return {"ok": False, "error": f"修改自动化设置失败：{exc}",
                    "applied": applied}
        if any(c.get("scope") == "global" and c.get("key") == "auto_train"
               and c.get("to") for c in applied):
            try:
                training_mod.scan_for_training()
            except Exception:  # noqa: BLE001
                pass
        settings = {
            "project_auto_route": router_mod.project_auto_route_enabled(self.project_id),
            "project_auto_train": training_mod.project_auto_train_enabled(self.project_id),
            "global_auto_route": router_mod.global_auto_route_enabled(),
            "global_auto_train": training_mod.global_auto_train_enabled(),
        }
        return {
            "ok": True,
            "confirmed": True,
            "applied": applied,
            "settings": settings,
            "note": "用户已确认；模型自动化设置已更新。",
        }

    # ------------------------------------------------------------------ #
    # 消息组装
    # ------------------------------------------------------------------ #

    def _restore_probe_cache(self, ctx: ToolContext) -> None:
        """把最近 probe/compare_tiling 的统计放回 ToolContext。

        ``probe_cache`` 只在单次 ``_run`` 内有效；用户下一条消息才建任务时，
        需要从落库的工具消息恢复，才能让 create_task 自动带上复核校准值。
        按时间倒序读取，``setdefault`` 保证最新的结果优先。
        """
        rows = db.query_all(
            "SELECT name, content FROM agent_message "
            "WHERE session_id = ? AND role = 'tool' "
            "AND name IN ('probe_prompt', 'compare_tiling') "
            "ORDER BY id DESC LIMIT 40",
            (self.session_id,),
        )
        for row in rows:
            try:
                payload = json.loads(row["content"] or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            name = _row_value(row, "name")
            if name == "compare_tiling":
                for key in ("off", "on"):
                    stats = payload.get(key)
                    if isinstance(stats, dict) and stats.get("prompt"):
                        ctx.probe_cache.setdefault(
                            (str(stats["prompt"]), bool(stats.get("tiling"))), stats,
                        )
                continue
            prompt = str(payload.get("prompt") or "")
            if prompt:
                ctx.probe_cache.setdefault(
                    (prompt, bool(payload.get("tiling"))), payload,
                )

    def _latest_probe(
        self, prompt: str = "", *, tiling: bool | None = None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        """从已落库的工具消息里找回最近一次探测结果。

        `probe_sheet` / `probe_stats` 只是 `_run()` 的局部变量，只在
        「探测 + create_task 同一轮」时有值。而 Agent 更常见的流程是：先探测，
        再用文字问用户「框对不对」，用户下一条消息才触发建任务——这时本轮
        变量为空，确认卡片就丢了拼图。工具消息本来就落库了，直接按时间倒序
        找最近一次 probe_prompt / compare_tiling 即可。

        `prompt` 非空时只认同一个提示词的探测；`tiling` 给定时，
        compare_tiling 结果按计划选择 on/off 的拼图。找不到匹配返回空，
        让卡片保持无图也不误导。
        """
        rows = db.query_all(
            "SELECT name, content FROM agent_message "
            "WHERE session_id = ? AND role = 'tool' "
            "AND name IN ('probe_prompt', 'compare_tiling') "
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
            name = _row_value(row, "name")
            if name == "compare_tiling":
                if tiling is None:
                    payload = payload.get("off") or payload.get("on") or {}
                else:
                    payload = payload.get("on" if tiling else "off") or {}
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

        一轮 Agent 不是原子的：assistant 的 tool_calls 先落库，工具执行完
        才写 tool 结果。进程如果在两者之间退出，历史里就留下一个永远闭不上
        的 tool_call——下一轮直接发给模型会被 API 判为非法，模型也不知道
        那次工具到底做没做。这里在组装时补一条 `interrupted=true` 的 tool
        消息并落库：明确告诉模型「结果没有记录，不要假设成功」，历史也恢复合法。

        ``awaiting_confirm`` 里的 pending tool_call 是**正常**的未闭合状态
        （正等用户点确认），不能当成中断补结果，否则确认卡片会被绕过去。
        """
        session = repo.get_session(self.session_id) or {}
        protected_call_id = ""
        if session.get("state") == "awaiting_confirm":
            protected_call_id = str(
                (session.get("pending_json") or {}).get("tool_call_id") or ""
            )

        # 有摘要时只发「摘要截止点之后」的原文。最近 200 条但只取新的那些：
        # 长会话里旧消息已经被压缩，再发一遍等于摘要没做。
        summary_upto_id = int(session.get("summary_upto_id") or 0)
        if summary_upto_id > 0:
            rows = repo.list_recent_messages_after(
                self.session_id, summary_upto_id, limit=200,
            )
        else:
            rows = repo.list_messages(self.session_id, limit=200)

        # 工具结果按 tool_call_id 索引。正常历史里它紧跟在 assistant 后面；
        # 中断后补写的消息 id 更大，物理顺序可能靠后，但输出时仍必须放回
        # 对应 tool_call 的位置，否则不符合 OpenAI 的消息顺序要求。
        tool_by_call: dict[str, dict[str, Any]] = {}
        for m in rows:
            if m["role"] == "tool" and m.get("tool_call_id"):
                tool_by_call[str(m["tool_call_id"])] = m

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_with_context()}
        ]
        repaired: list[tuple[str, str]] = []

        for m in rows:
            role = m["role"]
            if role == "user":
                messages.append({"role": "user", "content": m["content"]})
            elif role == "system":
                # 自动模式回执/后台任务通知：落库为 system，送给模型时加系统前缀
                messages.append(_system_notice_message(m.get("content") or ""))
            elif role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m["content"] or ""}
                calls = m.get("tool_calls_json") or []
                if calls:
                    msg["tool_calls"] = calls
                messages.append(msg)
                for tc in calls:
                    if not isinstance(tc, dict):
                        continue
                    call_id = str(tc.get("id") or "")
                    if not call_id:
                        continue
                    response = tool_by_call.get(call_id)
                    if response is not None:
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": response["content"],
                        })
                    elif call_id == protected_call_id:
                        # 用户还没确认这张卡片，保持悬而未决
                        continue
                    else:
                        name = str(((tc.get("function") or {}).get("name")) or "")
                        content = json.dumps(
                            _interrupted_tool_result(name), ensure_ascii=False,
                        )
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": content,
                        })
                        repaired.append((call_id, name))
            elif role == "tool":
                # 已在对应 assistant 的 tool_calls 处输出；孤儿 tool 消息
                # 不发给模型（否则 API 会报没有对应的 tool_call）。
                continue

        for call_id, name in repaired:
            try:
                repo.append_message(
                    self.session_id, "tool",
                    content=json.dumps(
                        _interrupted_tool_result(name), ensure_ascii=False,
                    ),
                    tool_call_id=call_id, name=name,
                )
            except Exception:  # noqa: BLE001 - 内存里的修复消息已足够本轮调用
                logger.exception(
                    "补写中断工具结果失败 session=%s call=%s",
                    self.session_id, call_id,
                )
        return messages

    def _system_with_context(self) -> str:
        """系统提示词 + 项目上下文。

        上下文放在系统提示词的**末尾**：它对同一个会话是常量，所以前缀依然稳定；
        但把项目状态（已索引多少张、有哪些类别）告诉模型，能显著减少无谓的探查调用。
        """
        project = repo.get_project(self.project_id) if self.project_id else None
        media_type = str((project or {}).get("media_type") or "image")
        parts = [video_system_prompt() if media_type == "video" else system_prompt()]
        try:
            if project:
                classes = repo.list_classes(self.project_id)
                class_text = (
                    "、".join(f"{c['name']}({c.get('name_en') or ''})" for c in classes)
                    if classes else "（无）"
                )
                if media_type == "video":
                    from ..services import media as media_service
                    from ..services import video_media, video_store

                    video = media_service.project_video(self.project_id)
                    if video is not None:
                        vname = Path(str(video.get("rel_path") or "video")).name
                        tc = video_store.video_track_counts(int(video["id"]))
                        recent = video_store.list_tasks(self.project_id, limit=3)
                        task_text = "；".join(
                            f"{t.get('name') or t['id']}[{t.get('state') or ''}]"
                            for t in recent
                        ) or "（无）"
                        ctx_lines = [
                            "",
                            "# 当前项目（视频）",
                            f"- 项目名：{project['name']}",
                            f"- 唯一视频：{vname}（id={video['id']}）",
                            f"- 时长 {float(video.get('duration') or 0):.2f}s，"
                            f"分辨率 {video.get('width')}×{video.get('height')}，"
                            f"源帧率 {float(video.get('fps') or 0):.2f}",
                            f"- 规范分析帧：{video.get('analysis_frame_count')} 帧 @ "
                            f"{float(video.get('analysis_fps') or 0):.2f}fps，"
                            f"{video.get('analysis_width')}×{video.get('analysis_height')}",
                            f"- 编码：{video.get('codec') or '未知'}；"
                            f"浏览器可播：{video_media.browser_playable(video)}；"
                            f"代理状态：{video.get('proxy_state') or '未生成'}",
                            f"- 已有类别：{class_text}",
                            f"- 轨道：{tc.get('total', 0)} 条"
                            f"（已确认 {tc.get('verified', 0)}，人工 {tc.get('manual', 0)}）",
                            f"- 最近任务：{task_text}",
                        ]
                        parts.append("\n".join(ctx_lines))
                    else:
                        parts.append("\n# 当前项目（视频）\n- 项目还没有导入视频")
                else:
                    counts = repo.image_status_counts(self.project_id)
                    ctx_lines = [
                        "",
                        "# 当前项目",
                        f"- 项目名：{project['name']}",
                        f"- 图片目录：{project.get('root_dir') or '（未设置，可让用户指定）'}",
                        f"- 已索引图片：{sum(counts.values())} 张（{counts}）",
                        f"- 已有类别：{class_text}",
                    ]
                    try:
                        from ..api import models as models_api
                        from ..services import model_registry as mr

                        bindings = mr.list_bindings(self.project_id)
                        if bindings:
                            primary = classes[0]["name"] if classes else "*"
                            cur = next(
                                (b for b in bindings if b["class_name"] == primary), None,
                            )
                            if cur is None:
                                cur = next(
                                    (b for b in bindings if b["class_name"] == "*"), None,
                                )
                            if cur is None:
                                cur = bindings[0]
                            prov = models_api._artifact_provenance(
                                self.project_id, str(cur.get("model_id") or ""),
                            )
                            ctx_lines.append(
                                "- 当前标注模型：" + str(
                                    prov.get("label") or cur.get("model_id")
                                )
                                + "（来源：" + models_api._source_label(
                                    cur.get("source")
                                ) + "）"
                            )
                    except Exception:  # noqa: BLE001 - 模型上下文失败不影响对话
                        pass
                    parts.append("\n".join(ctx_lines))
        except Exception as exc:  # noqa: BLE001 - 上下文取不到不该让对话失败
            logger.debug("组装项目上下文失败：%s", exc)

        # 滚动摘要放在项目上下文之后、Mem0 之前：它更新频率低，
        # 后面的 Mem0 每轮都可能变化。这样 DeepSeek 的前缀缓存只在
        # 摘要更新时失效一次。
        try:
            session = repo.get_session(self.session_id) or self.session
            summary = str(session.get("summary_text") or "").strip()
            if summary:
                parts.append(
                    "\n# 较早对话摘要\n"
                    "（以下内容由更早的对话压缩而来，细节可能不完整；"
                    "需要精确信息时请重新调用工具。）\n" + summary
                )
        except Exception as exc:  # noqa: BLE001 - 摘要取不到不该让对话失败
            logger.debug("读取会话摘要失败：%s", exc)

        # 长期记忆放在项目上下文之后：它随每轮输入变化，放最后不会破坏
        # 系统提示词前缀的稳定性（DeepSeek 上下文缓存仍然能命中前面的部分）。
        memory_ctx = format_memory_context(self._memory_hits)
        if memory_ctx:
            parts.append(memory_ctx)
        try:
            session = repo.get_session(self.session_id) or self.session
            if str(session.get("mode") or "manual").strip().lower() == "auto":
                parts.append(_AUTO_MODE_CONTEXT)
        except Exception as exc:  # noqa: BLE001 - 模式上下文失败不影响对话
            logger.debug("读取会话模式失败：%s", exc)
        return "\n".join(parts)


def _interrupted_tool_result(name: str) -> dict[str, Any]:
    """工具执行与结果落库之间进程中断时，补在历史里的 tool 结果。

    核心语义是「不知道」，不是「失败」：不能告诉模型失败（它可能已经执行了），
    也不能说成功（没有记录）。让它先查询现状，再决定是否重试。
    """
    hints = {
        "create_task": "建任务必须先经确认（自动模式下由系统自动执行）；先查询任务列表，确认是否已经创建，不要重复建任务。",
        "delete_annotations": "删除必须先经确认（自动模式下由系统自动执行）；先查询这些标注是否还在。",
        "delete_tracks": "删除轨道必须先经确认（自动模式下由系统自动执行）；先用 list_tracks 查看轨道是否还在。",
        "export_dataset": "导出必须先经用户确认；先调用 list_exports 查看是否已有产物，再决定是否重新生成确认卡片。",
        "probe_prompt": "探测结果没有记录，需要时重新探测。",
        "compare_tiling": "对照探测结果没有记录，需要时重新执行。",
    }
    return {
        "ok": False,
        "interrupted": True,
        "error": (
            "工具结果未写回：可能是执行中途服务中断，也可能是同一轮里前一个"
            "工具在等待用户确认而没有执行。不要假设它成功。"
        ),
        "hint": hints.get(name, "需要时重新调用该工具。"),
    }


BUDGET_TOOL_ERROR = {
    "tokens": "本轮预算用尽（token 用量）：该工具未执行",
    "tool_calls": "本轮预算用尽（工具调用次数）：该工具未执行",
    "seconds": "本轮预算用尽（墙钟时间）：该工具未执行",
}


def _budget_limits() -> tuple[int, int, float]:
    """读取单轮会话预算；0/缺失表示不限制。"""
    cfg = get_config()

    def _num(key: str, default: float) -> float:
        try:
            return max(0.0, float(cfg.get(key, default)))
        except (TypeError, ValueError):
            return default

    return (
        int(_num("agent.max_tokens", 120000)),
        int(_num("agent.max_tool_calls", 40)),
        _num("agent.max_seconds", 900),
    )


def _usage_tokens(usage: dict[str, int]) -> int:
    """只累计 prompt+completion；缓存命中字段是 prompt_tokens 的子集，不能重复加。"""
    return int(usage.get("prompt_tokens", 0) or 0) + int(
        usage.get("completion_tokens", 0) or 0
    )


def _budget_reply(label: str) -> str:
    return f"本轮预算用尽（{label}）。可以把需求拆小后继续。"


def _fill_unexecuted(session_id: str, messages: list[dict[str, Any]],
                     tool_calls: list[Any], executed: set[str],
                     error: str) -> None:
    """给未执行的 tool_call 补上结构化结果，保证下一轮历史合法。"""
    for tc in tool_calls:
        if tc.id in executed:
            continue
        skipped = json.dumps({"ok": False, "error": error}, ensure_ascii=False)
        repo.append_message(
            session_id, "tool", content=skipped,
            tool_call_id=tc.id, name=tc.name,
        )
        messages.append({
            "role": "tool", "tool_call_id": tc.id, "content": skipped,
        })


def _merge_usage(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = out.get(k, 0) + int(v or 0)
    return out


def create_session(project_id: str, title: str = "") -> dict[str, Any]:
    return repo.create_session(project_id=project_id, title=title or "新对话")
