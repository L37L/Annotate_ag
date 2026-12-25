"""Agent 自动模式的后台续跑器。

自动模式的 Agent 循环在创建任务/提交训练后会进入 waiting_task / waiting_training
状态并结束当前回合，不在 HTTP/LLM 线程里长时间阻塞。这里用一个进程内 daemon
线程轮询这些会话：后台任务到达终态后，通过 AgentLoop.continue_auto() 把任务结果
作为系统通知写回会话，唤醒 Agent 继续自动执行（下一步通常是生成导出确认卡片）。

等待状态和目标任务都持久化在 agent_session 中，所以 API 重启后仍能恢复；
参考 services/model_router.py 的 resume_pending/_ensure_thread 模式。
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from .. import db
from ..agent.loop import AgentBusy, AgentLoop, acquire_session_guard
from ..config import get_config
from . import repository as repo

logger = logging.getLogger(__name__)

_WAITING_STATES = ("waiting_task", "waiting_training", "auto_resume")
_TASK_TERMINAL = ("done", "partial", "failed", "cancelled")
_TRAINING_TERMINAL = ("done", "failed")

_THREAD: threading.Thread | None = None
_WAKE = threading.Event()
_LOCK = threading.Lock()

#: 启动恢复最多尝试次数，避免某个会话反复导致服务启动/崩溃循环。
_MAX_RESUME_ATTEMPTS = 2


def _poll_seconds() -> float:
    try:
        value = float(get_config().get("agent.auto_poll_seconds", 2.0))
    except (TypeError, ValueError):
        value = 2.0
    return max(0.5, value)


def wake() -> None:
    """通知续跑器尽快检查一次（线程未启动时仅置事件，不自动拉起）。"""
    _WAKE.set()


def _worker_loop() -> None:
    while True:
        _WAKE.wait(timeout=_poll_seconds())
        _WAKE.clear()
        try:
            step()
        except Exception:  # noqa: BLE001 - 后台线程不能因单次异常退出
            logger.exception("Agent 自动续跑器检查失败")


def _ensure_thread() -> None:
    global _THREAD
    with _LOCK:
        if _THREAD is None or not _THREAD.is_alive():
            _THREAD = threading.Thread(
                target=_worker_loop, name="agent-auto-runner", daemon=True,
            )
            _THREAD.start()


def resume_pending() -> None:
    """API 启动时恢复：重新拉起续跑线程，并处理被重启打断的自动会话。"""
    try:
        _recover_interrupted()
    except Exception:  # noqa: BLE001
        logger.exception("恢复自动模式会话失败")
    _ensure_thread()
    _WAKE.set()


def _recover_interrupted() -> None:
    """把处于 auto_running 的自动会话转入 auto_resume 队列。

    真正的续跑交给 step()/continue_auto()，并附系统提示让模型先核对现状；
    连续多次恢复失败则停下并提示用户，避免坏循环。
    """
    for session in repo.list_sessions_by_state(["auto_running"], mode="auto"):
        sid = str(session["id"])
        try:
            attempts = int(db.query_scalar(
                "SELECT COUNT(*) FROM agent_message "
                "WHERE session_id = ? AND role = 'system' AND name = 'auto_recovery'",
                (sid,), default=0,
            ) or 0)
            if attempts >= _MAX_RESUME_ATTEMPTS:
                repo.append_message(
                    sid, "system",
                    content=(
                        "自动模式执行在服务重启后连续中断，已停止自动续跑。"
                        "请检查项目状态后重新发送指令继续。"
                    ),
                    name="auto",
                )
                repo.update_session(sid, state="active", pending=None, auto_wait=None)
                continue
            repo.update_session(
                sid, state="auto_resume", pending=None,
                auto_wait={"kind": "resume", "id": "", "action": "resume",
                           "attempts": attempts + 1, "created_at": db.now()},
            )
        except Exception:  # noqa: BLE001 - 单个会话恢复失败不影响其他会话
            logger.exception("恢复自动会话失败 session=%s", sid)


def _task_id_for(session: dict[str, Any]) -> str:
    wait = session.get("auto_wait_json") or {}
    if isinstance(wait, dict):
        tid = wait.get("task_id") or (wait.get("id") if wait.get("kind") == "task" else "")
        if tid:
            return str(tid)
    return str(session.get("task_id") or "")


def _training_run_id_for(session: dict[str, Any]) -> int | None:
    wait = session.get("auto_wait_json") or {}
    if isinstance(wait, dict):
        raw = wait.get("run_id") or (wait.get("id") if wait.get("kind") == "training" else None)
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                return None
    return None


def _wait_identity(session: dict[str, Any]) -> tuple[str, str]:
    wait = session.get("auto_wait_json") or {}
    if not isinstance(wait, dict):
        wait = {}
    return str(wait.get("kind") or ""), str(wait.get("id") or "")


def _task_notification(task_id: str) -> str:
    from . import media as media_service

    # media.task_status 会按媒体类型调用对应的 maybe_finish，补齐 done/partial
    try:
        media_service.task_status(task_id)
    except Exception:  # noqa: BLE001
        logger.debug("校准任务状态失败 task=%s", task_id, exc_info=True)
    task = repo.get_task(task_id)
    if task is None:
        return (
            "自动模式等待的后台任务记录已不存在，可能已被删除。不要假设任务成功；"
            "请检查任务列表和当前标注状态后如实汇报：\n"
            + json.dumps({
                "kind": "task", "task_id": task_id, "state": "missing",
                "note": "任务记录不存在，可能已被删除。",
            }, ensure_ascii=False)
        )
    progress = repo.task_progress(task_id)
    info: dict[str, Any] = {
        "kind": "task",
        "task_id": task_id,
        "state": task.get("state"),
        "progress": {
            "total": progress.get("total", 0),
            "done": progress.get("done", 0),
            "failed": progress.get("failed", 0),
        },
        "error": task.get("error") or "",
    }
    summary: dict[str, Any] = {}
    try:
        raw_summary = media_service.summarize_task(task_id)
        if isinstance(raw_summary, dict):
            summary = raw_summary
            info["summary"] = summary
    except Exception:  # noqa: BLE001
        logger.debug("生成任务摘要失败 task=%s", task_id, exc_info=True)
    state = str(info.get("state") or "")
    total = int(progress.get("total") or 0)
    done = int(progress.get("done") or 0)
    failed = int(progress.get("failed") or 0)
    all_failed = bool(
        summary.get("all_failed")
        or (total > 0 and done == 0 and failed > 0 and state in ("partial", "failed"))
        or state == "failed"
    )
    failure_reasons = summary.get("failure_reasons") or {}
    job_errors = summary.get("job_errors") or []
    info["all_failed"] = all_failed
    info["failure_reasons"] = failure_reasons
    info["job_errors"] = job_errors
    if summary.get("error") and not info["error"]:
        info["error"] = summary["error"]
    if state == "done":
        instruction = (
            "自动模式后台任务已结束（成功完成），请根据以下结果继续自动流程"
            "（检查标注结果，随后调用 export_dataset 生成导出确认卡片）：\n"
        )
    elif state == "partial" and not all_failed:
        instruction = (
            "自动模式后台任务已结束，但存在部分失败。请先如实汇报成功/失败数量、"
            "failure_reasons 和 job_errors；仅当已成功的结果确实满足用户需求时才调用 "
            "export_dataset 生成导出确认卡片；若失败影响核心结果，不要导出，"
            "并给出具体可执行的修复或重试建议（如降低分析帧率/分辨率、缩短时间段、"
            "重试失败作业、检查视频文件/模型/worker 日志）：\n"
        )
    elif state == "partial" or state == "failed":
        instruction = (
            "自动模式后台任务失败（没有任何成功作业）。不要调用 export_dataset，"
            "也不要用正常完成流程的结果卡片代替说明；请根据 error、failure_reasons、"
            "job_errors 分析最可能的原因，用中文给出有建议性的回复：说明失败范围、"
            "最可能的根因及证据，以及可执行的下一步（例如降低 analysis_fps/max_frames/"
            "分析分辨率、缩短时间段、检查 GPU 显存占用、检查视频文件是否可读、检查 "
            "worker/sam3-main 模型与日志、修复后重试失败任务）。信息不足时列出待检查项，"
            "不要编造未证实的原因：\n"
        )
    elif state == "cancelled":
        instruction = (
            "自动模式后台任务已被取消，没有完整结果。不要调用 export_dataset；"
            "请如实说明任务已取消，并根据错误/进度信息给出继续或重新创建任务的建议：\n"
        )
    else:
        instruction = (
            "自动模式后台任务未成功结束，请不要继续导出；先如实汇报状态、错误原因"
            "并给出下一步排查或重试建议：\n"
        )
    return (
        instruction
        + json.dumps(info, ensure_ascii=False, default=str)[:8000]
    )


def _training_notification(run_id: int) -> str:
    from . import model_training as training_mod

    run = training_mod.get_run(run_id)
    if not isinstance(run, dict):
        return (
            "自动模式等待的训练任务记录已不存在。不要假设训练成功；"
            "请检查训练状态和当前模型绑定后如实汇报：\n"
            + json.dumps({
                "kind": "training", "run_id": run_id, "state": "missing",
                "note": "训练任务记录不存在。",
            }, ensure_ascii=False)
        )
    config = run.get("config_json")
    if not isinstance(config, dict):
        config = {}
    # get_run 解码后的字段名是 classes_json / metrics_json；兼容测试或旧调用
    # 直接传入 classes / metrics 的形状。
    classes = run.get("classes_json") or run.get("classes") or config.get("classes") or []
    metrics = run.get("metrics_json")
    if metrics is None:
        metrics = run.get("metrics")
    info: dict[str, Any] = {
        "kind": "training",
        "run_id": run_id,
        "state": run.get("state"),
        "model_id": run.get("model_id") or "",
        "gate_passed": run.get("gate_passed"),
        "classes": classes,
        "error": run.get("error") or "",
    }
    if metrics:
        info["metrics"] = metrics
    state = str(info.get("state") or "")
    if state == "failed":
        instruction = (
            "自动模式后台训练失败。不要声称模型已训练完成或已切换，也不要基于新模型"
            "重新创建标注任务；请根据 error 以及 classes/gate/metrics 信息如实分析失败"
            "原因并给出可执行的排查/重试建议（如检查训练数据、显存、训练日志后重试）：\n"
        )
    else:
        instruction = (
            "自动模式后台训练已结束。请先检查逐类闸门与当前模型绑定；若用户指令要求"
            "「微调模型后重新标注」，请在确认模型后调用 probe_prompt（如需）与 create_task "
            "创建重新标注任务并等待完成，不要直接导出旧标注；若用户只要求训练则汇报结果。"
            "以下为训练结果：\n"
        )
    return (
        instruction
        + json.dumps(info, ensure_ascii=False, default=str)[:8000]
    )


def _resume_session(session_id: str, notification: str, *,
                    expected_state: str, expected_wait: tuple[str, str] | None = None,
                    source: str = "auto") -> bool:
    """在持有会话锁的情况下唤醒自动会话；条件已变化则跳过。"""
    try:
        lease = acquire_session_guard(session_id)
    except AgentBusy:
        return False
    try:
        current = repo.get_session(session_id)
        if current is None:
            return False
        if current.get("mode") != "auto":
            return False
        if current.get("state") != expected_state:
            # 期间被取消/用户手动处理/已经续跑过，避免重复执行
            return False
        if expected_wait is not None and _wait_identity(current) != expected_wait:
            return False
        loop = AgentLoop(session_id)
        loop.continue_auto(notification, source=source)
        return True
    except Exception as exc:  # noqa: BLE001 - 单会话失败不能阻塞其他会话
        logger.exception("自动模式续跑失败 session=%s", session_id)
        try:
            repo.append_message(
                session_id, "system",
                content=f"自动模式续跑失败：{exc}",
                name="auto",
            )
            repo.update_session(session_id, state="active",
                                pending=None, auto_wait=None)
        except Exception:  # noqa: BLE001
            logger.exception("记录自动续跑失败状态失败 session=%s", session_id)
        return False
    finally:
        lease.release()


def step() -> int:
    """检查一次所有等待中的自动会话，返回本次唤醒的会话数。"""
    resumed = 0
    for session in repo.list_sessions_by_state(list(_WAITING_STATES), mode="auto"):
        sid = str(session["id"])
        state = str(session.get("state") or "")
        if state == "auto_resume":
            notice = (
                "自动模式上一次执行因服务重启中断。请先检查当前任务、标注和导出历史，"
                "确认没有重复执行后，再继续自动模式流程。"
            )
            if _resume_session(
                sid, notice, expected_state="auto_resume",
                expected_wait=_wait_identity(session), source="auto_recovery",
            ):
                resumed += 1
            continue
        if state == "waiting_task":
            task_id = _task_id_for(session)
            if not task_id:
                try:
                    repo.append_message(
                        sid, "system",
                        content="自动模式等待的任务 id 缺失，已停止等待。",
                        name="auto",
                    )
                    repo.update_session(sid, state="active",
                                        pending=None, auto_wait=None)
                except Exception:  # noqa: BLE001
                    logger.exception("处理缺失任务 id 失败 session=%s", sid)
                continue
            try:
                from . import media as media_service

                media_service.task_status(task_id)
            except Exception:  # noqa: BLE001
                logger.debug("自动续跑校准任务状态失败 task=%s", task_id, exc_info=True)
            task = repo.get_task(task_id)
            if task is None:
                # 任务被删除：让模型知道并继续/结束，而不是永久等待
                if _resume_session(
                    sid, _task_notification(task_id),
                    expected_state="waiting_task",
                    expected_wait=_wait_identity(session),
                ):
                    resumed += 1
                continue
            if str(task.get("state") or "") not in _TASK_TERMINAL:
                continue
            if _resume_session(
                sid, _task_notification(task_id),
                expected_state="waiting_task",
                expected_wait=_wait_identity(session),
            ):
                resumed += 1
            continue

        if state == "waiting_training":
            run_id = _training_run_id_for(session)
            if run_id is None:
                try:
                    repo.append_message(
                        sid, "system",
                        content="自动模式等待的训练任务 id 缺失，已停止等待。",
                        name="auto",
                    )
                    repo.update_session(sid, state="active",
                                        pending=None, auto_wait=None)
                except Exception:  # noqa: BLE001
                    logger.exception("处理缺失训练 id 失败 session=%s", sid)
                continue
            try:
                from . import model_training as training_mod

                run = training_mod.get_run(run_id)
            except Exception:  # noqa: BLE001
                # 瞬时读取失败：下个周期重试，不能误报为记录不存在
                logger.debug("读取训练状态失败 run=%s", run_id, exc_info=True)
                continue
            if not isinstance(run, dict):
                if _resume_session(
                    sid, _training_notification(run_id),
                    expected_state="waiting_training",
                    expected_wait=_wait_identity(session),
                ):
                    resumed += 1
                continue
            if str(run.get("state") or "") not in _TRAINING_TERMINAL:
                continue
            if _resume_session(
                sid, _training_notification(run_id),
                expected_state="waiting_training",
                expected_wait=_wait_identity(session),
            ):
                resumed += 1
    return resumed
