"""Worker ↔ API 的内部接口。

worker 是**主动拉取**的（claim），这样：
  - worker 无状态，可随时增删；
  - API 重启不影响正在跑的标注任务；
  - 天然支持将来把 worker 部署到另一台机器。

本组接口只在受信网络内使用（默认 API 只监听 127.0.0.1）。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import db
from ..config import get_config
from ..schemas import TaskSpec
from ..services import repository as repo
from ..services.review_signals import basic_signals, basic_signals_by_class, should_enqueue

logger = logging.getLogger(__name__)
router = APIRouter()

# 记录各 worker 的最后心跳，用于 /internal/workers 观测
_WORKERS: dict[str, float] = {}

# task_progress 事件写库的节流状态：进度本身每张图都写 task 表，
# 但每张图插一条 event 会额外产生一次 SQLite 写事务。
_PROGRESS_EVENT_LOCK = threading.Lock()
_LAST_PROGRESS_EVENT: dict[str, float] = {}


class ClaimIn(BaseModel):
    worker_id: str
    capabilities: list[str] = Field(default_factory=list)


class ReleaseIn(BaseModel):
    worker_id: str
    job_id: int


class ProgressIn(BaseModel):
    worker_id: str
    job_id: int
    done_delta: int = 1
    note: str = ""


class ResultIn(BaseModel):
    worker_id: str
    job_id: int
    image_id: int
    detections: list[dict] = Field(default_factory=list)
    masks: list[dict] = Field(default_factory=list)
    presence: float | None = None
    class_presence: dict[str, float] = Field(default_factory=dict)
    timings: dict[str, Any] = Field(default_factory=dict)
    model_id: str = ""
    error: str = ""


class HeartbeatIn(BaseModel):
    worker_id: str
    job_id: int | None = None


@router.post("/claim")
def claim(body: ClaimIn) -> dict:
    """worker 认领一个待处理作业。没有可做的工作时返回 job=None。"""
    _WORKERS[body.worker_id] = db.now()
    lease = int(get_config().get("tasks.job_lease_seconds", 900))
    max_attempts = int(get_config().get("tasks.job_max_attempts", 3))
    job = repo.claim_job(
        body.worker_id, lease_seconds=lease, max_attempts=max_attempts,
    )

    if job is None:
        return {"job": None}

    image = repo.get_image(job["image_id"])
    if image is None:
        repo.complete_job(job["id"], {}, state="failed", error="图片记录不存在")
        return {"job": None}

    # job 里带上执行所需的全部信息，worker 不必再回调 API 查
    job["image"] = image
    return {"job": job}


@router.post("/release")
def release(body: ReleaseIn) -> dict:
    """退回预认领（claim-ahead）但尚未开始执行的作业。"""
    _WORKERS[body.worker_id] = db.now()
    released = repo.release_job(body.job_id, body.worker_id)
    return {"ok": True, "released": released}


@router.post("/heartbeat")
def heartbeat(body: HeartbeatIn) -> dict:
    """续租。worker 处理大图耗时长，不续租会被判为掉线而重派。"""
    _WORKERS[body.worker_id] = db.now()
    if body.job_id is not None:
        lease = int(get_config().get("tasks.job_lease_seconds", 900))
        repo.heartbeat_job(body.job_id, lease_seconds=lease)
    return {"ok": True}


@router.post("/progress")
def progress(body: ProgressIn) -> dict:
    _WORKERS[body.worker_id] = db.now()
    return {"ok": True}


@router.post("/result")
def submit_result(body: ResultIn) -> dict:
    """接收单张图的标注结果并落库。

    这是整条链路的关键节点：worker 只负责算，写库、类别映射、复核标记
    都在这里做，worker 不需要知道数据库结构。
    """
    _WORKERS[body.worker_id] = db.now()

    job = db.query_one("SELECT * FROM job WHERE id = ?", (body.job_id,))
    if job is None:
        raise HTTPException(status_code=404, detail=f"作业不存在: {body.job_id}")
    if int(job["image_id"]) != int(body.image_id):
        raise HTTPException(status_code=409, detail="job 与 image_id 不一致")
    if job["worker_id"] and body.worker_id and job["worker_id"] != body.worker_id:
        raise HTTPException(status_code=409, detail="job 已被其他 worker 认领")
    if job["state"] != "running":
        raise HTTPException(
            status_code=409, detail=f"job 状态为 {job['state']}，拒绝回传"
        )

    task = repo.get_task(job["task_id"])
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task["state"] not in ("pending", "running"):
        raise HTTPException(
            status_code=409, detail=f"任务状态为 {task['state']}，拒绝迟到结果"
        )

    t_result_start = time.perf_counter()
    has_comparison = bool(task.get("comparison_id"))
    image = repo.get_image(body.image_id)
    if image is None:
        _complete_and_advance(
            body.job_id, task["id"], {}, state="failed",
            error="图片记录不存在", has_comparison=has_comparison,
        )
        return {"ok": False, "error": "图片记录不存在"}
    if image["project_id"] != task["project_id"]:
        raise HTTPException(status_code=409, detail="图片与任务不属于同一项目")

    if body.error:
        _complete_and_advance(
            body.job_id, task["id"], {}, state="failed",
            error=body.error, has_comparison=has_comparison,
        )
        return {"ok": False, "error": body.error}

    project_id = image["project_id"]
    spec = TaskSpec.model_validate(task["spec_json"])

    # 对比任务：候选写独立表，不碰主 annotation/mask
    if has_comparison:
        from ..services import comparison as comparison_service

        try:
            result = comparison_service.process_result(
                task, body.image_id,
                detections=body.detections, masks=body.masks,
            )
        except comparison_service.ComparisonConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except comparison_service.ComparisonError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _complete_and_advance(
            body.job_id, task["id"], result, state="done",
            has_comparison=True,
        )
        return {"ok": True, **result}

    # worker 会按类别逐次推理，并在每条检测上带 class_name。
    # 这里按类别映射落库；单类别任务行为与以前一致。
    if not spec.classes:
        _complete_and_advance(
            body.job_id, task["id"], {}, state="failed",
            error="TaskSpec 没有类别", has_comparison=has_comparison,
        )
        return {"ok": False, "error": "TaskSpec 没有类别"}

    class_rows, primary_id, primary_name, needs_normalize = (
        repo.ensure_task_classes(project_id, spec.classes)
    )
    if needs_normalize:
        repo.normalize_class_colors(project_id)
    primary = spec.primary_class()

    # 覆盖式写入：重跑同一张图时先清掉该图所有任务类别的自动标注，
    # 但**保留人工标注**（source 为 manual/edited），否则重跑会抹掉人的修正。
    # 整图写锁覆盖 mask 读改写 + 标注批量落库，避免与人工保存/其他 worker 交错。
    with repo.locked_image(project_id, body.image_id):
        mask_index_base = 0
        existing_masks: list[dict] = []
        # 只有结果带 mask 或检测引用了 mask 时才需要读现有 mask 文件。
        need_existing_masks = bool(body.masks) or any(
            int(det.get("mask_index", -1)) >= 0 for det in body.detections
        )
        if need_existing_masks:
            existing_masks = repo.read_masks(project_id, body.image_id)
            mask_index_base = len(existing_masks)
        if body.masks:
            repo.write_masks(
                project_id, body.image_id, [*existing_masks, *body.masks],
            )

        items: list[dict[str, Any]] = []
        class_counts: dict[str, int] = {}
        for det in body.detections:
            bbox = det.get("bbox") or []
            if len(bbox) < 4:
                continue
            cname = str(det.get("class_name") or primary_name)
            class_id = class_rows.get(cname, primary_id)
            if cname not in class_rows:
                logger.warning(
                    "任务 %s 的检测带了未知类别 %r，归到主类别",
                    task["id"], cname,
                )
                cname = primary_name or cname
            mi = int(det.get("mask_index", -1))
            if mi >= 0:
                mi += mask_index_base
            items.append({
                "class_id": class_id,
                "bbox": bbox,
                "polygon": det.get("polygon") or [],
                "mask_index": mi,
                "area": float(det.get("area", 0.0)),
                "score": float(det.get("score", 0.0)),
                "clip_score": float(det.get("clip_score", 0.0)),
                "source": "auto",
                "model": body.model_id or spec.model_id or "sam3",
                "prompt": str(det.get("label", "")),
            })
            class_counts[cname] = class_counts.get(cname, 0) + 1

        written = len(items)
        # 图片状态：有检出 -> auto；零检出 -> empty（与原行为一致）
        repo.persist_auto_annotations(
            body.image_id,
            list(class_rows.values()),
            items,
            status="auto" if written else "empty",
            revision_meta={
                "operation": "auto_annotate",
                "actor": "worker",
                "task_id": str(task["id"]),
            },
        )

    # 基础校验信号：probe 校准 + 全局保守默认值
    cfg = get_config()
    review_threshold = float(cfg.get("verify.review_score_threshold", 0.5))

    class_review = {
        c.name: c.review for c in spec.classes if c.review is not None
    }
    legacy_multi = len(spec.classes) > 1 and not class_review

    if legacy_multi:
        signals = basic_signals(
            body.detections, body.presence, spec.method.confidence, written,
            image_width=int(image.get("width") or 0),
            image_height=int(image.get("height") or 0),
            calibration=getattr(spec.verification, "review", None),
            clip_low=float(cfg.get("verify.clip_low", 0.18)),
            small_box_ratio=float(cfg.get("verify.small_box_ratio", 0.02)),
            zero_suspicious_absence_rate=float(
                cfg.get("verify.zero_suspicious_absence_rate", 0.2)
            ),
            count_high_factor=float(cfg.get("verify.count_high_factor", 2.0)),
            count_high_min_extra=float(cfg.get("verify.count_high_min_extra", 3)),
            dup_iou=float(cfg.get("verify.dup_iou", 0.5)),
        )
    else:
        thresholds = {
            c.name: spec.resolved_class_params(c)["confidence"] for c in spec.classes
        }
        calibrations = dict(class_review)
        if len(spec.classes) == 1 and not calibrations:
            only_cls = spec.classes[0]
            if spec.verification.review is not None:
                calibrations[only_cls.name] = spec.verification.review
        signals = basic_signals_by_class(
            body.detections,
            thresholds=thresholds,
            calibrations=calibrations,
            class_presence=body.class_presence,
            class_counts=class_counts,
            primary_name=primary.name if primary else "",
            image_width=int(image.get("width") or 0),
            image_height=int(image.get("height") or 0),
            clip_low=float(cfg.get("verify.clip_low", 0.18)),
            small_box_ratio=float(cfg.get("verify.small_box_ratio", 0.02)),
            zero_suspicious_absence_rate=float(
                cfg.get("verify.zero_suspicious_absence_rate", 0.2)
            ),
            count_high_factor=float(cfg.get("verify.count_high_factor", 2.0)),
            count_high_min_extra=float(cfg.get("verify.count_high_min_extra", 3)),
            dup_iou=float(cfg.get("verify.dup_iou", 0.5)),
        )

    signals["review_threshold"] = review_threshold
    if should_enqueue(signals, review_threshold):
        repo.upsert_review_item(
            image_id=body.image_id, task_id=task["id"],
            reason=signals["reason"], score=signals["review_score"],
            signals=signals,
        )
        repo.set_image_review_score(body.image_id, signals["review_score"])

    result = {
        "written": written,
        "class_counts": class_counts,
        "review_score": signals["review_score"],
        "timings": body.timings,
    }
    _complete_and_advance(
        body.job_id, task["id"], result, state="done",
        has_comparison=has_comparison,
    )
    logger.debug(
        "result job=%s image=%s written=%d masks=%d %.3fs",
        body.job_id, body.image_id, written, len(body.masks),
        time.perf_counter() - t_result_start,
    )

    return {"ok": True, **result}


def _complete_and_advance(
    job_id: int,
    task_id: str,
    result: dict,
    *,
    state: str = "done",
    error: str = "",
    has_comparison: bool = False,
) -> dict[str, Any]:
    outcome = repo.complete_job_and_advance(
        job_id, task_id, result, state=state, error=error,
    )
    p = outcome["progress"]
    if outcome["finished"]:
        with _PROGRESS_EVENT_LOCK:
            _LAST_PROGRESS_EVENT.pop(task_id, None)
        db.emit_event("task_finished", p, task_id=task_id)
        # 任务完成后的有预算 VLM 抽查（daemon 线程，不阻塞结果回写）
        try:
            from ..services import vlm_review

            vlm_review.maybe_schedule_vlm_review(task_id)
        except Exception:  # noqa: BLE001
            logger.exception("调度自动 VLM 复核失败 task=%s", task_id)
    else:
        interval = float(get_config().get("tasks.progress_event_interval", 0.5))
        now = time.time()
        emit = False
        with _PROGRESS_EVENT_LOCK:
            last = _LAST_PROGRESS_EVENT.get(task_id)
            if last is None or now - last >= interval:
                _LAST_PROGRESS_EVENT[task_id] = now
                emit = True
        if emit:
            db.emit_event("task_progress", p, task_id=task_id)
    if has_comparison:
        try:
            from ..services import comparison as comparison_service

            comparison_service.sync_task_state(task_id)
        except Exception:  # noqa: BLE001
            logger.exception("同步对比任务状态失败 task=%s", task_id)
    return outcome


@router.get("/workers")
def list_workers() -> dict:
    """观测用：哪些 worker 活着、多久没心跳了。"""
    now = db.now()
    return {
        "workers": [
            {"worker_id": wid, "last_seen_seconds": round(now - ts, 1)}
            for wid, ts in sorted(_WORKERS.items(), key=lambda kv: -kv[1])
        ]
    }
