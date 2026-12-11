"""Worker ↔ API 的内部接口。

worker 是**主动拉取**的（claim），这样：
  - worker 无状态，可随时增删；
  - API 重启不影响正在跑的标注任务；
  - 天然支持将来把 worker 部署到另一台机器。

本组接口只在受信网络内使用（默认 API 只监听 127.0.0.1）。
"""

from __future__ import annotations

import logging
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


class ClaimIn(BaseModel):
    worker_id: str
    capabilities: list[str] = Field(default_factory=list)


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

    image = repo.get_image(body.image_id)
    if image is None:
        repo.complete_job(body.job_id, {}, state="failed", error="图片记录不存在")
        return {"ok": False, "error": "图片记录不存在"}
    if image["project_id"] != task["project_id"]:
        raise HTTPException(status_code=409, detail="图片与任务不属于同一项目")

    if body.error:
        repo.complete_job(body.job_id, {}, state="failed", error=body.error)
        _bump_task(task["id"])
        return {"ok": False, "error": body.error}

    project_id = image["project_id"]
    spec = TaskSpec.model_validate(task["spec_json"])

    # 对比任务：候选写独立表，不碰主 annotation/mask
    if task.get("comparison_id"):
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
        repo.complete_job(body.job_id, result, state="done")
        _bump_task(task["id"])
        return {"ok": True, **result}

    # worker 会按类别逐次推理，并在每条检测上带 class_name。
    # 这里按类别映射落库；单类别任务行为与以前一致。
    if not spec.classes:
        repo.complete_job(body.job_id, {}, state="failed", error="TaskSpec 没有类别")
        _bump_task(task["id"])
        return {"ok": False, "error": "TaskSpec 没有类别"}

    class_rows: dict[str, int] = {}
    for c in spec.classes:
        row = repo.find_or_create_class(
            project_id, name=c.name, name_en=c.name_en
        )
        class_rows[c.name] = int(row["id"])
    repo.normalize_class_colors(project_id)
    primary = spec.primary_class()
    primary_id = class_rows[primary.name] if primary else next(iter(class_rows.values()))

    # 覆盖式写入：重跑同一张图时先清掉该图所有任务类别的自动标注，
    # 但**保留人工标注**（source 为 manual/edited），否则重跑会抹掉人的修正
    for cid in set(class_rows.values()):
        _clear_auto_annotations(body.image_id, cid)

    with repo.locked_masks(project_id, body.image_id):
        mask_index_base = len(repo.read_masks(project_id, body.image_id))
        if body.masks:
            existing = repo.read_masks(project_id, body.image_id)
            repo.write_masks(project_id, body.image_id, [*existing, *body.masks])

    written = 0
    class_counts: dict[str, int] = {}
    for det in body.detections:
        bbox = det.get("bbox") or []
        if len(bbox) < 4:
            continue
        cname = str(det.get("class_name") or (primary.name if primary else ""))
        class_id = class_rows.get(cname, primary_id)
        if cname not in class_rows:
            logger.warning(
                "任务 %s 的检测带了未知类别 %r，归到主类别", task["id"], cname
            )
            cname = primary.name if primary else cname
        mi = int(det.get("mask_index", -1))
        if mi >= 0:
            mi += mask_index_base
        repo.add_annotation(
            image_id=body.image_id, class_id=class_id, bbox=bbox,
            polygon=det.get("polygon") or [], mask_index=mi,
            area=float(det.get("area", 0.0)), score=float(det.get("score", 0.0)),
            clip_score=float(det.get("clip_score", 0.0)),
            source="auto", model="sam3", prompt=str(det.get("label", "")),
        )
        written += 1
        class_counts[cname] = class_counts.get(cname, 0) + 1

    # 图片状态：有检出且置信度都还行 -> auto；零检出 -> 保持 unlabeled 但记一笔
    if written:
        repo.set_image_status(body.image_id, "auto")
    else:
        repo.set_image_status(body.image_id, "empty")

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
    repo.complete_job(body.job_id, result, state="done")
    _bump_task(task["id"])

    return {"ok": True, **result}


def _clear_auto_annotations(image_id: int, class_id: int) -> int:
    """清掉该图该类别下的自动标注（保留人工的）。"""
    return db.update(
        "annotation",
        {"deleted_at": db.now(), "updated_at": db.now()},
        "image_id = ? AND class_id = ? AND source = 'auto' AND deleted_at IS NULL",
        (image_id, class_id),
    )


def _bump_task(task_id: str) -> None:
    p = repo.task_progress(task_id)
    repo.update_task(task_id, done=p["done"], failed=p["failed"])
    if p["total"] and p["done"] + p["failed"] >= p["total"]:
        repo.update_task(
            task_id, state="done" if p["failed"] == 0 else "partial",
            finished_at=db.now(),
        )
        db.emit_event("task_finished", p, task_id=task_id)
        # 任务完成后的有预算 VLM 抽查（daemon 线程，不阻塞结果回写）
        try:
            from ..services import vlm_review

            vlm_review.maybe_schedule_vlm_review(task_id)
        except Exception:  # noqa: BLE001
            logger.exception("调度自动 VLM 复核失败 task=%s", task_id)
    else:
        db.emit_event("task_progress", p, task_id=task_id)
    try:
        from ..services import comparison as comparison_service

        comparison_service.sync_task_state(task_id)
    except Exception:  # noqa: BLE001
        logger.exception("同步对比任务状态失败 task=%s", task_id)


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
