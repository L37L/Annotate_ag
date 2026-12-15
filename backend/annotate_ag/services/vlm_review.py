"""任务完成后的有预算 VLM 抽查。

VLM 只作为**复核证据**使用：accept/reject/uncertain、confidence、reason 写进
``review_item.signals_json``，不自动删除、不自动新增标注。候选只来自该任务
自己的 probe 校准（灰区分数/极小目标/clip 低）和全局预算，不按类别写阈值。

触发方式：
- 任务完成时由 ``api/internal.py`` 的 ``_bump_task`` 自动调度（可配置关闭）；
- ``POST /api/tasks/{id}/vlm_review`` 显式调用；
- Agent 工具 ``vlm_review_task`` 主动调用。

预算（``verify.vlm_review``）：默认每任务 20 条可疑标注 + 5 张零检出图。
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any

from ..config import get_config
from ..schemas import TaskSpec
from . import repository as repo
from .vision import get_vision_client

logger = logging.getLogger(__name__)

_TASK_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()
_SCHEDULED: set[str] = set()
_SCHED_GUARD = threading.Lock()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _task_lock(task_id: str) -> threading.RLock:
    with _LOCKS_GUARD:
        lock = _TASK_LOCKS.get(task_id)
        if lock is None:
            lock = threading.RLock()
            _TASK_LOCKS[task_id] = lock
        return lock


def _cal(calibration: Any, key: str, default: Any = None) -> Any:
    if calibration is None:
        return default
    if isinstance(calibration, dict):
        return calibration.get(key, default)
    return getattr(calibration, key, default)


def _small_box_px(calibration: Any, image: dict[str, Any],
                  ratio: float) -> float:
    w = int(image.get("width") or 0)
    h = int(image.get("height") or 0)
    dims = [v for v in (w, h) if v > 0]
    cap = max(8.0, ratio * min(dims)) if dims else 8.0
    try:
        value = float(_cal(calibration, "small_box_px"))
    except (TypeError, ValueError):
        value = cap
    if value <= 0:
        value = cap
    return min(value, cap)


def _task_images(task_id: str) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    cursor = 0
    while True:
        page = repo.list_task_images(task_id, cursor=cursor, limit=300)
        images.extend(page)
        if len(page) < 300:
            break
        cursor = int(page[-1]["id"])
    return images


def _class_info(spec: TaskSpec, project_id: str) -> dict[int, tuple[str, str]]:
    rows = {c["name"]: c for c in repo.list_classes(project_id)}
    out: dict[int, tuple[str, str]] = {}
    for cls in spec.classes:
        row = rows.get(cls.name)
        if row is not None:
            out[int(row["id"])] = (cls.name, cls.name_en or cls.name)
    return out


def _rank_annotations(
    images: list[dict[str, Any]],
    by_image: dict[int, list[dict[str, Any]]],
    class_info: dict[int, tuple[str, str]],
    calibration: Any,
    *,
    calibrations: dict[str, Any] | None = None,
    legacy: bool = False,
    clip_low: float,
    small_box_ratio: float,
    limit: int,
) -> list[dict[str, Any]]:
    """按“灰区分数 > clip 低 > 极小目标 > 分数低”排序候选标注。"""
    rows: list[dict[str, Any]] = []
    for image in images:
        image_id = int(image["id"])
        for ann in by_image.get(image_id, []):
            if ann.get("source") != "auto":
                continue
            class_id = int(ann.get("class_id", -1))
            if class_id not in class_info:
                continue
            cls_name = class_info[class_id][0]
            cal = calibration if legacy else (calibrations or {}).get(cls_name)
            small = _small_box_px(cal, image, small_box_ratio)
            gray_floor = _cal(cal, "score_gray_floor")
            try:
                gray_floor_f = float(gray_floor) if gray_floor is not None else None
            except (TypeError, ValueError):
                gray_floor_f = None
            box = [
                float(ann.get("bbox_x1") or 0.0),
                float(ann.get("bbox_y1") or 0.0),
                float(ann.get("bbox_x2") or 0.0),
                float(ann.get("bbox_y2") or 0.0),
            ]
            w, h = box[2] - box[0], box[3] - box[1]
            if w <= 0 or h <= 0:
                continue
            score = float(ann.get("score") or 0.0)
            clip = float(ann.get("clip_score") or 0.0)
            suspicion = max(0.0, 1.0 - score)
            reasons: list[str] = []
            if gray_floor_f is not None and score < gray_floor_f:
                suspicion += 4.0
                reasons.append("gray")
            if clip > 0 and clip_low > 0 and clip < clip_low:
                suspicion += 3.0
                reasons.append("clip_low")
            if min(w, h) < small:
                suspicion += 2.0
                reasons.append("tiny")
            rows.append({
                "image": image,
                "ann": ann,
                "class_id": class_id,
                "class_name": class_info[class_id][0],
                "class_name_en": class_info[class_id][1],
                "box": box,
                "score": score,
                "suspicion": round(suspicion, 4),
                "signals": reasons,
            })
    rows.sort(key=lambda r: (-r["suspicion"], r["score"], int(r["ann"]["id"])))
    return rows[: max(0, int(limit))]


def _zero_images(
    images: list[dict[str, Any]],
    by_image: dict[int, list[dict[str, Any]]],
    class_info: dict[int, tuple[str, str]],
    calibration: Any,
    *,
    calibrations: dict[str, Any] | None = None,
    legacy: bool = False,
    absence_max: float,
    limit: int,
) -> list[dict[str, Any]]:
    """挑“该类别通常存在，但本图零检出”的图做整图查验。

    多类别任务按类别分别判断；返回项带 class_name/class_name_en。
    """
    out: list[dict[str, Any]] = []
    for class_id, (name, name_en) in class_info.items():
        cal = calibration if legacy else (calibrations or {}).get(name)
        absence = _cal(cal, "expected_absence_rate")
        try:
            absence_f = float(absence) if absence is not None else None
        except (TypeError, ValueError):
            absence_f = None
        if absence_f is None or absence_f >= float(absence_max):
            continue

        for image in images:
            image_id = int(image["id"])
            present = any(
                int(a.get("class_id", -1)) == int(class_id)
                for a in by_image.get(image_id, [])
            )
            if present:
                continue
            out.append({
                "image": image,
                "class_name": name,
                "class_name_en": name_en,
            })
            if len(out) >= max(0, int(limit)):
                return out
    return out


def _merge_review(
    *, task_id: str, image: dict[str, Any], result: dict[str, Any],
    full_image: bool, floor: float, zero_score: float,
    min_confidence: float, signals_extra: list[str] | None = None,
) -> bool:
    """把 VLM 结论合并进复核项；已处理项不重开。返回是否写入。"""
    image_id = int(image["id"])
    existing = repo.get_review_item_for(image_id, task_id)
    if existing is not None and str(existing.get("state") or "") != "pending":
        return False

    verdict = str(result.get("verdict") or "uncertain").lower()
    if verdict not in ("accept", "reject", "uncertain"):
        verdict = "uncertain"
    confidence = float(result.get("confidence") or 0.0)
    reason = str(result.get("reason") or "").strip()
    issues = result.get("coverage_issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]
    issues = [str(x)[:160] for x in issues][:5]

    if full_image:
        vlm_reason = "VLM 漏标/覆盖不足"
        if issues:
            vlm_reason += "：" + "；".join(issues)
        elif reason:
            vlm_reason += "：" + reason
        score_floor = zero_score
    else:
        vlm_reason = f"VLM: {verdict}({confidence:.2f})"
        if reason:
            vlm_reason += f" {reason}"
        score_floor = (
            floor if verdict != "accept" and confidence >= min_confidence else 0.0
        )

    base_reason = str((existing or {}).get("reason") or "")
    # 重跑时不要叠加旧的 VLM 文案
    base_reason = base_reason.split("；VLM")[0].strip("； ")
    merged_reason = (
        f"{base_reason}；{vlm_reason}" if base_reason else vlm_reason
    )
    signals = dict((existing or {}).get("signals_json") or {})
    signals.update({
        "vlm_verdict": verdict,
        "vlm_confidence": round(confidence, 4),
        "vlm_reason": reason,
        "vlm_full_image": bool(full_image),
        "vlm_coverage_issues": issues,
        "vlm_checked_at": _now(),
        "vlm_signals": (
            ["full_image"] if full_image else list(signals_extra or [])
        ),
    })
    old_score = float((existing or {}).get("score") or 0.0)
    score = max(old_score, float(score_floor))
    rid = repo.upsert_review_item(
        image_id=image_id, task_id=task_id,
        reason=merged_reason, score=score, signals=signals,
        reopen=False,
    )
    if rid:
        repo.set_image_review_score(image_id, score)
    return bool(rid)


def _set_stats(task_id: str, payload: dict[str, Any]) -> None:
    task = repo.get_task(task_id)
    stats = dict((task or {}).get("stats_json") or {})
    stats["vlm_review"] = payload
    repo.update_task(task_id, stats=stats)


def review_task_vlm(
    task_id: str, *, force: bool = False,
    max_detections: int | None = None,
    max_zero_images: int | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """对一个已完成任务做有预算的 VLM 抽查；只写复核证据，不改标注。

    ``deadline`` 是 time.monotonic() 口径的整体时限（Agent 工具传入）。
    到达后不再开始新的图片，返回已完成的部分结果，并把 stopped 标成 deadline。
    """
    cfg = get_config()
    task = repo.get_task(task_id)
    if task is None:
        return {"available": False, "task_id": task_id, "error": "任务不存在"}
    if task.get("comparison_id"):
        return {"available": False, "task_id": task_id, "error": "对比任务不参与 VLM 抽查"}
    if task.get("state") not in ("done", "partial"):
        return {
            "available": False, "task_id": task_id,
            "error": f"任务还没跑完（state={task.get('state')}）",
        }

    if not bool(cfg.get("verify.vlm_review.enabled", True)):
        return {"available": False, "task_id": task_id, "error": "vlm_review.enabled=false"}

    stats = dict(task.get("stats_json") or {})
    previous = stats.get("vlm_review") or {}
    # 已完成直接跳过；running 时继续往下走，靠 per-task 锁等待自动线程结束，
    # 这样 benchmark 的显式调用不会在自动抽查跑一半时提前返回。
    if not force and previous.get("state") == "done":
        return {"available": True, "task_id": task_id, "skipped": True, **previous}

    lock = _task_lock(task_id)
    with lock:
        # 等锁期间另一个线程可能已经做完
        task = repo.get_task(task_id) or task
        stats = dict(task.get("stats_json") or {})
        previous = stats.get("vlm_review") or {}
        if not force and previous.get("state") == "done":
            return {"available": True, "task_id": task_id, "skipped": True, **previous}

        budget = {
            "max_detections": int(
                max_detections if max_detections is not None
                else cfg.get("verify.vlm_review.max_detections", 20)
            ),
            "max_zero_images": int(
                max_zero_images if max_zero_images is not None
                else cfg.get("verify.vlm_review.max_zero_images", 5)
            ),
        }
        started = _now()
        _set_stats(task_id, {"state": "running", "started_at": started, **budget})

        vision = get_vision_client()
        if not vision.available():
            payload = {
                "state": "skipped",
                "started_at": started,
                "finished_at": _now(),
                "available": False,
                "reason": "视觉服务不可用",
                **budget,
            }
            _set_stats(task_id, payload)
            return {"available": False, "task_id": task_id, **payload}

        spec = TaskSpec.model_validate(task.get("spec_json") or {})
        calibration = spec.verification.review
        class_info = _class_info(spec, str(task["project_id"]))
        images = _task_images(task_id)
        by_image = repo.list_annotations_for_images([int(i["id"]) for i in images])

        clip_low = float(cfg.get("verify.clip_low", 0.18))
        small_ratio = float(cfg.get("verify.small_box_ratio", 0.02))
        absence_max = float(cfg.get("verify.zero_suspicious_absence_rate", 0.2))
        floor = float(cfg.get("verify.vlm_review.review_score_floor", 0.85))
        zero_score = float(cfg.get("verify.vlm_review.zero_score", 0.9))
        min_conf = float(cfg.get("verify.vlm_review.min_confidence", 0.6))
        verify_timeout = float(cfg.get("verify.vlm_review.timeout_seconds", 300))

        class_review = {c.name: c.review for c in spec.classes if c.review is not None}
        legacy = len(spec.classes) > 1 and not class_review
        calibrations = dict(class_review)
        if (
            len(spec.classes) == 1
            and not calibrations
            and spec.verification.review is not None
        ):
            calibrations[spec.classes[0].name] = spec.verification.review

        candidates = _rank_annotations(
            images, by_image, class_info, calibration,
            calibrations=calibrations, legacy=legacy,
            clip_low=clip_low, small_box_ratio=small_ratio,
            limit=budget["max_detections"],
        )
        zero_images = _zero_images(
            images, by_image, class_info, calibration,
            calibrations=calibrations, legacy=legacy,
            absence_max=absence_max, limit=budget["max_zero_images"],
        )

        checked = zero_checked = upserts = 0
        errors: list[str] = []
        unavailable = False
        stopped = ""

        for item in candidates:
            if deadline is not None and time.monotonic() >= deadline:
                stopped = "deadline"
                break
            image = item["image"]
            ann = item["ann"]
            mask_rle = None
            try:
                mi = int(ann.get("mask_index") if ann.get("mask_index") is not None else -1)
                if mi >= 0:
                    masks = repo.read_masks(str(task["project_id"]), int(image["id"]))
                    if 0 <= mi < len(masks):
                        mask_rle = masks[mi]
            except Exception:  # noqa: BLE001 - 坏 mask 不影响 VLM
                mask_rle = None
            result = vision.verify(
                image_path=str(image["abs_path"]), box=item["box"],
                class_name=item["class_name"],
                class_name_en=item["class_name_en"],
                mask_rle=mask_rle, full_image=False, max_new_tokens=160,
                timeout=verify_timeout,
            )
            if not result.get("available"):
                unavailable = True
                errors.append(str(result.get("reason") or result.get("error") or "VLM 不可用"))
                break
            checked += 1
            if _merge_review(
                task_id=task_id, image=image, result=result,
                full_image=False, floor=floor,
                zero_score=zero_score, min_confidence=min_conf,
                signals_extra=item["signals"],
            ):
                upserts += 1

        if not unavailable and not stopped:
            for zero in zero_images:
                if deadline is not None and time.monotonic() >= deadline:
                    stopped = "deadline"
                    break
                image = zero["image"]
                result = vision.verify(
                    image_path=str(image["abs_path"]), box=None,
                    class_name=zero["class_name"],
                    class_name_en=zero["class_name_en"],
                    full_image=True, max_new_tokens=160,
                    timeout=verify_timeout,
                )
                if not result.get("available"):
                    unavailable = True
                    errors.append(str(result.get("reason") or result.get("error") or "VLM 不可用"))
                    break
                zero_checked += 1
                issues = result.get("coverage_issues") or []
                verdict = str(result.get("verdict") or "").lower()
                if issues or verdict == "reject":
                    if _merge_review(
                        task_id=task_id, image=image, result=result,
                        full_image=True, floor=floor,
                        zero_score=zero_score, min_confidence=min_conf,
                    ):
                        upserts += 1

        failed = unavailable or bool(stopped)
        payload = {
            "state": "partial" if failed and (checked or zero_checked) else (
                "failed" if failed else "done"
            ),
            "started_at": started,
            "finished_at": _now(),
            "available": not unavailable,
            "checked": checked,
            "zero_checked": zero_checked,
            "review_upserts": upserts,
            "errors": errors[:5],
            "stopped": stopped or None,
            **budget,
        }
        _set_stats(task_id, payload)
        logger.info(
            "VLM 复核 task=%s checked=%d zero=%d upserts=%d state=%s",
            task_id, checked, zero_checked, upserts, payload["state"],
        )
        return {"available": not unavailable, "task_id": task_id, **payload}


def maybe_schedule_vlm_review(task_id: str) -> None:
    """任务完成后自动调度一次；daemon 线程，不阻塞结果回写。"""
    cfg = get_config()
    if not bool(cfg.get("verify.vlm_review.enabled", True)):
        return
    if not bool(cfg.get("verify.vlm_review.after_task", True)):
        return
    task = repo.get_task(task_id)
    if task is None or task.get("comparison_id"):
        return
    previous = (task.get("stats_json") or {}).get("vlm_review") or {}
    if previous.get("state") in ("running", "done"):
        return
    with _SCHED_GUARD:
        if task_id in _SCHEDULED:
            return
        _SCHEDULED.add(task_id)

    def run() -> None:
        try:
            review_task_vlm(task_id)
        except Exception:  # noqa: BLE001
            logger.exception("自动 VLM 复核失败 task=%s", task_id)
            try:
                _set_stats(task_id, {
                    "state": "failed", "finished_at": _now(),
                    "error": "自动 VLM 复核异常",
                })
            except Exception:  # noqa: BLE001
                pass
        finally:
            with _SCHED_GUARD:
                _SCHEDULED.discard(task_id)

    threading.Thread(
        target=run, name=f"vlm-review-{task_id}", daemon=True,
    ).start()
