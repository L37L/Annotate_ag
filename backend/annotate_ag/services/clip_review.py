"""给已完成任务的标注补 clip 分数，并用它重算复核分。

批量 worker 只产出 SAM3 分数；clip（裁剪-概念相似度）来自本地 Vision
服务的 embedding。这里做一次显式的任务级补分：

1. 取任务图片与 auto 标注；
2. 批量调用 Vision ``/score_batch`` 得到每条标注的 clip 分数；
3. 写回 ``annotation.clip_score``；
4. 用补分后的标注 + task spec 的 probe 校准值重算复核信号，
   达到配置阈值才入队；已处理的复核项不重开（``reopen=False``）。

同步执行、可重复调用；Vision 不可用时直接返回，不改任何数据。
"""

from __future__ import annotations

import logging
from statistics import median
from typing import Any

from ..config import get_config
from ..schemas import TaskSpec
from . import repository as repo
from .review_signals import basic_signals, basic_signals_by_class, should_enqueue
from .vision import get_vision_client

logger = logging.getLogger(__name__)

NEGATIVE_TEXTS = ["background or other object", "empty scene"]
BATCH_SIZE = 32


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


def _annotation_box(ann: dict[str, Any]) -> list[float]:
    return [
        float(ann["bbox_x1"]), float(ann["bbox_y1"]),
        float(ann["bbox_x2"]), float(ann["bbox_y2"]),
    ]


def _recompute_review(
    *, task_id: str, image: dict[str, Any], annotations: list[dict[str, Any]],
    class_ids: set[int], threshold: float, review_threshold: float,
    clip_low: float, calibration: Any,
    params_by_class: dict[int, dict[str, Any]] | None = None,
) -> bool:
    """用补分后的标注重算复核分；返回是否写入了复核项。"""
    own = [
        a for a in annotations
        if int(a.get("class_id", -1)) in class_ids
        and a.get("source") == "auto"
    ]
    if not own:  # 用户可能把自动结果全删了；不要因此重新入队
        return False

    cfg = get_config()
    if params_by_class:
        detections = []
        for ann in own:
            cid = int(ann.get("class_id", -1))
            row = params_by_class.get(cid)
            if row is None:
                continue
            detections.append({
                "bbox": _annotation_box(ann),
                "score": float(ann.get("score") or 0.0),
                "clip_score": float(ann.get("clip_score") or 0.0),
                "class_id": cid,
                "class_name": row["name"],
            })

        signals = basic_signals_by_class(
            detections,
            thresholds={
                row["name"]: row["confidence"]
                for row in params_by_class.values()
            },
            calibrations={
                row["name"]: row["calibration"]
                for row in params_by_class.values()
            },
            image_width=int(image.get("width") or 0),
            image_height=int(image.get("height") or 0),
            clip_low=clip_low,
            small_box_ratio=float(cfg.get("verify.small_box_ratio", 0.02)),
            zero_suspicious_absence_rate=float(
                cfg.get("verify.zero_suspicious_absence_rate", 0.2)
            ),
            count_high_factor=float(cfg.get("verify.count_high_factor", 2.0)),
            count_high_min_extra=float(cfg.get("verify.count_high_min_extra", 3)),
            dup_iou=float(cfg.get("verify.dup_iou", 0.5)),
        )
    else:
        detections = [{
            "bbox": _annotation_box(a),
            "score": float(a.get("score") or 0.0),
            "clip_score": float(a.get("clip_score") or 0.0),
            "class_id": int(a.get("class_id", -1)),
        } for a in own]
        signals = basic_signals(
            detections, None, threshold, len(own),
            image_width=int(image.get("width") or 0),
            image_height=int(image.get("height") or 0),
            calibration=calibration,
            clip_low=clip_low,
            small_box_ratio=float(cfg.get("verify.small_box_ratio", 0.02)),
            zero_suspicious_absence_rate=float(
                cfg.get("verify.zero_suspicious_absence_rate", 0.2)
            ),
            count_high_factor=float(cfg.get("verify.count_high_factor", 2.0)),
            count_high_min_extra=float(cfg.get("verify.count_high_min_extra", 3)),
            dup_iou=float(cfg.get("verify.dup_iou", 0.5)),
        )
    signals["review_threshold"] = review_threshold
    if not should_enqueue(signals, review_threshold):
        return False
    repo.upsert_review_item(
        image_id=int(image["id"]), task_id=task_id,
        reason=signals["reason"], score=signals["review_score"],
        signals=signals, reopen=False,
    )
    repo.set_image_review_score(int(image["id"]), signals["review_score"])
    return True


def rescore_task_clip(task_id: str, *, limit: int | None = None) -> dict[str, Any]:
    """给一个任务的 auto 标注补 clip 分数并重算复核分。"""
    task = repo.get_task(task_id)
    if task is None:
        raise ValueError(f"任务不存在：{task_id}")
    if task.get("state") not in ("done", "partial"):
        raise ValueError(f"任务还没跑完（state={task.get('state')}），不能补分")

    cfg = get_config()
    vision = get_vision_client()
    if not vision.available():
        return {
            "available": False,
            "reason": "视觉服务不可用，未修改任何数据",
            "task_id": task_id,
        }

    spec = TaskSpec.model_validate(task.get("spec_json") or {})
    classes = {c["name"]: c for c in repo.list_classes(str(task["project_id"]))}
    class_ids: set[int] = set()
    class_prompts: dict[int, str] = {}
    class_negatives: dict[int, list[str]] = {}

    class_review = {c.name: c.review for c in spec.classes if c.review is not None}
    legacy = len(spec.classes) > 1 and not class_review
    params_by_class: dict[int, dict[str, Any]] = {}
    if not legacy:
        for cls in spec.classes:
            row = classes.get(cls.name)
            if row is None:
                continue
            cal = class_review.get(cls.name)
            if cal is None and len(spec.classes) == 1:
                cal = spec.verification.review
            params_by_class[int(row["id"])] = {
                "name": cls.name,
                "confidence": spec.resolved_class_params(cls)["confidence"],
                "calibration": cal,
            }
    for cls in spec.classes:
        row = classes.get(cls.name)
        if row is None:
            continue
        class_ids.add(int(row["id"]))
        class_prompts[int(row["id"])] = cls.name_en or cls.name
        class_negatives[int(row["id"])] = [
            str(t).strip() for t in cls.negative_en if str(t).strip()
        ]
    if not class_ids:
        return {
            "available": True, "task_id": task_id, "scored": 0, "updated": 0,
            "failed": 0, "review_upserts": 0, "truncated": False,
            "reason": "任务类别不在项目里",
        }

    images = _task_images(task_id)
    by_image = repo.list_annotations_for_images([int(i["id"]) for i in images])
    image_by_id = {int(i["id"]): i for i in images}
    candidates: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    for image in images:
        image_id = int(image["id"])
        for ann in by_image.get(image_id, []):
            if int(ann.get("class_id", -1)) not in class_ids:
                continue
            if ann.get("source") != "auto":
                continue
            prompt = str(
                ann.get("prompt")
                or class_prompts.get(int(ann["class_id"]), "")
            ).strip()
            if not prompt:
                continue
            candidates.append((image, ann, prompt))

    total = len(candidates)
    cap = int(limit if limit is not None
              else cfg.get("verify.clip_rescore_max_annotations", 2000))
    cap = max(1, cap)
    selected = candidates[:cap]
    truncated = total > len(selected)

    clip_values: list[float] = []
    updated = 0
    failed = 0
    touched_images: set[int] = set()

    for start in range(0, len(selected), BATCH_SIZE):
        chunk = selected[start:start + BATCH_SIZE]
        items = []
        for image, ann, prompt in chunk:
            negs = class_negatives.get(int(ann["class_id"])) or NEGATIVE_TEXTS
            items.append({
                "image_path": str(image["abs_path"]),
                "box": _annotation_box(ann),
                "texts": [prompt, *negs],
            })
        result = vision.score_batch(items)
        if not result.get("available"):
            return {
                "available": False,
                "task_id": task_id,
                "reason": result.get("error") or "批量打分失败，未继续",
                "scored": len(clip_values),
                "updated": updated,
                "failed": failed + (len(selected) - start),
                "review_upserts": 0,
                "truncated": truncated,
            }
        results = result.get("results") or []
        for (image, ann, prompt), item_res in zip(chunk, results):
            scores = {
                str(s.get("text")): float(s.get("score") or 0.0)
                for s in (item_res.get("scores") or [])
            }
            pos = scores.get(prompt)
            if pos is None:
                failed += 1
                continue
            ok, _ = repo.update_annotation(
                int(ann["id"]), clip_score=float(pos),
                revision_meta={
                    "operation": "clip_rescore", "actor": "system",
                    "derive_feedback": False,
                },
            )
            if not ok:
                failed += 1
                continue
            ann["clip_score"] = float(pos)
            clip_values.append(float(pos))
            updated += 1
            touched_images.add(int(image["id"]))

    review_threshold = float(cfg.get("verify.review_score_threshold", 0.5))
    clip_low = float(cfg.get("verify.clip_low", 0.18))
    review_upserts = 0
    for image_id in sorted(touched_images):
        image = image_by_id.get(image_id) or {}
        if _recompute_review(
            task_id=task_id, image=image,
            annotations=by_image.get(image_id, []),
            class_ids=class_ids,
            threshold=float(spec.method.confidence),
            calibration=spec.verification.review,
            params_by_class=params_by_class or None,
            review_threshold=review_threshold,
            clip_low=clip_low,
        ):
            review_upserts += 1

    return {
        "available": True,
        "task_id": task_id,
        "scored": len(clip_values),
        "updated": updated,
        "failed": failed,
        "review_upserts": review_upserts,
        "truncated": truncated,
        "candidates": total,
        "clip_low": clip_low,
        "clip_score_median": round(median(clip_values), 4) if clip_values else None,
        "clip_low_count": sum(1 for v in clip_values if v < clip_low),
    }
