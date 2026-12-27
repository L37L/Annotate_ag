"""复核队列接口。

复核是这个系统的核心闭环之一：模型不可能全对，**把「哪些需要人看」挑出来**
比把准确率再提高一个点更有价值。每一条复核项都带着 `signals_json`，
说明它为什么被判为需要复核（低置信、极小目标、零检出……），
前端据此展示原因，而不是只给一个「待复核」的红点。
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..services import repository as repo
from .http import gzip_json_response

logger = logging.getLogger(__name__)
router = APIRouter()

#: 允许的复核结果。
#: 用 `fixed` 而不是直接删除，是为了保留「哪类错误最常被人工修正」的统计——
#: 那是后续调提示词/阈值的依据。
_REVIEW_STATES = ("accepted", "fixed", "ignored")


class ResolveIn(BaseModel):
    state: str = "accepted"
    reason_code: str = ""
    note: str = ""


@router.get("/projects/{project_id}/review")
def list_review(project_id: str, request: Request, state: str = "pending", limit: int = 200,
                comparison_id: str | None = None,
                task_id: str | None = None):
    """按分数从高到低列出复核项（最可疑的排最前）。

    `comparison_id` 只列出某次对比的差异项；`task_id` 只列出某个任务的复核项
    （固定回归评测按任务取复核命中率时用）。
    """
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    filter_task_id = task_id or None
    if comparison_id:
        from ..services import comparison_store

        comp = comparison_store.get_comparison(comparison_id)
        if comp is None or comp["project_id"] != project_id:
            raise HTTPException(status_code=404, detail="对比不存在")
        filter_task_id = comp.get("task_id")
    items = repo.list_review_items(
        project_id, state=state, limit=int(limit), task_id=filter_task_id
    )
    return gzip_json_response(request, {
        "items": items, "counts": repo.review_counts(project_id),
    })


@router.post("/review/{review_id}/resolve")
def resolve_review(review_id: int, body: ResolveIn) -> dict:
    """人对某张图作出结论，并同步图片状态。

    复核只改状态、不碰标注内容；标注本身的修改走
    `PUT /images/{id}/annotations`，那条路径会把该图所有待复核项标成 fixed。

    同步规则（让工作台的图片状态与复核结果一致）：
      - accepted：保留自动标注，图片标记为 `verified`；
      - ignored：保留自动标注，只清掉复核分；
      - fixed：图片标记为 `manual`（人已经改过）。
    """
    if body.state not in _REVIEW_STATES:
        raise HTTPException(
            status_code=400,
            detail=f"state 必须是 {_REVIEW_STATES} 之一，收到 {body.state!r}",
        )

    item = repo.get_review_item(review_id)
    if item is None:
        raise HTTPException(status_code=404, detail="复核项不存在")
    signals = item.get("signals_json") or {}
    is_comparison = signals.get("kind") == "comparison"
    image_id = int(item["image_id"])

    if is_comparison:
        if body.state == "fixed":
            raise HTTPException(
                status_code=400,
                detail="对比项请在对比列表里逐实例选择“采用新/保留原”",
            )
        from ..services import comparison

        action = "keep_original" if body.state == "accepted" else "ignore"
        comp_view = None
        try:
            result = comparison.resolve_all(
                str(signals.get("comparison_id")), image_id, action
            )
            comp_view = result.get("comparison")
        except Exception as exc:  # noqa: BLE001
            logger.warning("收尾对比项失败 review=%s: %s", review_id, exc)
        # 放在 resolve_all 之后：_refresh_review 在 pending 清空时会自动
        # 写 accepted/fixed，这里以用户明确选择（尤其 ignored）为最终状态。
        if not repo.resolve_review_item(review_id, body.state):
            raise HTTPException(status_code=404, detail="复核项不存在")
        try:
            from ..services import annotation_history

            annotation_history.record_review_feedback(
                item, body.state, reason_code=body.reason_code, note=body.note,
            )
        except Exception:  # noqa: BLE001 - 反馈记录失败不反向阻断复核
            logger.exception("记录复核反馈失败 review=%s", review_id)
        # 不覆盖 image.status/review_score：导入标签的状态由导入批次维护
        image = repo.get_image(image_id)
        counts = repo.review_counts(image["project_id"]) if image else {}
        return {
            "ok": True, "state": body.state, "image_id": image_id,
            "counts": counts, "comparison": True, "comparison_view": comp_view,
        }

    if not repo.resolve_review_item(review_id, body.state):
        raise HTTPException(status_code=404, detail="复核项不存在")
    try:
        from ..services import annotation_history

        annotation_history.record_review_feedback(
            item, body.state, reason_code=body.reason_code, note=body.note,
        )
    except Exception:  # noqa: BLE001
        logger.exception("记录复核反馈失败 review=%s", review_id)

    if body.state == "accepted":
        repo.set_image_status(image_id, "verified")
    elif body.state == "fixed":
        repo.set_image_status(image_id, "manual")
    repo.set_image_review_score(image_id, 0.0)

    image = repo.get_image(image_id)
    counts = repo.review_counts(image["project_id"]) if image else {}
    if image:
        try:
            from ..services import model_router

            model_router.maybe_enqueue_on_labels(image["project_id"])
        except Exception:  # noqa: BLE001
            pass
        try:
            from ..services import model_training

            model_training.maybe_enqueue_on_labels(image["project_id"])
        except Exception:  # noqa: BLE001
            pass
    return {
        "ok": True,
        "state": body.state,
        "image_id": image_id,
        "counts": counts,
    }
