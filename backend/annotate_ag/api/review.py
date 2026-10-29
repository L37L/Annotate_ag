"""复核队列接口。

复核是这个系统的核心闭环之一：模型不可能全对，**把「哪些需要人看」挑出来**
比把准确率再提高一个点更有价值。每一条复核项都带着 `signals_json`，
说明它为什么被判为需要复核（低置信、极小目标、零检出……），
前端据此展示原因，而不是只给一个「待复核」的红点。
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..services import repository as repo

logger = logging.getLogger(__name__)
router = APIRouter()

#: 允许的复核结果。
#: 用 `fixed` 而不是直接删除，是为了保留「哪类错误最常被人工修正」的统计——
#: 那是后续调提示词/阈值的依据。
_REVIEW_STATES = ("accepted", "fixed", "ignored")


class ResolveIn(BaseModel):
    state: str = "accepted"


@router.get("/projects/{project_id}/review")
def list_review(project_id: str, state: str = "pending", limit: int = 200) -> dict:
    """按分数从高到低列出复核项（最可疑的排最前）。"""
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    items = repo.list_review_items(project_id, state=state, limit=int(limit))
    return {"items": items, "counts": repo.review_counts(project_id)}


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
    if not repo.resolve_review_item(review_id, body.state):
        raise HTTPException(status_code=404, detail="复核项不存在")

    image_id = int(item["image_id"])
    if body.state == "accepted":
        repo.set_image_status(image_id, "verified")
    elif body.state == "fixed":
        repo.set_image_status(image_id, "manual")
    repo.set_image_review_score(image_id, 0.0)

    image = repo.get_image(image_id)
    counts = repo.review_counts(image["project_id"]) if image else {}
    return {
        "ok": True,
        "state": body.state,
        "image_id": image_id,
        "counts": counts,
    }
