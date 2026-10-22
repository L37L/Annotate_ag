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
    """人对某张图作出结论。

    注意：这里只改复核项的状态。**标注本身的修改走 PUT /images/{id}/annotations**，
    而且那条路径会顺带把该图所有待复核项标成 fixed（见 annotations.py 的
    `resolve_pending_reviews`）——因为人一旦动手改过，原来那些疑点就都处理过了。
    """
    if body.state not in _REVIEW_STATES:
        raise HTTPException(
            status_code=400,
            detail=f"state 必须是 {_REVIEW_STATES} 之一，收到 {body.state!r}",
        )
    if not repo.resolve_review_item(review_id, body.state):
        raise HTTPException(status_code=404, detail="复核项不存在")
    return {"ok": True, "state": body.state}
