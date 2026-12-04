"""导入标签 vs 新推理的对比任务 API。"""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..schemas import TaskSpec
from ..services import comparison, comparison_store, repository as repo
from ..services.tasks import TaskError
from .http import gzip_json_response

logger = logging.getLogger(__name__)
router = APIRouter()


class ComparisonCreateIn(BaseModel):
    import_id: str | None = None
    name: str = ""
    scope: Literal["baseline", "all"] = "baseline"
    class_ids: list[int] = Field(default_factory=list)
    spec: TaskSpec
    match_iou: float = 0.5
    unchanged_iou: float = 0.8


class ResolveIn(BaseModel):
    action: Literal[
        "adopt_new", "keep_original", "keep_both", "delete_baseline", "ignore"
    ]


class ResolveAllIn(ResolveIn):
    pass


class FinalizeIn(BaseModel):
    #: 未处理差异的收尾方式：保留原标注（默认）或全部采用新推理
    pending_action: Literal["keep_original", "adopt_new"] = "keep_original"


def _raise(exc: Exception) -> None:
    if isinstance(exc, (comparison.ComparisonConflict, comparison.ComparisonStale)):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, (comparison.ComparisonError, TaskError)):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.exception("对比接口异常")
    raise HTTPException(status_code=500, detail=f"对比失败：{exc}") from exc


def _get(comparison_id: str) -> dict:
    comp = comparison.get_comparison(comparison_id)
    if comp is None:
        raise HTTPException(status_code=404, detail="对比不存在")
    return comp


@router.post("/projects/{project_id}/comparisons")
def create_comparison(project_id: str, body: ComparisonCreateIn) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        comp = comparison.create_comparison(
            project_id, import_id=body.import_id, name=body.name,
            scope=body.scope, class_ids=body.class_ids, spec=body.spec,
            match_iou=body.match_iou, unchanged_iou=body.unchanged_iou,
        )
        return {"comparison": comp}
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable


@router.get("/projects/{project_id}/comparisons")
def list_comparisons(project_id: str) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    return {"comparisons": comparison.list_comparisons(project_id)}


@router.get("/comparisons/{comparison_id}")
def get_comparison(comparison_id: str) -> dict:
    return {"comparison": _get(comparison_id)}


@router.get("/comparisons/{comparison_id}/images")
def list_images(comparison_id: str, only_pending: bool = False,
                limit: int = 500, offset: int = 0) -> dict:
    _get(comparison_id)
    items = comparison_store.image_summaries(
        comparison_id, only_pending=only_pending,
        limit=max(1, min(int(limit), 2000)), offset=max(0, int(offset)),
    )
    return {"items": items}


@router.get("/comparisons/{comparison_id}/images/{image_id}")
def image_detail(comparison_id: str, image_id: int, request: Request):
    try:
        payload = comparison.image_detail(comparison_id, image_id)
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable
    # mask RLE 很大，按 Accept-Encoding 压缩；图片本身不走这里
    return gzip_json_response(request, payload)


@router.post("/comparisons/{comparison_id}/items/{item_id}/resolve")
def resolve_item(comparison_id: str, item_id: int, body: ResolveIn) -> dict:
    try:
        return comparison.resolve_item(comparison_id, item_id, body.action)
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable


@router.post("/comparisons/{comparison_id}/images/{image_id}/resolve-all")
def resolve_all(comparison_id: str, image_id: int, body: ResolveAllIn) -> dict:
    try:
        return comparison.resolve_all(comparison_id, image_id, body.action)
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable


@router.post("/comparisons/{comparison_id}/finalize")
def finalize(comparison_id: str, body: FinalizeIn | None = None) -> dict:
    try:
        action = (body or FinalizeIn()).pending_action
        return {"comparison": comparison.finalize(comparison_id, action)}
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable


@router.post("/comparisons/{comparison_id}/cancel")
def cancel(comparison_id: str) -> dict:
    try:
        return {"comparison": comparison.cancel(comparison_id)}
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable


@router.post("/comparisons/{comparison_id}/retry")
def retry(comparison_id: str) -> dict:
    try:
        return {"comparison": comparison.retry(comparison_id)}
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable


@router.post("/comparisons/{comparison_id}/recompute")
def recompute(comparison_id: str) -> dict:
    try:
        return {"comparison": comparison.recompute(comparison_id)}
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable


@router.delete("/comparisons/{comparison_id}")
def delete(comparison_id: str) -> dict:
    try:
        return comparison.delete(comparison_id)
    except Exception as exc:  # noqa: BLE001
        _raise(exc)
        raise  # unreachable
