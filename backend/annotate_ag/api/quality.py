"""标注质量检查接口：重复标注分析/清理。

Agent 也可以调用同一套服务（见 agent/tools.py 的 analyze_annotations /
dedupe_annotations），保证「人点按钮」和「Agent 自动判断」用的是同一份规则。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..services import quality as quality_service
from ..services import repository as repo

router = APIRouter()


class QualityIn(BaseModel):
    task_id: str | None = None
    image_ids: list[int] | None = None
    same_class_only: bool = True
    iou_threshold: float = Field(0.6, ge=0.0, le=1.0)
    containment_threshold: float = Field(0.85, ge=0.0, le=1.0)
    limit_images: int = Field(200, ge=1, le=5000)
    #: dedupe 接口用；默认只预览，必须显式传 false 才真正删除
    dry_run: bool = True
    #: 非 dry-run 时必须由界面显式带上 confirm=true，防止误调用直接删数据
    confirm: bool = False


@router.post("/projects/{project_id}/annotations/analyze")
def analyze_annotations(project_id: str, body: QualityIn | None = None) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    body = body or QualityIn()
    return quality_service.analyze(
        project_id,
        task_id=body.task_id,
        image_ids=body.image_ids,
        same_class_only=body.same_class_only,
        iou_threshold=body.iou_threshold,
        containment_threshold=body.containment_threshold,
        limit_images=body.limit_images,
    )


@router.post("/projects/{project_id}/annotations/dedupe")
def dedupe_annotations(project_id: str, body: QualityIn | None = None) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    body = body or QualityIn()
    if not body.dry_run and not body.confirm:
        raise HTTPException(
            status_code=400,
            detail="删除重复标注需要界面二次确认（confirm=true）；"
                   "Agent 只能做 dry_run 预览。",
        )
    return quality_service.dedupe(
        project_id,
        task_id=body.task_id,
        image_ids=body.image_ids,
        same_class_only=body.same_class_only,
        iou_threshold=body.iou_threshold,
        containment_threshold=body.containment_threshold,
        limit_images=body.limit_images,
        dry_run=body.dry_run,
    )
