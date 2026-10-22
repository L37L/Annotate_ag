"""批量标注任务的 HTTP 接口。

这里的逻辑都很薄——真正的任务状态机在 `services/tasks.py`，
因为 Agent 的工具也要建任务、查进度，两边必须共用一份实现。
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..services import repository as repo
from ..services import tasks as task_service

logger = logging.getLogger(__name__)
router = APIRouter()


class TaskCreateIn(BaseModel):
    spec: dict
    name: str = ""
    # 直接指定要处理的 image_id（Agent 的「只重跑受影响子集」用）
    image_ids: list[int] | None = None


@router.post("/projects/{project_id}/tasks")
def create_task(project_id: str, body: TaskCreateIn) -> dict:
    """按 TaskSpec 建任务：解析图片集合并为每张图拆一个 job。"""
    try:
        task = task_service.create_annotation_task(
            project_id, body.spec, name=body.name, image_ids=body.image_ids
        )
    except task_service.TaskError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task["progress"] = repo.task_progress(task["id"])
    return {"task": task}


@router.get("/tasks/{task_id}")
def get_task(task_id: str) -> dict:
    task = task_service.task_status(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"task": task}


@router.get("/projects/{project_id}/tasks")
def list_tasks(project_id: str, limit: int = 50) -> dict:
    tasks = repo.list_tasks(project_id, limit=limit)
    for t in tasks:
        t["progress"] = repo.task_progress(t["id"])
    return {"tasks": tasks}


@router.post("/tasks/{task_id}/cancel")
def cancel_task(task_id: str) -> dict:
    try:
        result = task_service.cancel_task(task_id)
    except task_service.TaskError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, **result}


@router.post("/tasks/{task_id}/retry")
def retry_task(task_id: str) -> dict:
    try:
        result = task_service.retry_failed(task_id)
    except task_service.TaskError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, **result}


@router.get("/tasks/{task_id}/summary")
def task_summary(task_id: str) -> dict:
    """给 Agent 用的定量摘要（进度、失败原因分布），不含任何图像信息。"""
    try:
        return {"summary": task_service.summarize(task_id)}
    except task_service.TaskError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/tasks/{task_id}/jobs")
def list_jobs(task_id: str, state: str | None = None, limit: int = 200) -> dict:
    jobs = repo.jobs_for_task(task_id, state=state)[:limit]
    return {"jobs": jobs}


@router.get("/tasks/{task_id}/preview")
def task_preview(task_id: str, limit: int = 20) -> dict:
    """已完成作业的结果预览（前端任务面板里展示）。"""
    jobs = repo.jobs_for_task(task_id, state="done")[:limit]
    return {"jobs": jobs}
