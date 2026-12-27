"""批量标注任务的 HTTP 接口。

这里的逻辑都很薄——真正的任务状态机在 `services/tasks.py`，
因为 Agent 的工具也要建任务、查进度，两边必须共用一份实现。
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from ..services import idempotency
from ..services import repository as repo
from ..services import tasks as task_service
from ..services import video_store
from ..services import video_tasks

logger = logging.getLogger(__name__)
router = APIRouter()


class TaskCreateIn(BaseModel):
    spec: dict
    name: str = ""
    # 直接指定要处理的 image_id（Agent 的「只重跑受影响子集」用）
    image_ids: list[int] | None = None
    video_ids: list[int] | None = None


@router.post("/projects/{project_id}/tasks")
def create_task(
    project_id: str,
    body: TaskCreateIn,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    """按 TaskSpec 建任务：解析图片集合并为每张图拆一个 job。

    带 `Idempotency-Key` 时，请求超时后重试不会建出第二个任务：
    完成后重试直接返回第一次的响应，执行中重试返回 409。
    """
    raw = (idempotency_key or "").strip()
    key = f"task:{project_id}:{raw}" if raw else ""
    owned = False
    if key:
        status, stored = idempotency.begin(key, "task_create")
        if status == "done":
            return stored
        if status == "running":
            raise HTTPException(
                status_code=409, detail="这个建任务请求正在执行，请稍候刷新。",
            )
        owned = True
    try:
        project = repo.get_project(project_id)
        if project is None:
            raise task_service.TaskError("项目不存在")
        if str(project.get("media_type") or "image") == "video":
            task = video_tasks.create_video_task(
                project_id, body.spec, name=body.name,
                video_ids=body.video_ids,
            )
        else:
            task = task_service.create_annotation_task(
                project_id, body.spec, name=body.name, image_ids=body.image_ids
            )
        # 任务已经落库；进度查询失败不能让接口 500，否则客户端重试会再建一个
        # （幂等键此时被 abort）。进度可以稍后从 /tasks/{id} 再取。
        try:
            if task.get("media_type") == "video":
                task["progress"] = video_tasks.task_progress(task["id"])
            else:
                task["progress"] = repo.task_progress(task["id"])
        except Exception:  # noqa: BLE001
            logger.exception("读取新任务进度失败 task=%s", task.get("id"))
        payload = {"task": task}
    except (task_service.TaskError, video_tasks.VideoTaskError) as exc:
        if owned:
            # 删除占位
            idempotency.abort(key)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        if owned:
            idempotency.abort(key)
        raise

    if owned:
        try:
            # 操作完成将响应入库，完成幂等
            idempotency.finish(key, payload)
        except Exception:  # noqa: BLE001 - 记录失败不该让已建好的任务变成 500
            logger.exception("保存建任务幂等记录失败 key=%s", key)
    return payload


@router.get("/tasks/{task_id}")
def get_task(task_id: str) -> dict:
    task = task_service.task_status(task_id)
    if task is None:
        raw = video_store.get_task(task_id)
        if raw is not None and raw.get("media_type") == "video":
            task = video_tasks.task_status(task_id)
    elif task.get("media_type") == "video":
        task = video_tasks.task_status(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"task": task}


@router.get("/tasks/{task_id}/timing")
def get_task_timing(task_id: str) -> dict:
    """任务耗时汇总（读 job.result_json 里 worker 回传的 timings）。

    只做只读聚合：不触发任务收尾，也不改变任何状态；benchmark 用它把
    「引擎 s/图」写进回归记录。老任务没有阶段数据时返回 0/None 字段。
    """
    timing = repo.task_timing(task_id)
    if timing is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"timing": timing}


@router.get("/projects/{project_id}/tasks")
def list_tasks(project_id: str, limit: int = 50) -> dict:
    tasks = repo.list_tasks(project_id, limit=limit)
    for t in tasks:
        if t.get("media_type") == "video":
            t["progress"] = video_tasks.task_progress(t["id"])
        else:
            t["progress"] = repo.task_progress(t["id"])
    return {"tasks": tasks}


@router.post("/tasks/{task_id}/cancel")
def cancel_task(task_id: str) -> dict:
    task = video_store.get_task(task_id)
    if task is not None and task.get("media_type") == "video":
        try:
            result = video_tasks.cancel_task(task_id)
        except video_tasks.VideoTaskError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **result}
    try:
        result = task_service.cancel_task(task_id)
    except task_service.TaskError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, **result}


@router.post("/tasks/{task_id}/retry")
def retry_task(task_id: str) -> dict:
    task = video_store.get_task(task_id)
    if task is not None and task.get("media_type") == "video":
        try:
            result = video_tasks.retry_failed(task_id)
        except video_tasks.VideoTaskError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **result}
    try:
        result = task_service.retry_failed(task_id)
    except task_service.TaskError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, **result}


@router.get("/tasks/{task_id}/summary")
def task_summary(task_id: str) -> dict:
    """给 Agent 用的定量摘要（进度、失败原因分布），不含任何图像信息。"""
    task = video_store.get_task(task_id)
    if task is not None and task.get("media_type") == "video":
        try:
            return {"summary": video_tasks.summarize(task_id)}
        except video_tasks.VideoTaskError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        return {"summary": task_service.summarize(task_id)}
    except task_service.TaskError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/tasks/{task_id}/jobs")
def list_jobs(task_id: str, state: str | None = None, limit: int = 200) -> dict:
    task = video_store.get_task(task_id)
    if task is not None and task.get("media_type") == "video":
        jobs = video_store.list_video_jobs(task_id=task_id, state=state)[:limit]
        return {"jobs": jobs}
    jobs = repo.jobs_for_task(task_id, state=state)[:limit]
    return {"jobs": jobs}


@router.get("/tasks/{task_id}/preview")
def task_preview(task_id: str, limit: int = 20) -> dict:
    """已完成作业的结果预览（前端任务面板里展示）。"""
    jobs = repo.jobs_for_task(task_id, state="done")[:limit]
    return {"jobs": jobs}


@router.get("/tasks/{task_id}/images")
def list_task_images(task_id: str, cursor: int = 0, limit: int = 300) -> dict:
    """任务批次的图片列表，供工作台按批次浏览与前后切换。"""
    if repo.get_task(task_id) is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    limit = max(1, min(int(limit), 1000))
    rows = repo.list_task_images(task_id, cursor=cursor, limit=limit)
    next_cursor = rows[-1]["id"] if len(rows) == limit else None
    counts = repo.annotation_counts([r["id"] for r in rows])
    for r in rows:
        r["annotation_count"] = counts.get(r["id"], 0)
        r["has_thumbnail"] = bool(r.get("thumb_path"))
    return {
        "task_id": task_id,
        "images": rows,
        "next_cursor": next_cursor,
        "total": repo.count_task_images(task_id),
    }


@router.post("/tasks/{task_id}/rescore_clip")
def rescore_clip(task_id: str, limit: int | None = None) -> dict:
    """用本地 Vision embedding 给该任务的 auto 标注补 clip 分并重算复核分。

    同步执行（默认上限 `verify.clip_rescore_max_annotations`，2000 条），
    Vision 不可用时返回 available=false，不修改任何数据。
    """
    from ..services.clip_review import rescore_task_clip

    if repo.get_task(task_id) is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    try:
        return rescore_task_clip(task_id, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/tasks/{task_id}/vlm_review")
def vlm_review_task_endpoint(
    task_id: str, force: bool = False,
    max_detections: int | None = None,
    max_zero_images: int | None = None,
) -> dict:
    """有预算的 VLM 抽查：只写复核证据，不自动删/补标注。

    同步执行；VLM 不可用时返回 available=false，不改数据。
    """
    from ..services.vlm_review import review_task_vlm

    task = repo.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.get("comparison_id"):
        raise HTTPException(status_code=400, detail="对比任务不参与 VLM 抽查")
    if task.get("state") not in ("done", "partial"):
        raise HTTPException(status_code=400, detail="任务还没跑完")
    try:
        return review_task_vlm(
            task_id, force=bool(force),
            max_detections=max_detections,
            max_zero_images=max_zero_images,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/tasks/{task_id}/discard")
def discard_task_results(task_id: str) -> dict:
    """丢弃该任务的自动标注（保留人工修改），用于「换方案重试」。"""
    task = repo.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.get("comparison_id"):
        raise HTTPException(
            status_code=409,
            detail="对比任务不能丢弃结果；请关闭/删除对比，或逐实例处理",
        )
    result = repo.discard_task_results(
        task_id,
        revision_meta={"operation": "discard_task", "actor": "api"},
    )
    try:
        from ..services import annotation_history

        annotation_history.sync_strategy_trial(task_id)
    except Exception:  # noqa: BLE001 - 账本同步不阻塞丢弃结果
        logger.exception("同步策略账本失败 task=%s", task_id)
    return {"ok": True, **result}
