"""图片/视频共用入口：按项目媒体类型分派任务与导出。

图片和视频的底层执行方式不同（图片 job / 视频 video_job + 视频 worker），
但 API、Agent 工具和确认流程共用这里的入口与返回形状，避免维护两套分支。
"""

from __future__ import annotations

from typing import Any, Callable

from . import repository as repo
from . import tasks as image_tasks
from . import video_export, video_tasks, video_store
from ..video_schemas import VideoExportIn


def media_type_of(project_id: str) -> str:
    project = repo.get_project(project_id)
    if project is None:
        raise ValueError("项目不存在")
    return str(project.get("media_type") or "image")


def is_video_project(project_id: str) -> bool:
    return media_type_of(project_id) == "video"


def create_task_for_project(project_id: str, spec: Any, *, name: str = "") -> dict[str, Any]:
    media = media_type_of(project_id)
    if media == "video":
        return video_tasks.create_video_task(project_id, spec, name=name)
    return image_tasks.create_annotation_task(project_id, spec, name=name)


def task_status(task_id: str) -> dict[str, Any] | None:
    raw = repo.get_task(task_id)
    if raw is None:
        return None
    if str(raw.get("media_type") or "image") == "video":
        return video_tasks.task_status(task_id)
    return image_tasks.task_status(task_id)


def cancel_task(task_id: str) -> dict[str, Any]:
    raw = repo.get_task(task_id)
    if raw is None:
        raise ValueError("任务不存在")
    if str(raw.get("media_type") or "image") == "video":
        return video_tasks.cancel_task(task_id)
    return image_tasks.cancel_task(task_id)


def retry_task(task_id: str) -> dict[str, Any]:
    raw = repo.get_task(task_id)
    if raw is None:
        raise ValueError("任务不存在")
    if str(raw.get("media_type") or "image") == "video":
        return video_tasks.retry_failed(task_id)
    return image_tasks.retry_failed(task_id)


def summarize_task(task_id: str) -> dict[str, Any]:
    raw = repo.get_task(task_id)
    if raw is None:
        raise ValueError("任务不存在")
    if str(raw.get("media_type") or "image") == "video":
        return video_tasks.summarize(task_id)
    return image_tasks.summarize(task_id)


def list_project_tasks(project_id: str, limit: int = 20) -> list[dict[str, Any]]:
    rows = repo.list_tasks(project_id, limit=limit)
    for t in rows:
        if str(t.get("media_type") or "image") == "video":
            t["progress"] = video_tasks.task_progress(t["id"])
    return rows


def preview_export_for_project(project_id: str, body: Any) -> dict[str, Any]:
    media = media_type_of(project_id)
    if media == "video":
        if not isinstance(body, VideoExportIn):
            body = VideoExportIn.model_validate(body)
        return video_export.build_video_export_preview(project_id, body)
    from ..api.exports import ExportIn, build_export_preview

    if not isinstance(body, ExportIn):
        body = ExportIn.model_validate(body)
    return build_export_preview(project_id, body)


def execute_export_for_project(
    project_id: str, body: Any,
    should_stop: Callable[[], None] | None = None,
) -> dict[str, Any]:
    media = media_type_of(project_id)
    if media == "video":
        if not isinstance(body, VideoExportIn):
            body = VideoExportIn.model_validate(body)
        return video_export.execute_video_export(
            project_id, body, should_stop=should_stop,
        )
    from ..api.exports import ExportIn, execute_export

    if not isinstance(body, ExportIn):
        body = ExportIn.model_validate(body)
    return execute_export(project_id, body, should_stop=should_stop)


def project_video(project_id: str) -> dict[str, Any] | None:
    """返回项目唯一视频（含浏览器可播性）；无视频返回 None。"""
    rows = video_store.list_videos(project_id, limit=2)
    if not rows:
        return None
    return rows[0]
