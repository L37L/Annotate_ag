"""Worker ↔ API 的视频内部接口（claim/heartbeat/progress/result）。"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import db
from ..config import get_config
from ..services import video_store

logger = logging.getLogger(__name__)
router = APIRouter()


class VideoClaimIn(BaseModel):
    worker_id: str
    capabilities: list[str] = Field(default_factory=list)


class VideoHeartbeatIn(BaseModel):
    worker_id: str
    job_id: int


class VideoReleaseIn(BaseModel):
    worker_id: str
    job_id: int


class VideoProgressIn(BaseModel):
    worker_id: str
    job_id: int
    stage: str = ""
    progress: float = 0.0
    progress_json: dict[str, Any] = Field(default_factory=dict)


class VideoPartialResultIn(BaseModel):
    worker_id: str
    job_id: int
    video_id: int
    class_id: int
    tracks: list[dict[str, Any]] = Field(default_factory=list)
    prompt: str = ""
    model: str = ""
    prompt_frame: int = 0
    replace_previous: bool = True
    meta: dict[str, Any] = Field(default_factory=dict)


class VideoResultIn(BaseModel):
    worker_id: str
    job_id: int
    video_id: int
    result: dict[str, Any] = Field(default_factory=dict)
    error: str = ""


@router.post("/video/claim")
def video_claim(body: VideoClaimIn) -> dict[str, Any]:
    lease = int(get_config().get("tasks.video_job_lease_seconds")
                or get_config().get("tasks.job_lease_seconds", 900))
    max_attempts = int(get_config().get("tasks.job_max_attempts", 3))
    job = video_store.claim_video_job(
        body.worker_id, lease_seconds=lease, max_attempts=max_attempts,
    )
    if job is None:
        return {"job": None}
    if job.get("video") is None:
        video_store.complete_video_job(
            int(job["id"]), {}, state="failed", error="视频记录不存在",
        )
        return {"job": None}
    return {"job": job}


@router.post("/video/release")
def video_release(body: VideoReleaseIn) -> dict[str, Any]:
    return {"ok": True, "released": video_store.release_video_job(
        body.job_id, body.worker_id,
    )}


@router.post("/video/heartbeat")
def video_heartbeat(body: VideoHeartbeatIn) -> dict[str, Any]:
    lease = int(get_config().get("tasks.video_job_lease_seconds")
                or get_config().get("tasks.job_lease_seconds", 900))
    cancel = video_store.heartbeat_video_job(body.job_id, lease_seconds=lease)
    return {"ok": True, "cancel": bool(cancel)}


@router.post("/video/progress")
def video_progress(body: VideoProgressIn) -> dict[str, Any]:
    job = video_store.get_video_job(body.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="视频作业不存在")
    if body.worker_id and job.get("worker_id") and job["worker_id"] != body.worker_id:
        raise HTTPException(status_code=409, detail="视频作业已被其他 worker 认领")
    if job["state"] not in ("running",):
        return {"ok": True, "ignored": True}
    video_store.update_video_job_progress(
        body.job_id, stage=body.stage, progress=body.progress,
        progress_json=body.progress_json,
    )
    return {"ok": True}


@router.post("/video/partial_result")
def video_partial_result(body: VideoPartialResultIn) -> dict[str, Any]:
    job = video_store.get_video_job(body.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="视频作业不存在")
    if int(job["video_id"]) != int(body.video_id):
        raise HTTPException(status_code=409, detail="video_id 与作业不一致")
    if body.worker_id and job.get("worker_id") and job["worker_id"] != body.worker_id:
        raise HTTPException(status_code=409, detail="视频作业已被其他 worker 认领")
    if job["state"] not in ("running",):
        return {"ok": True, "ignored": True}
    task_id = job.get("task_id")
    if not task_id:
        raise HTTPException(status_code=409, detail="只有自动标注作业支持部分结果")
    ids = video_store.replace_auto_tracks(
        int(body.video_id), int(body.class_id), str(task_id), body.tracks,
        prompt=body.prompt, model=body.model, prompt_frame=int(body.prompt_frame),
        replace_previous=bool(body.replace_previous), meta=body.meta,
    )
    progress_json = dict(job.get("progress_json") or {})
    completed = set(progress_json.get("completed_classes") or [])
    completed.add(str(int(body.class_id)))
    progress_json["completed_classes"] = sorted(completed)
    video_store.update_video_job_progress(
        body.job_id, progress_json=progress_json,
    )
    db.emit_event(
        "video_tracks_updated",
        {"video_id": int(body.video_id), "class_id": int(body.class_id),
         "tracks": len(ids)},
        task_id=str(task_id),
    )
    return {"ok": True, "track_ids": ids}


@router.post("/video/result")
def video_result(body: VideoResultIn) -> dict[str, Any]:
    job = video_store.get_video_job(body.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="视频作业不存在")
    if int(job["video_id"]) != int(body.video_id):
        raise HTTPException(status_code=409, detail="video_id 与作业不一致")
    if body.worker_id and job.get("worker_id") and job["worker_id"] != body.worker_id:
        raise HTTPException(status_code=409, detail="视频作业已被其他 worker 认领")
    if job["state"] == "done":
        return {"ok": True, "already": True, "result": job.get("result_json") or {}}
    if job["state"] != "running":
        raise HTTPException(
            status_code=409, detail=f"视频作业状态为 {job['state']}，拒绝回传",
        )
    if body.error:
        done = video_store.complete_video_job(
            body.job_id, {"error": body.error}, state="failed", error=body.error,
        )
        if job.get("task_id"):
            video_store.touch_video(int(body.video_id))
        return {"ok": False, "error": body.error, **done}

    result = dict(body.result or {})
    if job.get("kind") == "add_track":
        if not result.get("track"):
            err = "交互新增结果缺少 track"
            video_store.complete_video_job(body.job_id, {"error": err}, state="failed", error=err)
            return {"ok": False, "error": err}
        track = result["track"]
        video = video_store.get_video(int(body.video_id))
        if video is None:
            raise HTTPException(status_code=404, detail="视频不存在")
        class_id = int(track.get("class_id") or (job.get("spec") or {}).get("class_id") or 0)
        frames = list(track.get("frames") or [])
        track_id = video_store.insert_manual_track(
            int(body.video_id), class_id, frames,
            track_key=track.get("track_key"),
            prompt=str(track.get("prompt") or ""),
            model=str(track.get("model") or ""),
            prompt_frame=int(track.get("prompt_frame") or 0),
            meta=dict(track.get("meta") or {}),
            revision_meta={
                "operation": "video_track_create", "actor": "interactive",
            },
        )
        out = {"track_id": track_id, "frames": len(frames)}
        done = video_store.complete_video_job(body.job_id, out, state="done")
        if video.get("status") in ("unlabeled", "empty"):
            video_store.update_video(int(body.video_id), status="manual")
        db.emit_event(
            "video_track_created",
            {"video_id": int(body.video_id), "track_id": track_id},
        )
        try:
            from ..services import video_tasks

            video_tasks.notify_track_change(str(video["project_id"]))
        except Exception:  # noqa: BLE001 - 不影响结果回传
            logger.warning("人工新增轨道后检查自动训练失败 video=%s", body.video_id,
                           exc_info=True)
        return {"ok": True, **out, **done}

    # 自动标注：允许最终消息直接携带 tracks_by_class（也兼容只走 partial_result）
    if result.get("tracks_by_class"):
        task_id = str(job.get("task_id") or "")
        for item in result["tracks_by_class"]:
            video_store.replace_auto_tracks(
                int(body.video_id), int(item["class_id"]), task_id,
                list(item.get("tracks") or []),
                prompt=str(item.get("prompt") or ""),
                model=str(item.get("model") or ""),
                prompt_frame=int(item.get("prompt_frame") or 0),
                replace_previous=bool(item.get("replace_previous", True)),
            )
    track_count = int(result.get("tracks") or 0)
    frame_count = int(result.get("frames") or 0)
    if not track_count:
        track_count = video_store.video_track_counts(int(body.video_id))["total"]
    if not frame_count:
        frame_count = int(db.query_scalar(
            "SELECT COUNT(*) FROM video_track_frame f JOIN video_track t "
            "ON t.id = f.track_id WHERE t.video_id = ? AND t.deleted_at IS NULL",
            (int(body.video_id),), default=0,
        ) or 0)
    result["tracks"] = track_count
    result["frames"] = frame_count
    done = video_store.complete_video_job(body.job_id, result, state="done")
    video_store.update_video(
        int(body.video_id),
        status="auto" if track_count > 0 else "empty",
        error="",
    )
    db.emit_event(
        "video_annotated",
        {"video_id": int(body.video_id), "tracks": track_count, "frames": frame_count},
        task_id=str(job.get("task_id")) if job.get("task_id") else None,
    )
    return {"ok": True, **result, **done}
