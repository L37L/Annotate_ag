"""视频、轨道、时间轴数据与交互新增操作 API。"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from .. import db
from ..config import get_config
from ..services import repository as repo
from ..services import storage
from ..services import video_media
from ..services import video_store
from ..services import video_tasks
from ..video_schemas import (
    VideoFrameEditIn,
    VideoPlanPreviewIn,
    VideoPromptIn,
    VideoTrackPatch,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# --------------------------------------------------------------------------- #
# HTTP Range 流（浏览器视频播放/拖动必需）
# --------------------------------------------------------------------------- #

def _parse_range(header: str, size: int) -> tuple[int, int] | None:
    if size <= 0 or not header:
        return None
    text = header.strip()
    if not text.lower().startswith("bytes="):
        return None
    spec = text[6:].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    try:
        if start_s == "":
            suffix = int(end_s)
            if suffix <= 0:
                return None
            start = max(0, size - suffix)
            end = size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
    except ValueError:
        return None
    if start < 0 or start >= size or end < start:
        return None
    return start, min(end, size - 1)


def _stream_file(path: Path, request: Request, media_type: str,
                 extra_headers: dict[str, str] | None = None) -> Response:
    try:
        st = path.stat()
    except OSError as exc:
        raise HTTPException(status_code=404, detail="视频文件不存在") from exc
    size = st.st_size
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=300",
        **(extra_headers or {}),
    }
    if_none_match = request.headers.get("if-none-match")
    etag = f'"{path.name}-{st.st_mtime_ns}-{size}"'
    headers["ETag"] = etag
    range_header = request.headers.get("range", "")
    # 视频 <video> 会发 Range + If-None-Match；此时若返回 304（无 body）部分浏览器
    # 会直接判定媒体加载失败。有 Range 时始终按 Range 返回 206，只在普通请求用 304。
    if if_none_match == etag and not range_header:
        return Response(status_code=304, headers=headers)

    if range_header:
        rng = _parse_range(range_header, size)
        if rng is None:
            headers["Content-Range"] = f"bytes */{size}"
            return Response(status_code=416, headers=headers)
    else:
        rng = None

    is_head = request.method.upper() == "HEAD"
    if rng is None:
        headers["Content-Length"] = str(size)
        status_code = 200
        if is_head:
            return Response(status_code=status_code, media_type=media_type, headers=headers)
        return StreamingResponse(
            _iter_file(path, 0, size - 1),
            media_type=media_type, headers=headers, status_code=status_code,
        )
    start, end = rng
    length = end - start + 1
    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    headers["Content-Length"] = str(length)
    if is_head:
        return Response(status_code=206, media_type=media_type, headers=headers)
    return StreamingResponse(
        _iter_file(path, start, end),
        media_type=media_type, status_code=206, headers=headers,
    )


def _iter_file(path: Path, start: int, end: int, chunk: int = 256 * 1024) -> Iterator[bytes]:
    with path.open("rb") as fh:
        fh.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = fh.read(min(chunk, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


# --------------------------------------------------------------------------- #
# 视频列表 / 详情 / 流 / 缩略图
# --------------------------------------------------------------------------- #

def _decorate_video(row: dict[str, Any]) -> dict[str, Any]:
    """统一给视频行补上浏览器可播性、当前可用源和流缓存版本。"""
    return video_media.decorate_playback(row)


@router.get("/projects/{project_id}/videos")
def list_videos(project_id: str, status: str | None = None,
                search: str | None = None, cursor: int = 0,
                limit: int = 200) -> dict[str, Any]:
    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    if str(project.get("media_type") or "image") != "video":
        raise HTTPException(status_code=400, detail="项目不是视频项目")
    limit = max(1, min(int(limit), 1000))
    rows = video_store.list_videos(
        project_id, status=status, search=search, cursor=cursor, limit=limit,
    )
    for row in rows:
        _decorate_video(row)
        row["track_counts"] = video_store.video_track_counts(int(row["id"]))
        row["has_thumbnail"] = bool(
            row.get("thumb_path") and Path(row["thumb_path"]).exists()
        )
    next_cursor = int(rows[-1]["id"]) if len(rows) == limit else None
    counts = video_store.video_status_counts(project_id)
    total = video_store.count_videos(project_id)
    return {
        "videos": rows, "next_cursor": next_cursor, "total": total,
        "counts": counts, "coverage": video_store.video_coverage(project_id),
    }


@router.get("/videos/{video_id}")
def get_video(video_id: int) -> dict[str, Any]:
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    _decorate_video(video)
    video["track_counts"] = video_store.video_track_counts(video_id)
    return {"video": video}


@router.post("/video-plan-preview")
def video_plan_preview(body: VideoPlanPreviewIn) -> dict[str, Any]:
    """导入前预览规范分析帧网格（帧数/覆盖范围/预计缓存体积/截断与上限提示）。"""
    try:
        resolved = storage.resolve_under_roots(body.path)
    except storage.PathNotAllowed as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"视频文件不存在：{resolved}")
    meta = video_media.probe_video(resolved)
    if meta is None:
        raise HTTPException(status_code=400, detail="无法读取视频元数据，请检查文件是否完整")
    size_bytes = int(resolved.stat().st_size)
    try:
        opts = body.options.normalize()
        plan = video_media.compute_analysis_plan(
            {**meta, "size_bytes": size_bytes}, opts,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"视频参数无效：{exc}") from exc
    limit = video_media.max_analysis_frames()
    count = int(plan["analysis_frame_count"])
    width = int(plan["analysis_width"] or meta.get("width") or 0)
    height = int(plan["analysis_height"] or meta.get("height") or 0)
    per_frame = max(
        12_000,
        int(width * height * video_media.ANALYSIS_FRAME_BYTES_PER_PIXEL),
    )
    probe_row = {**meta, "size_bytes": size_bytes}
    proxy_reason = video_media.proxy_recommend_reason(probe_row)
    proxy_rec = video_media.proxy_recommended(probe_row)
    warnings: list[str] = []
    requested_fps = float(plan.get("requested_analysis_fps") or plan["analysis_fps"])
    if plan.get("fps_adjusted"):
        warnings.append(
            f"受 max_frames={plan.get('max_frames')} 限制，分析帧率已从 "
            f"{requested_fps:.2f} fps 自动降为 {plan['analysis_fps']:.2f} fps，"
            "以保留完整时间段。"
        )
    if plan.get("truncated"):
        warnings.append(
            f"受 max_frames={plan.get('max_frames')} 限制，仅覆盖 "
            f"{plan['start_sec']:.1f}–{float(plan.get('end_sec') or 0):.1f}s"
            f"（共 {count} 帧）；如需完整覆盖请提高 max_frames 或降低分析帧率。"
        )
    exceeds = bool(limit > 0 and count > limit)
    if exceeds:
        warnings.append(
            f"预计 {count} 帧超过单任务安全上限 {limit} 帧"
            "（worker.video.max_analysis_frames），标注任务会失败；"
            "请降低分析帧率、调小 max_frames 或截取较短时间段。"
        )
    if proxy_rec and str(opts.get("proxy_mode") or "auto") != "never":
        warnings.append(
            f"建议生成浏览器代理（{proxy_reason}）：直接播放源文件可能卡顿，"
            "代理仅用于网页播放，不影响分析帧与导出。"
        )
    return {
        "path": str(resolved),
        "probe": probe_row,
        "plan": {k: v for k, v in plan.items() if k != "options"},
        "max_analysis_frames": limit,
        "exceeds_limit": exceeds,
        "estimated_frame_bytes": per_frame,
        "estimated_disk_bytes": per_frame * count,
        "proxy_recommended": proxy_rec,
        "proxy_recommend_reason": proxy_reason,
        "warnings": warnings,
    }


@router.get("/videos/{video_id}/timing")
def get_video_timing(video_id: int) -> dict[str, Any]:
    """返回分析帧号与实际播放文件的帧时序映射（供前端精确 seek / 播放同步）。"""
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    try:
        timing = video_media.playback_frame_timing(video)
    except video_media.VideoMediaError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"video_id": video_id, **timing}


@router.post("/videos/{video_id}/proxy")
def regenerate_proxy(video_id: int) -> dict[str, Any]:
    """手动重新生成浏览器代理（代理失败或缺失时使用）。"""
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    src = Path(str(video.get("abs_path") or ""))
    if not src.is_file():
        raise HTTPException(status_code=410, detail="源视频文件已不存在")
    project = repo.get_project(str(video["project_id"]))
    opts = ((project or {}).get("settings_json") or {}).get("video_defaults") or {}
    try:
        max_side = int(opts.get("proxy_max_side") or 1280)
    except (TypeError, ValueError):
        max_side = 1280
    video_media.schedule_proxy(
        str(video["project_id"]), video_id, src, max_side=max_side,
    )
    latest = video_store.get_video(video_id) or video
    _decorate_video(latest)
    return {"ok": True, "video": latest}


@router.api_route("/videos/{video_id}/stream", methods=["GET", "HEAD"])
def video_stream(video_id: int, request: Request):
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    playable = video_media.browser_playable(video)
    proxy = Path(str(video.get("proxy_path") or ""))
    if video.get("proxy_state") == "ready" and proxy.is_file():
        return _stream_file(
            proxy, request, "video/mp4",
            {
                "X-Video-Source": "proxy",
                "Cache-Control": "private, max-age=3600",
            },
        )
    if not playable:
        state = str(video.get("proxy_state") or "missing")
        error = str(video.get("proxy_error") or "")
        detail = (
            "视频代理生成失败，请重新生成代理"
            if state == "failed" else
            "浏览器无法直接解码该视频，代理仍在生成中，请稍后重试"
        )
        return JSONResponse(
            status_code=409,
            content={
                "detail": detail,
                "proxy_state": state,
                "proxy_error": error,
                "codec": video.get("codec") or "",
                "browser_playable": False,
            },
            headers={
                "Cache-Control": "no-store",
                "Retry-After": "1",
                "X-Video-Proxy-State": state,
            },
        )
    original = Path(str(video.get("abs_path") or ""))
    if not original.is_file():
        raise HTTPException(status_code=410, detail="源视频文件已不存在")
    suffix = original.suffix.lower()
    media_type = {
        ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
        ".webm": "video/webm", ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
    }.get(suffix, "application/octet-stream")
    return _stream_file(
        original, request, media_type,
        {
            "X-Video-Source": "original",
            "Cache-Control": "private, max-age=300",
        },
    )


@router.get("/videos/{video_id}/thumbnail")
def video_thumbnail(video_id: int, request: Request, force: bool = False):
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    path = Path(str(video.get("thumb_path") or ""))
    if force or not path.is_file():
        src = Path(str(video.get("abs_path") or ""))
        if not src.is_file():
            raise HTTPException(status_code=410, detail="源视频文件已不存在")
        start = float(video.get("start_sec") or 0.0)
        path = video_media.ensure_thumbnail(
            video_id, src, timestamp=start + 0.1, force=force,
        )
        if path.is_file():
            video_store.update_video(video_id, thumb_path=str(path))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="缩略图不可用")
    return FileResponse(path, media_type="image/webp",
                        headers={"Cache-Control": "private, max-age=3600"})


@router.delete("/videos/{video_id}")
def delete_video(video_id: int) -> dict[str, Any]:
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    project_id = str(video["project_id"])
    with db.transaction() as conn:
        conn.execute("DELETE FROM video WHERE id = ?", (int(video_id),))
    try:
        vdir = storage.video_dir(video_id).resolve()
        root = (Path(get_config().data_root) / "videos").resolve()
        if vdir.exists() and vdir.parent == root:
            shutil.rmtree(vdir, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("清理视频派生目录失败 %s: %s", video_id, exc)
    repo.touch_project(project_id)
    return {"ok": True}


# --------------------------------------------------------------------------- #
# 轨道 / 帧 / mask
# --------------------------------------------------------------------------- #

@router.get("/videos/{video_id}/tracks")
def list_tracks(video_id: int, class_id: int | None = None,
                source: str | None = None,
                include_deleted: bool = False) -> dict[str, Any]:
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    tracks = video_store.list_tracks(
        video_id, class_id=class_id, include_deleted=include_deleted, source=source,
    )
    return {
        "video_id": video_id,
        "tracks": tracks,
        "counts": video_store.video_track_counts(video_id),
    }


@router.get("/videos/{video_id}/frames/{frame_index}/annotations")
def frame_annotations(video_id: int, frame_index: int) -> dict[str, Any]:
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    n = int(video.get("analysis_frame_count") or 0)
    if frame_index < 0 or (n and frame_index >= n):
        raise HTTPException(status_code=400, detail=f"frame_index 超出范围 0..{max(0, n - 1)}")
    items = video_store.get_frame_annotations(video_id, frame_index)
    return {
        "video_id": video_id,
        "frame_index": frame_index,
        "timestamp": video_media.frame_timestamp(video, frame_index),
        "orig_frame_index": video_media.orig_frame_index(video, frame_index),
        "annotations": items,
    }


@router.get("/videos/{video_id}/frames/{frame_index}/image")
def frame_image(video_id: int, frame_index: int):
    """规范分析帧 JPEG（帧编辑器/逐帧复核画布底图）。"""
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    try:
        path = video_media.analysis_frame_file(
            str(video["project_id"]), video, int(frame_index),
        )
    except video_media.VideoMediaError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        st = path.stat()
    except OSError as exc:
        raise HTTPException(status_code=404, detail="分析帧文件不可用") from exc
    headers = {
        "Cache-Control": "private, max-age=300",
        "ETag": f'"{path.name}-{st.st_mtime_ns}-{st.st_size}"',
    }
    return FileResponse(path, media_type="image/jpeg", headers=headers)


@router.get("/videos/{video_id}/frames/{frame_index}/editor")
def frame_editor(video_id: int, frame_index: int) -> dict[str, Any]:
    """当前帧编辑器数据（分析帧坐标 + mask RLE + 指纹）。"""
    if video_store.get_video(video_id) is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    try:
        return video_store.frame_editor_payload(video_id, frame_index)
    except video_store.FrameEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/videos/{video_id}/frames/{frame_index}/editor")
def save_frame_editor(video_id: int, frame_index: int,
                      body: VideoFrameEditIn) -> dict[str, Any]:
    """整帧保存：已有轨道观测的帧级覆盖修改、删除或新增单帧 manual 轨道。"""
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    try:
        res = video_store.replace_frame_annotations(
            video_id, frame_index,
            [a.model_dump() for a in body.annotations],
            expected_fingerprint=body.expected_fingerprint,
            revision_meta={
                "operation": "video_frame_save", "actor": "api",
                "reason_code": body.reason_code, "note": body.note,
            },
        )
    except video_store.FrameEditConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except video_store.FrameEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res.get("changed"):
        emptied = set(res.get("emptied_track_ids") or [])
        for tid in res.get("changed_track_ids") or []:
            if tid in emptied:
                db.emit_event("video_track_deleted", {
                    "video_id": int(video_id), "track_id": int(tid),
                })
            db.emit_event("video_track_updated", {
                "video_id": int(video_id), "track_id": int(tid),
            })
        video_tasks.notify_track_change(str(video["project_id"]))
    return res


@router.get("/videos/{video_id}/overlay")
def video_overlay(video_id: int, start_frame: int, end_frame: int,
                  include_masks: bool = True,
                  mask_max_side: int = 0) -> dict[str, Any]:
    """批量返回播放所需的逐帧标注框和 RLE 掩码。

    ``mask_max_side > 0`` 时后端先降采样 mask 到该长边上限（前端播放绘制
    使用 320），减小远程链路的 JSON/gzip 体积。0 表示全分辨率。
    """
    video = video_store.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    n = int(video.get("analysis_frame_count") or 0)
    if start_frame < 0 or end_frame < start_frame:
        raise HTTPException(status_code=400, detail="帧区间无效")
    if n and end_frame >= n:
        raise HTTPException(status_code=400, detail=f"帧区间超出范围 0..{max(0, n - 1)}")
    if end_frame - start_frame + 1 > 120:
        raise HTTPException(status_code=400, detail="单次最多查询 120 帧")
    if mask_max_side < 0 or mask_max_side > 4096:
        raise HTTPException(status_code=400, detail="mask_max_side 需在 0~4096 之间")
    frames = video_store.get_overlay_range(
        video_id, start_frame, end_frame, include_masks=include_masks,
        mask_max_side=mask_max_side,
    )
    return {
        "video_id": video_id,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "include_masks": include_masks,
        "mask_max_side": mask_max_side,
        "frames": {str(k): v for k, v in frames.items()},
    }


@router.get("/video-tracks/{track_id}/frames/{frame_index}/mask")
def track_mask(track_id: int, frame_index: int) -> dict[str, Any]:
    track = video_store.get_track(track_id)
    if track is None:
        raise HTTPException(status_code=404, detail="轨道不存在")
    mask = video_store.get_track_mask(track_id, frame_index)
    if mask is None:
        raise HTTPException(status_code=404, detail="该帧没有 mask")
    if mask.get("rle") is None:
        raise HTTPException(status_code=404, detail="该帧只有框，没有 mask")
    mask["track_id"] = int(track_id)
    mask["class_id"] = int(track["class_id"])
    return mask


@router.patch("/video-tracks/{track_id}")
def patch_track(track_id: int, body: VideoTrackPatch) -> dict[str, Any]:
    track = video_store.get_track(track_id)
    if track is None:
        raise HTTPException(status_code=404, detail="轨道不存在")
    video = video_store.get_video(int(track["video_id"]))
    if video is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    if body.class_id is not None:
        cls = repo.get_class(int(body.class_id))
        if cls is None or str(cls.get("project_id")) != str(video["project_id"]):
            raise HTTPException(status_code=400, detail="类别不存在或不属于该项目")
        if int(body.class_id) != int(track["class_id"]):
            source = str(track.get("source") or "auto")
            if source == "auto":
                source = "edited"
            track = video_store.update_track(
                track_id, class_id=int(body.class_id), source=source,
                revision_meta={
                    "operation": "video_track_patch", "actor": "api",
                    "reason_code": body.reason_code, "note": body.note,
                },
            )
    if body.verified is not None:
        track = video_store.verify_track(
            track_id, bool(body.verified),
            revision_meta={
                "operation": "video_track_verify" if body.verified
                else "video_track_unverify",
                "actor": "api", "reason_code": body.reason_code, "note": body.note,
            },
        )
    track = video_store.get_track(track_id)
    db.emit_event(
        "video_track_updated",
        {"video_id": int(track["video_id"]), "track_id": int(track_id)},
    )
    video_tasks.notify_track_change(str(video["project_id"]))
    return {"track": track}


@router.delete("/video-tracks/{track_id}")
def delete_track(track_id: int, reason_code: str = "", note: str = "") -> dict[str, Any]:
    track = video_store.get_track(track_id)
    if track is None:
        raise HTTPException(status_code=404, detail="轨道不存在")
    video = video_store.get_video(int(track["video_id"]))
    video_store.soft_delete_track(
        track_id,
        revision_meta={
            "operation": "video_track_delete", "actor": "api",
            "reason_code": reason_code, "note": note,
        },
    )
    db.emit_event("video_track_deleted", {
        "video_id": int(track["video_id"]), "track_id": int(track_id),
    })
    if video is not None:
        video_tasks.notify_track_change(str(video["project_id"]))
    return {"ok": True}


@router.post("/video-tracks/{track_id}/restore")
def restore_track(track_id: int, reason_code: str = "", note: str = "") -> dict[str, Any]:
    track = video_store.get_track(track_id)
    if track is None:
        raise HTTPException(status_code=404, detail="轨道不存在")
    video_store.restore_track(
        track_id,
        revision_meta={
            "operation": "video_track_restore", "actor": "api",
            "reason_code": reason_code, "note": note,
        },
    )
    video = video_store.get_video(int(track["video_id"]))
    if video is not None:
        video_tasks.notify_track_change(str(video["project_id"]))
    return {"ok": True, "track": video_store.get_track(track_id)}


@router.post("/videos/{video_id}/tracks/prompt")
def prompt_track(video_id: int, body: VideoPromptIn) -> dict[str, Any]:
    try:
        job = video_tasks.create_prompt_operation(video_id, body)
    except video_tasks.VideoTaskError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"operation_id": job["id"], "job": job}


@router.get("/video-operations/{op_id}")
def get_operation(op_id: int) -> dict[str, Any]:
    job = video_tasks.get_operation(op_id)
    if job is None:
        raise HTTPException(status_code=404, detail="视频操作不存在")
    return {"operation": job}
