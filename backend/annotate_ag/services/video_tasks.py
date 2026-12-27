"""视频标注任务与交互操作的服务层。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

from .. import db
from ..video_schemas import VideoPromptIn, VideoTaskSpec
from . import repository as repo
from . import video_store

logger = logging.getLogger(__name__)


class VideoTaskError(ValueError):
    """视频任务创建/操作时的可预期错误。"""


def _resolve_videos(project_id: str, wanted: Sequence[int] | None) -> list[dict[str, Any]]:
    rows = video_store.list_videos(project_id, limit=2)
    if len(rows) > 1:
        raise VideoTaskError("视频项目只支持一个视频")
    if wanted:
        wanted_ids = list(dict.fromkeys(int(v) for v in wanted))
        if len(wanted_ids) > 1:
            raise VideoTaskError("视频项目只支持一个视频，video_ids 最多包含 1 个 id")
        if not rows or wanted_ids[0] != int(rows[0]["id"]):
            raise VideoTaskError(
                f"视频不属于本项目或不存在：{wanted_ids}"
            )
    return rows


def _resolve_classes(project_id: str, spec: VideoTaskSpec) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for c in spec.classes:
        row = repo.find_or_create_class(
            project_id, name=c.name, name_en=c.name_en or "",
        )
        resolved.append({
            "class_id": int(row["id"]),
            "name": row["name"],
            "name_en": c.name_en or row.get("name_en") or row["name"],
            "prompt": c.name_en or row.get("name_en") or c.name,
            "synonyms_en": list(c.synonyms_en or []),
            "color": row.get("color") or c.color,
            "confidence": c.confidence,
        })
    return resolved


def _resolve_task_model(
    project_id: str,
    spec: VideoTaskSpec,
    resolved_classes: list[dict[str, Any]],
) -> str:
    """解析视频任务模型（显式 > 项目/类别绑定 > 基座）并按绑定阈值填充类别置信度。"""
    explicit = str(spec.method.model_id or "").strip()
    selected = ""
    try:
        from . import model_registry as mr

        if not mr.model_memory_enabled():
            return ""
        if explicit:
            if explicit != mr.BASE_MODEL_ID:
                mr.load_manifest(mr.registry_root_from_config(), explicit)
            selected = explicit
        else:
            names = [str(c["name"]) for c in resolved_classes] or ["*"]
            by_cls = mr.bindings_for_task(project_id, names)
            chosen = set(by_cls.values())
            selected = chosen.pop() if len(chosen) == 1 else mr.BASE_MODEL_ID
        if selected and selected != mr.BASE_MODEL_ID:
            for rc in resolved_classes:
                binding = (mr.get_binding(project_id, str(rc["name"]))
                           or mr.get_binding(project_id, "*"))
                if binding and binding.get("model_id") == selected:
                    if rc.get("confidence") is None:
                        rc["confidence"] = float(binding["threshold"])
                    rc["threshold_source"] = "binding"
    except Exception as exc:  # noqa: BLE001 - 注册表异常不阻塞建任务，回退基座
        logger.warning("解析视频任务模型版本失败，回退基座: %s", exc)
        selected = ""
    return selected


def create_video_task(
    project_id: str,
    spec: VideoTaskSpec | dict[str, Any],
    *,
    name: str = "",
    video_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    project = repo.get_project(project_id)
    if project is None:
        raise VideoTaskError("项目不存在")
    if str(project.get("media_type") or "image") != "video":
        raise VideoTaskError("项目不是视频项目，不能创建视频标注任务")

    if isinstance(spec, dict):
        try:
            spec = VideoTaskSpec.model_validate({**spec, "project_id": project_id})
        except Exception as exc:  # noqa: BLE001
            raise VideoTaskError(f"VideoTaskSpec 校验失败：{exc}") from exc
    if not spec.classes:
        raise VideoTaskError("视频任务至少要有一个类别")

    wanted = list(video_ids) if video_ids else (list(spec.video_ids) if spec.video_ids else None)
    videos = _resolve_videos(project_id, wanted)
    if not videos:
        raise VideoTaskError("项目里还没有视频，请先导入视频")
    ids = [int(v["id"]) for v in videos]
    resolved_classes = _resolve_classes(project_id, spec)
    model_id = _resolve_task_model(project_id, spec, resolved_classes)
    spec.method.model_id = model_id
    try:
        repo.normalize_class_colors(project_id)
    except Exception:  # noqa: BLE001
        pass

    payload = spec.model_dump(mode="json")
    payload["model_id"] = model_id
    payload["resolved_classes"] = resolved_classes
    payload["video_ids"] = ids
    payload["project_id"] = project_id
    default_name = (
        f"{'、'.join(c.name for c in spec.classes) or '视频标注'} · "
        f"{Path(str(videos[0].get('rel_path') or '视频')).name}"
    )
    task = video_store.create_video_task(
        project_id, payload, ids, name=name or default_name, model_id=model_id,
    )
    db.emit_event(
        "task_created", {"task_id": task["id"], "total": len(ids), "media_type": "video"},
        task_id=task["id"],
    )
    try:
        from . import annotation_history

        annotation_history.sync_strategy_trial(task["id"])
    except Exception:  # noqa: BLE001
        logger.exception("同步策略账本失败 task=%s", task.get("id"))
    task["progress"] = task_progress(task["id"])
    task["jobs"] = video_store.list_video_jobs(task_id=task["id"])
    return task


def task_progress(task_id: str) -> dict[str, Any]:
    jobs = video_store.list_video_jobs(task_id=task_id)
    total = len(jobs)
    done = sum(1 for j in jobs if j["state"] == "done")
    failed = sum(1 for j in jobs if j["state"] == "failed")
    running = sum(1 for j in jobs if j["state"] == "running")
    queued = sum(1 for j in jobs if j["state"] == "queued")
    # 视频粒度进度：运行中 job 的 progress 按比例计入
    running_progress = sum(float(j.get("progress") or 0.0) for j in jobs)
    percent = ((done + failed + running_progress) / total * 100.0) if total else 0.0
    return {
        "total": total, "done": done, "failed": failed,
        "running": running, "queued": queued,
        "percent": round(min(100.0, percent), 1),
        "videos": [
            {
                "job_id": j["id"], "video_id": j["video_id"],
                "state": j["state"], "stage": j.get("stage") or "",
                "progress": float(j.get("progress") or 0.0),
                "error": j.get("error") or "",
            }
            for j in jobs
        ],
    }


def maybe_finish(task_id: str) -> dict[str, Any] | None:
    task = video_store.get_task(task_id)
    if task is None:
        return None
    if task.get("media_type") != "video":
        return task
    if task["state"] in ("pending", "running"):
        p = task_progress(task_id)
        if p["total"] and p["done"] + p["failed"] >= p["total"]:
            new_state = "done" if p["failed"] == 0 else "partial"
            err_msg = ""
            if p["failed"]:
                failed_videos = [j for j in video_store.list_video_jobs(task_id=task_id)
                                 if j.get("state") == "failed"]
                first = str((failed_videos[0].get("error")
                             if failed_videos else "") or "").strip()
                err_msg = f"{p['failed']} 个视频失败" + (
                    f"：{first[:300]}" if first else ""
                )
            db.update("task", {
                "state": new_state, "done": p["done"], "failed": p["failed"],
                "finished_at": db.now(), "error": err_msg,
            }, "id = ?", (task_id,))
            db.emit_event("task_finished", p, task_id=task_id)
            try:
                from . import annotation_history

                annotation_history.sync_strategy_trial(task_id)
            except Exception:  # noqa: BLE001
                logger.exception("同步策略账本失败 task=%s", task_id)
    return video_store.get_task(task_id)


def task_status(task_id: str) -> dict[str, Any] | None:
    task = video_store.get_task(task_id)
    if task is None:
        return None
    if task.get("media_type") != "video":
        return task  # 由图片 services.tasks 处理
    maybe_finish(task_id)
    task = video_store.get_task(task_id)
    if task is None:
        return None
    task["progress"] = task_progress(task_id)
    task["jobs"] = video_store.list_video_jobs(task_id=task_id)
    videos = {
        int(v["id"]): v
        for v in video_store.list_videos(str(task["project_id"]), limit=2)
    }
    for job in task["jobs"]:
        v = videos.get(int(job["video_id"]))
        if v:
            job["video_rel_path"] = v["rel_path"]
            job["video_status"] = v["status"]
    return task


def cancel_task(task_id: str) -> dict[str, Any]:
    task = video_store.get_task(task_id)
    if task is None:
        raise VideoTaskError("任务不存在")
    if task.get("media_type") != "video":
        raise VideoTaskError("不是视频任务")
    cancelled = video_store.cancel_video_task(task_id)
    db.update("task", {
        "state": "cancelled", "finished_at": db.now(), "error": "用户取消",
    }, "id = ?", (task_id,))
    db.emit_event("task_cancelled", {"cancelled": cancelled}, task_id=task_id)
    return {"cancelled": cancelled}


def retry_failed(task_id: str) -> dict[str, Any]:
    task = video_store.get_task(task_id)
    if task is None:
        raise VideoTaskError("任务不存在")
    if task.get("media_type") != "video":
        raise VideoTaskError("不是视频任务")
    n = video_store.reset_failed_video_jobs(task_id)
    db.update("task", {
        "state": "running", "finished_at": None, "error": "",
    }, "id = ?", (task_id,))
    return {"requeued": n}


def summarize(task_id: str) -> dict[str, Any]:
    task = task_status(task_id)
    if task is None:
        raise VideoTaskError("任务不存在")
    spec = task.get("spec_json") or {}
    p = task.get("progress") or task_progress(task_id)
    classes = [c.get("name") for c in (spec.get("resolved_classes") or spec.get("classes") or [])]
    jobs = task.get("jobs") or []
    video_ids = list(dict.fromkeys(int(j["video_id"]) for j in jobs if j.get("video_id")))
    if not video_ids and spec.get("video_ids"):
        video_ids = [int(v) for v in spec["video_ids"]][:1]
    reasons: dict[str, int] = {}
    job_errors: list[dict[str, Any]] = []
    for j in jobs:
        if j.get("state") == "failed":
            key = (j.get("error") or "未知")[:80]
            reasons[key] = reasons.get(key, 0) + 1
            if len(job_errors) < 5:
                job_errors.append({
                    "job_id": int(j.get("id") or 0),
                    "video_id": int(j.get("video_id") or 0),
                    "stage": str(j.get("stage") or ""),
                    "error": str(j.get("error") or "未知")[:500],
                })

    sources: dict[str, int] = {}
    total_tracks = 0
    total_frames = 0
    sample: list[dict[str, Any]] = []
    for vid in video_ids:
        video = video_store.get_video(vid)
        if not video:
            continue
        tracks = video_store.list_tracks(vid, include_deleted=False)
        total_tracks += len(tracks)
        for t in tracks:
            src = str(t.get("source") or "auto")
            sources[src] = sources.get(src, 0) + 1
        total_frames += int(db.query_scalar(
            "SELECT COUNT(*) FROM video_track_frame f "
            "JOIN video_track t ON t.id = f.track_id "
            "WHERE t.video_id = ? AND t.deleted_at IS NULL",
            (vid,), default=0,
        ) or 0)
        for t in tracks[:8]:
            sample.append({
                "track_id": int(t["id"]),
                "class_name": t.get("class_name") or "",
                "start_frame": int(t.get("start_frame") or 0),
                "end_frame": int(t.get("end_frame") or 0),
                "frame_count": int(t.get("frame_count") or 0),
                "score": float(t.get("score") or 0),
                "source": str(t.get("source") or "auto"),
            })
    verified = int(sources.get("verified") or 0)
    review_pending = int(sources.get("auto") or 0)
    results = {
        "task_kind": "video",
        "media_type": "video",
        "videos": len(video_ids),
        "tracks": total_tracks,
        "frames": total_frames,
        "verified_tracks": verified,
        "review_pending": review_pending,
        "source_counts": sources,
        "sample": sample[:8],
        # 通用别名：便于跨媒体脚本/汇报直接读取，不参与图片卡片渲染
        "detections": total_tracks,
        "images_with_detections": 0,
        "images_empty": 0,
    }
    return {
        "task_id": task_id,
        "task_name": task.get("name", ""),
        "task_kind": "video",
        "media_type": "video",
        "state": task["state"],
        "error": task.get("error") or "",
        "all_failed": bool(
            p.get("total") and p.get("done") == 0 and p.get("failed", 0) > 0
            and task["state"] in ("partial", "failed")
        ),
        "model_id": task.get("model_id") or spec.get("model_id") or "",
        "classes": classes,
        "prompt": (spec.get("method") or {}).get("prompt") if isinstance(spec.get("method"), dict) else None,
        "confidence": (spec.get("method") or {}).get("confidence") if isinstance(spec.get("method"), dict) else None,
        "progress": p,
        "percent": round((p["done"] + p["failed"]) / p["total"] * 100, 1) if p.get("total") else 0.0,
        "failure_reasons": reasons,
        "job_errors": job_errors,
        "results": results,
        "elapsed_seconds": (
            round((task.get("finished_at") or db.now()) - (task.get("started_at") or 0), 1)
            if task.get("started_at") else None
        ),
    }


# --------------------------------------------------------------------------- #
# 交互新增轨道操作
# --------------------------------------------------------------------------- #

def _resolve_class_model_id(project_id: str, class_name: str) -> str:
    """交互新增轨道使用当前类别绑定模型；注册表不可用时回退基座。"""
    try:
        from . import model_registry as mr

        if not mr.model_memory_enabled():
            return ""
        binding = (mr.get_binding(project_id, class_name)
                   or mr.get_binding(project_id, "*"))
        return str(binding.get("model_id") or mr.BASE_MODEL_ID) if binding else mr.BASE_MODEL_ID
    except Exception as exc:  # noqa: BLE001
        logger.warning("解析交互轨道模型失败，回退基座: %s", exc)
        return ""


def notify_track_change(project_id: str) -> dict[str, Any]:
    """轨道确认/改类/删除/恢复/新增后检查自动训练（异常不影响主流程）。"""
    try:
        from . import model_training

        return model_training.maybe_enqueue_on_labels(project_id)
    except Exception:  # noqa: BLE001
        logger.warning("视频轨道变更后检查自动训练失败 project=%s", project_id, exc_info=True)
        return {}


def create_prompt_operation(video_id: int, body: VideoPromptIn) -> dict[str, Any]:
    video = video_store.get_video(int(video_id))
    if video is None:
        raise VideoTaskError("视频不存在")
    project_id = str(video["project_id"])
    cls = repo.get_class(int(body.class_id))
    if cls is None or str(cls.get("project_id")) != project_id:
        raise VideoTaskError("类别不存在或不属于该视频项目")
    n_frames = int(video.get("analysis_frame_count") or 0)
    if n_frames <= 0:
        raise VideoTaskError("视频没有可用的分析帧，请重新导入")
    if body.frame_index < 0 or body.frame_index >= n_frames:
        raise VideoTaskError(f"frame_index 超出范围：应在 0..{n_frames - 1}")
    if body.mode == "box":
        if not body.box or len(body.box) != 4:
            raise VideoTaskError("box 模式需要 4 个坐标 [x1, y1, x2, y2]")
        x1, y1, x2, y2 = [float(v) for v in body.box]
        if x2 <= x1 or y2 <= y1:
            raise VideoTaskError("box 需要满足 x2>x1 且 y2>y1")
    else:
        if not body.points:
            raise VideoTaskError("points 模式至少需要一个点")
        for p in body.points:
            if "x" not in p or "y" not in p:
                raise VideoTaskError("points 每项需要 x/y")
    spec = body.model_dump(mode="json")
    spec["model_id"] = _resolve_class_model_id(project_id, str(cls["name"]))
    job = video_store.create_interactive_job(int(video_id), spec)
    db.emit_event(
        "video_operation_created",
        {"job_id": job["id"], "video_id": int(video_id), "kind": "add_track"},
    )
    return job


def get_operation(op_id: int) -> dict[str, Any] | None:
    job = video_store.get_video_job(int(op_id))
    if job is None or job.get("kind") != "add_track":
        return None
    job["video"] = video_store.get_video(int(job["video_id"]))
    return job
