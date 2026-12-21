"""视频项目、视频轨道与视频作业的数据访问层。

图片链路继续使用 repository.py 的 image/job 表；视频使用独立的 video /
video_track / video_track_frame / video_job 表，避免视频行与图片作业互相污染。
"""

from __future__ import annotations

import json
import logging
import uuid
import zlib
from typing import Any, Iterable, Sequence

from .. import db
from ..utils import rle as rle_utils

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# RLE 压缩（与 utils/rle.py 的未压缩 COCO RLE 字典兼容）
# --------------------------------------------------------------------------- #

def compress_rle(rle: dict[str, Any] | None) -> bytes | None:
    if not rle:
        return None
    raw = json.dumps(rle, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return zlib.compress(raw, level=6)


def decompress_rle(blob: bytes | None) -> dict[str, Any] | None:
    if not blob:
        return None
    try:
        return json.loads(zlib.decompress(bytes(blob)).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# 视频项目行
# --------------------------------------------------------------------------- #

def upsert_videos(project_id: str, refs: Iterable[Any],
                  options: dict[str, Any] | None = None) -> int:
    """按 rel_path 幂等写入视频及规范分析帧网格。

    refs 可以是 storage.VideoRef，也可以是带同名字段的 dict。
    """
    from . import video_media

    opts = video_media.normalize_video_options(options or {})
    ts = db.now()
    n = 0
    with db.transaction() as conn:
        for ref in refs:
            d = ref if isinstance(ref, dict) else vars(ref)
            try:
                plan = video_media.compute_analysis_plan(d, opts)
            except video_media.VideoMediaError as exc:
                logger.warning("视频 %s 分析参数无效，跳过: %s", d.get("rel_path"), exc)
                continue
            values = {
                "project_id": project_id,
                "rel_path": str(d["rel_path"]),
                "abs_path": str(d["abs_path"]),
                "width": int(d.get("width") or 0),
                "height": int(d.get("height") or 0),
                "fps": float(d.get("fps") or 0),
                "duration": float(d.get("duration") or 0),
                "frame_count": int(d.get("frame_count") or 0),
                "rotation": int(d.get("rotation") or 0),
                "codec": str(d.get("codec") or ""),
                "container": str(d.get("container") or ""),
                "size_bytes": int(d.get("size_bytes") or 0),
                "mtime": float(d.get("mtime") or 0),
                "sha1": str(d.get("sha1") or ""),
                "analysis_fps": plan["analysis_fps"],
                "analysis_width": plan["analysis_width"],
                "analysis_height": plan["analysis_height"],
                "analysis_frame_count": plan["analysis_frame_count"],
                "start_sec": plan["start_sec"],
                "end_sec": plan["end_sec"],
                "max_frames": plan["max_frames"],
                "updated_at": ts,
            }
            cols = ", ".join(values)
            marks = ", ".join("?" for _ in values)
            updates = ", ".join(f"{k}=excluded.{k}" for k in values if k not in ("project_id", "rel_path"))
            conn.execute(
                f"INSERT INTO video ({cols}, created_at, proxy_state, status) "
                f"VALUES ({marks}, ?, '', 'unlabeled') "
                f"ON CONFLICT(project_id, rel_path) DO UPDATE SET {updates}",
                [*values.values(), ts],
            )
            n += 1
    return n


def get_video(video_id: int) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM video WHERE id = ?", (int(video_id),)),
    )


def list_videos(project_id: str, *, ids: Sequence[int] | None = None,
                limit: int = 500, cursor: int = 0,
                status: str | None = None, search: str | None = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM video WHERE project_id = ?"
    params: list[Any] = [project_id]
    if ids:
        ints = [int(i) for i in ids]
        if not ints:
            return []
        marks = ",".join("?" for _ in ints)
        sql += f" AND id IN ({marks})"
        params.extend(ints)
    if cursor:
        sql += " AND id > ?"
        params.append(int(cursor))
    if status:
        sql += " AND status = ?"
        params.append(status)
    if search:
        sql += " AND (rel_path LIKE ? OR abs_path LIKE ?)"
        like = f"%{search}%"
        params.extend([like, like])
    sql += " ORDER BY id LIMIT ?"
    params.append(max(1, min(int(limit), 2000)))
    return db.rows_to_dicts(db.query_all(sql, params))


def count_videos(project_id: str) -> int:
    return int(db.query_scalar(
        "SELECT COUNT(*) FROM video WHERE project_id = ?", (project_id,), default=0
    ) or 0)


def video_status_counts(project_id: str) -> dict[str, int]:
    rows = db.query_all(
        "SELECT status, COUNT(*) AS n FROM video WHERE project_id = ? GROUP BY status",
        (project_id,),
    )
    return {str(r["status"]): int(r["n"]) for r in rows}


def video_coverage(project_id: str) -> dict[str, int]:
    total = count_videos(project_id)
    processed = int(db.query_scalar(
        "SELECT COUNT(*) FROM video WHERE project_id = ? AND status != 'unlabeled'",
        (project_id,), default=0,
    ) or 0)
    annotated = int(db.query_scalar(
        "SELECT COUNT(DISTINCT v.id) FROM video v JOIN video_track t "
        "ON t.video_id = v.id WHERE v.project_id = ? AND t.deleted_at IS NULL",
        (project_id,), default=0,
    ) or 0)
    return {"total": total, "processed": processed, "annotated": annotated}


def update_video(video_id: int, **fields: Any) -> bool:
    allowed = {
        "proxy_path", "proxy_state", "proxy_error", "thumb_path", "status",
        "split", "review_score", "error", "analysis_fps", "analysis_width",
        "analysis_height", "analysis_frame_count", "start_sec", "end_sec",
        "max_frames",
    }
    values = {k: v for k, v in fields.items() if k in allowed}
    if not values:
        return False
    values["updated_at"] = db.now()
    return db.update("video", values, "id = ?", (int(video_id),)) > 0


def touch_video(video_id: int) -> None:
    db.update("video", {"updated_at": db.now()}, "id = ?", (int(video_id),))


# --------------------------------------------------------------------------- #
# 视频任务与作业
# --------------------------------------------------------------------------- #

def create_video_task(project_id: str, spec: dict[str, Any],
                      video_ids: Sequence[int], name: str = "") -> dict[str, Any]:
    tid = uuid.uuid4().hex[:12]
    ts = db.now()
    ids = [int(v) for v in video_ids]
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO task (id, project_id, name, spec_json, state, total, "
            "done, failed, stats_json, error, media_type, created_at) "
            "VALUES (?, ?, ?, ?, 'pending', ?, 0, 0, '{}', '', 'video', ?)",
            (tid, project_id, name, json.dumps(spec, ensure_ascii=False), len(ids), ts),
        )
        for vid in ids:
            conn.execute(
                "INSERT INTO video_job (task_id, video_id, kind, state, "
                "spec_json, result_json, created_at, updated_at) "
                "VALUES (?, ?, 'annotate', 'queued', '{}', '{}', ?, ?)",
                (tid, vid, ts, ts),
            )
    return get_task(tid)  # type: ignore[return-value]


def get_task(task_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM task WHERE id = ?", (task_id,)),
        json_fields=["spec_json", "stats_json"],
    )


def list_tasks(project_id: str, limit: int = 50) -> list[dict[str, Any]]:
    return db.rows_to_dicts(
        db.query_all(
            "SELECT * FROM task WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
            (project_id, limit),
        ),
        json_fields=["spec_json", "stats_json"],
    )


def list_video_jobs(task_id: str | None = None,
                    video_id: int | None = None,
                    state: str | None = None) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if task_id is not None:
        clauses.append("task_id = ?")
        params.append(task_id)
    if video_id is not None:
        clauses.append("video_id = ?")
        params.append(int(video_id))
    if state:
        clauses.append("state = ?")
        params.append(state)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return db.rows_to_dicts(
        db.query_all(
            f"SELECT * FROM video_job {where} ORDER BY id", params,
        ),
        json_fields=["progress_json", "spec_json", "result_json"],
    )


def get_video_job(job_id: int) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM video_job WHERE id = ?", (int(job_id),)),
        json_fields=["progress_json", "spec_json", "result_json"],
    )


def create_interactive_job(video_id: int, spec: dict[str, Any]) -> dict[str, Any]:
    """创建一条人工交互新增轨道操作（无 task）。"""
    ts = db.now()
    jid = db.insert("video_job", {
        "task_id": None, "video_id": int(video_id), "kind": "add_track",
        "state": "queued", "spec_json": json.dumps(spec, ensure_ascii=False),
        "result_json": "{}", "progress_json": "{}",
        "created_at": ts, "updated_at": ts,
    })
    return get_video_job(jid)  # type: ignore[return-value]


def claim_video_job(worker_id: str, lease_seconds: int = 900,
                    max_attempts: int = 3) -> dict[str, Any] | None:
    """认领一个视频作业（annotate 或 add_track）；支持租约回收与次数上限。"""
    ts = db.now()
    max_attempts = int(max_attempts or 0)
    with db.transaction(immediate=True) as conn:
        if max_attempts > 0:
            conn.execute(
                "UPDATE video_job SET state='failed', error=?, lease_until=NULL, "
                "updated_at=? WHERE state='running' AND lease_until IS NOT NULL "
                "AND lease_until < ? AND attempts >= ?",
                (f"超过最大尝试次数（{max_attempts}），已停止重派", ts, ts, max_attempts),
            )
            conn.execute(
                "UPDATE video_job SET state='failed', error=?, updated_at=? "
                "WHERE state='queued' AND attempts >= ?",
                (f"超过最大尝试次数（{max_attempts}），已停止重派", ts, max_attempts),
            )
        conn.execute(
            "UPDATE video_job SET state='queued', worker_id='', updated_at=? "
            "WHERE state='running' AND lease_until IS NOT NULL AND lease_until < ?",
            (ts, ts),
        )
        row = conn.execute(
            """
            UPDATE video_job
               SET state='running', worker_id=?, attempts=attempts + 1,
                   lease_until=?, updated_at=?
             WHERE id = (
                 SELECT j.id FROM video_job j
                   LEFT JOIN task t ON t.id = j.task_id
                  WHERE j.state='queued'
                    AND (j.task_id IS NULL OR t.state IN ('pending', 'running'))
                    AND (? <= 0 OR j.attempts < ?)
                  ORDER BY j.id
                  LIMIT 1
             )
            RETURNING id, task_id, video_id, kind, spec_json, attempts
            """,
            (worker_id, ts + lease_seconds, ts, max_attempts, max_attempts),
        ).fetchone()
    if row is None:
        return None
    job = dict(row)
    job["spec"] = _safe_json_obj(job.pop("spec_json", "{}"))
    video = get_video(int(job["video_id"]))
    task = get_task(str(job["task_id"])) if job.get("task_id") else None
    if task and task.get("state") == "pending":
        db.update("task", {
            "state": "running", "started_at": ts,
        }, "id = ?", (task["id"],))
        task = get_task(str(task["id"]))
    if video and video.get("status") == "unlabeled":
        # 保持 unlabeled 直到结果回传；这里不改状态
        pass
    job["video"] = video
    job["task"] = task
    job["task_spec"] = (task or {}).get("spec_json") or {}
    return job


def heartbeat_video_job(job_id: int, lease_seconds: int = 900) -> bool:
    db.update(
        "video_job", {"lease_until": db.now() + lease_seconds},
        "id = ? AND state = 'running'", (int(job_id),),
    )
    return is_cancel_requested(job_id)


def is_cancel_requested(job_id: int) -> bool:
    row = db.query_one(
        "SELECT j.state, j.task_id, t.state AS task_state "
        "FROM video_job j LEFT JOIN task t ON t.id = j.task_id WHERE j.id = ?",
        (int(job_id),),
    )
    if row is None:
        return True
    if row["state"] != "running":
        return True
    if row["task_id"] and row["task_state"] in ("cancelled", "done", "failed", "partial"):
        return True
    return False


def release_video_job(job_id: int, worker_id: str = "") -> bool:
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT state, worker_id FROM video_job WHERE id = ?", (int(job_id),),
        ).fetchone()
        if row is None or row["state"] != "running":
            return False
        if worker_id and row["worker_id"] and row["worker_id"] != worker_id:
            return False
        cur = conn.execute(
            "UPDATE video_job SET state='queued', worker_id='', lease_until=NULL, "
            "attempts=CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END, "
            "updated_at=? WHERE id = ? AND state='running'",
            (db.now(), int(job_id)),
        )
        return cur.rowcount > 0


def update_video_job_progress(job_id: int, *, stage: str | None = None,
                              progress: float | None = None,
                              progress_json: dict[str, Any] | None = None) -> dict[str, Any] | None:
    values: dict[str, Any] = {"updated_at": db.now()}
    if stage is not None:
        values["stage"] = str(stage)[:64]
    if progress is not None:
        values["progress"] = max(0.0, min(1.0, float(progress)))
    if progress_json is not None:
        values["progress_json"] = json.dumps(progress_json, ensure_ascii=False)
    db.update("video_job", values, "id = ?", (int(job_id),))
    return get_video_job(job_id)


def complete_video_job(job_id: int, result: dict[str, Any], *,
                       state: str = "done", error: str = "") -> dict[str, Any]:
    """完成视频作业并推进任务进度/收尾。"""
    ts = db.now()
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT task_id, video_id FROM video_job WHERE id = ?", (int(job_id),),
        ).fetchone()
        if row is None:
            raise KeyError(f"video_job {job_id} 不存在")
        conn.execute(
            "UPDATE video_job SET state=?, result_json=?, error=?, lease_until=NULL, "
            "progress=?, stage=?, updated_at=? WHERE id = ?",
            (state, json.dumps(result, ensure_ascii=False), error,
             1.0 if state == "done" else 0.0, "done" if state == "done" else "failed",
             ts, int(job_id)),
        )
        task_id = row["task_id"]
        progress = {"total": 0, "done": 0, "failed": 0, "running": 0}
        finished = False
        task_state = ""
        if task_id:
            agg = conn.execute(
                "SELECT COUNT(*) AS total, "
                "SUM(CASE WHEN state='done' THEN 1 ELSE 0 END) AS done, "
                "SUM(CASE WHEN state='failed' THEN 1 ELSE 0 END) AS failed, "
                "SUM(CASE WHEN state='running' THEN 1 ELSE 0 END) AS running "
                "FROM video_job WHERE task_id = ?", (task_id,),
            ).fetchone()
            progress = {
                "total": int((agg["total"] if agg else 0) or 0),
                "done": int((agg["done"] if agg else 0) or 0),
                "failed": int((agg["failed"] if agg else 0) or 0),
                "running": int((agg["running"] if agg else 0) or 0),
            }
            trow = conn.execute(
                "SELECT state FROM task WHERE id = ?", (task_id,),
            ).fetchone()
            task_state = str(trow["state"]) if trow else ""
            finished = bool(
                task_state in ("pending", "running")
                and progress["total"]
                and progress["done"] + progress["failed"] >= progress["total"]
            )
            if finished:
                new_state = "done" if progress["failed"] == 0 else "partial"
                conn.execute(
                    "UPDATE task SET done=?, failed=?, state=?, finished_at=?, error=? "
                    "WHERE id = ?",
                    (progress["done"], progress["failed"], new_state, ts,
                     "" if new_state == "done" else f"{progress['failed']} 个视频失败",
                     task_id),
                )
                task_state = new_state
            else:
                conn.execute(
                    "UPDATE task SET done=?, failed=? WHERE id = ?",
                    (progress["done"], progress["failed"], task_id),
                )
    if task_id:
        db.emit_event(
            "video_task_progress",
            {"task_id": task_id, "job_id": int(job_id), "progress": progress,
             "video_id": int(row["video_id"]), "state": state},
            task_id=str(task_id),
        )
        if finished:
            db.emit_event("task_finished", progress, task_id=str(task_id))
    return {"progress": progress, "finished": finished, "task_state": task_state}


def reset_failed_video_jobs(task_id: str) -> int:
    with db.transaction() as conn:
        cur = conn.execute(
            "UPDATE video_job SET state='queued', error='', worker_id='', "
            "lease_until=NULL, updated_at=? WHERE task_id = ? AND state='failed'",
            (db.now(), task_id),
        )
        return cur.rowcount


def cancel_video_task(task_id: str) -> int:
    with db.transaction() as conn:
        cur = conn.execute(
            "UPDATE video_job SET state='failed', error='cancelled', updated_at=? "
            "WHERE task_id = ? AND state='queued'",
            (db.now(), task_id),
        )
        return cur.rowcount


# --------------------------------------------------------------------------- #
# 轨道与逐帧结果
# --------------------------------------------------------------------------- #

def _track_frame_values(track_id: int, frames: Iterable[dict[str, Any]]) -> list[tuple]:
    out = []
    for f in frames:
        bbox = f.get("bbox") or (0, 0, 0, 0)
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        rle = f.get("rle") or f.get("segmentation")
        blob = compress_rle(rle) if rle else None
        out.append((
            int(track_id), int(f["frame_index"]), int(f.get("orig_frame_index") or 0),
            float(f.get("timestamp") or 0.0),
            x1, y1, x2, y2, float(f.get("area") or 0.0),
            float(f.get("score") or 0.0),
            json.dumps(f.get("polygon") or [], ensure_ascii=False),
            blob, int(f.get("mask_width") or 0), int(f.get("mask_height") or 0),
        ))
    return out


def _insert_track_conn(conn, *, video_id: int, class_id: int, track_key: str,
                       task_id: str | None, source: str, prompt: str, model: str,
                       prompt_frame: int, frames: list[dict[str, Any]],
                       meta: dict[str, Any] | None = None) -> int:
    ts = db.now()
    frame_indices = [int(f["frame_index"]) for f in frames]
    scores = [float(f.get("score") or 0.0) for f in frames]
    areas = [float(f.get("area") or 0.0) for f in frames]
    score = sum(scores) / len(scores) if scores else 0.0
    area_avg = sum(areas) / len(areas) if areas else 0.0
    cur = conn.execute(
        "INSERT INTO video_track (video_id, class_id, track_key, task_id, source, "
        "prompt, model, prompt_frame, score, start_frame, end_frame, frame_count, "
        "area_avg, meta_json, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (int(video_id), int(class_id), track_key, task_id, source, prompt, model,
         int(prompt_frame), score,
         min(frame_indices) if frame_indices else 0,
         max(frame_indices) if frame_indices else 0,
         len(frames), area_avg,
         json.dumps(meta or {}, ensure_ascii=False), ts, ts),
    )
    track_id = int(cur.lastrowid)
    rows = _track_frame_values(track_id, frames)
    if rows:
        conn.executemany(
            "INSERT INTO video_track_frame (track_id, frame_index, orig_frame_index, "
            "timestamp, bbox_x1, bbox_y1, bbox_x2, bbox_y2, area, score, "
            "polygon_json, mask_rle_z, mask_width, mask_height) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return track_id


def replace_auto_tracks(video_id: int, class_id: int, task_id: str,
                        tracks: Sequence[dict[str, Any]], *,
                        prompt: str = "", model: str = "",
                        prompt_frame: int = 0,
                        replace_previous: bool = True,
                        meta: dict[str, Any] | None = None) -> list[int]:
    """替换某视频某类别的自动轨道。

    - replace_previous=True：删除该视频该类别旧的 **auto** 轨道（保留
      manual/edited/verified/imported）；
    - False：只替换当前 task 之前产生的 auto 轨道，便于追加式重跑。
    """
    ts = db.now()
    ids: list[int] = []
    with db.transaction(immediate=True) as conn:
        if replace_previous:
            conn.execute(
                "DELETE FROM video_track WHERE video_id = ? AND class_id = ? "
                "AND source = 'auto' AND deleted_at IS NULL",
                (int(video_id), int(class_id)),
            )
        else:
            conn.execute(
                "DELETE FROM video_track WHERE video_id = ? AND class_id = ? "
                "AND source = 'auto' AND task_id = ?",
                (int(video_id), int(class_id), task_id),
            )
        for tr in tracks:
            key = str(tr.get("track_key") or f"auto:{task_id}:{class_id}:{tr.get('obj_id', uuid.uuid4().hex[:8])}")
            frames = list(tr.get("frames") or [])
            if not frames:
                continue
            # 同一 track_key 可能残余（软删/旧版本），先清掉避免 UNIQUE 冲突
            conn.execute(
                "DELETE FROM video_track WHERE video_id = ? AND track_key = ?",
                (int(video_id), key),
            )
            entry_meta = dict(meta or {})
            entry_meta.update(tr.get("meta") or {})
            tid = _insert_track_conn(
                conn, video_id=int(video_id), class_id=int(class_id),
                track_key=key, task_id=str(task_id), source="auto",
                prompt=prompt, model=model, prompt_frame=int(prompt_frame),
                frames=frames, meta=entry_meta,
            )
            ids.append(tid)
    return ids


def insert_manual_track(video_id: int, class_id: int, frames: Sequence[dict[str, Any]], *,
                        track_key: str | None = None, prompt: str = "",
                        model: str = "", prompt_frame: int = 0,
                        meta: dict[str, Any] | None = None) -> int:
    key = track_key or f"manual:{uuid.uuid4().hex[:12]}"
    with db.transaction(immediate=True) as conn:
        return _insert_track_conn(
            conn, video_id=int(video_id), class_id=int(class_id), track_key=key,
            task_id=None, source="manual", prompt=prompt, model=model,
            prompt_frame=int(prompt_frame), frames=list(frames), meta=meta,
        )


def get_track(track_id: int) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM video_track WHERE id = ?", (int(track_id),)),
        json_fields=["meta_json"],
    )


def list_tracks(video_id: int, *, class_id: int | None = None,
                include_deleted: bool = False,
                source: str | None = None) -> list[dict[str, Any]]:
    sql = "SELECT t.*, c.name AS class_name, c.color AS class_color " \
          "FROM video_track t LEFT JOIN class_label c ON c.id = t.class_id " \
          "WHERE t.video_id = ?"
    params: list[Any] = [int(video_id)]
    if not include_deleted:
        sql += " AND t.deleted_at IS NULL"
    if class_id is not None:
        sql += " AND t.class_id = ?"
        params.append(int(class_id))
    if source:
        sql += " AND t.source = ?"
        params.append(source)
    sql += " ORDER BY t.start_frame, t.id"
    return db.rows_to_dicts(db.query_all(sql, params), json_fields=["meta_json"])


def update_track(track_id: int, **fields: Any) -> dict[str, Any] | None:
    allowed = {"class_id", "source", "deleted_at", "version"}
    values = {k: v for k, v in fields.items() if k in allowed}
    if "meta" in fields:
        values["meta_json"] = json.dumps(fields["meta"] or {}, ensure_ascii=False)
    if values:
        values["updated_at"] = db.now()
        db.update("video_track", values, "id = ?", (int(track_id),))
    return get_track(track_id)


def verify_track(track_id: int, verified: bool) -> dict[str, Any] | None:
    track = get_track(track_id)
    if track is None:
        return None
    meta = dict(track.get("meta_json") or {})
    current = str(track.get("source") or "auto")
    if verified:
        if current != "verified":
            meta["pre_verified_source"] = current
        source = "verified"
    else:
        if current == "verified":
            prev = str(meta.pop("pre_verified_source", "") or "")
            source = prev if prev in ("auto", "manual", "edited", "imported") else (
                "auto" if track.get("task_id") else "manual"
            )
        else:
            source = current
    return update_track(track_id, source=source, meta=meta)


def soft_delete_track(track_id: int) -> bool:
    return db.update(
        "video_track", {"deleted_at": db.now(), "updated_at": db.now()},
        "id = ? AND deleted_at IS NULL", (int(track_id),),
    ) > 0


def restore_track(track_id: int) -> bool:
    return db.update(
        "video_track", {"deleted_at": None, "updated_at": db.now()},
        "id = ? AND deleted_at IS NOT NULL", (int(track_id),),
    ) > 0


def get_frame_annotations(video_id: int, frame_index: int,
                          *, include_deleted: bool = False) -> list[dict[str, Any]]:
    sql = (
        "SELECT f.track_id, f.frame_index, f.orig_frame_index, f.timestamp, "
        "f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2, f.area, f.score, "
        "f.polygon_json, f.mask_width, f.mask_height, "
        "CASE WHEN f.mask_rle_z IS NOT NULL THEN 1 ELSE 0 END AS has_mask, "
        "t.class_id, t.source, t.score AS track_score, t.track_key, "
        "c.name AS class_name, c.color AS class_color "
        "FROM video_track_frame f JOIN video_track t ON t.id = f.track_id "
        "LEFT JOIN class_label c ON c.id = t.class_id "
        "WHERE t.video_id = ? AND f.frame_index = ?"
    )
    params: list[Any] = [int(video_id), int(frame_index)]
    if not include_deleted:
        sql += " AND t.deleted_at IS NULL"
    sql += " ORDER BY f.track_id"
    rows = db.rows_to_dicts(db.query_all(sql, params), json_fields=["polygon_json"])
    for r in rows:
        r["bbox"] = [r["bbox_x1"], r["bbox_y1"], r["bbox_x2"], r["bbox_y2"]]
        r["has_mask"] = bool(r.get("has_mask"))
    return rows


def get_overlay_range(video_id: int, start_frame: int, end_frame: int,
                      *, include_masks: bool = True,
                      include_deleted: bool = False,
                      mask_max_side: int = 0) -> dict[int, list[dict[str, Any]]]:
    """批量读取帧区间内的标注（可选带 RLE mask），供播放叠层按帧绘制。

    只返回有标注的帧；调用方把缺失的帧号视为无目标。
    ``mask_max_side > 0`` 时先把 RLE mask 降采样到该长边上限再返回，
    减少远程播放时的传输量（0 保持全分辨率以兼容旧调用方）。
    """
    sql = (
        "SELECT f.track_id, f.frame_index, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2, "
        "f.score, f.mask_width, f.mask_height, f.mask_rle_z, "
        "t.class_id, t.source, "
        "c.name AS class_name, c.color AS class_color "
        "FROM video_track_frame f JOIN video_track t ON t.id = f.track_id "
        "LEFT JOIN class_label c ON c.id = t.class_id "
        "WHERE t.video_id = ? AND f.frame_index >= ? AND f.frame_index <= ?"
    )
    params: list[Any] = [int(video_id), int(start_frame), int(end_frame)]
    if not include_deleted:
        sql += " AND t.deleted_at IS NULL"
    sql += " ORDER BY f.frame_index, f.track_id"
    frames: dict[int, list[dict[str, Any]]] = {}
    for row in db.query_all(sql, params):
        fi = int(row["frame_index"])
        blob = row["mask_rle_z"]
        rle = decompress_rle(blob) if include_masks and blob is not None else None
        if (
            include_masks
            and rle is not None
            and mask_max_side > 0
            and max(int(rle["size"][0]), int(rle["size"][1])) > mask_max_side
        ):
            rle = rle_utils.downsample(rle, mask_max_side)
        item: dict[str, Any] = {
            "track_id": int(row["track_id"]),
            "frame_index": fi,
            "class_id": int(row["class_id"]),
            "class_name": row["class_name"],
            "class_color": row["class_color"],
            "source": row["source"],
            "score": row["score"],
            "bbox": [row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"]],
            "mask_width": int(row["mask_width"] or 0),
            "mask_height": int(row["mask_height"] or 0),
            "has_mask": blob is not None,
        }
        if include_masks:
            item["rle"] = rle
        frames.setdefault(fi, []).append(item)
    return frames


def get_track_frame(track_id: int, frame_index: int) -> dict[str, Any] | None:
    row = db.row_to_dict(
        db.query_one(
            "SELECT * FROM video_track_frame WHERE track_id = ? AND frame_index = ?",
            (int(track_id), int(frame_index)),
        ),
        json_fields=["polygon_json"],
    )
    return row


def get_track_mask(track_id: int, frame_index: int) -> dict[str, Any] | None:
    row = db.query_one(
        "SELECT mask_rle_z, mask_width, mask_height, bbox_x1, bbox_y1, bbox_x2, bbox_y2, "
        "area, score, polygon_json FROM video_track_frame "
        "WHERE track_id = ? AND frame_index = ?",
        (int(track_id), int(frame_index)),
    )
    if row is None:
        return None
    rle = decompress_rle(row["mask_rle_z"])
    return {
        "track_id": int(track_id), "frame_index": int(frame_index),
        "rle": rle, "width": int(row["mask_width"] or 0),
        "height": int(row["mask_height"] or 0),
        "bbox": [row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"]],
        "area": row["area"], "score": row["score"],
        "polygon": _safe_json_list(row["polygon_json"]),
    }


def track_frames(track_id: int) -> list[dict[str, Any]]:
    return db.rows_to_dicts(db.query_all(
        "SELECT * FROM video_track_frame WHERE track_id = ? ORDER BY frame_index",
        (int(track_id),),
    ), json_fields=["polygon_json"])


def video_track_counts(video_id: int) -> dict[str, int]:
    row = db.query_one(
        "SELECT COUNT(*) AS total, "
        "SUM(CASE WHEN source='verified' THEN 1 ELSE 0 END) AS verified, "
        "SUM(CASE WHEN source='manual' THEN 1 ELSE 0 END) AS manual, "
        "SUM(CASE WHEN source='edited' THEN 1 ELSE 0 END) AS edited, "
        "SUM(CASE WHEN source='auto' THEN 1 ELSE 0 END) AS auto "
        "FROM video_track WHERE video_id = ? AND deleted_at IS NULL",
        (int(video_id),),
    )
    if row is None:
        return {"total": 0, "verified": 0, "manual": 0, "edited": 0, "auto": 0}
    return {k: int(row[k] or 0) for k in ("total", "verified", "manual", "edited", "auto")}


def _safe_json_obj(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _safe_json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value or "[]")
        return parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []
