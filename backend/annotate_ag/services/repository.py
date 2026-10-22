"""数据访问层：项目 / 图片 / 类别 / 标注 / 任务 / 作业 / 复核 / 会话。

所有 SQL 都集中在这里，上层（API、Agent、导出）只调函数，不写 SQL。
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Iterable, Sequence

from .. import db
from ..utils import rle as rle_utils

# --------------------------------------------------------------------------- #
# 项目
# --------------------------------------------------------------------------- #

def create_project(name: str, root_dir: str, description: str = "",
                   settings: dict | None = None) -> dict[str, Any]:
    pid = uuid.uuid4().hex[:12]
    ts = db.now()
    db.insert("project", {
        "id": pid, "name": name, "root_dir": str(root_dir),
        "description": description,
        "settings_json": json.dumps(settings or {}, ensure_ascii=False),
        "created_at": ts, "updated_at": ts,
    })
    return get_project(pid)  # type: ignore[return-value]


def get_project(project_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM project WHERE id = ?", (project_id,)),
        json_fields=["settings_json"],
    )


def list_projects() -> list[dict[str, Any]]:
    return db.rows_to_dicts(
        db.query_all("SELECT * FROM project ORDER BY updated_at DESC"),
        json_fields=["settings_json"],
    )


def update_project(project_id: str, **fields: Any) -> bool:
    allowed = {"name", "root_dir", "description"}
    values = {k: v for k, v in fields.items() if k in allowed}
    if "settings" in fields:
        values["settings_json"] = json.dumps(fields["settings"], ensure_ascii=False)
    if not values:
        return False
    values["updated_at"] = db.now()
    return db.update("project", values, "id = ?", (project_id,)) > 0


def delete_project(project_id: str) -> bool:
    """删除项目及其全部关联数据（外键 CASCADE 会带走图片、标注、任务）。

    ⚠️ 不能用 `db.execute(...) > 0` 判断：`db.execute` 返回的是 lastrowid，
    DELETE 语句的 lastrowid 恒为 0，会造成「数据删掉了、接口却回 404」。
    必须看 cursor.rowcount。
    """
    with db.transaction() as conn:
        cur = conn.execute("DELETE FROM project WHERE id = ?", (project_id,))
        return cur.rowcount > 0


def touch_project(project_id: str) -> None:
    db.update("project", {"updated_at": db.now()}, "id = ?", (project_id,))


# --------------------------------------------------------------------------- #
# 类别
# --------------------------------------------------------------------------- #

def add_class(project_id: str, name: str, name_en: str = "", color: str = "#22d3ee",
              synonyms: Sequence[str] | None = None,
              order_index: int | None = None) -> dict[str, Any]:
    if order_index is None:
        order_index = db.query_scalar(
            "SELECT COALESCE(MAX(order_index), -1) + 1 FROM class_label WHERE project_id = ?",
            (project_id,), default=0,
        )
    cid = db.insert("class_label", {
        "project_id": project_id, "name": name, "name_en": name_en,
        "synonyms_json": json.dumps(list(synonyms or []), ensure_ascii=False),
        "color": color, "order_index": int(order_index), "created_at": db.now(),
    })
    return get_class(cid)  # type: ignore[return-value]


def get_class(class_id: int) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM class_label WHERE id = ?", (class_id,)),
        json_fields=["synonyms_json"],
    )


def list_classes(project_id: str) -> list[dict[str, Any]]:
    return db.rows_to_dicts(
        db.query_all(
            "SELECT * FROM class_label WHERE project_id = ? ORDER BY order_index, id",
            (project_id,),
        ),
        json_fields=["synonyms_json"],
    )


def delete_class(class_id: int) -> bool:
    with db.transaction() as conn:
        cur = conn.execute("DELETE FROM class_label WHERE id = ?", (class_id,))
        return cur.rowcount > 0


def find_or_create_class(project_id: str, name: str, name_en: str = "") -> dict[str, Any]:
    """按名字（或同义词）找类别，找不到就建。

    类别归一化的入口：避免同一个概念在库里出现「船/ship/vessel/boat」四条记录。
    """
    for c in list_classes(project_id):
        if c["name"] == name:
            return c
        if name_en and (c["name_en"] == name_en or name_en in (c["synonyms_json"] or [])):
            return c
        if name in (c["synonyms_json"] or []):
            return c
    return add_class(project_id, name=name, name_en=name_en or "")


# --------------------------------------------------------------------------- #
# 图片
# --------------------------------------------------------------------------- #

def upsert_images(project_id: str, refs: Iterable[Any]) -> int:
    """把索引结果写入（已存在的只更新尺寸/大小/时间，不覆盖标注与状态）。"""
    rows = []
    ts = db.now()
    for r in refs:
        rows.append((
            project_id, r.rel_path, str(r.abs_path), r.width, r.height,
            r.size_bytes, r.mtime, ts,
        ))
    if not rows:
        return 0
    with db.transaction() as conn:
        conn.executemany(
            """
            INSERT INTO image (project_id, rel_path, abs_path, width, height,
                               size_bytes, mtime, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(project_id, rel_path) DO UPDATE SET
                abs_path   = excluded.abs_path,
                width      = excluded.width,
                height     = excluded.height,
                size_bytes = excluded.size_bytes,
                mtime      = excluded.mtime
            """,
            rows,
        )
    return len(rows)


def get_image(image_id: int) -> dict[str, Any] | None:
    return db.row_to_dict(db.query_one("SELECT * FROM image WHERE id = ?", (image_id,)))


def list_images(
    project_id: str, *, status: str | None = None, split: str | None = None,
    search: str | None = None, cursor: int = 0, limit: int = 200,
    ids: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """游标分页。用 id > cursor 而不是 OFFSET——10 万张图时 OFFSET 会越来越慢。"""
    sql = "SELECT * FROM image WHERE project_id = ? AND id > ?"
    params: list[Any] = [project_id, cursor]
    if status:
        sql += " AND status = ?"
        params.append(status)
    if split:
        sql += " AND split = ?"
        params.append(split)
    if search:
        sql += " AND rel_path LIKE ?"
        params.append(f"%{search}%")
    if ids:
        placeholders = ",".join("?" for _ in ids)
        sql += f" AND id IN ({placeholders})"
        params.extend(ids)
    sql += " ORDER BY id LIMIT ?"
    params.append(int(limit))
    return db.rows_to_dicts(db.query_all(sql, params))


def count_images(project_id: str, status: str | None = None) -> int:
    if status:
        return int(db.query_scalar(
            "SELECT COUNT(*) FROM image WHERE project_id = ? AND status = ?",
            (project_id, status), default=0,
        ))
    return int(db.query_scalar(
        "SELECT COUNT(*) FROM image WHERE project_id = ?", (project_id,), default=0,
    ))


def image_status_counts(project_id: str) -> dict[str, int]:
    rows = db.query_all(
        "SELECT status, COUNT(*) AS n FROM image WHERE project_id = ? GROUP BY status",
        (project_id,),
    )
    return {r["status"]: r["n"] for r in rows}


def set_image_status(image_id: int, status: str) -> None:
    db.update("image", {"status": status}, "id = ?", (image_id,))


def set_image_review_score(image_id: int, score: float) -> None:
    db.update("image", {"review_score": float(score)}, "id = ?", (image_id,))


def set_image_thumbnail(image_id: int, thumb_path: str) -> None:
    db.update("image", {"thumb_path": thumb_path}, "id = ?", (image_id,))


def set_image_sha1(image_id: int, sha1: str) -> None:
    db.update("image", {"sha1": sha1}, "id = ?", (image_id,))


def set_image_split(image_id: int, split: str) -> None:
    """记录划分结果。

    导出时算出来的 train/val/test 会写回图片表，这样：
      - 下次导出可以沿用同一套划分（用户改了导出选项才重算）；
      - 工作台可以按 split 筛选查看。
    """
    db.update("image", {"split": split}, "id = ?", (image_id,))


# --------------------------------------------------------------------------- #
# 标注
# --------------------------------------------------------------------------- #

def list_annotations(image_id: int, include_deleted: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM annotation WHERE image_id = ?"
    if not include_deleted:
        sql += " AND deleted_at IS NULL"
    sql += " ORDER BY id"
    return db.rows_to_dicts(db.query_all(sql, (image_id,)), json_fields=["polygon_json"])


def list_annotations_for_images(image_ids: Sequence[int]) -> dict[int, list[dict[str, Any]]]:
    """批量取多张图的标注（导出用，避免 N+1 查询）。"""
    if not image_ids:
        return {}
    out: dict[int, list[dict[str, Any]]] = {i: [] for i in image_ids}
    # SQLite 变量上限约 999，分批
    for chunk_start in range(0, len(image_ids), 500):
        chunk = list(image_ids[chunk_start:chunk_start + 500])
        placeholders = ",".join("?" for _ in chunk)
        rows = db.query_all(
            f"SELECT * FROM annotation WHERE image_id IN ({placeholders}) "
            f"AND deleted_at IS NULL ORDER BY id",
            chunk,
        )
        for r in db.rows_to_dicts(rows, json_fields=["polygon_json"]):
            out.setdefault(r["image_id"], []).append(r)
    return out


def add_annotation(
    image_id: int, class_id: int, bbox: Sequence[float], *,
    polygon: list | None = None, mask_index: int = -1, area: float = 0.0,
    score: float = 0.0, clip_score: float = 0.0, source: str = "auto",
    model: str = "", prompt: str = "",
) -> int:
    ts = db.now()
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    return db.insert("annotation", {
        "image_id": image_id, "class_id": class_id,
        "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
        "polygon_json": json.dumps(polygon or [], ensure_ascii=False),
        "mask_index": int(mask_index), "area": float(area),
        "score": float(score), "clip_score": float(clip_score),
        "source": source, "model": model, "prompt": prompt,
        "version": 1, "created_at": ts, "updated_at": ts,
    })


def update_annotation(annotation_id: int, *, expected_version: int | None = None,
                      **fields: Any) -> tuple[bool, str]:
    """更新标注。带乐观锁：expected_version 不匹配则拒绝。

    并发场景：两个标签页同时改同一张图，或人工编辑时 Agent 正在写入。
    宁可用 409 让前端提示重载，也不要静默覆盖别人的修改。

    Returns:
        (是否成功, 失败原因)
    """
    allowed = {"class_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
               "polygon_json", "mask_index", "area", "score", "clip_score",
               "source", "model", "prompt", "deleted_at"}
    values = {k: v for k, v in fields.items() if k in allowed}
    if "polygon" in fields:
        values["polygon_json"] = json.dumps(fields["polygon"] or [], ensure_ascii=False)
    if not values:
        return False, "没有可更新的字段"

    row = db.query_one("SELECT version FROM annotation WHERE id = ?", (annotation_id,))
    if row is None:
        return False, "标注不存在"
    if expected_version is not None and int(row["version"]) != int(expected_version):
        return False, f"版本冲突：期望 {expected_version}，当前 {row['version']}"

    values["version"] = int(row["version"]) + 1
    values["updated_at"] = db.now()
    db.update("annotation", values, "id = ?", (annotation_id,))
    return True, ""


def soft_delete_annotation(annotation_id: int) -> bool:
    """软删除（支持撤销）。"""
    return db.update("annotation", {"deleted_at": db.now(), "updated_at": db.now()},
                     "id = ?", (annotation_id,)) > 0


def restore_annotation(annotation_id: int) -> bool:
    return db.update("annotation", {"deleted_at": None, "updated_at": db.now()},
                     "id = ?", (annotation_id,)) > 0


def delete_annotations_for_image(image_id: int) -> int:
    return db.update("annotation", {"deleted_at": db.now(), "updated_at": db.now()},
                     "image_id = ? AND deleted_at IS NULL", (image_id,))


def replace_annotations(image_id: int, items: Sequence[dict[str, Any]]) -> int:
    """整图替换：把该图现有标注软删除，再写入新的一批。

    前端的保存语义是「这张图的标注现在长这样」，整图替换比逐条 diff 简单可靠，
    也天然避免了逐条版本冲突。
    """
    delete_annotations_for_image(image_id)
    n = 0
    for it in items:
        add_annotation(
            image_id, int(it["class_id"]), it["bbox"],
            polygon=it.get("polygon"), mask_index=int(it.get("mask_index", -1)),
            area=float(it.get("area", 0.0)), score=float(it.get("score", 0.0)),
            clip_score=float(it.get("clip_score", 0.0)),
            source=str(it.get("source", "manual")), model=str(it.get("model", "")),
            prompt=str(it.get("prompt", "")),
        )
        n += 1
    # 有任何人工标注就标记为 manual
    if n:
        set_image_status(image_id, "manual")
    return n


# --------------------------------------------------------------------------- #
# Mask 文件（每张图一个 JSON，一次读全该图所有 mask）
# --------------------------------------------------------------------------- #

def read_masks(project_id: str, image_id: int) -> list[dict]:
    from .storage import mask_file

    path = mask_file(project_id, image_id)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def write_masks(project_id: str, image_id: int, masks: Sequence[dict]) -> str:
    """写 mask 文件。返回路径。

    存的是**未压缩 RLE**（见 utils/rle.py 的说明）。
    """
    from .storage import mask_file

    path = mask_file(project_id, image_id)
    path.write_text(json.dumps(list(masks), ensure_ascii=False), encoding="utf-8")
    return str(path)


def append_mask(project_id: str, image_id: int, mask_rle: dict) -> int:
    """追加一个 mask，返回它的下标（写进 annotation.mask_index）。"""
    masks = read_masks(project_id, image_id)
    masks.append(mask_rle)
    write_masks(project_id, image_id, masks)
    return len(masks) - 1


def load_annotation_masks(project_id: str, image_id: int,
                          annotations: Sequence[dict[str, Any]]) -> None:
    """给标注对象挂上 rle 字段（就地修改），供导出使用。"""
    masks = read_masks(project_id, image_id)
    for ann in annotations:
        idx = int(ann.get("mask_index", -1))
        ann["rle"] = masks[idx] if 0 <= idx < len(masks) else None


# --------------------------------------------------------------------------- #
# 任务与作业
# --------------------------------------------------------------------------- #

def create_task(project_id: str, spec: dict, name: str = "",
                image_ids: Sequence[int] | None = None) -> dict[str, Any]:
    """建任务并把作业拆好（每张图一个 job）。"""
    tid = uuid.uuid4().hex[:12]
    ts = db.now()
    ids = list(image_ids or [])
    db.insert("task", {
        "id": tid, "project_id": project_id, "name": name,
        "spec_json": json.dumps(spec, ensure_ascii=False),
        "state": "pending", "total": len(ids), "created_at": ts,
    })
    if ids:
        with db.transaction() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO job (task_id, image_id, state, payload_json, "
                "result_json, created_at, updated_at) VALUES (?, ?, 'queued', ?, '{}', ?, ?)",
                [(tid, i, "{}", ts, ts) for i in ids],
            )
    return get_task(tid)  # type: ignore[return-value]


def get_task(task_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM task WHERE id = ?", (task_id,)),
        json_fields=["spec_json", "stats_json"],
    )


def list_tasks(project_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    if project_id:
        rows = db.query_all(
            "SELECT * FROM task WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
            (project_id, limit),
        )
    else:
        rows = db.query_all(
            "SELECT * FROM task ORDER BY created_at DESC LIMIT ?", (limit,)
        )
    return db.rows_to_dicts(rows, json_fields=["spec_json", "stats_json"])


def update_task(task_id: str, **fields: Any) -> None:
    allowed = {"state", "total", "done", "failed", "error", "started_at", "finished_at"}
    values = {k: v for k, v in fields.items() if k in allowed}
    if "stats" in fields:
        values["stats_json"] = json.dumps(fields["stats"], ensure_ascii=False)
    if values:
        db.update("task", values, "id = ?", (task_id,))


def task_progress(task_id: str) -> dict[str, int]:
    row = db.query_one(
        """
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN state = 'done'   THEN 1 ELSE 0 END) AS done,
               SUM(CASE WHEN state = 'failed' THEN 1 ELSE 0 END) AS failed,
               SUM(CASE WHEN state = 'running' THEN 1 ELSE 0 END) AS running
        FROM job WHERE task_id = ?
        """,
        (task_id,),
    )
    if row is None:
        return {"total": 0, "done": 0, "failed": 0, "running": 0}
    return {
        "total": int(row["total"] or 0),
        "done": int(row["done"] or 0),
        "failed": int(row["failed"] or 0),
        "running": int(row["running"] or 0),
    }


def claim_job(worker_id: str, lease_seconds: int = 900) -> dict[str, Any] | None:
    """认领一个待处理的作业（worker 主动拉取）。

    用 `UPDATE ... RETURNING` 在一条语句里完成「挑一个 + 标记为 running」，
    避免两个 worker 抢到同一个 job。同时把租约过期的 running job 回收，
    这样 worker 崩溃后任务不会永久卡住。
    """
    ts = db.now()
    with db.transaction() as conn:
        # 回收租约过期的作业
        conn.execute(
            "UPDATE job SET state = 'queued', worker_id = '', updated_at = ? "
            "WHERE state = 'running' AND lease_until IS NOT NULL AND lease_until < ?",
            (ts, ts),
        )
        row = conn.execute(
            """
            UPDATE job
               SET state = 'running', worker_id = ?, attempts = attempts + 1,
                   lease_until = ?, updated_at = ?
             WHERE id = (
                 SELECT j.id FROM job j
                   JOIN task t ON t.id = j.task_id
                  WHERE j.state = 'queued' AND t.state IN ('pending', 'running')
                  ORDER BY j.id
                  LIMIT 1
             )
            RETURNING id, task_id, image_id, payload_json, attempts
            """,
            (worker_id, ts + lease_seconds, ts),
        ).fetchone()
    if row is None:
        return None

    job = dict(row)
    job["payload"] = _safe_json(job.pop("payload_json", "{}"))
    task = get_task(job["task_id"])
    job["spec"] = (task or {}).get("spec_json", {})
    # 认领成功后把任务置为 running
    if task and task["state"] == "pending":
        update_task(job["task_id"], state="running", started_at=ts)
    return job


def heartbeat_job(job_id: int, lease_seconds: int = 900) -> None:
    db.update("job", {"lease_until": db.now() + lease_seconds},
              "id = ? AND state = 'running'", (job_id,))


def complete_job(job_id: int, result: dict, state: str = "done", error: str = "") -> None:
    db.update("job", {
        "state": state, "result_json": json.dumps(result, ensure_ascii=False),
        "error": error, "lease_until": None, "updated_at": db.now(),
    }, "id = ?", (job_id,))


def jobs_for_task(task_id: str, state: str | None = None) -> list[dict[str, Any]]:
    if state:
        rows = db.query_all(
            "SELECT * FROM job WHERE task_id = ? AND state = ? ORDER BY id",
            (task_id, state),
        )
    else:
        rows = db.query_all("SELECT * FROM job WHERE task_id = ? ORDER BY id", (task_id,))
    return db.rows_to_dicts(rows, json_fields=["result_json", "payload_json"])


def reset_failed_jobs(task_id: str) -> int:
    """把失败作业重置为待处理，用于重跑。"""
    with db.transaction() as conn:
        cur = conn.execute(
            "UPDATE job SET state = 'queued', error = '', updated_at = ? "
            "WHERE task_id = ? AND state = 'failed'",
            (db.now(), task_id),
        )
        return cur.rowcount


def _safe_json(raw: str) -> Any:
    try:
        return json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}


# --------------------------------------------------------------------------- #
# 复核
# --------------------------------------------------------------------------- #

def upsert_review_item(image_id: int, task_id: str | None, reason: str,
                       score: float, signals: dict) -> int:
    existing = db.query_one(
        "SELECT id FROM review_item WHERE image_id = ? AND task_id IS ?",
        (image_id, task_id),
    )
    payload = json.dumps(signals, ensure_ascii=False)
    if existing:
        db.update("review_item", {
            "reason": reason, "score": float(score), "signals_json": payload,
            "state": "pending",
        }, "id = ?", (existing["id"],))
        return int(existing["id"])
    return db.insert("review_item", {
        "image_id": image_id, "task_id": task_id, "reason": reason,
        "score": float(score), "signals_json": payload,
        "state": "pending", "created_at": db.now(),
    })


def list_review_items(project_id: str, *, state: str = "pending",
                      limit: int = 200) -> list[dict[str, Any]]:
    rows = db.query_all(
        """
        SELECT r.*, i.rel_path, i.abs_path, i.width, i.height, i.thumb_path
          FROM review_item r
          JOIN image i ON i.id = r.image_id
         WHERE i.project_id = ? AND r.state = ?
         ORDER BY r.score DESC, r.id
         LIMIT ?
        """,
        (project_id, state, limit),
    )
    return db.rows_to_dicts(rows, json_fields=["signals_json"])


def resolve_review_item(review_id: int, state: str) -> bool:
    return db.update(
        "review_item", {"state": state, "resolved_at": db.now()},
        "id = ?", (review_id,),
    ) > 0


def resolve_pending_reviews(image_id: int, state: str = "fixed") -> int:
    """人工改过这张图之后，之前的复核项就不再需要人看了。

    标成 fixed 而不是直接删掉——保留记录才能统计「哪类错误最常被人工修正」，
    这个统计是后续改进提示词/阈值的依据。
    """
    return db.update(
        "review_item", {"state": state, "resolved_at": db.now()},
        "image_id = ? AND state = 'pending'", (image_id,),
    )


def review_counts(project_id: str) -> dict[str, int]:
    rows = db.query_all(
        """
        SELECT r.state, COUNT(*) AS n
          FROM review_item r JOIN image i ON i.id = r.image_id
         WHERE i.project_id = ? GROUP BY r.state
        """,
        (project_id,),
    )
    return {r["state"]: r["n"] for r in rows}


# --------------------------------------------------------------------------- #
# Agent 会话
# --------------------------------------------------------------------------- #

def create_session(project_id: str | None = None, title: str = "") -> dict[str, Any]:
    sid = uuid.uuid4().hex[:12]
    ts = db.now()
    db.insert("agent_session", {
        "id": sid, "project_id": project_id, "title": title,
        "state": "active", "spec_json": "{}", "created_at": ts, "updated_at": ts,
    })
    return get_session(sid)  # type: ignore[return-value]


def get_session(session_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM agent_session WHERE id = ?", (session_id,)),
        json_fields=["spec_json", "pending_json"],
    )


def update_session(session_id: str, **fields: Any) -> None:
    allowed = {"state", "title", "task_id", "spec_json", "pending_json"}
    values: dict[str, Any] = {}
    for k, v in fields.items():
        if k not in allowed:
            continue
        values[k] = json.dumps(v, ensure_ascii=False) if k.endswith("_json") else v
    # 允许直接传 spec / pending
    if "spec" in fields:
        values["spec_json"] = json.dumps(fields["spec"], ensure_ascii=False)
    if "pending" in fields:
        values["pending_json"] = (
            None if fields["pending"] is None
            else json.dumps(fields["pending"], ensure_ascii=False)
        )
    if values:
        values["updated_at"] = db.now()
        db.update("agent_session", values, "id = ?", (session_id,))


def append_message(session_id: str, role: str, content: str = "",
                   tool_calls: list | None = None, tool_call_id: str = "",
                   name: str = "", usage: dict | None = None) -> int:
    usage = usage or {}
    return db.insert("agent_message", {
        "session_id": session_id, "role": role, "content": content,
        "tool_calls_json": json.dumps(tool_calls or [], ensure_ascii=False),
        "tool_call_id": tool_call_id, "name": name,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "cached_tokens": int(usage.get("cached_tokens", 0)),
        "created_at": db.now(),
    })


def list_messages(session_id: str, limit: int = 200) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT * FROM agent_message WHERE session_id = ? ORDER BY id LIMIT ?",
        (session_id, limit),
    )
    return db.rows_to_dicts(rows, json_fields=["tool_calls_json"])


def list_sessions(project_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """列出会话（最近的在前），并带上消息数。

    `message_count` 用于前端恢复会话时跳过「建了但一句话没说」的空会话——
    早期前端每次进入 Agent 面板都会新建会话，切一次页签就多一条空记录。
    """
    sql = (
        "SELECT s.*, "
        "(SELECT COUNT(*) FROM agent_message m WHERE m.session_id = s.id) AS message_count "
        "FROM agent_session s "
    )
    if project_id:
        rows = db.query_all(
            sql + "WHERE s.project_id = ? ORDER BY s.updated_at DESC LIMIT ?",
            (project_id, limit),
        )
    else:
        rows = db.query_all(sql + "ORDER BY s.updated_at DESC LIMIT ?", (limit,))
    return db.rows_to_dicts(rows, json_fields=["spec_json", "pending_json"])
