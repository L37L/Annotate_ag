"""导入批次的 SQL 存储层（v2）。

与 repository.py 分开：导入/对比是两块相对独立的领域，SQL 放这里避免
repository 继续膨胀。所有函数都只做数据库读写，不碰文件。
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterable, Sequence

from .. import db


def _now() -> float:
    return db.now()


def create_import(project_id: str, *, name: str, fmt: str, source_path: str,
                  class_map: dict[str, Any]) -> dict[str, Any]:
    iid = uuid.uuid4().hex[:12]
    ts = _now()
    db.insert("label_import", {
        "id": iid,
        "project_id": project_id,
        "name": name,
        "format": fmt,
        "source_path": source_path,
        "class_map_json": json.dumps(class_map, ensure_ascii=False),
        "stats_json": "{}",
        "state": "importing",
        "created_at": ts,
        "updated_at": ts,
    })
    return get_import(iid)  # type: ignore[return-value]


def get_import(import_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM label_import WHERE id = ?", (import_id,)),
        json_fields=["class_map_json", "stats_json"],
    )


def list_imports(project_id: str, limit: int = 50) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT * FROM label_import WHERE project_id = ? "
        "ORDER BY created_at DESC LIMIT ?",
        (project_id, int(limit)),
    )
    return db.rows_to_dicts(rows, json_fields=["class_map_json", "stats_json"])


def get_active_import(project_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one(
            "SELECT * FROM label_import WHERE project_id = ? AND state = 'active' "
            "ORDER BY created_at DESC LIMIT 1",
            (project_id,),
        ),
        json_fields=["class_map_json", "stats_json"],
    )


def get_pending_import(project_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one(
            "SELECT * FROM label_import WHERE project_id = ? "
            "AND state IN ('importing', 'activating') "
            "ORDER BY created_at DESC LIMIT 1",
            (project_id,),
        ),
        json_fields=["class_map_json", "stats_json"],
    )


def update_import(import_id: str, **fields: Any) -> None:
    allowed = {"name", "format", "source_path", "class_map_json", "stats_json",
               "state", "error"}
    values: dict[str, Any] = {}
    for k, v in fields.items():
        if k not in allowed:
            continue
        if k in ("class_map_json", "stats_json") and not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False)
        values[k] = v
    if "stats" in fields and "stats_json" not in values:
        values["stats_json"] = json.dumps(fields["stats"], ensure_ascii=False)
    if not values:
        return
    values["updated_at"] = _now()
    db.update("label_import", values, "id = ?", (import_id,))


def add_import_images(import_id: str, items: Iterable[tuple[int, int]]) -> None:
    """items: (image_id, has_annotations 0/1)."""
    db.executemany(
        "INSERT OR REPLACE INTO label_import_image "
        "(import_id, image_id, has_annotations) VALUES (?, ?, ?)",
        [(import_id, int(image_id), int(has)) for image_id, has in items],
    )


def list_import_images(import_id: str) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT * FROM label_import_image WHERE import_id = ? ORDER BY image_id",
        (import_id,),
    )
    return [dict(r) for r in rows]


def list_import_image_ids(import_id: str) -> list[int]:
    rows = db.query_all(
        "SELECT image_id FROM label_import_image WHERE import_id = ? ORDER BY image_id",
        (import_id,),
    )
    return [int(r["image_id"]) for r in rows]


def count_import_annotations(import_id: str, *, only_live: bool = True) -> int:
    sql = "SELECT COUNT(*) FROM annotation WHERE import_id = ?"
    if only_live:
        sql += " AND deleted_at IS NULL"
    return int(db.query_scalar(sql, (import_id,), default=0))


def add_staging_annotations(rows: Sequence[dict[str, Any]]) -> None:
    """批量插入隐藏的 staging 标注（deleted_at 非空）。

    每行字段与 annotation 表一致；用 executemany 避免逐条事务。
    """
    if not rows:
        return
    cols = [
        "image_id", "class_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "polygon_json", "mask_index", "area", "score", "clip_score", "source",
        "model", "prompt", "import_id", "external_id", "external_class",
        "version", "deleted_at", "created_at", "updated_at",
    ]
    sql = (
        f"INSERT INTO annotation ({', '.join(cols)}) "
        f"VALUES ({', '.join('?' for _ in cols)})"
    )
    db.executemany(sql, [tuple(r.get(c) for c in cols) for r in rows])


def staging_annotations(import_id: str) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT id, image_id, mask_index FROM annotation WHERE import_id = ? "
        "AND source = 'imported'",
        (import_id,),
    )
    return [dict(r) for r in rows]


def soft_delete_import_annotations(import_id: str, *, only_unedited: bool = True) -> int:
    sql = "UPDATE annotation SET deleted_at = ?, updated_at = ? WHERE import_id = ?"
    params: list[Any] = [_now(), _now(), import_id]
    if only_unedited:
        sql += " AND source = 'imported'"
    sql += " AND deleted_at IS NULL"
    with db.transaction() as conn:
        return conn.execute(sql, params).rowcount


def purge_import_annotations(import_id: str) -> int:
    """彻底删除 staging 行（失败清理用；只删仍隐藏的行）。"""
    with db.transaction() as conn:
        return conn.execute(
            "DELETE FROM annotation WHERE import_id = ? AND deleted_at IS NOT NULL",
            (import_id,),
        ).rowcount


def activate_import(import_id: str, *, mask_updates: Sequence[tuple[int, int]],
                    old_import_id: str | None, image_flags: Sequence[tuple[int, int]],
                    stats: dict[str, Any]) -> None:
    """在一个事务里激活批次。

    mask_updates: [(annotation_id, new_mask_index)]
    image_flags: [(image_id, has_annotations)]
    """
    from . import annotation_history as history

    ts = _now()
    with db.transaction() as conn:
        imp = conn.execute(
            "SELECT project_id FROM label_import WHERE id = ?", (import_id,),
        ).fetchone()
        old_count = int(conn.execute(
            "SELECT COUNT(*) FROM annotation WHERE import_id = ? "
            "AND source = 'imported' AND deleted_at IS NULL",
            (old_import_id,),
        ).fetchone()[0] or 0) if old_import_id else 0
        new_count = int(conn.execute(
            "SELECT COUNT(*) FROM annotation WHERE import_id = ? "
            "AND source = 'imported'",
            (import_id,),
        ).fetchone()[0] or 0)
        # 先释放 active 唯一索引，再激活新批次
        if old_import_id:
            conn.execute(
                "UPDATE label_import SET state = 'replaced', updated_at = ? WHERE id = ?",
                (ts, old_import_id),
            )
            conn.execute(
                "UPDATE annotation SET deleted_at = ?, updated_at = ? "
                "WHERE import_id = ? AND source = 'imported' AND deleted_at IS NULL",
                (ts, ts, old_import_id),
            )
        for annotation_id, new_index in mask_updates:
            conn.execute(
                "UPDATE annotation SET mask_index = ?, deleted_at = NULL, updated_at = ? "
                "WHERE id = ? AND import_id = ?",
                (int(new_index), ts, int(annotation_id), import_id),
            )
        # 没有 mask 更新也要把所有 staging 行置为可见
        conn.execute(
            "UPDATE annotation SET deleted_at = NULL, updated_at = ? "
            "WHERE import_id = ? AND deleted_at IS NOT NULL",
            (ts, import_id),
        )
        conn.executemany(
            "INSERT OR REPLACE INTO label_import_image "
            "(import_id, image_id, has_annotations) VALUES (?, ?, ?)",
            [(import_id, int(iid), int(has)) for iid, has in image_flags],
        )
        conn.execute(
            "UPDATE label_import SET state = 'active', stats_json = ?, error = '', "
            "updated_at = ? WHERE id = ?",
            (json.dumps(stats, ensure_ascii=False), ts, import_id),
        )
        if imp is not None:
            # 批量导入按项目级事件记录摘要；旧批次标注行仍保留为软删，
            # 可通过 import_id + before/after 统计追溯，不复制逐图大快照。
            history.record_project_revision(
                str(imp["project_id"]), "import_activate",
                media_type="image", actor="import",
                before={"import_id": old_import_id or "", "annotation_count": old_count},
                after={"import_id": import_id, "annotation_count": new_count},
                diff={
                    "added_count": new_count,
                    "removed_count": old_count,
                    "image_count": len(image_flags),
                },
                meta={
                    "import_id": import_id,
                    "old_import_id": old_import_id or "",
                    "stats": stats,
                },
                conn=conn,
            )


def image_statuses(image_ids: Sequence[int]) -> dict[int, str]:
    if not image_ids:
        return {}
    out: dict[int, str] = {}
    with db.connect(readonly=True) as conn:
        for start in range(0, len(image_ids), 500):
            chunk = list(image_ids[start:start + 500])
            marks = ",".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT id, status FROM image WHERE id IN ({marks})", chunk
            ):
                out[int(row["id"])] = str(row["status"])
    return out


def edited_external_keys(image_ids: Sequence[int]) -> set[tuple[int, str]]:
    """已被人编辑/手工确认过的 (image_id, external_id)。

    重导入时这些源标注跳过，避免把用户的修正覆盖掉。
    """
    out: set[tuple[int, str]] = set()
    if not image_ids:
        return out
    with db.connect(readonly=True) as conn:
        for start in range(0, len(image_ids), 500):
            chunk = list(image_ids[start:start + 500])
            marks = ",".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT image_id, external_id FROM annotation "
                f"WHERE image_id IN ({marks}) AND deleted_at IS NULL "
                f"AND external_id IS NOT NULL "
                f"AND source IN ('edited', 'manual', 'verified')",
                chunk,
            ):
                out.add((int(row["image_id"]), str(row["external_id"])))
    return out


def set_image_splits(items: Sequence[tuple[int, str]]) -> None:
    """只填充空的 image.split，不覆盖用户已有划分。"""
    rows = [(str(split), int(image_id)) for image_id, split in items if split]
    if not rows:
        return
    with db.transaction() as conn:
        conn.executemany(
            "UPDATE image SET split = ? WHERE id = ? AND (split IS NULL OR split = '')",
            rows,
        )


def set_image_statuses(image_ids: Sequence[int], status: str) -> None:
    if not image_ids:
        return
    with db.transaction() as conn:
        conn.executemany(
            "UPDATE image SET status = ? WHERE id = ?",
            [(status, int(i)) for i in image_ids],
        )


def recompute_image_statuses(image_ids: Sequence[int]) -> None:
    """按剩余标注重算图片状态（删除批次/导入失败后）。"""
    if not image_ids:
        return
    with db.transaction() as conn:
        for start in range(0, len(image_ids), 500):
            chunk = list(image_ids[start:start + 500])
            marks = ",".join("?" for _ in chunk)
            conn.execute(
                f"""
                UPDATE image
                   SET status = CASE
                     WHEN EXISTS (
                       SELECT 1 FROM annotation a
                        WHERE a.image_id = image.id AND a.deleted_at IS NULL
                          AND a.source IN ('manual', 'edited', 'verified')
                     ) THEN 'manual'
                     WHEN EXISTS (
                       SELECT 1 FROM annotation a
                        WHERE a.image_id = image.id AND a.deleted_at IS NULL
                     ) THEN 'imported'
                     ELSE 'unlabeled'
                   END
                 WHERE id IN ({marks})
                """,
                chunk,
            )


def delete_import_images(import_id: str) -> None:
    db.execute("DELETE FROM label_import_image WHERE import_id = ?", (import_id,))


def mark_import_deleted(import_id: str) -> None:
    db.update(
        "label_import",
        {"state": "deleted", "updated_at": _now()},
        "id = ?",
        (import_id,),
    )


def mark_import_failed(import_id: str, error: str) -> None:
    db.update(
        "label_import",
        {"state": "failed", "error": error[:2000], "updated_at": _now()},
        "id = ?",
        (import_id,),
    )


def stale_pending_imports(older_than: float) -> list[str]:
    rows = db.query_all(
        "SELECT id FROM label_import WHERE state IN ('importing', 'activating') "
        "AND updated_at < ?",
        (older_than,),
    )
    return [str(r["id"]) for r in rows]
