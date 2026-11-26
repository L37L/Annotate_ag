"""对比任务的 SQL 存储层（v2）。"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterable, Sequence

from .. import db


def _now() -> float:
    return db.now()


def create_comparison(project_id: str, *, import_id: str | None, name: str,
                      scope: str, class_ids: Sequence[int],
                      match_iou: float, unchanged_iou: float) -> dict[str, Any]:
    cid = uuid.uuid4().hex[:12]
    ts = _now()
    db.insert("comparison", {
        "id": cid, "project_id": project_id, "import_id": import_id,
        "name": name or "数据集对比", "baseline_kind": "import",
        "scope": scope, "class_ids_json": json.dumps([int(c) for c in class_ids]),
        "match_iou": float(match_iou), "unchanged_iou": float(unchanged_iou),
        "state": "created", "stats_json": "{}", "created_at": ts, "updated_at": ts,
    })
    return get_comparison(cid)  # type: ignore[return-value]


def get_comparison(comparison_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM comparison WHERE id = ?", (comparison_id,)),
        json_fields=["class_ids_json", "stats_json"],
    )


def get_comparison_by_task(task_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM comparison WHERE task_id = ?", (task_id,)),
        json_fields=["class_ids_json", "stats_json"],
    )


def list_comparisons(project_id: str, limit: int = 50) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT * FROM comparison WHERE project_id = ? "
        "ORDER BY created_at DESC LIMIT ?",
        (project_id, int(limit)),
    )
    return db.rows_to_dicts(rows, json_fields=["class_ids_json", "stats_json"])


def update_comparison(comparison_id: str, **fields: Any) -> None:
    allowed = {"name", "task_id", "scope", "class_ids_json", "match_iou",
               "unchanged_iou", "state", "stats_json", "error", "finished_at"}
    values: dict[str, Any] = {}
    for k, v in fields.items():
        if k not in allowed:
            continue
        if k in ("class_ids_json", "stats_json") and not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False)
        values[k] = v
    if not values:
        return
    values["updated_at"] = _now()
    db.update("comparison", values, "id = ?", (comparison_id,))


def open_comparison_for_import(import_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one(
            "SELECT * FROM comparison WHERE import_id = ? "
            "AND state NOT IN ('closed', 'cancelled', 'failed') "
            "ORDER BY created_at DESC LIMIT 1",
            (import_id,),
        ),
        json_fields=["class_ids_json", "stats_json"],
    )


# --------------------------------------------------------------------------- #
# candidates / items
# --------------------------------------------------------------------------- #

def add_candidates(comparison_id: str, image_id: int,
                   rows: Sequence[dict[str, Any]]) -> list[int]:
    out: list[int] = []
    ts = _now()
    for row in rows:
        out.append(db.insert("comparison_candidate", {
            "comparison_id": comparison_id, "image_id": int(image_id),
            "class_id": int(row["class_id"]),
            "bbox_x1": float(row["bbox"][0]), "bbox_y1": float(row["bbox"][1]),
            "bbox_x2": float(row["bbox"][2]), "bbox_y2": float(row["bbox"][3]),
            "polygon_json": json.dumps(row.get("polygon") or [], ensure_ascii=False),
            "mask_index": int(row.get("mask_index", -1)),
            "area": float(row.get("area", 0.0)),
            "score": float(row.get("score", 0.0)),
            "clip_score": float(row.get("clip_score", 0.0)),
            "prompt": str(row.get("prompt", "")),
            "created_at": ts,
        }))
    return out


def list_candidates(comparison_id: str, image_id: int) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT * FROM comparison_candidate WHERE comparison_id = ? AND image_id = ? "
        "ORDER BY id",
        (comparison_id, int(image_id)),
    )
    return db.rows_to_dicts(rows, json_fields=["polygon_json"])


def get_candidate(candidate_id: int) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM comparison_candidate WHERE id = ?", (candidate_id,)),
        json_fields=["polygon_json"],
    )


def delete_image_artifacts(comparison_id: str, image_id: int) -> dict[str, int]:
    with db.transaction() as conn:
        items = conn.execute(
            "DELETE FROM comparison_item WHERE comparison_id = ? AND image_id = ?",
            (comparison_id, int(image_id)),
        ).rowcount
        cands = conn.execute(
            "DELETE FROM comparison_candidate WHERE comparison_id = ? AND image_id = ?",
            (comparison_id, int(image_id)),
        ).rowcount
    return {"items": items, "candidates": cands}


def delete_image_items(comparison_id: str, image_id: int) -> int:
    with db.transaction() as conn:
        return conn.execute(
            "DELETE FROM comparison_item WHERE comparison_id = ? AND image_id = ?",
            (comparison_id, int(image_id)),
        ).rowcount


def add_item(comparison_id: str, image_id: int, item: dict[str, Any]) -> int:
    return db.insert("comparison_item", {
        "comparison_id": comparison_id, "image_id": int(image_id),
        "diff_type": str(item["diff_type"]),
        "iou": float(item.get("iou", 0.0)),
        "iou_kind": str(item.get("iou_kind", "")),
        "baseline_annotation_id": item.get("baseline_annotation_id"),
        "baseline_class_id": item.get("baseline_class_id"),
        "baseline_bbox_json": json.dumps(item.get("baseline_bbox") or []),
        "baseline_polygon_json": json.dumps(
            item.get("baseline_polygon") or [], ensure_ascii=False
        ),
        "baseline_updated_at": item.get("baseline_updated_at"),
        "candidate_id": item.get("candidate_id"),
        "state": str(item.get("state", "pending")),
        "created_at": _now(),
    })


def list_items(comparison_id: str, image_id: int | None = None,
               *, only_pending: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM comparison_item WHERE comparison_id = ?"
    params: list[Any] = [comparison_id]
    if image_id is not None:
        sql += " AND image_id = ?"
        params.append(int(image_id))
    if only_pending:
        sql += " AND state = 'pending'"
    sql += " ORDER BY image_id, id"
    rows = db.query_all(sql, params)
    return db.rows_to_dicts(
        rows, json_fields=["baseline_bbox_json", "baseline_polygon_json"]
    )


def get_item(item_id: int) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM comparison_item WHERE id = ?", (item_id,)),
        json_fields=["baseline_bbox_json", "baseline_polygon_json"],
    )


def update_item(item_id: int, **fields: Any) -> bool:
    allowed = {"state", "resolved_annotation_id", "resolved_at"}
    values = {k: v for k, v in fields.items() if k in allowed}
    if not values:
        return False
    return db.update("comparison_item", values, "id = ?", (item_id,)) > 0


def reset_stuck_items(comparison_id: str) -> int:
    """进程崩溃后恢复卡在 adopting 的项。

    有 resolved_annotation_id 说明事务已提交，补成 adopted；
    没有则说明还没落库，重置 pending 让用户重试。

    先做一次只读探测：绝大多数请求没有卡住的项，直接返回，
    避免每个读接口都开一次写事务（数据盘是 FUSE 时写事务明显更贵）。
    """
    stuck = db.query_one(
        "SELECT 1 FROM comparison_item WHERE comparison_id = ? "
        "AND state = 'adopting' LIMIT 1",
        (comparison_id,),
    )
    if stuck is None:
        return 0
    with db.transaction() as conn:
        conn.execute(
            "UPDATE comparison_item SET state = 'adopted' "
            "WHERE comparison_id = ? AND state = 'adopting' "
            "AND resolved_annotation_id IS NOT NULL",
            (comparison_id,),
        )
        cur = conn.execute(
            "UPDATE comparison_item SET state = 'pending' "
            "WHERE comparison_id = ? AND state = 'adopting' "
            "AND resolved_annotation_id IS NULL",
            (comparison_id,),
        )
        return cur.rowcount


def claim_items(item_ids: Sequence[int]) -> set[int]:
    """批量 pending -> adopting，返回抢到的 id。

    「本图全部采用新」以前逐条走 claim_item，每条约一个事务；这里一次事务
    处理整张图的差异，配合调用方的单次 mask 写入，把批量操作从 N 次往返
    降到 1 次。
    """
    ids = [int(i) for i in item_ids]
    if not ids:
        return set()
    claimed: set[int] = set()
    with db.transaction() as conn:
        # 逐条 UPDATE + rowcount：同一个事务里完成抢占，避免
        # “先 SELECT 再 UPDATE”之间被别的进程处理掉。
        for item_id in ids:
            cur = conn.execute(
                "UPDATE comparison_item SET state = 'adopting' "
                "WHERE id = ? AND state = 'pending'",
                (item_id,),
            )
            if cur.rowcount:
                claimed.add(item_id)
    return claimed


def count_items(comparison_id: str, image_id: int | None = None,
                *, state: str | None = None) -> int:
    sql = "SELECT COUNT(*) FROM comparison_item WHERE comparison_id = ?"
    params: list[Any] = [comparison_id]
    if image_id is not None:
        sql += " AND image_id = ?"
        params.append(int(image_id))
    if state:
        sql += " AND state = ?"
        params.append(state)
    return int(db.query_scalar(sql, params, default=0))


def stats(comparison_id: str) -> dict[str, Any]:
    rows = db.query_all(
        "SELECT diff_type, state, COUNT(*) AS n FROM comparison_item "
        "WHERE comparison_id = ? GROUP BY diff_type, state",
        (comparison_id,),
    )
    by_type: dict[str, int] = {}
    by_state: dict[str, int] = {}
    for r in rows:
        n = int(r["n"])
        by_type[str(r["diff_type"])] = by_type.get(str(r["diff_type"]), 0) + n
        by_state[str(r["state"])] = by_state.get(str(r["state"]), 0) + n
    pending = by_state.get("pending", 0) + by_state.get("adopting", 0)
    return {
        "by_type": by_type,
        "by_state": by_state,
        "pending": pending,
        "total": sum(by_type.values()),
        "images": len(list_item_image_ids(comparison_id)),
    }


def list_item_image_ids(comparison_id: str) -> list[int]:
    rows = db.query_all(
        "SELECT DISTINCT image_id FROM comparison_item WHERE comparison_id = ? "
        "ORDER BY image_id",
        (comparison_id,),
    )
    return [int(r["image_id"]) for r in rows]


def image_summaries(comparison_id: str, *, only_pending: bool = False,
                    limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
    having = "HAVING SUM(CASE WHEN ci.state = 'pending' THEN 1 ELSE 0 END) > 0" \
        if only_pending else ""
    rows = db.query_all(
        f"""
        SELECT ci.image_id, i.rel_path, i.width, i.height,
               COUNT(*) AS total,
               SUM(CASE WHEN ci.state = 'pending' THEN 1 ELSE 0 END) AS pending,
               SUM(CASE WHEN ci.diff_type = 'added' THEN 1 ELSE 0 END) AS added,
               SUM(CASE WHEN ci.diff_type = 'missing' THEN 1 ELSE 0 END) AS missing,
               SUM(CASE WHEN ci.diff_type = 'modified' THEN 1 ELSE 0 END) AS modified,
               SUM(CASE WHEN ci.diff_type = 'class_changed' THEN 1 ELSE 0 END) AS class_changed,
               SUM(CASE WHEN ci.diff_type = 'unchanged' THEN 1 ELSE 0 END) AS unchanged
          FROM comparison_item ci JOIN image i ON i.id = ci.image_id
         WHERE ci.comparison_id = ?
         GROUP BY ci.image_id
         {having}
         ORDER BY pending DESC, ci.image_id
         LIMIT ? OFFSET ?
        """,
        (comparison_id, int(limit), int(offset)),
    )
    return [dict(r) for r in rows]


def clear_candidate_refs(comparison_id: str) -> int:
    """先把差异记录指向候选的外键置空。

    `comparison_item.candidate_id` 是 ON DELETE CASCADE；要保留差异记录
    就必须先断开引用，再删候选行。
    """
    with db.transaction() as conn:
        return conn.execute(
            "UPDATE comparison_item SET candidate_id = NULL WHERE comparison_id = ?",
            (comparison_id,),
        ).rowcount


def delete_candidates(comparison_id: str) -> int:
    with db.transaction() as conn:
        return conn.execute(
            "DELETE FROM comparison_candidate WHERE comparison_id = ?",
            (comparison_id,),
        ).rowcount


def delete_comparison_rows(comparison_id: str) -> None:
    with db.transaction() as conn:
        conn.execute("DELETE FROM comparison_item WHERE comparison_id = ?", (comparison_id,))
        conn.execute("DELETE FROM comparison_candidate WHERE comparison_id = ?", (comparison_id,))
        conn.execute("DELETE FROM comparison WHERE id = ?", (comparison_id,))
