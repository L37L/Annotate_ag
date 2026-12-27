"""标注修订历史、人工反馈与策略实验账本。

阶段 0 只负责**记录和查询**，不自动应用规则或回滚标注：
- `annotation_revision`：每次标注内容变化的前后逻辑快照与差异摘要；
- `annotation_feedback`：人工修改/复核产生的语义反馈（漏检、误检、串类、
  边界/框修正、确认等），按修订 + 类型聚合；
- `strategy_trial`：任务级策略参数、样本范围、结果和人工反馈账本。

设计取舍：
- 快照只存逻辑标注（bbox/polygon/source/model/prompt 等），不复制 mask
  像素；视频自动轨道替换只存轨道摘要，避免在长视频上把逐帧 RLE 再存一份；
- 所有写入函数都可以接收现有事务连接，保证修订记录与标注变更同事务提交；
- 记录失败不应静默丢失，但任务账本同步属于派生数据，由调用方容错。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

from .. import db

_FEEDBACK_KIND_ORDER = (
    "missed_detection", "false_positive", "class_confusion",
    "boundary_adjust", "box_adjust", "confirmed", "marked_fixed",
    "ignored", "note", "other",
)
_MAX_DETAILS = 50
_MATCH_IOU = 0.5


# --------------------------------------------------------------------------- #
# 快照归一化
# --------------------------------------------------------------------------- #

def _json_field(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return default
        return parsed
    return value


def _norm_bbox(value: Any) -> list[float]:
    if value is None:
        return [0.0, 0.0, 0.0, 0.0]
    if isinstance(value, Mapping) or hasattr(value, "keys"):
        try:
            return [
                round(float(value[k]), 2)
                for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")
            ]
        except Exception:  # noqa: BLE001
            return [0.0, 0.0, 0.0, 0.0]
    vals = [round(float(v), 2) for v in list(value)[:4]]
    while len(vals) < 4:
        vals.append(0.0)
    return vals


def _norm_polygon(value: Any) -> list[list[float]]:
    raw = _json_field(value, [])
    out: list[list[float]] = []
    if not isinstance(raw, list):
        return out
    for pt in raw:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out.append([round(float(pt[0]), 2), round(float(pt[1]), 2)])
    return out


def _row_get(row: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    if hasattr(row, "get"):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, IndexError):
        return default


def snapshot_image_row(row: Mapping[str, Any] | Any) -> dict[str, Any]:
    """把 annotation 行（db Row 或 dict）归一化成逻辑快照。"""
    def get(key: str, default: Any = None) -> Any:
        return _row_get(row, key, default)

    bbox_raw = get("bbox")
    bbox = _norm_bbox(
        bbox_raw if bbox_raw is not None else {
            "bbox_x1": get("bbox_x1", 0.0),
            "bbox_y1": get("bbox_y1", 0.0),
            "bbox_x2": get("bbox_x2", 0.0),
            "bbox_y2": get("bbox_y2", 0.0),
        }
    )
    polygon = _norm_polygon(
        get("polygon") if get("polygon") is not None else get("polygon_json")
    )
    return {
        "id": int(get("id") or get("annotation_id") or 0),
        "class_id": int(get("class_id") or 0),
        "bbox": bbox,
        "polygon": polygon,
        "mask_index": int(get("mask_index", -1) if get("mask_index") is not None else -1),
        "area": round(float(get("area") or 0.0), 2),
        "score": round(float(get("score") or 0.0), 4),
        "clip_score": round(float(get("clip_score") or 0.0), 4),
        "source": str(get("source") or ""),
        "model": str(get("model") or ""),
        "prompt": str(get("prompt") or ""),
        "import_id": get("import_id"),
        "external_id": get("external_id"),
        "external_class": get("external_class"),
    }


def snapshot_image_rows(rows: Iterable[Any]) -> list[dict[str, Any]]:
    return [snapshot_image_row(r) for r in rows]


def build_image_snapshot_conn(conn, image_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT id, class_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, polygon_json, "
        "mask_index, area, score, clip_score, source, model, prompt, import_id, "
        "external_id, external_class "
        "FROM annotation WHERE image_id = ? AND deleted_at IS NULL ORDER BY id",
        (int(image_id),),
    ).fetchall()
    return [snapshot_image_row(r) for r in rows]


def build_image_snapshot(image_id: int) -> list[dict[str, Any]]:
    with db.connect(readonly=True) as conn:
        return build_image_snapshot_conn(conn, image_id)


def snapshot_track_row(row: Mapping[str, Any] | Any) -> dict[str, Any]:
    def get(key: str, default: Any = None) -> Any:
        return _row_get(row, key, default)

    return {
        "id": int(get("id") or 0),
        "track_key": str(get("track_key") or ""),
        "class_id": int(get("class_id") or 0),
        "source": str(get("source") or ""),
        "task_id": get("task_id"),
        "prompt": str(get("prompt") or ""),
        "model": str(get("model") or ""),
        "prompt_frame": int(get("prompt_frame") or 0),
        "start_frame": int(get("start_frame") or 0),
        "end_frame": int(get("end_frame") or 0),
        "frame_count": int(get("frame_count") or 0),
        "area_avg": round(float(get("area_avg") or 0.0), 2),
        "score": round(float(get("score") or 0.0), 4),
        "deleted_at": get("deleted_at"),
    }


def snapshot_track_rows(rows: Iterable[Any]) -> list[dict[str, Any]]:
    return [snapshot_track_row(r) for r in rows]


def snapshot_frame_row(row: Mapping[str, Any] | Any) -> dict[str, Any]:
    def get(key: str, default: Any = None) -> Any:
        return _row_get(row, key, default)

    bbox_raw = get("bbox")
    if bbox_raw is None:
        bbox_raw = [get(f"bbox_{k}") for k in ("x1", "y1", "x2", "y2")]
    return {
        "track_id": int(get("track_id") or 0),
        "class_id": int(get("class_id") or 0),
        "bbox": _norm_bbox(bbox_raw),
        "polygon": _norm_polygon(get("polygon_json") or get("polygon")),
        "area": round(float(get("area") or 0.0), 2),
        "score": round(float(get("score") or 0.0), 4),
        "source": str(get("source") or ""),
        "track_key": str(get("track_key") or ""),
        "has_mask": bool(get("mask_rle_z") or get("mask_rle") or get("has_mask")),
    }


def snapshot_frame_rows(rows: Iterable[Any]) -> list[dict[str, Any]]:
    return [snapshot_frame_row(r) for r in rows]


# --------------------------------------------------------------------------- #
# 差异计算
# --------------------------------------------------------------------------- #

def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a[:4])
    bx1, by1, bx2, by2 = (float(v) for v in b[:4])
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return round(inter / union, 4) if union > 0 else 0.0


def _same_bbox(a: Sequence[float], b: Sequence[float], tol: float = 0.5) -> bool:
    return all(abs(float(a[i]) - float(b[i])) <= tol for i in range(4))


def _same_polygon(a: Sequence[Sequence[float]],
                  b: Sequence[Sequence[float]], tol: float = 0.5) -> bool:
    if len(a) != len(b):
        return False
    for pa, pb in zip(a, b):
        if abs(float(pa[0]) - float(pb[0])) > tol:
            return False
        if abs(float(pa[1]) - float(pb[1])) > tol:
            return False
    return True


def _entry(item: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    out = {
        "id": item.get("id") or item.get("track_id"),
        "class_id": int(item.get("class_id") or 0),
        "bbox": item.get("bbox") or [],
        "source": str(item.get("source") or ""),
        "score": item.get("score", 0.0),
    }
    out.update(extra)
    return out


def _identity(item: Mapping[str, Any], key: str) -> Any:
    if key == "track_id":
        return item.get("track_id")
    return item.get(key) if item.get(key) is not None else item.get("id")


def diff_instances(before: Sequence[Mapping[str, Any]],
                   after: Sequence[Mapping[str, Any]], *,
                   identity_key: str = "id",
                   match_iou: float = _MATCH_IOU) -> dict[str, Any]:
    """按实例比较两份标注快照，返回计数与截断示例。

    - 优先按稳定 id（同一行更新/帧编辑的 track_id）配对；
    - 其余按 bbox IoU 贪心配对，IoU >= match_iou 视为同一个目标；
    - 类别变化记 class_changed；否则按 polygon/area 或 bbox 变化分类；
    - mask_index 变化不算边界修改（人工保存会重排 mask 下标）。
    """
    used_b = [False] * len(after)
    pairs: list[tuple[int, int, float, str]] = []

    # 1) 稳定 id 配对
    by_b_ident: dict[Any, int] = {}
    for j, b in enumerate(after):
        ident = _identity(b, identity_key)
        if ident not in (None, 0, ""):
            by_b_ident[ident] = j
    matched_a: set[int] = set()
    for i, a in enumerate(before):
        ident = _identity(a, identity_key)
        if ident in (None, 0, ""):
            continue
        j = by_b_ident.get(ident)
        if j is not None and not used_b[j]:
            used_b[j] = True
            matched_a.add(i)
            pairs.append((i, j, 1.0, "identity"))

    # 2) 几何贪心配对
    candidates: list[tuple[float, int, int]] = []
    for i, a in enumerate(before):
        if i in matched_a:
            continue
        for j, b in enumerate(after):
            if used_b[j]:
                continue
            iou = _bbox_iou(a.get("bbox") or [], b.get("bbox") or [])
            if iou >= match_iou:
                candidates.append((iou, i, j))
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    geo_used_a: set[int] = set()
    for iou, i, j in candidates:
        if i in geo_used_a or used_b[j]:
            continue
        geo_used_a.add(i)
        used_b[j] = True
        pairs.append((i, j, iou, "iou"))

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    class_changed: list[dict[str, Any]] = []
    boundary_changed: list[dict[str, Any]] = []
    box_changed: list[dict[str, Any]] = []
    unchanged = 0

    paired_a = {i for i, _, _, _ in pairs}
    paired_b = {j for _, j, _, _ in pairs}
    for i, a in enumerate(before):
        if i not in paired_a:
            removed.append(_entry(a))
    for j, b in enumerate(after):
        if j not in paired_b:
            added.append(_entry(b))

    for i, j, iou, how in pairs:
        a = before[i]
        b = after[j]
        if int(a.get("class_id") or 0) != int(b.get("class_id") or 0):
            class_changed.append(_entry(
                b, from_id=a.get("id") or a.get("track_id"),
                to_id=b.get("id") or b.get("track_id"),
                from_class_id=int(a.get("class_id") or 0),
                to_class_id=int(b.get("class_id") or 0),
                from_bbox=a.get("bbox") or [], iou=iou, matched_by=how,
            ))
            continue
        bbox_changed = not _same_bbox(
            a.get("bbox") or [0, 0, 0, 0], b.get("bbox") or [0, 0, 0, 0]
        )
        area_a = float(a.get("area") or 0.0)
        area_b = float(b.get("area") or 0.0)
        area_changed = abs(area_a - area_b) > max(1.0, 0.01 * max(area_a, area_b))
        poly_changed = not _same_polygon(
            a.get("polygon") or [], b.get("polygon") or []
        )
        if poly_changed or (area_changed and not bbox_changed):
            boundary_changed.append(_entry(
                b, before_id=a.get("id") or a.get("track_id"),
                iou=iou, matched_by=how,
            ))
        elif bbox_changed:
            box_changed.append(_entry(
                b, before_id=a.get("id") or a.get("track_id"),
                from_bbox=a.get("bbox") or [], iou=iou, matched_by=how,
            ))
        else:
            unchanged += 1

    def _cut(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return items[:_MAX_DETAILS]

    return {
        "before_count": len(before),
        "after_count": len(after),
        "added_count": len(added),
        "removed_count": len(removed),
        "class_changed_count": len(class_changed),
        "boundary_changed_count": len(boundary_changed),
        "box_changed_count": len(box_changed),
        "unchanged_count": unchanged,
        "added": _cut(added),
        "removed": _cut(removed),
        "class_changed": _cut(class_changed),
        "boundary_changed": _cut(boundary_changed),
        "box_changed": _cut(box_changed),
    }


def diff_tracks(before: Sequence[Mapping[str, Any]],
                after: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """比较轨道摘要（按 track_key，其次 id）。"""
    def _key(t: Mapping[str, Any]) -> str:
        key = str(t.get("track_key") or "")
        return f"k:{key}" if key else f"id:{t.get('id')}"

    bmap = {_key(t): t for t in before}
    amap = {_key(t): t for t in after}
    added = [snapshot_track_row(after_item) for k, after_item in amap.items()
             if k not in bmap]
    removed = [snapshot_track_row(before_item) for k, before_item in bmap.items()
               if k not in amap]
    class_changed: list[dict[str, Any]] = []
    range_changed: list[dict[str, Any]] = []
    source_changed: list[dict[str, Any]] = []
    unchanged = 0
    for key, b in bmap.items():
        a = amap.get(key)
        if a is None:
            continue
        changed = False
        if int(b.get("class_id") or 0) != int(a.get("class_id") or 0):
            class_changed.append(_entry(a, from_id=b.get("id"), to_id=a.get("id"),
                                        from_class_id=int(b.get("class_id") or 0),
                                        to_class_id=int(a.get("class_id") or 0)))
            changed = True
        if (
            int(b.get("start_frame") or 0) != int(a.get("start_frame") or 0)
            or int(b.get("end_frame") or 0) != int(a.get("end_frame") or 0)
            or int(b.get("frame_count") or 0) != int(a.get("frame_count") or 0)
        ):
            range_changed.append(_entry(a, before_id=b.get("id")))
            changed = True
        if str(b.get("source") or "") != str(a.get("source") or ""):
            source_changed.append(_entry(a, before_id=b.get("id")))
            changed = True
        if not changed:
            unchanged += 1
    return {
        "before_count": len(before),
        "after_count": len(after),
        "added_count": len(added),
        "removed_count": len(removed),
        "class_changed_count": len(class_changed),
        "range_changed_count": len(range_changed),
        "source_changed_count": len(source_changed),
        "unchanged_count": unchanged,
        "added": added[:_MAX_DETAILS],
        "removed": removed[:_MAX_DETAILS],
        "class_changed": class_changed[:_MAX_DETAILS],
        "range_changed": range_changed[:_MAX_DETAILS],
        "source_changed": source_changed[:_MAX_DETAILS],
    }


def _instance_feedback_items(diff: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    mapping = (
        ("added_count", "added", "missed_detection"),
        ("removed_count", "removed", "false_positive"),
        ("class_changed_count", "class_changed", "class_confusion"),
        ("boundary_changed_count", "boundary_changed", "boundary_adjust"),
        ("box_changed_count", "box_changed", "box_adjust"),
    )
    for count_key, detail_key, kind in mapping:
        count = int(diff.get(count_key) or 0)
        if count <= 0:
            continue
        examples = list(diff.get(detail_key) or [])
        item: dict[str, Any] = {
            "kind": kind, "count": count, "examples": examples,
            "source": "auto_diff",
        }
        # 单实例时把类别放到列上，方便按类别统计串类/漏检/误检
        if count == 1 and examples:
            ex = examples[0]
            if kind == "class_confusion":
                item["class_id"] = ex.get("to_class_id") or ex.get("class_id")
                item["from_class_id"] = ex.get("from_class_id")
            else:
                item["class_id"] = ex.get("class_id")
        out.append(item)
    return out


def _track_feedback_items(diff: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    mapping = (
        ("added_count", "added", "missed_detection"),
        ("removed_count", "removed", "false_positive"),
        ("class_changed_count", "class_changed", "class_confusion"),
    )
    for count_key, detail_key, kind in mapping:
        count = int(diff.get(count_key) or 0)
        if count <= 0:
            continue
        examples = list(diff.get(detail_key) or [])
        item: dict[str, Any] = {
            "kind": kind, "count": count, "examples": examples,
            "source": "auto_diff",
        }
        if count == 1 and examples:
            ex = examples[0]
            if kind == "class_confusion":
                item["class_id"] = ex.get("to_class_id") or ex.get("class_id")
                item["from_class_id"] = ex.get("from_class_id")
            else:
                item["class_id"] = ex.get("class_id")
        out.append(item)
    return out


# --------------------------------------------------------------------------- #
# 任务推断与写入
# --------------------------------------------------------------------------- #

def _infer_image_task_id(conn, image_id: int) -> str | None:
    row = conn.execute(
        "SELECT task_id FROM review_item WHERE image_id = ? AND task_id IS NOT NULL "
        "ORDER BY id DESC LIMIT 1",
        (int(image_id),),
    ).fetchone()
    if row is not None and row["task_id"]:
        return str(row["task_id"])
    row = conn.execute(
        "SELECT j.task_id FROM job j JOIN task t ON t.id = j.task_id "
        "WHERE j.image_id = ? ORDER BY t.created_at DESC, j.id DESC LIMIT 1",
        (int(image_id),),
    ).fetchone()
    return str(row["task_id"]) if row is not None and row["task_id"] else None


def _infer_video_task_id(conn, video_id: int) -> str | None:
    row = conn.execute(
        "SELECT j.task_id FROM video_job j JOIN task t ON t.id = j.task_id "
        "WHERE j.video_id = ? AND j.task_id IS NOT NULL "
        "ORDER BY t.created_at DESC, j.id DESC LIMIT 1",
        (int(video_id),),
    ).fetchone()
    return str(row["task_id"]) if row is not None and row["task_id"] else None


def _insert_revision_conn(
    conn, *,
    project_id: str,
    media_type: str = "image",
    target_type: str = "image",
    image_id: int | None = None,
    video_id: int | None = None,
    frame_index: int | None = None,
    operation: str,
    actor: str = "system",
    task_id: str | None = None,
    session_id: str | None = None,
    review_id: int | None = None,
    change_set_id: str | None = None,
    reason_code: str = "",
    note: str = "",
    before: Any = None,
    after: Any = None,
    diff: Any = None,
    meta: Mapping[str, Any] | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO annotation_revision (project_id, media_type, target_type, "
        "image_id, video_id, frame_index, operation, actor, task_id, session_id, "
        "review_id, change_set_id, reason_code, note, before_json, after_json, "
        "diff_json, meta_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            project_id, media_type, target_type, image_id, video_id, frame_index,
            operation, actor or "system", task_id, session_id, review_id,
            change_set_id, str(reason_code or ""), str(note or ""),
            json.dumps(before if before is not None else {}, ensure_ascii=False),
            json.dumps(after if after is not None else {}, ensure_ascii=False),
            json.dumps(diff if diff is not None else {}, ensure_ascii=False),
            json.dumps(dict(meta or {}), ensure_ascii=False),
            db.now(),
        ),
    )
    return int(cur.lastrowid)


def _insert_feedback_conn(
    conn, *,
    project_id: str,
    kind: str,
    count: int = 1,
    media_type: str = "image",
    target_type: str = "image",
    image_id: int | None = None,
    video_id: int | None = None,
    frame_index: int | None = None,
    revision_id: int | None = None,
    task_id: str | None = None,
    review_id: int | None = None,
    class_id: int | None = None,
    from_class_id: int | None = None,
    source: str = "auto_diff",
    reason_code: str = "",
    note: str = "",
    payload: Mapping[str, Any] | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO annotation_feedback (project_id, media_type, target_type, "
        "image_id, video_id, frame_index, revision_id, task_id, review_id, "
        "class_id, from_class_id, kind, count, source, reason_code, note, "
        "payload_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            project_id, media_type, target_type, image_id, video_id, frame_index,
            revision_id, task_id, review_id, class_id, from_class_id, kind,
            int(count or 1), source, str(reason_code or ""), str(note or ""),
            json.dumps(dict(payload or {}), ensure_ascii=False), db.now(),
        ),
    )
    return int(cur.lastrowid)


def _insert_feedback_items_conn(
    conn, *,
    project_id: str,
    items: Sequence[Mapping[str, Any]],
    media_type: str,
    target_type: str,
    image_id: int | None = None,
    video_id: int | None = None,
    frame_index: int | None = None,
    revision_id: int | None = None,
    task_id: str | None = None,
    reason_code: str = "",
    note: str = "",
) -> int:
    count = 0
    for item in items:
        kind = str(item.get("kind") or "other")
        n = int(item.get("count") or 1)
        if n <= 0:
            continue
        payload = {
            "examples": list(item.get("examples") or []),
        }
        if item.get("payload"):
            payload.update(dict(item["payload"]))
        _insert_feedback_conn(
            conn, project_id=project_id, kind=kind, count=n,
            media_type=media_type, target_type=target_type,
            image_id=image_id, video_id=video_id, frame_index=frame_index,
            revision_id=revision_id, task_id=task_id,
            class_id=item.get("class_id"), from_class_id=item.get("from_class_id"),
            source=str(item.get("source") or "auto_diff"),
            reason_code=str(item.get("reason_code") or reason_code),
            note=str(item.get("note") or note),
            payload=payload,
        )
        count += 1
    return count


def record_image_revision_conn(
    conn, image_id: int, operation: str,
    before: Sequence[Mapping[str, Any]] | None,
    after: Sequence[Mapping[str, Any]] | None, *,
    actor: str = "api",
    task_id: str | None = None,
    session_id: str | None = None,
    review_id: int | None = None,
    change_set_id: str | None = None,
    reason_code: str = "",
    note: str = "",
    meta: Mapping[str, Any] | None = None,
    derive_feedback: bool = True,
    feedback_items: Sequence[Mapping[str, Any]] | None = None,
) -> int | None:
    row = conn.execute(
        "SELECT project_id FROM image WHERE id = ?", (int(image_id),),
    ).fetchone()
    if row is None:
        return None
    task_id = task_id or _infer_image_task_id(conn, image_id)
    b = snapshot_image_rows(before or [])
    a = snapshot_image_rows(after or [])
    diff = diff_instances(b, a, identity_key="id")
    rid = _insert_revision_conn(
        conn, project_id=str(row["project_id"]), media_type="image",
        target_type="image", image_id=int(image_id), operation=operation,
        actor=actor, task_id=task_id, session_id=session_id,
        review_id=review_id, change_set_id=change_set_id,
        reason_code=reason_code, note=note, before=b, after=a, diff=diff,
        meta=meta,
    )
    items: list[Mapping[str, Any]] = []
    if derive_feedback:
        items.extend(_instance_feedback_items(diff))
    if feedback_items:
        items.extend(feedback_items)
    if items:
        _insert_feedback_items_conn(
            conn, project_id=str(row["project_id"]), items=items,
            media_type="image", target_type="image", image_id=int(image_id),
            revision_id=rid, task_id=task_id,
            reason_code=reason_code, note=note,
        )
    elif reason_code or note:
        _insert_feedback_conn(
            conn, project_id=str(row["project_id"]), kind="note",
            media_type="image", target_type="image", image_id=int(image_id),
            revision_id=rid, task_id=task_id, source="explicit",
            reason_code=reason_code, note=note, payload={"examples": []},
        )
    return rid


def record_image_revision(
    image_id: int, operation: str,
    before: Sequence[Mapping[str, Any]] | None,
    after: Sequence[Mapping[str, Any]] | None, **kwargs: Any,
) -> int | None:
    with db.transaction(immediate=True) as conn:
        return record_image_revision_conn(
            conn, image_id, operation, before, after, **kwargs,
        )


def record_video_frame_revision_conn(
    conn, video_id: int, frame_index: int, operation: str,
    before: Sequence[Mapping[str, Any]] | None,
    after: Sequence[Mapping[str, Any]] | None, *,
    actor: str = "api",
    task_id: str | None = None,
    session_id: str | None = None,
    review_id: int | None = None,
    change_set_id: str | None = None,
    reason_code: str = "",
    note: str = "",
    meta: Mapping[str, Any] | None = None,
    derive_feedback: bool = True,
    feedback_items: Sequence[Mapping[str, Any]] | None = None,
) -> int | None:
    row = conn.execute(
        "SELECT project_id FROM video WHERE id = ?", (int(video_id),),
    ).fetchone()
    if row is None:
        return None
    task_id = task_id or _infer_video_task_id(conn, video_id)
    b = snapshot_frame_rows(before or [])
    a = snapshot_frame_rows(after or [])
    diff = diff_instances(b, a, identity_key="track_id")
    rid = _insert_revision_conn(
        conn, project_id=str(row["project_id"]), media_type="video",
        target_type="video_frame", video_id=int(video_id),
        frame_index=int(frame_index), operation=operation, actor=actor,
        task_id=task_id, session_id=session_id, review_id=review_id,
        change_set_id=change_set_id, reason_code=reason_code, note=note,
        before=b, after=a, diff=diff, meta=meta,
    )
    items: list[Mapping[str, Any]] = []
    if derive_feedback:
        items.extend(_instance_feedback_items(diff))
    if feedback_items:
        items.extend(feedback_items)
    if items:
        _insert_feedback_items_conn(
            conn, project_id=str(row["project_id"]), items=items,
            media_type="video", target_type="video_frame",
            video_id=int(video_id), frame_index=int(frame_index),
            revision_id=rid, task_id=task_id, reason_code=reason_code, note=note,
        )
    elif reason_code or note:
        _insert_feedback_conn(
            conn, project_id=str(row["project_id"]), kind="note",
            media_type="video", target_type="video_frame",
            video_id=int(video_id), frame_index=int(frame_index),
            revision_id=rid, task_id=task_id, source="explicit",
            reason_code=reason_code, note=note, payload={"examples": []},
        )
    return rid


def record_video_track_revision_conn(
    conn, video_id: int, operation: str,
    before: Sequence[Mapping[str, Any]] | None,
    after: Sequence[Mapping[str, Any]] | None, *,
    actor: str = "api",
    frame_index: int | None = None,
    task_id: str | None = None,
    session_id: str | None = None,
    review_id: int | None = None,
    change_set_id: str | None = None,
    reason_code: str = "",
    note: str = "",
    meta: Mapping[str, Any] | None = None,
    derive_feedback: bool = True,
    feedback_items: Sequence[Mapping[str, Any]] | None = None,
    target_type: str = "video_track",
) -> int | None:
    row = conn.execute(
        "SELECT project_id FROM video WHERE id = ?", (int(video_id),),
    ).fetchone()
    if row is None:
        return None
    task_id = task_id or _infer_video_task_id(conn, video_id)
    b = snapshot_track_rows(before or [])
    a = snapshot_track_rows(after or [])
    diff = diff_tracks(b, a)
    rid = _insert_revision_conn(
        conn, project_id=str(row["project_id"]), media_type="video",
        target_type=target_type, video_id=int(video_id),
        frame_index=frame_index, operation=operation, actor=actor,
        task_id=task_id, session_id=session_id, review_id=review_id,
        change_set_id=change_set_id, reason_code=reason_code, note=note,
        before=b, after=a, diff=diff, meta=meta,
    )
    items: list[Mapping[str, Any]] = []
    if derive_feedback:
        items.extend(_track_feedback_items(diff))
    if feedback_items:
        items.extend(feedback_items)
    if items:
        _insert_feedback_items_conn(
            conn, project_id=str(row["project_id"]), items=items,
            media_type="video", target_type=target_type, video_id=int(video_id),
            frame_index=frame_index, revision_id=rid, task_id=task_id,
            reason_code=reason_code, note=note,
        )
    elif reason_code or note:
        _insert_feedback_conn(
            conn, project_id=str(row["project_id"]), kind="note",
            media_type="video", target_type=target_type, video_id=int(video_id),
            frame_index=frame_index, revision_id=rid, task_id=task_id,
            source="explicit", reason_code=reason_code, note=note,
            payload={"examples": []},
        )
    return rid


def record_video_collection_revision_conn(
    conn, video_id: int, operation: str,
    before_tracks: Sequence[Mapping[str, Any]] | None,
    after_tracks: Sequence[Mapping[str, Any]] | None, *,
    actor: str = "worker",
    task_id: str | None = None,
    meta: Mapping[str, Any] | None = None,
    derive_feedback: bool = False,
) -> int | None:
    return record_video_track_revision_conn(
        conn, video_id, operation, before_tracks, after_tracks,
        actor=actor, task_id=task_id, meta=meta,
        derive_feedback=derive_feedback, target_type="video",
    )


def record_project_revision(
    project_id: str, operation: str, *,
    media_type: str = "image",
    actor: str = "system",
    before: Any = None,
    after: Any = None,
    diff: Any = None,
    meta: Mapping[str, Any] | None = None,
    reason_code: str = "",
    note: str = "",
    conn=None,
) -> int:
    if conn is None:
        with db.transaction(immediate=True) as tx:
            return _insert_revision_conn(
                tx, project_id=project_id, media_type=media_type,
                target_type="project", operation=operation, actor=actor,
                reason_code=reason_code, note=note, before=before, after=after,
                diff=diff, meta=meta,
            )
    return _insert_revision_conn(
        conn, project_id=project_id, media_type=media_type,
        target_type="project", operation=operation, actor=actor,
        reason_code=reason_code, note=note, before=before, after=after,
        diff=diff, meta=meta,
    )


def record_review_feedback(
    review: Mapping[str, Any], state: str, *,
    reason_code: str = "",
    note: str = "",
) -> int | None:
    """复核结论落成反馈；不改标注内容，所以不写 annotation_revision。"""
    image_id = review.get("image_id")
    if image_id is None:
        return None
    kind_map = {
        "accepted": "confirmed",
        "fixed": "marked_fixed",
        "ignored": "ignored",
    }
    kind = kind_map.get(state, "other")
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT project_id FROM image WHERE id = ?", (int(image_id),),
        ).fetchone()
        if row is None:
            return None
        signals = review.get("signals_json")
        if isinstance(signals, str):
            try:
                signals = json.loads(signals or "{}")
            except json.JSONDecodeError:
                signals = {}
        return _insert_feedback_conn(
            conn, project_id=str(row["project_id"]), kind=kind,
            media_type="image", target_type="image", image_id=int(image_id),
            task_id=review.get("task_id"),
            review_id=int(review["id"]) if review.get("id") is not None else None,
            source="review", reason_code=reason_code, note=note,
            payload={
                "review_state": state,
                "reason": review.get("reason") or "",
                "signals": signals if isinstance(signals, dict) else {},
            },
        )


# --------------------------------------------------------------------------- #
# 查询
# --------------------------------------------------------------------------- #

def get_revision(revision_id: int) -> dict[str, Any] | None:
    row = db.query_one(
        "SELECT * FROM annotation_revision WHERE id = ?", (int(revision_id),),
    )
    if row is None:
        return None
    return db.row_to_dict(row, json_fields=[
        "before_json", "after_json", "diff_json", "meta_json",
    ])


def list_revisions(
    project_id: str, *,
    media_type: str | None = None,
    target_type: str | None = None,
    image_id: int | None = None,
    video_id: int | None = None,
    task_id: str | None = None,
    operation: str | None = None,
    limit: int = 100,
    before_id: int | None = None,
) -> list[dict[str, Any]]:
    clauses = ["project_id = ?"]
    params: list[Any] = [project_id]
    if media_type:
        clauses.append("media_type = ?")
        params.append(media_type)
    if target_type:
        clauses.append("target_type = ?")
        params.append(target_type)
    if image_id is not None:
        clauses.append("image_id = ?")
        params.append(int(image_id))
    if video_id is not None:
        clauses.append("video_id = ?")
        params.append(int(video_id))
    if task_id:
        clauses.append("task_id = ?")
        params.append(task_id)
    if operation:
        clauses.append("operation = ?")
        params.append(operation)
    if before_id is not None:
        clauses.append("id < ?")
        params.append(int(before_id))
    params.append(max(1, min(int(limit), 1000)))
    rows = db.query_all(
        f"SELECT * FROM annotation_revision WHERE {' AND '.join(clauses)} "
        f"ORDER BY id DESC LIMIT ?",
        params,
    )
    return db.rows_to_dicts(rows, json_fields=[
        "before_json", "after_json", "diff_json", "meta_json",
    ])


def list_feedback(
    project_id: str, *,
    media_type: str | None = None,
    target_type: str | None = None,
    kind: str | None = None,
    task_id: str | None = None,
    image_id: int | None = None,
    video_id: int | None = None,
    revision_id: int | None = None,
    review_id: int | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    clauses = ["project_id = ?"]
    params: list[Any] = [project_id]
    if media_type:
        clauses.append("media_type = ?")
        params.append(media_type)
    if target_type:
        clauses.append("target_type = ?")
        params.append(target_type)
    if kind:
        clauses.append("kind = ?")
        params.append(kind)
    if task_id:
        clauses.append("task_id = ?")
        params.append(task_id)
    if image_id is not None:
        clauses.append("image_id = ?")
        params.append(int(image_id))
    if video_id is not None:
        clauses.append("video_id = ?")
        params.append(int(video_id))
    if revision_id is not None:
        clauses.append("revision_id = ?")
        params.append(int(revision_id))
    if review_id is not None:
        clauses.append("review_id = ?")
        params.append(int(review_id))
    params.append(max(1, min(int(limit), 5000)))
    rows = db.query_all(
        f"SELECT * FROM annotation_feedback WHERE {' AND '.join(clauses)} "
        f"ORDER BY id DESC LIMIT ?",
        params,
    )
    return db.rows_to_dicts(rows, json_fields=["payload_json"])


def feedback_summary(
    project_id: str, *,
    media_type: str | None = None,
    task_id: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """项目/任务的修订与反馈聚合，供内部脚本和后续 Agent 工具使用。"""
    def _filters(prefix: str = "") -> tuple[list[str], list[Any]]:
        p = f"{prefix}." if prefix else ""
        clauses = [f"{p}project_id = ?"]
        params: list[Any] = [project_id]
        if media_type:
            clauses.append(f"{p}media_type = ?")
            params.append(media_type)
        if task_id:
            clauses.append(f"{p}task_id = ?")
            params.append(task_id)
        if since is not None:
            clauses.append(f"{p}created_at >= ?")
            params.append(float(since))
        return clauses, params

    rclauses, rparams = _filters()
    rev_total = int(db.query_scalar(
        f"SELECT COUNT(*) FROM annotation_revision WHERE {' AND '.join(rclauses)}",
        rparams, default=0,
    ) or 0)
    by_operation: dict[str, int] = {}
    for row in db.query_all(
        f"SELECT operation, COUNT(*) AS n FROM annotation_revision "
        f"WHERE {' AND '.join(rclauses)} GROUP BY operation ORDER BY n DESC",
        rparams,
    ):
        by_operation[str(row["operation"] or "")] = int(row["n"] or 0)
    by_actor: dict[str, int] = {}
    for row in db.query_all(
        f"SELECT actor, COUNT(*) AS n FROM annotation_revision "
        f"WHERE {' AND '.join(rclauses)} GROUP BY actor ORDER BY n DESC",
        rparams,
    ):
        by_actor[str(row["actor"] or "")] = int(row["n"] or 0)

    fclauses, fparams = _filters()
    fb_total = int(db.query_scalar(
        f"SELECT COALESCE(SUM(count), 0) FROM annotation_feedback "
        f"WHERE {' AND '.join(fclauses)}",
        fparams, default=0,
    ) or 0)
    by_kind: dict[str, int] = {}
    for row in db.query_all(
        f"SELECT kind, COALESCE(SUM(count), 0) AS n FROM annotation_feedback "
        f"WHERE {' AND '.join(fclauses)} GROUP BY kind",
        fparams,
    ):
        by_kind[str(row["kind"] or "")] = int(row["n"] or 0)
    by_source: dict[str, int] = {}
    for row in db.query_all(
        f"SELECT source, COALESCE(SUM(count), 0) AS n FROM annotation_feedback "
        f"WHERE {' AND '.join(fclauses)} GROUP BY source",
        fparams,
    ):
        by_source[str(row["source"] or "")] = int(row["n"] or 0)
    by_media: dict[str, int] = {}
    for row in db.query_all(
        f"SELECT media_type, COALESCE(SUM(count), 0) AS n FROM annotation_feedback "
        f"WHERE {' AND '.join(fclauses)} GROUP BY media_type",
        fparams,
    ):
        by_media[str(row["media_type"] or "")] = int(row["n"] or 0)
    by_class: dict[str, int] = {}
    for row in db.query_all(
        f"SELECT class_id, COALESCE(SUM(count), 0) AS n FROM annotation_feedback "
        f"WHERE {' AND '.join(fclauses)} AND class_id IS NOT NULL GROUP BY class_id",
        fparams,
    ):
        by_class[str(int(row["class_id"]))] = int(row["n"] or 0)
    ordered_kinds = {
        k: by_kind[k] for k in _FEEDBACK_KIND_ORDER if k in by_kind
    }
    ordered_kinds.update({k: v for k, v in by_kind.items() if k not in ordered_kinds})
    return {
        "project_id": project_id,
        "task_id": task_id,
        "media_type": media_type,
        "revisions_total": rev_total,
        "revisions_by_operation": by_operation,
        "revisions_by_actor": by_actor,
        "feedback_total": fb_total,
        "feedback_by_kind": ordered_kinds,
        "feedback_by_source": by_source,
        "feedback_by_media_type": by_media,
        "feedback_by_class": by_class,
    }


# --------------------------------------------------------------------------- #
# 策略实验账本
# --------------------------------------------------------------------------- #

def _json_obj(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value or "{}")
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _task_spec(task: Mapping[str, Any]) -> dict[str, Any]:
    return _json_obj(task.get("spec_json"))


def _extract_strategy(task: Mapping[str, Any]) -> dict[str, Any]:
    spec = _task_spec(task)
    classes = []
    for c in spec.get("classes") or []:
        if isinstance(c, dict):
            classes.append({
                "name": c.get("name") or "",
                "name_en": c.get("name_en") or "",
                "synonyms_en": list(c.get("synonyms_en") or []),
                "negatives_en": list(c.get("negatives_en") or []),
                "confidence": c.get("confidence"),
                "nms_iou": c.get("nms_iou"),
                "nms_containment": c.get("nms_containment"),
            })
    method = spec.get("method") if isinstance(spec.get("method"), dict) else {}
    return {
        "intent": spec.get("intent") or "",
        "media_type": task.get("media_type") or "image",
        "model_id": task.get("model_id") or spec.get("model_id") or "",
        "threshold_source": spec.get("threshold_source") or "",
        "classes": classes,
        "method": method,
        "verification": spec.get("verification") or {},
        "granularity": spec.get("granularity") or "",
        "selection": spec.get("images") or {},
        "comparison_id": task.get("comparison_id") or "",
    }


def _extract_sample(task: Mapping[str, Any]) -> dict[str, Any]:
    media = str(task.get("media_type") or "image")
    if media == "video":
        rows = db.query_all(
            "SELECT video_id FROM video_job WHERE task_id = ? ORDER BY id",
            (task["id"],),
        )
        ids = [int(r["video_id"]) for r in rows]
        return {
            "kind": "video", "count": len(ids), "video_ids": ids,
        }
    rows = db.query_all(
        "SELECT image_id FROM job WHERE task_id = ? ORDER BY image_id",
        (task["id"],),
    )
    ids = [int(r["image_id"]) for r in rows]
    digest = hashlib.sha1(
        ",".join(str(i) for i in ids).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "kind": "image",
        "count": len(ids),
        "image_ids_sha1": digest,
        "image_ids_preview": ids[:10],
        "selector": _task_spec(task).get("images") or {},
    }


def sync_strategy_trial(task_id: str) -> dict[str, Any] | None:
    """把一个任务当前状态同步进策略账本（幂等）。"""
    task = db.row_to_dict(
        db.query_one("SELECT * FROM task WHERE id = ?", (str(task_id),)),
        json_fields=["spec_json", "stats_json"],
    )
    if task is None:
        return None
    media = str(task.get("media_type") or "image")
    table = "video_job" if media == "video" else "job"
    prog = db.query_one(
        f"SELECT COUNT(*) AS total, "
        f"SUM(CASE WHEN state = 'done' THEN 1 ELSE 0 END) AS done, "
        f"SUM(CASE WHEN state = 'failed' THEN 1 ELSE 0 END) AS failed "
        f"FROM {table} WHERE task_id = ?",
        (task["id"],),
    )
    total = int(prog["total"] or 0) if prog else 0
    done = int(prog["done"] or 0) if prog else 0
    failed = int(prog["failed"] or 0) if prog else 0
    review_stats: dict[str, int] = {}
    for row in db.query_all(
        "SELECT state, COUNT(*) AS n FROM review_item WHERE task_id = ? GROUP BY state",
        (task["id"],),
    ):
        review_stats[str(row["state"] or "")] = int(row["n"] or 0)
    revision_stats: dict[str, int] = {}
    for row in db.query_all(
        "SELECT operation, COUNT(*) AS n FROM annotation_revision WHERE task_id = ? "
        "GROUP BY operation",
        (task["id"],),
    ):
        revision_stats[str(row["operation"] or "")] = int(row["n"] or 0)
    feedback_stats: dict[str, int] = {}
    for row in db.query_all(
        "SELECT kind, COALESCE(SUM(count), 0) AS n FROM annotation_feedback "
        "WHERE task_id = ? GROUP BY kind",
        (task["id"],),
    ):
        feedback_stats[str(row["kind"] or "")] = int(row["n"] or 0)
    spec = _task_spec(task)
    strategy = _extract_strategy(task)
    sample = _extract_sample(task)
    ts = db.now()
    existing = db.query_one(
        "SELECT created_at FROM strategy_trial WHERE task_id = ?", (task["id"],),
    )
    created_at = float(existing["created_at"]) if existing else ts
    db.execute(
        "INSERT INTO strategy_trial (task_id, project_id, media_type, trial_kind, "
        "intent, name, model_id, threshold_source, spec_json, strategy_json, "
        "sample_json, state, total, done, failed, stats_json, revision_stats_json, "
        "feedback_stats_json, error, started_at, finished_at, created_at, updated_at) "
        "VALUES (?, ?, ?, 'task', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(task_id) DO UPDATE SET "
        "project_id=excluded.project_id, media_type=excluded.media_type, "
        "intent=excluded.intent, name=excluded.name, model_id=excluded.model_id, "
        "threshold_source=excluded.threshold_source, spec_json=excluded.spec_json, "
        "strategy_json=excluded.strategy_json, sample_json=excluded.sample_json, "
        "state=excluded.state, total=excluded.total, done=excluded.done, "
        "failed=excluded.failed, stats_json=excluded.stats_json, "
        "revision_stats_json=excluded.revision_stats_json, "
        "feedback_stats_json=excluded.feedback_stats_json, error=excluded.error, "
        "started_at=excluded.started_at, finished_at=excluded.finished_at, "
        "updated_at=excluded.updated_at",
        (
            task["id"], task["project_id"], media, strategy.get("intent") or "",
            task.get("name") or "", strategy.get("model_id") or "",
            strategy.get("threshold_source") or "",
            json.dumps(spec, ensure_ascii=False),
            json.dumps(strategy, ensure_ascii=False),
            json.dumps(sample, ensure_ascii=False),
            str(task.get("state") or "pending"), total, done, failed,
            json.dumps(_json_obj(task.get("stats_json")), ensure_ascii=False),
            json.dumps({
                "review": review_stats,
                "revisions": revision_stats,
            }, ensure_ascii=False),
            json.dumps(feedback_stats, ensure_ascii=False),
            str(task.get("error") or ""),
            task.get("started_at"), task.get("finished_at"), created_at, ts,
        ),
    )
    return get_strategy_trial(task["id"])


def get_strategy_trial(task_id: str) -> dict[str, Any] | None:
    row = db.query_one("SELECT * FROM strategy_trial WHERE task_id = ?", (str(task_id),))
    if row is None:
        return None
    return db.row_to_dict(row, json_fields=[
        "spec_json", "strategy_json", "sample_json", "stats_json",
        "revision_stats_json", "feedback_stats_json",
    ])


def list_strategy_trials(project_id: str, limit: int = 100) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT * FROM strategy_trial WHERE project_id = ? "
        "ORDER BY created_at DESC, task_id DESC LIMIT ?",
        (project_id, max(1, min(int(limit), 1000))),
    )
    return db.rows_to_dicts(rows, json_fields=[
        "spec_json", "strategy_json", "sample_json", "stats_json",
        "revision_stats_json", "feedback_stats_json",
    ])


def sync_project_strategy_trials(project_id: str, limit: int = 200) -> int:
    """为项目最近的任务补/刷新账本，报告脚本用。"""
    rows = db.query_all(
        "SELECT id FROM task WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
        (project_id, max(1, min(int(limit), 2000))),
    )
    n = 0
    for row in rows:
        if sync_strategy_trial(str(row["id"])) is not None:
            n += 1
    return n
