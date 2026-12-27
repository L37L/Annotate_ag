"""数据访问层：项目 / 图片 / 类别 / 标注 / 任务 / 作业 / 复核 / 会话。

所有 SQL 都集中在这里，上层（API、Agent、导出）只调函数，不写 SQL。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import threading
import uuid
from typing import Any, Iterable, Sequence

from .. import db

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 每图 mask 文件锁
#
# mask 是「读 JSON -> 改 -> 写回」的读改写操作。人工保存、交互 refine、
# worker 回传结果都可能同时发生；没有锁时两个请求会互相覆盖。
# 锁只在本 API 进程内有效——所有 mask 写入都发生在 API 进程，worker 只回传
# RLE，不直接写文件，因此进程内锁足够。
# --------------------------------------------------------------------------- #

_MASK_LOCKS: dict[tuple[str, int], threading.RLock] = {}
_MASK_LOCKS_GUARD = threading.Lock()


def mask_lock(project_id: str, image_id: int) -> threading.RLock:
    key = (project_id, int(image_id))
    with _MASK_LOCKS_GUARD:
        lock = _MASK_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _MASK_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def locked_masks(project_id: str, image_id: int):
    with mask_lock(project_id, image_id):
        yield


def image_write_lock(project_id: str, image_id: int) -> threading.RLock:
    """图像级写锁：整图保存、worker 回写、导入激活、adopt 共用。

    与 mask 锁是同一把 RLock。除了 mask 文件，还要覆盖
    「读指纹 → 软删/重写 annotation」整个窗口，避免 adopt 插入的标注
    被并发的整图保存顺手软删。
    """
    return mask_lock(project_id, image_id)


@contextlib.contextmanager
def locked_image(project_id: str, image_id: int):
    with image_write_lock(project_id, image_id):
        yield


# --------------------------------------------------------------------------- #
# 项目
# --------------------------------------------------------------------------- #

def create_project(name: str, root_dir: str, description: str = "",
                   settings: dict | None = None,
                   media_type: str = "image") -> dict[str, Any]:
    pid = uuid.uuid4().hex[:12]
    ts = db.now()
    db.insert("project", {
        "id": pid, "name": name, "root_dir": str(root_dir),
        "description": description,
        "media_type": media_type if media_type in ("image", "video") else "image",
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
    allowed = {"name", "root_dir", "description", "media_type"}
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

def add_class(project_id: str, name: str, name_en: str = "",
              color: str | None = None,
              synonyms: Sequence[str] | None = None,
              order_index: int | None = None) -> dict[str, Any]:
    if order_index is None:
        order_index = db.query_scalar(
            "SELECT COALESCE(MAX(order_index), -1) + 1 FROM class_label WHERE project_id = ?",
            (project_id,), default=0,
        )
    if not color:
        from ..utils.colors import color_for_name

        color = color_for_name(name)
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


def update_class(class_id: int, *, name: str | None = None,
                 name_en: str | None = None,
                 color: str | None = None,
                 synonyms: Sequence[str] | None = None) -> dict[str, Any]:
    """修改类别属性；改名会同步到未完成任务，并把旧名留作同义词。

    旧名进 synonyms 是兼容「worker 已经按旧 spec 在跑」的关键：
    结果回传时带的 class_name 还是旧名，`find_or_create_class` 会通过
    同义词命中同一行，不会新建一个重复类别。
    """
    row = get_class(class_id)
    if row is None:
        raise ValueError(f"类别不存在：{class_id}")
    project_id = str(row["project_id"])
    old_name = str(row["name"])
    values: dict[str, Any] = {}

    if name is not None:
        new_name = str(name).strip()
        if not new_name:
            raise ValueError("类别名不能为空")
        if new_name != old_name:
            for other in list_classes(project_id):
                if int(other["id"]) != int(class_id) and str(other["name"]) == new_name:
                    raise ValueError(f"项目里已经有类别「{new_name}」")
            values["name"] = new_name
            syn = [str(s) for s in (row.get("synonyms_json") or []) if str(s).strip()]
            if old_name not in syn:
                syn.append(old_name)
            values["synonyms_json"] = json.dumps(syn, ensure_ascii=False)

    if name_en is not None:
        values["name_en"] = str(name_en).strip()
    if color is not None:
        values["color"] = str(color).strip()
    if synonyms is not None:
        syn = [str(s).strip() for s in synonyms if str(s).strip()]
        if values.get("name") and old_name not in syn:
            syn.append(old_name)
        values["synonyms_json"] = json.dumps(syn, ensure_ascii=False)

    if values:
        db.update("class_label", values, "id = ?", (int(class_id),))
        if "name" in values:
            rename_class_in_open_tasks(project_id, old_name, str(values["name"]))
    return get_class(class_id)  # type: ignore[return-value]


def rename_class_in_open_tasks(project_id: str, old_name: str, new_name: str) -> int:
    """把尚未完成任务的 spec_json 里的旧类别名改成新名。

    已完成任务保留历史原样；running 任务可能已被 worker 取走 spec，
    但结果映射靠 synonyms 仍会落到改名后的类别。
    """
    changed = 0
    rows = db.query_all(
        "SELECT id, spec_json FROM task "
        "WHERE project_id = ? AND state IN ('pending', 'running')",
        (project_id,),
    )
    for row in rows:
        try:
            spec = json.loads(row["spec_json"] or "{}")
        except (TypeError, ValueError):
            continue
        hit = False
        for cls in spec.get("classes") or []:
            if str(cls.get("name") or "") == old_name:
                cls["name"] = new_name
                hit = True
        if not hit:
            continue
        db.update(
            "task", {"spec_json": json.dumps(spec, ensure_ascii=False)},
            "id = ?", (row["id"],),
        )
        changed += 1
    return changed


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


def ensure_task_classes(
    project_id: str, spec_classes: Sequence[Any],
) -> tuple[dict[str, int], int, str, bool]:
    """一次结果回传只查一次类别表；只为缺失类别建行。

    与 ``find_or_create_class`` 保持相同的匹配优先级（name、name_en、
    synonyms），但放在一个事务里完成，避免每张图重复多次 SELECT/INSERT 和
    无条件 ``normalize_class_colors``。

    Returns:
        (name -> class_id, 主类别 id, 主类别 name, 是否新建/需要修色)
    """
    ts = db.now()
    created = 0
    needs_normalize = False
    with db.transaction(immediate=True) as conn:
        rows = conn.execute(
            "SELECT * FROM class_label WHERE project_id = ? ORDER BY order_index, id",
            (project_id,),
        ).fetchall()
        classes: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["synonyms"] = json.loads(item.get("synonyms_json") or "[]")
            except (TypeError, ValueError):
                item["synonyms"] = []
            classes.append(item)
            if not str(item.get("color") or "").strip():
                needs_normalize = True
        next_order = max((int(c["order_index"]) for c in classes), default=-1) + 1

        def match(name: str, name_en: str) -> dict[str, Any] | None:
            for c in classes:
                syn = c.get("synonyms") or []
                if c["name"] == name:
                    return c
                if name_en and (
                    c.get("name_en") == name_en or name_en in syn
                ):
                    return c
                if name in syn:
                    return c
            return None

        wanted: list[tuple[str, str, dict[str, Any]]] = []
        for c in spec_classes:
            if isinstance(c, dict):
                name = str(c.get("name") or "")
                name_en = str(c.get("name_en") or "")
            else:
                name = str(getattr(c, "name", "") or "")
                name_en = str(getattr(c, "name_en", "") or "")
            if not name:
                continue
            wanted.append((name, name_en, c))

        class_rows: dict[str, int] = {}
        primary_id = 0
        primary_name = ""
        for name, name_en, _raw in wanted:
            row = match(name, name_en)
            if row is None:
                from ..utils.colors import color_for_name

                color = color_for_name(name)
                cur = conn.execute(
                    "INSERT INTO class_label (project_id, name, name_en, "
                    "synonyms_json, color, order_index, created_at) "
                    "VALUES (?, ?, ?, '[]', ?, ?, ?)",
                    (project_id, name, name_en, color, next_order, ts),
                )
                next_order += 1
                row = {
                    "id": int(cur.lastrowid), "name": name,
                    "name_en": name_en, "synonyms": [], "color": color,
                }
                classes.append(row)
                created += 1
            class_rows[name] = int(row["id"])
            if not primary_name:
                primary_id = int(row["id"])
                primary_name = name
        if not primary_name and classes:
            primary_id = int(classes[0]["id"])
            primary_name = str(classes[0]["name"])
    if created:
        needs_normalize = True
    return class_rows, primary_id, primary_name, needs_normalize


def normalize_class_colors(project_id: str) -> int:
    """修复重复/缺失的类别颜色，返回修改条数。

    老版本导入时用数据库默认色，多个新类别会全是同一个青色；
    这里只改“重复或为空”的颜色，不动用户自己设过的唯一颜色。
    """
    from ..utils.colors import PALETTE, next_color

    classes = list_classes(project_id)
    used: set[str] = set()
    changed = 0
    for c in classes:
        color = str(c.get("color") or "").strip().lower()
        if color and color in PALETTE and color not in used:
            used.add(color)
            continue
        if not color:
            color = next_color(used, str(c["name"]))
        else:
            # 非调色板颜色（用户自定义）只要不重复就保留
            if color not in used:
                used.add(color)
                continue
            color = next_color(used, str(c["name"]))
        db.update("class_label", {"color": color}, "id = ?", (int(c["id"]),))
        used.add(color)
        changed += 1
    return changed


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


def image_rel_abs(project_id: str) -> dict[str, str]:
    """项目的 rel_path -> abs_path 映射。

    新增图片目录时需要判断「这张文件是不是已经以别的 rel_path 入库」：
    同一个文件既可能在项目根下被索引，也可能通过额外来源目录再次被扫到。
    没有这份映射就会插入重复图片（标注也会被拆成两份）。
    """
    rows = db.query_all(
        "SELECT rel_path, abs_path FROM image WHERE project_id = ?", (project_id,)
    )
    return {str(r["rel_path"]): str(r["abs_path"]) for r in rows}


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


def list_project_image_ids(
    project_id: str, *, offset: int = 0, limit: int | None = None,
    tail: bool = False,
) -> list[int]:
    """按项目图片顺序（id 升序）选出一段 image_id。

    - ``tail=False``：跳过开头 ``offset`` 张后取 ``limit`` 张；
    - ``tail=True``：从末尾往前跳过 ``offset`` 张后取 ``limit`` 张
      （例如 offset=0、limit=250 = 最后 250 张）；
    - ``limit=None``：取该方向剩余的全部；结果始终按 id 升序返回。
    """
    offset = max(0, int(offset))
    if limit is not None:
        limit = max(0, int(limit))
        if limit == 0:
            return []

    if not tail:
        if limit is None:
            rows = db.query_all(
                "SELECT id FROM image WHERE project_id = ? "
                "ORDER BY id LIMIT -1 OFFSET ?",
                (project_id, offset),
            )
        else:
            rows = db.query_all(
                "SELECT id FROM image WHERE project_id = ? "
                "ORDER BY id LIMIT ? OFFSET ?",
                (project_id, limit, offset),
            )
        return [int(r["id"]) for r in rows]

    total = count_images(project_id)
    end = max(0, total - offset)
    if limit is None:
        start = 0
        take = end
    else:
        start = max(0, end - limit)
        take = end - start
    if take <= 0:
        return []
    rows = db.query_all(
        "SELECT id FROM image WHERE project_id = ? "
        "ORDER BY id LIMIT ? OFFSET ?",
        (project_id, take, start),
    )
    return [int(r["id"]) for r in rows]


def annotation_counts(image_ids: Sequence[int]) -> dict[int, int]:
    """批量统计每张图的标注数（一次 SQL，避免 N+1）。"""
    if not image_ids:
        return {}
    out: dict[int, int] = {}
    for start in range(0, len(image_ids), 500):
        chunk = list(image_ids[start:start + 500])
        marks = ",".join("?" for _ in chunk)
        rows = db.query_all(
            f"SELECT image_id, COUNT(*) AS n FROM annotation "
            f"WHERE image_id IN ({marks}) AND deleted_at IS NULL GROUP BY image_id",
            chunk,
        )
        for r in rows:
            out[int(r["image_id"])] = int(r["n"])
    return out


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


def image_coverage(project_id: str) -> dict[str, int]:
    """项目图片进度：总数 / 已处理 / 有标注。

    不能用 status 直接加总：
    - `imported`、`empty` 都是处理过的状态，旧前端只加了 auto/manual/verified；
    - 导入批次会给没有标签的图也写 `imported`，而 `empty` 图也可能有历史标注。
    所以「有标注」必须从 annotation 表按 image 去重统计。
    """
    total = count_images(project_id)
    unlabeled = int(db.query_scalar(
        "SELECT COUNT(*) FROM image WHERE project_id = ? AND status = 'unlabeled'",
        (project_id,), default=0,
    ))
    annotated = int(db.query_scalar(
        "SELECT COUNT(DISTINCT a.image_id) FROM annotation a "
        "JOIN image i ON i.id = a.image_id "
        "WHERE i.project_id = ? AND a.deleted_at IS NULL",
        (project_id,), default=0,
    ))
    return {"total": total, "processed": total - unlabeled, "annotated": annotated}


def set_image_status(image_id: int, status: str) -> None:
    db.update("image", {"status": status}, "id = ?", (image_id,))


def set_image_review_score(image_id: int, score: float) -> None:
    db.update("image", {"review_score": float(score)}, "id = ?", (image_id,))


def set_image_thumbnail(image_id: int, thumb_path: str) -> None:
    db.update("image", {"thumb_path": thumb_path}, "id = ?", (image_id,))


def set_image_thumbnails(items: Sequence[tuple[int, str]]) -> None:
    """批量写缩略图路径。

    预热每 50 张提交一次，而不是每张一个事务：数据盘是 FUSE 时，单条
    UPDATE 的连接+提交开销就能到几百毫秒，逐张写会让预热拖上十几分钟，
    还会长期占着写锁、阻塞删除/索引等前台操作。
    """
    if not items:
        return
    with db.transaction() as conn:
        conn.executemany(
            "UPDATE image SET thumb_path = ? WHERE id = ?",
            [(str(path), int(image_id)) for image_id, path in items],
        )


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


def get_annotation(annotation_id: int) -> dict[str, Any] | None:
    """按 id 取一条未删除的标注，并带上所属图片与类别信息。"""
    return db.row_to_dict(
        db.query_one(
            """
            SELECT a.*, i.project_id, i.rel_path, i.abs_path, i.width, i.height,
                   c.name AS class_name, c.name_en AS class_en
              FROM annotation a
              JOIN image i ON i.id = a.image_id
              JOIN class_label c ON c.id = a.class_id
             WHERE a.id = ? AND a.deleted_at IS NULL
            """,
            (int(annotation_id),),
        ),
        json_fields=["polygon_json"],
    )


#: list_annotations 的排序白名单。绝不能把用户/模型给的字符串直接拼进 ORDER BY。
_ANNOTATION_ORDERS = {
    "score_asc": "a.score ASC, a.id ASC",
    "score_desc": "a.score DESC, a.id ASC",
    "area_asc": "a.area ASC, a.id ASC",
    "area_desc": "a.area DESC, a.id ASC",
    "id": "a.id ASC",
}


def search_annotations(
    project_id: str,
    *,
    class_name: str = "",
    image_id: int | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
    order_by: str = "score_asc",
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """跨图片检索标注，用于「找出最低分/最大/最小的标注去复查」。

    返回 ``{total, items}``；total 是**符合筛选条件的全部条数**，
    不受 limit 影响，避免 Agent 把「返回 20 条」误读成「全项目只有 20 条」。
    """
    where = ["i.project_id = ?", "a.deleted_at IS NULL"]
    params: list[Any] = [project_id]

    cls = (class_name or "").strip()
    if cls:
        where.append("(c.name = ? OR c.name_en = ?)")
        params.extend([cls, cls])
    if image_id:
        where.append("a.image_id = ?")
        params.append(int(image_id))
    if min_score is not None:
        where.append("a.score >= ?")
        params.append(float(min_score))
    if max_score is not None:
        where.append("a.score <= ?")
        params.append(float(max_score))

    cond = " AND ".join(where)
    total_row = db.query_one(
        f"""
        SELECT COUNT(*) AS n
          FROM annotation a
          JOIN image i ON i.id = a.image_id
          JOIN class_label c ON c.id = a.class_id
         WHERE {cond}
        """,
        tuple(params),
    )
    order = _ANNOTATION_ORDERS.get(order_by, _ANNOTATION_ORDERS["score_asc"])
    rows = db.query_all(
        f"""
        SELECT a.id AS annotation_id, a.image_id, i.rel_path AS image,
               a.bbox_x1, a.bbox_y1, a.bbox_x2, a.bbox_y2,
               a.area, a.score, a.clip_score, a.mask_index, a.source, a.prompt,
               c.name AS class_name, c.name_en AS class_en
          FROM annotation a
          JOIN image i ON i.id = a.image_id
          JOIN class_label c ON c.id = a.class_id
         WHERE {cond}
         ORDER BY {order}
         LIMIT ? OFFSET ?
        """,
        tuple(params) + (max(1, min(int(limit), 200)), max(0, int(offset))),
    )
    return {
        "total": int(total_row["n"] or 0) if total_row is not None else 0,
        "items": db.rows_to_dicts(rows),
    }


def images_without_annotations(
    project_id: str,
    *,
    class_name: str = "",
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """列出项目里没有任何（该类）标注的图片——零检出图。"""
    cls = (class_name or "").strip()
    if cls:
        not_exists = (
            "NOT EXISTS (SELECT 1 FROM annotation a "
            "JOIN class_label c ON c.id = a.class_id "
            "WHERE a.image_id = i.id AND a.deleted_at IS NULL "
            "AND (c.name = ? OR c.name_en = ?))"
        )
        params: list[Any] = [project_id, cls, cls]
    else:
        not_exists = (
            "NOT EXISTS (SELECT 1 FROM annotation a "
            "WHERE a.image_id = i.id AND a.deleted_at IS NULL)"
        )
        params = [project_id]

    total_row = db.query_one(
        f"SELECT COUNT(*) AS n FROM image i WHERE i.project_id = ? AND {not_exists}",
        tuple(params),
    )
    rows = db.query_all(
        f"""
        SELECT i.id AS image_id, i.rel_path, i.width, i.height,
               i.status, i.review_score
          FROM image i
         WHERE i.project_id = ? AND {not_exists}
         ORDER BY i.id
         LIMIT ? OFFSET ?
        """,
        tuple(params) + (max(1, min(int(limit), 500)), max(0, int(offset))),
    )
    return {
        "total": int(total_row["n"] or 0) if total_row is not None else 0,
        "images": db.rows_to_dicts(rows),
    }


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
    import_id: str | None = None, external_id: str | None = None,
    external_class: str | None = None, deleted_at: float | None = None,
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
        "import_id": import_id, "external_id": external_id,
        "external_class": external_class,
        "version": 1, "deleted_at": deleted_at,
        "created_at": ts, "updated_at": ts,
    })


def update_annotation(
    annotation_id: int, *, expected_version: int | None = None,
    revision_meta: dict[str, Any] | None = None,
    **fields: Any,
) -> tuple[bool, str]:
    """更新标注。带乐观锁：expected_version 不匹配则拒绝。

    并发场景：两个标签页同时改同一张图，或人工编辑时 Agent 正在写入。
    宁可用 409 让前端提示重载，也不要静默覆盖别人的修改。

    Returns:
        (是否成功, 失败原因)
    """
    from . import annotation_history as history

    allowed = {"class_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
               "polygon_json", "mask_index", "area", "score", "clip_score",
               "source", "model", "prompt", "deleted_at",
               "import_id", "external_id", "external_class"}
    values = {k: v for k, v in fields.items() if k in allowed}
    if "polygon" in fields:
        values["polygon_json"] = json.dumps(fields["polygon"] or [], ensure_ascii=False)
    if not values:
        return False, "没有可更新的字段"

    kwargs = _revision_kwargs(
        revision_meta, operation="patch", actor="api", derive_feedback=True,
    )
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT version, image_id FROM annotation WHERE id = ?",
            (annotation_id,),
        ).fetchone()
        if row is None:
            return False, "标注不存在"
        if expected_version is not None and int(row["version"]) != int(expected_version):
            return False, f"版本冲突：期望 {expected_version}，当前 {row['version']}"

        image_id = int(row["image_id"])
        before = history.build_image_snapshot_conn(conn, image_id)
        values["version"] = int(row["version"]) + 1
        values["updated_at"] = db.now()
        sets = ", ".join(f"{k} = ?" for k in values)
        conn.execute(
            f"UPDATE annotation SET {sets} WHERE id = ?",
            [*values.values(), annotation_id],
        )
        after = history.build_image_snapshot_conn(conn, image_id)
        history.record_image_revision_conn(
            conn, image_id, before=before, after=after, **kwargs,
        )
    return True, ""


def soft_delete_annotation(
    annotation_id: int, *, revision_meta: dict[str, Any] | None = None,
) -> bool:
    """软删除（支持撤销），并记录一条删除修订。"""
    from . import annotation_history as history

    kwargs = _revision_kwargs(
        revision_meta, operation="delete", actor="api", derive_feedback=True,
    )
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT image_id, deleted_at FROM annotation WHERE id = ?",
            (annotation_id,),
        ).fetchone()
        if row is None:
            return False
        image_id = int(row["image_id"])
        before = history.build_image_snapshot_conn(conn, image_id)
        ts = db.now()
        conn.execute(
            "UPDATE annotation SET deleted_at = ?, updated_at = ? WHERE id = ?",
            (ts, ts, annotation_id),
        )
        after = history.build_image_snapshot_conn(conn, image_id)
        if row["deleted_at"] is None:
            history.record_image_revision_conn(
                conn, image_id, before=before, after=after, **kwargs,
            )
    return True


def restore_annotation(
    annotation_id: int, *, revision_meta: dict[str, Any] | None = None,
) -> bool:
    from . import annotation_history as history

    kwargs = _revision_kwargs(
        revision_meta, operation="restore", actor="api", derive_feedback=True,
    )
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT image_id, deleted_at FROM annotation WHERE id = ?",
            (annotation_id,),
        ).fetchone()
        if row is None:
            return False
        image_id = int(row["image_id"])
        before = history.build_image_snapshot_conn(conn, image_id)
        ts = db.now()
        conn.execute(
            "UPDATE annotation SET deleted_at = NULL, updated_at = ? WHERE id = ?",
            (ts, annotation_id),
        )
        after = history.build_image_snapshot_conn(conn, image_id)
        if row["deleted_at"] is not None:
            history.record_image_revision_conn(
                conn, image_id, before=before, after=after, **kwargs,
            )
    return True


def _norm_bbox(value: Sequence[float]) -> tuple[float, ...]:
    return tuple(round(float(v), 3) for v in value[:4])


def _norm_polygon(points: Sequence[Sequence[float]] | None) -> tuple:
    return tuple(
        (round(float(p[0]), 2), round(float(p[1]), 2))
        for p in (points or []) if len(p) >= 2
    )


def annotations_fingerprint(
    image_id: int,
    annotations: Sequence[dict[str, Any]] | None = None,
) -> str:
    """当前标注内容的指纹，用于乐观并发控制。

    为什么不用 annotation.version：整图替换会 soft-delete 再插入新行，新行
    version 恒为 1；用「最大 version」做乐观锁在并发写入时几乎永远相等，
    等于没有锁。指纹包含 id/几何/类别/mask 下标/分数/来源，任何一方改写都会变。

    调用方已经拿到 ``list_annotations`` 时可直接传入，避免同一次读请求
    对 annotation 表做第二遍查询。
    """
    if annotations is None:
        rows: Sequence[Any] = db.query_all(
            "SELECT id, class_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, polygon_json, "
            "mask_index, score, source FROM annotation "
            "WHERE image_id = ? AND deleted_at IS NULL ORDER BY id",
            (image_id,),
        )
    else:
        rows = annotations
    payload = []
    for r in rows:
        raw_polygon = r["polygon_json"]
        if isinstance(raw_polygon, str):
            try:
                polygon = json.loads(raw_polygon or "[]")
            except (TypeError, json.JSONDecodeError):
                polygon = []
        elif raw_polygon is None:
            polygon = []
        else:
            polygon = raw_polygon
        payload.append([
            int(r["id"]), int(r["class_id"]),
            *[round(float(r[k]), 3) for k in
              ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")],
            _norm_polygon(polygon),
            int(r["mask_index"]), round(float(r["score"]), 4),
            str(r["source"]),
        ])
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def annotations_equal(image_id: int, items: Sequence[dict[str, Any]]) -> bool:
    """提交内容与库里是否一致（忽略来源/ID，只看人真正改了什么）。

    一致时保存直接返回：不软删重建、不重写 mask、不把复核项标成已修正。
    """
    existing = list_annotations(image_id)
    if len(existing) != len(items):
        return False

    def sig_existing(a: dict[str, Any]) -> tuple:
        return (
            int(a["class_id"]),
            _norm_bbox((a["bbox_x1"], a["bbox_y1"], a["bbox_x2"], a["bbox_y2"])),
            _norm_polygon(a.get("polygon_json") or []),
            int(a.get("mask_index", -1)),
            round(float(a.get("score", 0.0)), 4),
        )

    def sig_item(it: dict[str, Any]) -> tuple:
        return (
            int(it["class_id"]),
            _norm_bbox(it.get("bbox") or ()),
            _norm_polygon(it.get("polygon") or []),
            int(it.get("mask_index", -1)),
            round(float(it.get("score", 0.0)), 4),
        )

    return sorted(sig_existing(a) for a in existing) == sorted(
        sig_item(it) for it in items
    )


def _revision_kwargs(
    revision_meta: dict[str, Any] | None, *,
    operation: str, actor: str, derive_feedback: bool,
) -> dict[str, Any]:
    meta = dict(revision_meta or {})
    return {
        "operation": str(meta.pop("operation", operation) or operation),
        "actor": str(meta.pop("actor", actor) or actor),
        "task_id": meta.pop("task_id", None) or None,
        "session_id": meta.pop("session_id", None) or None,
        "review_id": meta.pop("review_id", None),
        "change_set_id": meta.pop("change_set_id", None) or None,
        "reason_code": str(meta.pop("reason_code", "") or ""),
        "note": str(meta.pop("note", "") or ""),
        "derive_feedback": bool(meta.pop("derive_feedback", derive_feedback)),
        "feedback_items": meta.pop("feedback_items", None),
        "meta": meta,
    }


def persist_auto_annotations(
    image_id: int,
    class_ids: Sequence[int],
    items: Sequence[dict[str, Any]],
    *,
    status: str,
    revision_meta: dict[str, Any] | None = None,
) -> int:
    """在一个写事务里完成 worker 结果的「清旧 auto + 插新 + 改图状态」。

    与逐条 ``add_annotation`` 相比少了 N 次连接/提交；保留人工标注
    （``source != 'auto'``）与既有覆盖语义。调用方应持有该图
    ``locked_image`` 锁，避免与人工保存/其他 worker 结果交错。

    阶段 0：同一事务内写 `annotation_revision`（worker 自动回写默认不派生
    人工反馈，只保留可审计的前后快照与差异）。
    """
    from . import annotation_history as history

    cids = sorted({int(c) for c in class_ids})
    ts = db.now()
    kwargs = _revision_kwargs(
        revision_meta, operation="auto_annotate", actor="worker",
        derive_feedback=False,
    )
    with db.transaction(immediate=True) as conn:
        before = history.build_image_snapshot_conn(conn, image_id)
        if cids:
            marks = ",".join("?" for _ in cids)
            conn.execute(
                f"UPDATE annotation SET deleted_at = ?, updated_at = ? "
                f"WHERE image_id = ? AND class_id IN ({marks}) "
                f"AND source = 'auto' AND deleted_at IS NULL",
                [ts, ts, image_id, *cids],
            )
        for it in items:
            _insert_annotation_row(conn, image_id, it, ts)
        conn.execute(
            "UPDATE image SET status = ? WHERE id = ?", (status, image_id),
        )
        after = history.build_image_snapshot_conn(conn, image_id)
        history.record_image_revision_conn(
            conn, image_id, before=before, after=after, **kwargs,
        )
    return len(items)


def replace_annotations(
    image_id: int, items: Sequence[dict[str, Any]], *,
    revision_meta: dict[str, Any] | None = None,
) -> int:
    """整图替换：把该图现有标注软删除，再写入新的一批。

    **软删 + 全部插入 + 状态更新必须在同一个事务里完成。** 旧实现先软删、
    再逐条插入（每条一个事务），插入中途失败就会留下「旧标注已删、新标注只有
    一半」的状态，用户会直接丢标注。

    mask 压缩：交互式 SAM 辅助每点一次就会往 mask 文件里追加一批结果，
    用户不采用的那些会变成孤儿。保存时按「本次提交实际引用的 mask」重建文件，
    顺带把旧下标重映射到新下标，避免 mask 文件无限增长。mask 文件在数据库
    提交成功后才写——事务回滚时旧标注仍然指向原来的 mask 文件。
    """
    img = get_image(image_id)
    if img is None:
        # 保持旧行为：插入会因外键约束失败
        return _write_replacement(image_id, list(items), revision_meta=revision_meta)

    project_id = str(img["project_id"])
    with locked_image(project_id, image_id):
        prepared, masks = _prepare_compact_masks(project_id, image_id, items)
        n = _write_replacement(image_id, prepared, revision_meta=revision_meta)
        if masks is not None:
            write_masks(project_id, image_id, masks)
    return n


def _write_replacement(
    image_id: int, items: Sequence[dict[str, Any]], *,
    revision_meta: dict[str, Any] | None = None,
) -> int:
    """在一个写事务里完成整图替换；任何一步失败都整体回滚。"""
    from . import annotation_history as history

    ts = db.now()
    kwargs = _revision_kwargs(
        revision_meta, operation="manual_save", actor="api",
        derive_feedback=True,
    )
    with db.transaction(immediate=True) as conn:
        before = history.build_image_snapshot_conn(conn, image_id)
        conn.execute(
            "UPDATE annotation SET deleted_at = ?, updated_at = ? "
            "WHERE image_id = ? AND deleted_at IS NULL",
            (ts, ts, image_id),
        )
        for it in items:
            _insert_annotation_row(conn, image_id, it, ts)
        if items:
            # 有任何人工标注就标记为 manual
            conn.execute("UPDATE image SET status = 'manual' WHERE id = ?", (image_id,))
        after = history.build_image_snapshot_conn(conn, image_id)
        history.record_image_revision_conn(
            conn, image_id, before=before, after=after, **kwargs,
        )
    return len(items)


def _insert_annotation_row(
    conn, image_id: int, it: dict[str, Any], ts: float,
) -> None:
    """在给定事务连接里插入一条标注。"""
    x1, y1, x2, y2 = (float(v) for v in it["bbox"][:4])
    conn.execute(
        "INSERT INTO annotation (image_id, class_id, bbox_x1, bbox_y1, bbox_x2, "
        "bbox_y2, polygon_json, mask_index, area, score, clip_score, source, "
        "model, prompt, import_id, external_id, external_class, version, "
        "created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
        (
            image_id, int(it["class_id"]), x1, y1, x2, y2,
            json.dumps(it.get("polygon") or [], ensure_ascii=False),
            int(it.get("mask_index", -1)), float(it.get("area", 0.0)),
            float(it.get("score", 0.0)), float(it.get("clip_score", 0.0)),
            str(it.get("source", "manual")), str(it.get("model", "")),
            str(it.get("prompt", "")), it.get("import_id"),
            it.get("external_id"), it.get("external_class"), ts, ts,
        ),
    )


def _prepare_compact_masks(
    project_id: str, image_id: int, items: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict] | None]:
    """计算压紧后的 mask 列表，但**不落盘**。

    返回 `(重映射后的 items, 待写入的 mask 列表)`；第二个元素为 None 表示
    这张图没有 mask 文件，不需要写。调用方应在数据库事务提交后再写文件，
    避免回滚后旧标注指向压紧后的新下标。
    """
    with locked_masks(project_id, image_id):
        masks = read_masks(project_id, image_id)
        if not masks:
            return [
                {**it, "mask_index": -1} if int(it.get("mask_index", -1)) >= 0 else it
                for it in items
            ], None

        mapping: dict[int, int] = {}
        compact: list[dict] = []
        out: list[dict[str, Any]] = []
        for it in items:
            old = int(it.get("mask_index", -1))
            if 0 <= old < len(masks):
                if old not in mapping:
                    mapping[old] = len(compact)
                    compact.append(masks[old])
                out.append({**it, "mask_index": mapping[old]})
            else:
                out.append({**it, "mask_index": -1} if old >= 0 else it)
        return out, compact


# --------------------------------------------------------------------------- #
# Mask 文件（每张图一个 JSON，一次读全该图所有 mask）
# --------------------------------------------------------------------------- #

def compact_masks_for_image(project_id: str, image_id: int) -> int:
    """按当前未删除标注重建 mask 文件，并同步更新 DB 里的 mask_index。

    只用于导入替换/删除批次后的清理。不能裸调 `_prepare_compact_masks()`：
    它只返回重映射后的 items，不负责更新数据库行。
    """
    with locked_image(project_id, image_id):
        anns = list_annotations(image_id)
        compacted, masks = _prepare_compact_masks(project_id, image_id, anns)
        if masks is not None:
            write_masks(project_id, image_id, masks)
        # 按 id 写回当前下标；即使下标没变，UPDATE 也是幂等的。
        updates = [
            (int(it["mask_index"]), int(it["id"]))
            for it in compacted if it.get("id") is not None
        ]
        if updates:
            with db.transaction() as conn:
                conn.executemany(
                    "UPDATE annotation SET mask_index = ? WHERE id = ?",
                    updates,
                )
        return len(updates)


def read_masks(project_id: str, image_id: int) -> list[dict]:
    from .storage import mask_file

    path = mask_file(project_id, image_id)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - 坏 mask 文件不应让整图标注接口 500
        logger.warning("读取 mask 文件失败 %s: %s", path, exc)
        return []


def write_masks(project_id: str, image_id: int, masks: Sequence[dict]) -> str:
    """写 mask 文件。返回路径。

    存的是**未压缩 RLE**（见 utils/rle.py 的说明）。
    先写同目录临时文件再 os.replace：避免进程在写一半时被杀，留下半个 JSON
    让整张图的标注都读不出来。
    """
    from .storage import mask_file

    path = mask_file(project_id, image_id)
    tmp = path.with_name(
        f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    )
    with locked_masks(project_id, image_id):
        tmp.write_text(
            json.dumps(list(masks), ensure_ascii=False), encoding="utf-8"
        )
        os.replace(tmp, path)
    return str(path)


# --------------------------------------------------------------------------- #
# 任务与作业
# --------------------------------------------------------------------------- #

def create_task(project_id: str, spec: dict, name: str = "",
                image_ids: Sequence[int] | None = None,
                comparison_id: str | None = None) -> dict[str, Any]:
    """建任务并把作业拆好（每张图一个 job）。"""
    tid = uuid.uuid4().hex[:12]
    ts = db.now()
    ids = list(image_ids or [])
    db.insert("task", {
        "id": tid, "project_id": project_id, "name": name,
        "spec_json": json.dumps(spec, ensure_ascii=False),
        "model_id": str(spec.get("model_id") or ""),
        "state": "pending", "total": len(ids), "created_at": ts,
        "comparison_id": comparison_id,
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
    allowed = {"state", "total", "done", "failed", "error", "started_at", "finished_at",
               "comparison_id"}
    values = {k: v for k, v in fields.items() if k in allowed}
    if "stats" in fields:
        values["stats_json"] = json.dumps(fields["stats"], ensure_ascii=False)
    if values:
        db.update("task", values, "id = ?", (task_id,))


def task_progress(task_id: str) -> dict[str, int]:
    """任务进度；视频任务统计 video_job，图片任务保持原 job 表口径。"""
    media = db.query_scalar(
        "SELECT media_type FROM task WHERE id = ?", (task_id,), default="image"
    )
    table = "video_job" if str(media or "image") == "video" else "job"
    row = db.query_one(
        f"""
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN state = 'done'   THEN 1 ELSE 0 END) AS done,
               SUM(CASE WHEN state = 'failed' THEN 1 ELSE 0 END) AS failed,
               SUM(CASE WHEN state = 'running' THEN 1 ELSE 0 END) AS running
        FROM {table} WHERE task_id = ?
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


_TIMING_STAGE_KEYS = (
    "decode_s", "load_s", "encode_s", "text_s", "grounding_s",
    "postprocess_s", "nms_s", "preprocess_s", "serialize_s",
)


def _percentile(values: Sequence[float], q: float) -> float | None:
    """最近秩百分位（q=0.5/0.9）；样本少时也不会插值出不存在的时间。"""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(round(q * len(ordered))) - 1))
    return ordered[idx]


def task_timing(task_id: str) -> dict[str, Any] | None:
    """汇总任务内已完成作业的耗时，供 benchmark / 诊断读取。

    数据来自 ``job.result_json["timings"]``（worker 回传时落库），不读 worker、
    不建新表。老任务的 timings 只有 ``total``，阶段值按 0 计并体现在
    ``stages``/``missing`` 上，不会报错。
    """
    task = get_task(task_id)
    if task is None:
        return None

    rows = db.query_all(
        "SELECT result_json FROM job WHERE task_id = ? AND state = 'done'",
        (task_id,),
    )
    totals: list[float] = []
    stages = {key: 0.0 for key in _TIMING_STAGE_KEYS}
    encode_calls = encode_hits = grounding_calls = 0
    text_calls = text_hits = 0
    decode_prefetched = 0
    decode_wait_total = serialize_wait_total = pipeline_overlap_total = 0.0
    missing = 0

    for row in rows:
        try:
            result = json.loads(row["result_json"] or "{}")
        except (TypeError, ValueError):
            missing += 1
            continue
        timings = result.get("timings") or {}
        total = timings.get("total")
        if total is None:
            missing += 1
            continue
        totals.append(float(total))
        job_stages = timings.get("stages") or {}
        if job_stages:
            # 新格式：worker 已在 job 顶层把各类别阶段耗时求和
            for key, value in job_stages.items():
                if key in stages and key not in ("decode_s", "serialize_s"):
                    stages[key] += float(value or 0.0)
            for key in ("decode_s", "serialize_s"):
                stages[key] += float(timings.get(key, 0.0) or 0.0)
        else:
            # 旧格式：阶段值只存在 classes.<name> 里，逐类累加
            for item in (timings.get("classes") or {}).values():
                item = item or {}
                for key in _TIMING_STAGE_KEYS[1:]:
                    if key not in ("decode_s", "serialize_s"):
                        stages[key] += float(item.get(key, 0.0) or 0.0)
                stages["serialize_s"] += float(item.get("serialize_s", 0.0) or 0.0)
            stages["decode_s"] += float(timings.get("decode_s", 0.0) or 0.0)
        encode_calls += int(timings.get("encode_calls") or 0)
        encode_hits += int(timings.get("encode_hits") or 0)
        text_calls += int(timings.get("text_calls") or 0)
        text_hits += int(timings.get("text_hits") or 0)
        grounding_calls += int(timings.get("grounding_calls") or 0)
        if timings.get("decode_prefetched"):
            decode_prefetched += 1
        decode_wait_total += float(timings.get("decode_wait_s") or 0.0)
        serialize_wait_total += float(timings.get("serialize_wait_s") or 0.0)
        pipeline_overlap_total += float(timings.get("pipeline_overlap_s") or 0.0)

    images = len(totals)
    total_images = int(task.get("total") or 0) or images
    wall_s = None
    if task.get("started_at") and task.get("finished_at"):
        wall_s = round(
            float(task["finished_at"]) - float(task["started_at"]), 4,
        )

    stage_values = {key: round(value, 4) for key, value in stages.items()}
    engine_s = round(sum(totals), 4) if totals else None
    # decode 在 timings.total 之外，占比分母用「引擎 + 解码」，避免各阶段加起来 >100%
    measured_s = (
        engine_s + stage_values.get("decode_s", 0.0)
        if engine_s is not None else None
    )
    stage_share: dict[str, float] = {}
    if measured_s:
        for key, value in stage_values.items():
            stage_share[key] = round(value / measured_s, 4)
        residual = measured_s - sum(stage_values.values())
        if residual > 0:
            stage_share["other_s"] = round(residual / measured_s, 4)

    engine_per_image = (
        round(engine_s / images, 4) if engine_s is not None and images else None
    )
    wall_per_image = (
        round(wall_s / total_images, 4)
        if wall_s is not None and total_images else None
    )
    overhead_per_image = None
    if wall_per_image is not None and engine_per_image is not None:
        decode_per_image = (
            stage_values.get("decode_s", 0.0) / images if images else 0.0
        )
        overhead_per_image = round(
            max(0.0, wall_per_image - engine_per_image - decode_per_image), 4,
        )

    return {
        "images": images,
        "missing": missing,
        "engine_s": engine_s,
        "engine_per_image_s": engine_per_image,
        "p50_s": _percentile(totals, 0.5),
        "p90_s": _percentile(totals, 0.9),
        "wall_s": wall_s,
        "wall_per_image_s": wall_per_image,
        "overhead_per_image_s": overhead_per_image,
        "stages": stage_values,
        "stage_share": stage_share,
        "encode_cache_hit_rate": (
            round(encode_hits / encode_calls, 4) if encode_calls else None
        ),
        "text_cache_hit_rate": (
            round(text_hits / text_calls, 4) if text_calls else None
        ),
        "grounding_calls_per_image": (
            round(grounding_calls / images, 4) if images else None
        ),
        "decode_prefetched_rate": (
            round(decode_prefetched / images, 4) if images else None
        ),
        "decode_wait_s": round(decode_wait_total, 4),
        "serialize_wait_s": round(serialize_wait_total, 4),
        "serialize_wait_per_image_s": (
            round(serialize_wait_total / images, 4) if images else None
        ),
        "pipeline_overlap_s": round(pipeline_overlap_total, 4),
        "pipeline_overlap_per_image_s": (
            round(pipeline_overlap_total / images, 4) if images else None
        ),
    }


def task_result_stats(task_id: str) -> dict[str, Any]:
    """任务完成后的结果统计，供 Agent 汇报与前端结果卡片使用。

    `written` 是 worker 回传时 `/internal/result` 写进 `job.result_json` 的
    「这张图实际写入了多少条标注」——比事后 join annotation 更准确：
    图片上可能还留着上一次任务的标注。
    """
    row = db.query_one(
        """
        SELECT COUNT(*) AS images_done,
               COALESCE(SUM(CASE WHEN COALESCE(json_extract(result_json, '$.written'), 0) > 0
                                 THEN 1 ELSE 0 END), 0) AS images_with_detections,
               COALESCE(SUM(CASE WHEN COALESCE(json_extract(result_json, '$.written'), 0) = 0
                                 THEN 1 ELSE 0 END), 0) AS images_empty,
               COALESCE(SUM(COALESCE(json_extract(result_json, '$.written'), 0)), 0) AS detections
          FROM job
         WHERE task_id = ? AND state = 'done'
        """,
        (task_id,),
    )

    review_pending = int(db.query_scalar(
        "SELECT COUNT(*) FROM review_item WHERE task_id = ? AND state = 'pending'",
        (task_id,), default=0,
    ))

    # 抽查几张检出最多的图给前端做缩略图；顺带让 Agent 知道结果长什么样
    samples = db.query_all(
        """
        SELECT j.image_id, i.rel_path, i.width, i.height,
               COALESCE(json_extract(j.result_json, '$.written'), 0) AS written
          FROM job j JOIN image i ON i.id = j.image_id
         WHERE j.task_id = ? AND j.state = 'done'
               AND COALESCE(json_extract(j.result_json, '$.written'), 0) > 0
         ORDER BY written DESC, j.id
         LIMIT 8
        """,
        (task_id,),
    )

    # 人工改过多少：用户手动调整后，Agent 可以据此比较自动结果与人工结果
    sources = db.query_all(
        """
        SELECT a.source, COUNT(*) AS n
          FROM annotation a
          JOIN job j ON j.image_id = a.image_id
         WHERE j.task_id = ? AND a.deleted_at IS NULL
         GROUP BY a.source
        """,
        (task_id,),
    )

    return {
        "images_done": int(row["images_done"] or 0) if row else 0,
        "images_with_detections": int(row["images_with_detections"] or 0) if row else 0,
        "images_empty": int(row["images_empty"] or 0) if row else 0,
        "detections": int(row["detections"] or 0) if row else 0,
        "review_pending": review_pending,
        "source_counts": {str(r["source"]): int(r["n"]) for r in sources},
        "sample": [dict(r) for r in samples],
    }


def claim_job(worker_id: str, lease_seconds: int = 900,
              max_attempts: int = 0) -> dict[str, Any] | None:
    """认领一个待处理的作业（worker 主动拉取）。

    用 `UPDATE ... RETURNING` 在一条语句里完成「挑一个 + 标记为 running」，
    避免两个 worker 抢到同一个 job。同时把租约过期的 running job 回收，
    这样 worker 崩溃后任务不会永久卡住。

    ``max_attempts`` 是同一个 job 被认领的次数上限（<=0 表示不限制）。
    毒任务（一张图稳定让 worker 崩溃）以前会被无限重派：worker 一崩、
    租约过期、又认领，任务永远跑不完。达到上限后直接标 failed，
    由任务状态机收尾，用户可以在任务详情里点「重试」显式重跑。
    """
    ts = db.now()
    max_attempts = int(max_attempts or 0)
    failed_task_ids: set[str] = set()
    with db.transaction() as conn:
        if max_attempts > 0:
            # 达到上限且已掉线的作业：停止重派
            error = f"超过最大尝试次数（{max_attempts}），已停止重派"
            rows = conn.execute(
                "UPDATE job SET state = 'failed', error = ?, lease_until = NULL, "
                "updated_at = ? "
                "WHERE state = 'running' AND lease_until IS NOT NULL "
                "AND lease_until < ? AND attempts >= ? "
                "RETURNING task_id",
                (error, ts, ts, max_attempts),
            ).fetchall()
            failed_task_ids.update(str(r["task_id"]) for r in rows)

            # 上限调小后可能留下「排队但 attempts 已超限」的作业，一并收掉，
            # 否则它们永远不会被认领，任务也永远不结束。
            rows = conn.execute(
                "UPDATE job SET state = 'failed', error = ?, updated_at = ? "
                "WHERE state = 'queued' AND attempts >= ? "
                "RETURNING task_id",
                (error, ts, max_attempts),
            ).fetchall()
            failed_task_ids.update(str(r["task_id"]) for r in rows)

            # 未达上限的过期作业照常回收
            conn.execute(
                "UPDATE job SET state = 'queued', worker_id = '', updated_at = ? "
                "WHERE state = 'running' AND lease_until IS NOT NULL AND lease_until < ? "
                "AND attempts < ?",
                (ts, ts, max_attempts),
            )
        else:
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
                    AND (? <= 0 OR j.attempts < ?)
                  -- 先按 model_id 分组，尽量减少 worker 的权重切换；同组内
                  -- 再按图片优先，让后一个 job 命中前一个 job 的 backbone 编码。
                  -- 旧路径/仅基座时 model_id 相同，顺序与原来一致。
                  ORDER BY t.model_id, j.image_id, j.id
                  LIMIT 1
             )
            RETURNING id, task_id, image_id, payload_json, attempts
            """,
            (worker_id, ts + lease_seconds, ts, max_attempts, max_attempts),
        ).fetchone()

    # 有作业因超过尝试次数被标记失败时，顺手推进任务状态，避免任务一直
    # 显示 running（前端轮询会再触发，但这里主动收尾更及时）。
    for task_id in failed_task_ids:
        try:
            from .tasks import maybe_finish

            maybe_finish(task_id)
        except Exception:  # noqa: BLE001 - 收尾失败不影响认领其他作业
            logger.exception("尝试次数超限后收尾任务失败 task=%s", task_id)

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


def release_job(job_id: int, worker_id: str = "") -> bool:
    """把尚未开始执行的预认领 job 退回队列（claim-ahead 取消/优雅停止用）。

    只允许退回 ``running`` 且属于该 worker 的作业；attempts 减回 1，避免
    预认领被算作一次失败尝试。重复调用/状态不符直接返回 False。
    """
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT state, worker_id FROM job WHERE id = ?", (int(job_id),),
        ).fetchone()
        if row is None or row["state"] != "running":
            return False
        if worker_id and row["worker_id"] and row["worker_id"] != worker_id:
            return False
        cur = conn.execute(
            "UPDATE job SET state = 'queued', worker_id = '', lease_until = NULL, "
            "attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END, "
            "updated_at = ? WHERE id = ? AND state = 'running'",
            (db.now(), int(job_id)),
        )
        return cur.rowcount > 0


def complete_job(job_id: int, result: dict, state: str = "done", error: str = "") -> None:
    db.update("job", {
        "state": state, "result_json": json.dumps(result, ensure_ascii=False),
        "error": error, "lease_until": None, "updated_at": db.now(),
    }, "id = ?", (job_id,))


def complete_job_and_advance(
    job_id: int, task_id: str, result: dict, state: str = "done", error: str = "",
) -> dict[str, Any]:
    """同一个事务里完成 job 并推进 task 进度/收尾。

    返回 ``{"progress": {...}, "finished": bool, "task_state": str}``。
    事件、VLM 复核、对比同步等副作用由调用方在事务提交后做，避免长事务里
    跑其它服务逻辑。
    """
    ts = db.now()
    payload = json.dumps(result, ensure_ascii=False)
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE job SET state = ?, result_json = ?, error = ?, "
            "lease_until = NULL, updated_at = ? WHERE id = ?",
            (state, payload, error, ts, int(job_id)),
        )
        row = conn.execute(
            "SELECT COUNT(*) AS total, "
            "SUM(CASE WHEN state = 'done' THEN 1 ELSE 0 END) AS done, "
            "SUM(CASE WHEN state = 'failed' THEN 1 ELSE 0 END) AS failed, "
            "SUM(CASE WHEN state = 'running' THEN 1 ELSE 0 END) AS running "
            "FROM job WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        progress = {
            "total": int((row["total"] if row else 0) or 0),
            "done": int((row["done"] if row else 0) or 0),
            "failed": int((row["failed"] if row else 0) or 0),
            "running": int((row["running"] if row else 0) or 0),
        }
        task_row = conn.execute(
            "SELECT state FROM task WHERE id = ?", (task_id,),
        ).fetchone()
        task_state = str(task_row["state"]) if task_row else ""
        finished = bool(
            task_state in ("pending", "running")
            and progress["total"]
            and progress["done"] + progress["failed"] >= progress["total"]
        )
        if finished:
            new_state = "done" if progress["failed"] == 0 else "partial"
            err_msg = ""
            if progress["failed"]:
                erow = conn.execute(
                    "SELECT error FROM job WHERE task_id = ? AND state = 'failed' "
                    "AND error != '' ORDER BY id LIMIT 1",
                    (task_id,),
                ).fetchone()
                first = str((erow["error"] if erow else "") or "").strip()
                err_msg = f"{progress['failed']} 个作业失败" + (
                    f"：{first[:300]}" if first else ""
                )
            conn.execute(
                "UPDATE task SET done = ?, failed = ?, state = ?, finished_at = ?, "
                "error = ? WHERE id = ?",
                (progress["done"], progress["failed"], new_state, ts, err_msg, task_id),
            )
            task_state = new_state
        elif task_row is not None:
            conn.execute(
                "UPDATE task SET done = ?, failed = ? WHERE id = ?",
                (progress["done"], progress["failed"], task_id),
            )
    if finished:
        try:
            from . import annotation_history

            annotation_history.sync_strategy_trial(task_id)
        except Exception:  # noqa: BLE001 - 账本同步不阻塞任务收尾
            logger.exception("同步策略账本失败 task=%s", task_id)
    return {
        "progress": progress,
        "finished": finished,
        "task_state": task_state,
    }


def jobs_for_task(task_id: str, state: str | None = None) -> list[dict[str, Any]]:
    if state:
        rows = db.query_all(
            "SELECT * FROM job WHERE task_id = ? AND state = ? ORDER BY id",
            (task_id, state),
        )
    else:
        rows = db.query_all("SELECT * FROM job WHERE task_id = ? ORDER BY id", (task_id,))
    return db.rows_to_dicts(rows, json_fields=["result_json", "payload_json"])


def list_task_images(task_id: str, *, cursor: int = 0, limit: int = 300) -> list[dict[str, Any]]:
    """任务批次的图片列表（按 image id 游标分页）。

    前端“查看并手动调整”需要能在左侧网格里浏览这一批图的全部结果，
    而不是只跳到结果卡片里的第一张。
    """
    rows = db.query_all(
        """
        SELECT i.*
          FROM job j JOIN image i ON i.id = j.image_id
         WHERE j.task_id = ? AND i.id > ?
         ORDER BY i.id
         LIMIT ?
        """,
        (task_id, int(cursor), int(limit)),
    )
    return db.rows_to_dicts(rows)


def count_task_images(task_id: str) -> int:
    return int(db.query_scalar(
        "SELECT COUNT(*) FROM job WHERE task_id = ?", (task_id,), default=0,
    ))


def discard_task_results(
    task_id: str, *, revision_meta: dict[str, Any] | None = None,
) -> dict[str, int]:
    """丢弃一个任务的自动标注（保留人工修改）。

    用于「换方案重试」时用户明确选择不保留这批结果。只软删除 source='auto'
    的标注；manual/edited 是人手动改过的，不能被这次丢弃带走。
    """
    from . import annotation_history as history

    rows = db.query_all("SELECT image_id FROM job WHERE task_id = ?", (task_id,))
    image_ids = sorted({int(r["image_id"]) for r in rows})
    if not image_ids:
        return {"annotations": 0, "images": 0, "review_items": 0}

    ts = db.now()
    removed = 0
    kw = _revision_kwargs(
        revision_meta, operation="discard_task", actor="api",
        derive_feedback=False,
    )
    kw["task_id"] = kw.get("task_id") or task_id
    rev_meta = kw.pop("meta", {}) or {}
    rev_meta.setdefault("discarded_task_id", task_id)
    kw["meta"] = rev_meta
    for start in range(0, len(image_ids), 200):
        chunk = image_ids[start:start + 200]
        marks = ",".join("?" for _ in chunk)
        with db.transaction(immediate=True) as conn:
            affected_rows = conn.execute(
                f"SELECT DISTINCT image_id FROM annotation WHERE image_id IN ({marks}) "
                f"AND source = 'auto' AND deleted_at IS NULL",
                chunk,
            ).fetchall()
            affected = sorted({int(r["image_id"]) for r in affected_rows})
            before_map = {
                iid: history.build_image_snapshot_conn(conn, iid) for iid in affected
            }
            cur = conn.execute(
                f"UPDATE annotation SET deleted_at = ?, updated_at = ? "
                f"WHERE image_id IN ({marks}) AND source = 'auto' AND deleted_at IS NULL",
                [ts, ts, *chunk],
            )
            removed += cur.rowcount
            for iid in affected:
                after = history.build_image_snapshot_conn(conn, iid)
                history.record_image_revision_conn(
                    conn, iid, before=before_map[iid], after=after, **kw,
                )

    # 图片状态、复核项同步：没有剩余标注就回到未标注；待复核项一并忽略。
    # 用一条 UPDATE + EXISTS 完成，避免几万张图时逐张开关事务。
    for start in range(0, len(image_ids), 500):
        chunk = image_ids[start:start + 500]
        marks = ",".join("?" for _ in chunk)
        with db.transaction() as conn:
            conn.execute(
                f"""
                UPDATE image
                   SET status = CASE WHEN EXISTS (
                         SELECT 1 FROM annotation a
                          WHERE a.image_id = image.id AND a.deleted_at IS NULL
                       ) THEN 'manual' ELSE 'unlabeled' END,
                       review_score = 0.0
                 WHERE id IN ({marks})
                """,
                chunk,
            )
    with db.transaction() as conn:
        cur = conn.execute(
            "UPDATE review_item SET state = 'ignored', resolved_at = ? "
            "WHERE task_id = ? AND state = 'pending'",
            (ts, task_id),
        )
        review_items = cur.rowcount

    return {"annotations": removed, "images": len(image_ids), "review_items": review_items}


def reset_failed_jobs(task_id: str) -> int:
    """把失败作业重置为待处理，用于重跑。

    同时把 attempts 清零：不重置的话，因「超过最大尝试次数」失败的作业
    一放回队列就会被立刻判定超限，用户点重试等于没点。
    """
    with db.transaction() as conn:
        cur = conn.execute(
            "UPDATE job SET state = 'queued', error = '', attempts = 0, "
            "worker_id = '', lease_until = NULL, updated_at = ? "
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
                       score: float, signals: dict, *,
                       reopen: bool = True) -> int:
    """新建或更新一张图的复核项。

    ``reopen=False`` 用于任务跑完后的补分：只更新仍待处理的项，
    已 accepted/fixed/ignored 的项保持原状。
    """
    existing = db.query_one(
        "SELECT id, state FROM review_item WHERE image_id = ? AND task_id IS ?",
        (image_id, task_id),
    )
    payload = json.dumps(signals, ensure_ascii=False)
    if existing:
        if not reopen and existing["state"] != "pending":
            return int(existing["id"])
        values = {
            "reason": reason, "score": float(score), "signals_json": payload,
        }
        if reopen:
            values["state"] = "pending"
        db.update("review_item", values, "id = ?", (existing["id"],))
        return int(existing["id"])
    return db.insert("review_item", {
        "image_id": image_id, "task_id": task_id, "reason": reason,
        "score": float(score), "signals_json": payload,
        "state": "pending", "created_at": db.now(),
    })


def upsert_vision_review(image_id: int, reason: str, score: float,
                         signals: dict) -> dict[str, Any]:
    """把 Agent 的视觉复核结论挂到该图**现有**的待复核项上。

    同一张图可能已经有「零检出」「低置信」等复核项（task_id 非空）。
    再插一条会让界面出现两条重复项，所以优先更新最近一条 pending；
    没有才新建（task_id=None）。

    返回 ``{"review_id", "created"}``：调用方据此如实告诉 Agent 是新建还是
    更新了已有条目——否则模型会看到 id 没变/变小，误判成「重复入队」。
    """
    existing = db.query_one(
        "SELECT id FROM review_item WHERE image_id = ? AND state = 'pending' "
        "AND COALESCE(json_extract(signals_json, '$.kind'), '') != 'comparison' "
        "ORDER BY id DESC LIMIT 1",
        (int(image_id),),
    )
    payload = json.dumps(signals, ensure_ascii=False)
    if existing is not None:
        db.update("review_item", {
            "reason": reason, "score": float(score), "signals_json": payload,
        }, "id = ?", (existing["id"],))
        return {"review_id": int(existing["id"]), "created": False}
    rid = db.insert("review_item", {
        "image_id": int(image_id), "task_id": None, "reason": reason,
        "score": float(score), "signals_json": payload,
        "state": "pending", "created_at": db.now(),
    })
    return {"review_id": int(rid), "created": True}


def list_review_items(project_id: str, *, state: str = "pending",
                      limit: int = 200,
                      task_id: str | None = None) -> list[dict[str, Any]]:
    sql = """
        SELECT r.*, i.rel_path, i.abs_path, i.width, i.height, i.thumb_path
          FROM review_item r
          JOIN image i ON i.id = r.image_id
         WHERE i.project_id = ? AND r.state = ?
    """
    params: list[Any] = [project_id, state]
    if task_id:
        sql += " AND r.task_id = ?"
        params.append(task_id)
    sql += " ORDER BY r.score DESC, r.id LIMIT ?"
    params.append(int(limit))
    rows = db.query_all(sql, params)
    return db.rows_to_dicts(rows, json_fields=["signals_json"])


def get_review_item(review_id: int) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM review_item WHERE id = ?", (review_id,)),
        json_fields=["signals_json"],
    )


def get_review_item_for(image_id: int, task_id: str | None) -> dict[str, Any] | None:
    """按图片+任务取复核项（不区分状态）。VLM 复核合并信号时用。"""
    return db.row_to_dict(
        db.query_one(
            "SELECT * FROM review_item WHERE image_id = ? AND task_id IS ?",
            (int(image_id), task_id),
        ),
        json_fields=["signals_json"],
    )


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
        "image_id = ? AND state = 'pending' "
        "AND COALESCE(json_extract(signals_json, '$.kind'), '') != 'comparison'",
        (image_id,),
    )


def resolve_review_for_task(image_id: int, task_id: str, state: str) -> int:
    """收尾某张图属于某个任务的复核项（对比任务用）。"""
    return db.update(
        "review_item",
        {"state": state, "resolved_at": db.now()},
        "image_id = ? AND task_id = ? AND state = 'pending'",
        (int(image_id), task_id),
    )


def resolve_review_items_for_task(task_id: str, state: str = "accepted") -> int:
    """收尾某个任务下所有仍未处理的复核项。

    对比收尾时用：逐图处理已按 changed/accepted 写好，这里只兜底清理
    没有对应差异图、但仍挂在任务上的 pending 项。
    """
    return db.update(
        "review_item",
        {"state": state, "resolved_at": db.now()},
        "task_id = ? AND state = 'pending'",
        (task_id,),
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

def create_session(project_id: str | None = None, title: str = "",
                   mode: str = "manual") -> dict[str, Any]:
    sid = uuid.uuid4().hex[:12]
    ts = db.now()
    mode = "auto" if str(mode or "").strip().lower() == "auto" else "manual"
    db.insert("agent_session", {
        "id": sid, "project_id": project_id, "title": title,
        "state": "active", "mode": mode, "spec_json": "{}",
        "created_at": ts, "updated_at": ts,
    })
    return get_session(sid)  # type: ignore[return-value]


def get_session(session_id: str) -> dict[str, Any] | None:
    return db.row_to_dict(
        db.query_one("SELECT * FROM agent_session WHERE id = ?", (session_id,)),
        json_fields=["spec_json", "pending_json", "auto_wait_json"],
    )


def update_session(session_id: str, **fields: Any) -> None:
    allowed = {"state", "title", "task_id", "mode", "spec_json",
               "pending_json", "auto_wait_json"}
    values: dict[str, Any] = {}
    for k, v in fields.items():
        if k not in allowed:
            continue
        values[k] = json.dumps(v, ensure_ascii=False) if k.endswith("_json") else v
    # 允许直接传 spec / pending / auto_wait
    if "spec" in fields:
        values["spec_json"] = json.dumps(fields["spec"], ensure_ascii=False)
    if "pending" in fields:
        values["pending_json"] = (
            None if fields["pending"] is None
            else json.dumps(fields["pending"], ensure_ascii=False)
        )
    if "auto_wait" in fields:
        values["auto_wait_json"] = (
            None if fields["auto_wait"] is None
            else json.dumps(fields["auto_wait"], ensure_ascii=False)
        )
    if values:
        values["updated_at"] = db.now()
        db.update("agent_session", values, "id = ?", (session_id,))


def list_sessions_by_state(states: Sequence[str], *,
                           mode: str | None = None) -> list[dict[str, Any]]:
    """按状态列出会话（后台自动续跑器用）。"""
    states = [str(s) for s in states if s]
    if not states:
        return []
    marks = ",".join("?" for _ in states)
    sql = f"SELECT * FROM agent_session WHERE state IN ({marks})"
    params: list[Any] = list(states)
    if mode:
        sql += " AND mode = ?"
        params.append(mode)
    sql += " ORDER BY updated_at ASC, id ASC"
    rows = db.query_all(sql, params)
    return db.rows_to_dicts(
        rows, json_fields=["spec_json", "pending_json", "auto_wait_json"],
    )


def claim_pending(session_id: str) -> dict[str, Any] | None:
    """原子地取走会话里待确认的卡片。

    确认请求可能因为超时被重试、也可能被并发提交。以前是「先读 pending，
    干活，最后才清 pending」，两个请求会同时看到同一张卡片、各执行一次
    （建任务就会变成两个任务）。这里在同一个 IMMEDIATE 事务里完成
    「检查 + 读 + 清空」，只有第一个请求能拿到内容。

    Returns:
        被取走的 pending；会话不在 awaiting_confirm（或已被别人取走）时返回 None。
    """
    # SQLite 的 RETURNING 返回的是 UPDATE 之后的行，先清空再 RETURNING 只能
    # 拿到 NULL。用 IMMEDIATE 事务把「读 pending → 置为已处理」串行化：
    # 并发的第二个请求会等第一个提交，然后因为 state 已变而读不到。
    with db.transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT pending_json FROM agent_session "
            "WHERE id = ? AND state = 'awaiting_confirm'",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE agent_session SET state = 'active', pending_json = NULL, "
            "updated_at = ? WHERE id = ?",
            (db.now(), session_id),
        )
    raw = row["pending_json"]
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("会话 %s 的 pending_json 不是合法 JSON", session_id)
        return {}
    return payload if isinstance(payload, dict) else {}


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
    """最近 ``limit`` 条消息，按时间正序返回。

    注意是「最近」不是「最早」：早期写成 ``ORDER BY id LIMIT``，长会话
    超过 200 条后反而丢掉最新消息，模型完全看不到当前问题。
    """
    rows = db.query_all(
        "SELECT * FROM agent_message WHERE session_id = ? ORDER BY id DESC LIMIT ?",
        (session_id, limit),
    )
    return list(reversed(db.rows_to_dicts(rows, json_fields=["tool_calls_json"])))


def list_messages_after(session_id: str, after_id: int = 0,
                        limit: int = 500) -> list[dict[str, Any]]:
    """id > after_id 的消息，按时间正序（摘要器用）。"""
    rows = db.query_all(
        "SELECT * FROM agent_message WHERE session_id = ? AND id > ? "
        "ORDER BY id LIMIT ?",
        (session_id, after_id, limit),
    )
    return db.rows_to_dicts(rows, json_fields=["tool_calls_json"])


def list_recent_messages_after(session_id: str, after_id: int = 0,
                               limit: int = 200) -> list[dict[str, Any]]:
    """id > after_id 的**最近** N 条，按时间正序（Agent 组装提示词用）。"""
    rows = db.query_all(
        "SELECT * FROM agent_message WHERE session_id = ? AND id > ? "
        "ORDER BY id DESC LIMIT ?",
        (session_id, after_id, limit),
    )
    return list(reversed(db.rows_to_dicts(rows, json_fields=["tool_calls_json"])))


def count_messages_after(session_id: str, after_id: int = 0) -> int:
    return int(db.query_scalar(
        "SELECT COUNT(*) FROM agent_message WHERE session_id = ? AND id > ?",
        (session_id, after_id), default=0,
    ))


def message_chars_after(session_id: str, after_id: int = 0) -> int:
    """未摘要消息的字符总数（SQL 聚合，不把大工具 JSON 读进内存）。"""
    return int(db.query_scalar(
        "SELECT COALESCE(SUM(LENGTH(content) + LENGTH(tool_calls_json)), 0) "
        "FROM agent_message WHERE session_id = ? AND id > ?",
        (session_id, after_id), default=0,
    ))


def update_session_summary(session_id: str, text: str, upto_id: int) -> None:
    """保存滚动摘要。不更新 updated_at——摘要不是用户活动。"""
    db.update(
        "agent_session",
        {"summary_text": text, "summary_upto_id": int(upto_id),
         "summary_updated_at": db.now()},
        "id = ?",
        (session_id,),
    )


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
    return db.rows_to_dicts(rows, json_fields=["spec_json", "pending_json", "auto_wait_json"])
