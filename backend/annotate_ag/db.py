"""SQLite 数据层。

关于选型的一点偏离：方案里写的是「SQLAlchemy ORM」，实际用标准库 `sqlite3` +
显式 SQL 实现。理由：
  1. 依赖更少（少一个会随版本变化的库），部署更简单；
  2. 任务队列的认领查询（`UPDATE ... WHERE state='queued' ... RETURNING`）用显式 SQL
     表达最清楚，ORM 反而要绕；
  3. 表结构固定且不复杂（11 张表），不需要 ORM 的关系映射能力。

并发策略：每次操作开一个短连接（SQLite 本地连接开销是微秒级），
开启 WAL 后读写可并发，彻底回避 sqlite3 对象的线程安全问题。
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .config import get_config

SCHEMA_VERSION = 1

# --------------------------------------------------------------------------- #
# 表结构
# --------------------------------------------------------------------------- #

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- 项目：一个项目对应一个图片根目录 + 一套类别
CREATE TABLE IF NOT EXISTS project (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    root_dir      TEXT NOT NULL,           -- 图片根目录（绝对路径）
    description   TEXT DEFAULT '',
    settings_json TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);

-- 类别：中文显示名 + 英文提示名 + 同义词（用于归一「船/ship/vessel/boat」）
CREATE TABLE IF NOT EXISTS class_label (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    name          TEXT NOT NULL,           -- 显示名 / 导出名（可为中文）
    name_en       TEXT DEFAULT '',         -- 送给 SAM3 的英文提示词
    synonyms_json TEXT NOT NULL DEFAULT '[]',
    color         TEXT NOT NULL DEFAULT '#22d3ee',
    order_index   INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    UNIQUE (project_id, name)
);

-- 图片：width/height 存的是 EXIF 转正之后的尺寸
CREATE TABLE IF NOT EXISTS image (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    rel_path      TEXT NOT NULL,           -- 相对 root_dir
    abs_path      TEXT NOT NULL,
    width         INTEGER NOT NULL DEFAULT 0,
    height        INTEGER NOT NULL DEFAULT 0,
    sha1          TEXT DEFAULT '',         -- 内容哈希：特征缓存键 / 去重
    size_bytes    INTEGER NOT NULL DEFAULT 0,
    mtime         REAL NOT NULL DEFAULT 0,
    thumb_path    TEXT DEFAULT '',
    split         TEXT DEFAULT '',         -- train|val|test|''
    status        TEXT NOT NULL DEFAULT 'unlabeled',  -- unlabeled|auto|manual|verified|needs_review
    review_score  REAL NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    UNIQUE (project_id, rel_path)
);
CREATE INDEX IF NOT EXISTS idx_image_project_status ON image(project_id, status);
CREATE INDEX IF NOT EXISTS idx_image_project_split  ON image(project_id, split);

-- 标注：bbox + 抽稀多边形内联存（列表/导出快），mask 存 RLE 文件
CREATE TABLE IF NOT EXISTS annotation (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    class_id      INTEGER NOT NULL REFERENCES class_label(id) ON DELETE CASCADE,
    bbox_x1       REAL NOT NULL,
    bbox_y1       REAL NOT NULL,
    bbox_x2       REAL NOT NULL,
    bbox_y2       REAL NOT NULL,
    polygon_json  TEXT NOT NULL DEFAULT '[]',   -- [[x,y], ...]，抽稀到 <=200 点
    mask_index    INTEGER NOT NULL DEFAULT -1,  -- 在该图 masks/<image_id>.json 中的下标；-1 表示无 mask
    area          REAL NOT NULL DEFAULT 0,
    score         REAL NOT NULL DEFAULT 0,      -- SAM3 置信度
    clip_score    REAL NOT NULL DEFAULT 0,      -- CLIP 裁剪-类别相似度
    source        TEXT NOT NULL DEFAULT 'auto', -- auto|manual|edited
    model         TEXT DEFAULT '',              -- 产出该标注的模型
    prompt        TEXT DEFAULT '',              -- 产出该标注的提示词（便于追溯/重跑）
    version       INTEGER NOT NULL DEFAULT 1,   -- 乐观锁
    deleted_at    REAL,                         -- 软删除，支持撤销
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_annotation_image ON annotation(image_id) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_annotation_class ON annotation(class_id);

-- 任务：一次批量标注
CREATE TABLE IF NOT EXISTS task (
    id            TEXT PRIMARY KEY,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    name          TEXT DEFAULT '',
    spec_json     TEXT NOT NULL,           -- TaskSpec
    state         TEXT NOT NULL DEFAULT 'pending', -- pending|running|paused|done|failed|cancelled
    total         INTEGER NOT NULL DEFAULT 0,
    done          INTEGER NOT NULL DEFAULT 0,
    failed        INTEGER NOT NULL DEFAULT 0,
    stats_json    TEXT NOT NULL DEFAULT '{}',
    error         TEXT DEFAULT '',
    created_at    REAL NOT NULL,
    started_at    REAL,
    finished_at   REAL
);
CREATE INDEX IF NOT EXISTS idx_task_project ON task(project_id, created_at DESC);

-- 作业：任务拆成的单图工作单元，供 worker 认领
CREATE TABLE IF NOT EXISTS job (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       TEXT NOT NULL REFERENCES task(id) ON DELETE CASCADE,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    state         TEXT NOT NULL DEFAULT 'queued', -- queued|running|done|failed
    worker_id     TEXT DEFAULT '',
    attempts      INTEGER NOT NULL DEFAULT 0,
    lease_until   REAL,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    result_json   TEXT NOT NULL DEFAULT '{}',
    error         TEXT DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    UNIQUE (task_id, image_id)
);
CREATE INDEX IF NOT EXISTS idx_job_claim ON job(state, lease_until, id);
CREATE INDEX IF NOT EXISTS idx_job_task  ON job(task_id, state);

-- 复核项：为什么这张图需要人看一眼，以及各信号明细
CREATE TABLE IF NOT EXISTS review_item (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    task_id       TEXT REFERENCES task(id) ON DELETE SET NULL,
    reason        TEXT NOT NULL DEFAULT '',
    score         REAL NOT NULL DEFAULT 0,
    signals_json  TEXT NOT NULL DEFAULT '{}',  -- {"low_conf":2,"clip_low":1,...}
    state         TEXT NOT NULL DEFAULT 'pending', -- pending|accepted|fixed|ignored
    created_at    REAL NOT NULL,
    resolved_at   REAL,
    UNIQUE (image_id, task_id)
);
CREATE INDEX IF NOT EXISTS idx_review_pending ON review_item(state, score DESC);

-- Agent 会话：awaiting_confirm 是「人工确认卡片」挂起的那个状态
CREATE TABLE IF NOT EXISTS agent_session (
    id                TEXT PRIMARY KEY,
    project_id        TEXT REFERENCES project(id) ON DELETE CASCADE,
    task_id           TEXT REFERENCES task(id) ON DELETE SET NULL,
    title             TEXT DEFAULT '',
    state             TEXT NOT NULL DEFAULT 'active', -- active|awaiting_confirm|done|failed
    spec_json         TEXT NOT NULL DEFAULT '{}',
    pending_json      TEXT,                -- 挂起的确认请求（含拼图 URL / 指标）
    created_at        REAL NOT NULL,
    updated_at        REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_message (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL REFERENCES agent_session(id) ON DELETE CASCADE,
    role          TEXT NOT NULL,           -- user|assistant|tool|system
    content       TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    tool_call_id  TEXT DEFAULT '',
    name          TEXT DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_session ON agent_message(session_id, id);

-- 事件流：前端 WebSocket 断线后可重放进度
CREATE TABLE IF NOT EXISTS event (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       TEXT,
    session_id    TEXT,
    kind          TEXT NOT NULL,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_event_task ON event(task_id, id);
CREATE INDEX IF NOT EXISTS idx_event_session ON event(session_id, id);

-- 已消费的图片特征缓存登记（跨进程重启后可判断磁盘上是否已有特征）
CREATE TABLE IF NOT EXISTS feature_cache (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    sha1          TEXT NOT NULL,
    resolution    INTEGER NOT NULL,
    path          TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    UNIQUE (sha1, resolution)
);
"""


# --------------------------------------------------------------------------- #
# 连接管理
# --------------------------------------------------------------------------- #

def _db_file() -> Path:
    return get_config().db_path


@contextlib.contextmanager
def connect(readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """开一个短连接。WAL 模式下并发读写是安全的。

    不启用 `check_same_thread=False`：每个连接只在创建它的线程里用，
    因为我们每次都是现开现关。
    """
    path = _db_file()
    uri = f"file:{path}?mode=ro" if readonly else f"file:{path}"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        if not readonly:
            # WAL 是持久属性，但每次连接设一遍无害且能覆盖新库
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """写事务：正常提交，异常回滚。"""
    with connect() as conn:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def init_db() -> None:
    """建表（幂等）。"""
    with transaction() as conn:
        conn.executescript(SCHEMA)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


# --------------------------------------------------------------------------- #
# 便捷查询
# --------------------------------------------------------------------------- #

def query_all(sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
    with connect(readonly=True) as conn:
        return list(conn.execute(sql, tuple(params)))


def query_one(sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
    with connect(readonly=True) as conn:
        return conn.execute(sql, tuple(params)).fetchone()


def query_scalar(sql: str, params: Iterable[Any] = (), default: Any = None) -> Any:
    row = query_one(sql, params)
    if row is None:
        return default
    return row[0]


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    """执行写语句，返回 lastrowid。"""
    with transaction() as conn:
        cur = conn.execute(sql, tuple(params))
        return cur.lastrowid or 0


def executemany(sql: str, seq: Iterable[Iterable[Any]]) -> None:
    with transaction() as conn:
        conn.executemany(sql, [tuple(p) for p in seq])


def insert(table: str, values: dict[str, Any]) -> int:
    cols = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    return execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(values.values()))


def update(table: str, values: dict[str, Any], where: str, params: Iterable[Any]) -> int:
    if not values:
        return 0
    sets = ", ".join(f"{k} = ?" for k in values)
    with transaction() as conn:
        cur = conn.execute(
            f"UPDATE {table} SET {sets} WHERE {where}", [*values.values(), *params]
        )
        return cur.rowcount


def row_to_dict(row: sqlite3.Row | None, json_fields: Iterable[str] = ()) -> dict[str, Any] | None:
    """Row -> dict，顺带把 JSON 字段解出来。"""
    if row is None:
        return None
    d = dict(row)
    for f in json_fields:
        if f in d and isinstance(d[f], str):
            try:
                d[f] = json.loads(d[f])
            except (json.JSONDecodeError, TypeError):
                pass
    return d


def rows_to_dicts(rows: Iterable[sqlite3.Row], json_fields: Iterable[str] = ()) -> list[dict[str, Any]]:
    return [row_to_dict(r, json_fields) for r in rows]  # type: ignore[misc]


def now() -> float:
    return time.time()


# --------------------------------------------------------------------------- #
# 事件（供 WebSocket 推送 / 断线重放）
# --------------------------------------------------------------------------- #

def emit_event(kind: str, payload: dict[str, Any], *,
               task_id: str | None = None, session_id: str | None = None) -> int:
    return insert("event", {
        "task_id": task_id,
        "session_id": session_id,
        "kind": kind,
        "payload_json": json.dumps(payload, ensure_ascii=False),
        "created_at": now(),
    })


def events_since(task_id: str, after_id: int = 0, limit: int = 500) -> list[dict[str, Any]]:
    rows = query_all(
        "SELECT * FROM event WHERE task_id = ? AND id > ? ORDER BY id LIMIT ?",
        (task_id, after_id, limit),
    )
    return rows_to_dicts(rows, json_fields=["payload_json"])


def session_events_since(session_id: str, after_id: int = 0, limit: int = 500) -> list[dict[str, Any]]:
    rows = query_all(
        "SELECT * FROM event WHERE session_id = ? AND id > ? ORDER BY id LIMIT ?",
        (session_id, after_id, limit),
    )
    return rows_to_dicts(rows, json_fields=["payload_json"])
