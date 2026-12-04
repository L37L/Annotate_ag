"""有副作用请求的幂等键。

场景：用户点了「确认删除 / 确认建任务」后请求超时，前端保留卡片让人重试；
或者同一个确认被并发提交。没有幂等键时，服务端会把同一件事做两遍
（最贵的是建任务——重复任务会被 worker 各跑一遍）。

用法：

    status, stored = begin(key, "agent_confirm")
    if status == "done":     # 之前已经完成，直接返回第一次的结果
        return stored
    if status == "running":  # 另一个请求正在做，拒绝重复执行
        ...
    try:
        payload = do_the_thing()
        finish(key, payload)
    except Exception:
        abort(key)           # 没做成时删掉，允许用户重试
        raise

`begin` 先做一次 TTL 清理，避免表无限增长；键本身由调用方拼上业务
前缀（例如 session_id），不同接口之间不会互相命中。
"""

from __future__ import annotations

import json
import logging

from .. import db

logger = logging.getLogger(__name__)

#: 完成的幂等记录保留 7 天。前端重试通常发生在几秒到几分钟内。
_TTL_SECONDS = 7 * 24 * 3600
#: 键长上限，避免异常输入把主键撑爆
_MAX_KEY_LENGTH = 200


def _normalize(key: str) -> str:
    return (key or "").strip()[:_MAX_KEY_LENGTH]


def begin(key: str, scope: str = "") -> tuple[str, dict | None]:
    """登记一次请求。

    Returns:
        ("new", None)      第一次见到这个键，调用方负责执行并 finish/abort；
        ("done", payload)  之前已经完成，payload 是保存下来的响应；
        ("running", None)  另一个请求正在执行同一个键。
    """
    key = _normalize(key)
    if not key:
        return "new", None

    now = db.now()
    with db.transaction() as conn:
        conn.execute(
            "DELETE FROM idempotency_key WHERE created_at < ?",
            (now - _TTL_SECONDS,),
        )
        # 用 INSERT OR IGNORE + 回读，把「判断是否已存在」和「占坑」
        # 合成一条原子路径；并发请求只有一个能拿到 new。
        cur = conn.execute(
            "INSERT OR IGNORE INTO idempotency_key "
            "(key, scope, status, response_json, created_at, updated_at) "
            "VALUES (?, ?, 'running', '', ?, ?)",
            (key, scope, now, now),
        )
        if cur.rowcount == 1:
            # 这一行是本次插入的，调用方拥有执行权
            return "new", None
        row = conn.execute(
            "SELECT status, response_json FROM idempotency_key WHERE key = ?",
            (key,),
        ).fetchone()

    if row is None:  # 极端情况下被并发的 TTL 清理删掉，当作新请求
        return "new", None
    if row["status"] == "done":
        try:
            payload = json.loads(row["response_json"] or "{}")
        except (TypeError, ValueError):
            logger.warning("幂等记录 %s 的响应不是合法 JSON，忽略重放", key)
            return "new", None
        return "done", payload
    return "running", None


def finish(key: str, response: dict) -> None:
    """标记完成并保存响应，供重试时原样返回。"""
    key = _normalize(key)
    if not key:
        return
    db.update(
        "idempotency_key",
        {
            "status": "done",
            "response_json": json.dumps(response, ensure_ascii=False, default=str),
            "updated_at": db.now(),
        },
        "key = ?",
        (key,),
    )


def abort(key: str) -> None:
    """执行失败时删除占位，让用户可以用同一个键重试。"""
    key = _normalize(key)
    if key:
        db.execute("DELETE FROM idempotency_key WHERE key = ?", (key,))
