"""前台请求活跃度标记。

用途：后台缩略图预热是「空闲时补作业」，不应该和用户正在看的图库请求
抢磁盘/CPU。每个 HTTP 请求进来时 ``touch()`` 一下，预热线程据此让路。

单独放一个模块而不是塞进 projects.py：images / annotations / main 都要用，
放在这里不会产生循环导入。
"""

from __future__ import annotations

import threading
import time

_LOCK = threading.Lock()
_LAST_AT = 0.0


def touch() -> None:
    """记录一次前台活动（monotonic 时钟）。"""
    global _LAST_AT
    with _LOCK:
        _LAST_AT = time.monotonic()


def last_activity() -> float:
    with _LOCK:
        return _LAST_AT


def idle_seconds() -> float:
    """距最近一次前台活动的秒数；从未有请求时返回 inf。"""
    last = last_activity()
    if last <= 0:
        return float("inf")
    return max(0.0, time.monotonic() - last)


def busy(window_seconds: float = 1.0) -> bool:
    """最近 ``window_seconds`` 秒内有没有前台请求。"""
    return idle_seconds() < window_seconds
