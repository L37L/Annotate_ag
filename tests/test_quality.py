"""重复标注判重的回归测试。

重点覆盖一个真实踩过的坑：框嵌套但 mask 不相交的合法多实例
（大水域框里套着一块独立小水域）不能被判成重复。早先实现取
``max(框指标, mask指标)``，这类 pair 的框包含度≈1，会被误报为可删。
"""

from __future__ import annotations

import json

import numpy as np

from annotate_ag.services.quality import (
    mask_overlap_stats,
    pair_overlap_stats,
)


def _mask(shape, y1, y2, x1, x2) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def test_mask_overlap_returns_none_when_not_comparable():
    """形状不一致表示「没有可比 mask」，不能当成「确实不重叠」。"""
    a = np.zeros((5, 5), dtype=bool)
    b = np.zeros((6, 6), dtype=bool)
    assert mask_overlap_stats(a, b) is None
    assert mask_overlap_stats(None, None) is None


def test_pair_overlap_prefers_mask_for_disjoint_masks_in_nested_boxes():
    """框包含度 1.0，但两张 mask 完全不相交 → 不是重复。"""
    big_mask = _mask((10, 10), 2, 9, 2, 9)
    small_mask = _mask((10, 10), 0, 2, 0, 2)

    iou, contain, basis = pair_overlap_stats(
        (0, 0, 10, 10), (0, 0, 2, 2), big_mask, small_mask,
    )

    assert basis == "mask"
    assert iou == 0.0
    assert contain == 0.0


def test_pair_overlap_still_flags_genuinely_nested_masks():
    """mask 真嵌套（小 mask 完全落在大 mask 里）时仍应判重。"""
    big_mask = _mask((20, 20), 2, 18, 2, 18)
    small_mask = _mask((20, 20), 5, 10, 5, 10)

    iou, contain, basis = pair_overlap_stats(
        (0, 0, 20, 20), (4, 4, 11, 11), big_mask, small_mask,
    )

    assert basis == "mask"
    assert contain == 1.0
    assert 0.0 < iou < 1.0


def test_pair_overlap_falls_back_to_box_without_masks():
    """没有 mask（旧数据/解码失败）时才退回框指标。"""
    iou, contain, basis = pair_overlap_stats(
        (0, 0, 10, 10), (0, 0, 10, 10), None, None,
    )

    assert basis == "box"
    assert iou == 1.0
    assert contain == 1.0


# --------------------------------------------------------------------------- #
# 确认卡片跨轮取回探测拼图
# --------------------------------------------------------------------------- #

def test_latest_probe_reads_persisted_tool_messages(monkeypatch):
    """probe_prompt 与 create_task 不在同一轮时，仍能从库里找回拼图。"""
    from annotate_ag.agent import loop as loop_module

    probe_result = {
        "ok": True,
        "prompt": "water",
        "contact_sheet_url": "/api/sheets/probe_x_water_12.jpg",
    }
    rows = [{"content": json.dumps(probe_result, ensure_ascii=False)}]
    monkeypatch.setattr(
        loop_module.db, "query_all", lambda *args, **kwargs: rows,
    )

    agent = object.__new__(loop_module.AgentLoop)
    agent.session_id = "session-test"

    url, stats = agent._latest_probe("water")
    assert url == "/api/sheets/probe_x_water_12.jpg"
    assert stats is not None and stats["prompt"] == "water"

    # 提示词对不上时不贴旧拼图，避免把上一个目标的图贴到新计划上
    assert agent._latest_probe("ship") == (None, None)
