"""类别颜色：与前端 `utils/format.ts` 的 colorForName 保持同一套算法。

导入标签时后端会自动创建类别；如果所有新类别都用数据库默认色，
画布上就分不清类别。这里按名称给稳定颜色，同名永远同色。
"""

from __future__ import annotations

PALETTE = [
    "#22d3ee", "#f97316", "#a78bfa", "#4ade80", "#f472b6",
    "#facc15", "#38bdf8", "#fb7185", "#34d399", "#c084fc",
]


def color_for_name(name: str) -> str:
    h = 0
    for ch in str(name):
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return PALETTE[h % len(PALETTE)]


def next_color(used: set[str], name: str) -> str:
    """在 used 中挑一个未被占用的颜色；优先 color_for_name(name)。"""
    base = color_for_name(name)
    if base not in used:
        return base
    start = PALETTE.index(base)
    for offset in range(1, len(PALETTE) + 1):
        candidate = PALETTE[(start + offset) % len(PALETTE)]
        if candidate not in used:
            return candidate
    return base
