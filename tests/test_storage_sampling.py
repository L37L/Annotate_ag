"""probe 抽样：按图幅分层，覆盖尺寸两端且结果可复现。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from annotate_ag.services.storage import (  # noqa: E402
    ImageRef,
    sample_refs,
    sample_refs_stratified,
)


def _refs(count: int = 100) -> list[ImageRef]:
    out = []
    for i in range(count):
        side = 100 + i * 10
        out.append(ImageRef(
            abs_path=Path(f"/tmp/images/{i:03d}.jpg"),
            rel_path=f"{i:03d}.jpg",
            width=side,
            height=side + 50,
            size_bytes=1000,
            mtime=0.0,
        ))
    return out


def test_stratified_covers_size_extremes_and_is_deterministic():
    refs = _refs(100)
    picked = sample_refs_stratified(refs, 12, seed=0)
    assert len(picked) == 12
    assert len({r.rel_path for r in picked}) == 12

    sides = sorted(min(r.width, r.height) for r in picked)
    # 最小层 / 最大层都必须有代表
    assert sides[0] <= 100 + 33 * 10          # 前 1/3 层
    assert sides[-1] >= 100 + 66 * 10         # 后 1/3 层

    again = sample_refs_stratified(refs, 12, seed=0)
    assert [r.rel_path for r in again] == [r.rel_path for r in picked]
    # 不同 seed 结果不同（但仍分层）
    other = sample_refs_stratified(refs, 12, seed=7)
    assert [r.rel_path for r in other] != [r.rel_path for r in picked]


def test_stratified_returns_all_when_n_exceeds_pool():
    refs = _refs(5)
    picked = sample_refs_stratified(refs, 50, seed=0)
    assert [r.rel_path for r in picked] == sorted(r.rel_path for r in refs)


def test_stratified_with_tiny_n_still_spans_sizes():
    refs = _refs(100)
    picked = sample_refs_stratified(refs, 2, seed=0)
    assert len(picked) == 2
    sides = sorted(min(r.width, r.height) for r in picked)
    assert sides[0] < 100 + 50 * 10
    assert sides[-1] >= 100 + 50 * 10


def test_plain_sample_refs_is_unchanged():
    refs = _refs(20)
    assert [r.rel_path for r in sample_refs(refs, 5, seed=3)] == \
        [r.rel_path for r in sample_refs(refs, 5, seed=3)]
