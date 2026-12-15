"""分块后处理：跨 tile seam 合并与常规 NMS 的边界。

不需要 GPU：直接构造 Detection(mask=...) 调 nms / annotate_image。
重点是验证「大区域在相邻块各检出一份」会被并成一条，而相邻的不同目标
（mask 没有像素交集）不会被误并。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from worker.adapters.base import Detection  # noqa: E402
from worker.ops.annotate_batch import (  # noqa: E402
    _remap,
    annotate_image,
    nms,
)


def _mask(width: int, height: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((height, width), dtype=bool)
    m[:, x0:x1] = True
    return m


def _det(bbox, mask, score=0.9, tile_box=None) -> Detection:
    meta = {}
    if tile_box is not None:
        meta["tile_box"] = list(tile_box)
    return Detection(bbox=tuple(float(v) for v in bbox), score=score,
                     mask=mask, label="water", meta=meta)


def test_seam_merge_joins_fragments_across_tiles():
    w, h = 200, 100
    a = _det((0, 0, 60, h), _mask(w, h, 0, 60), tile_box=(0, 0, 100, h))
    b = _det((40, 0, 100, h), _mask(w, h, 40, 100), score=0.8,
             tile_box=(100, 0, 200, h))
    # IoU=0.2、包含度=0.33：常规阈值都不会判重
    assert len(nms([a, b], seam_containment=None)) == 2
    merged = nms([a, b], seam_containment=0.15)
    assert len(merged) == 1
    assert merged[0].bbox == (0.0, 0.0, 100.0, float(h))
    assert merged[0].meta["merged"] == 2


def test_seam_merge_does_not_touch_same_tile():
    w, h = 200, 100
    # 同一 tile 内 IoU≈0.36、包含度≈0.6：不应被 seam 规则合并
    a = _det((0, 0, 60, h), _mask(w, h, 0, 60), tile_box=(0, 0, 200, h))
    b = _det((24, 0, 100, h), _mask(w, h, 24, 100), score=0.8,
             tile_box=(0, 0, 200, h))
    assert len(nms([a, b], seam_containment=0.15)) == 2


def test_seam_merge_keeps_disjoint_neighbours():
    w, h = 200, 100
    a = _det((0, 0, 40, h), _mask(w, h, 0, 40), tile_box=(0, 0, 100, h))
    b = _det((80, 0, 120, h), _mask(w, h, 80, 120), score=0.8,
             tile_box=(100, 0, 200, h))
    assert len(nms([a, b], seam_containment=0.15)) == 2


def test_remap_records_tile_box():
    det = Detection(bbox=(1, 2, 10, 20), score=0.5,
                    mask=np.ones((20, 10), dtype=bool))
    out = _remap(det, 100, 50, 400, 300, tile_box=(100, 50, 200, 150))
    assert out.meta["tile"] == [100, 50]
    assert out.meta["tile_box"] == [100, 50, 200, 150]
    assert out.mask.shape == (300, 400)
    assert out.bbox == (101.0, 52.0, 110.0, 70.0)


class _FullCropAdapter:
    """每块都返回「整块都是水面」的分割结果（模拟大区域被分块拆碎）。"""

    def __init__(self):
        self.calls = 0
        self.cache_keys: list[str | None] = []
        self.cache_pools: list[str] = []

    def annotate(self, image, *, text, confidence, label="", cache_key=None,
                 cache_pool="interactive", timings=None):
        self.calls += 1
        self.cache_keys.append(cache_key)
        self.cache_pools.append(cache_pool)
        w, h = image.size
        mask = np.ones((h, w), dtype=bool)
        if timings is not None:
            timings["encode_s"] = 0.1
            timings["text_s"] = 0.05
            timings["grounding_s"] = 0.2
            timings["postprocess_s"] = 0.01
            timings["encode_calls"] = 1
            timings["encode_hits"] = int(cache_key is not None)
            timings["grounding_calls"] = 1
        return [Detection(bbox=(0, 0, w, h), score=0.9, mask=mask, label=text)]


def test_tiling_forwards_stable_tile_cache_keys():
    """多类别复用：同一张图两次标注（模拟两个类别）的 tile key 必须一致。"""
    image = Image.new("RGB", (200, 100), (10, 20, 30))
    tiling = {"enabled": True, "grid": [2, 1], "overlap": 0.2}

    adapter = _FullCropAdapter()
    annotate_image(adapter, image, text="car", tiling=tiling,
                   cache_key="img.jpg#job", cache_pool="job")
    first = list(adapter.cache_keys)
    annotate_image(adapter, image, text="person", tiling=tiling,
                   cache_key="img.jpg#job", cache_pool="job")
    second = adapter.cache_keys[len(first):]

    assert first == second
    assert len(first) == 2
    assert len(set(first)) == 2
    assert all(key and "#tile" in key for key in first)
    assert adapter.cache_pools == ["job", "job", "job", "job"]


def test_tiling_without_cache_key_does_not_cache():
    image = Image.new("RGB", (200, 100), (10, 20, 30))
    tiling = {"enabled": True, "grid": [2, 1], "overlap": 0.2}
    adapter = _FullCropAdapter()
    annotate_image(adapter, image, text="water", tiling=tiling)
    assert adapter.cache_keys == [None, None]


def test_annotate_image_merges_cross_tile_fragments():
    image = Image.new("RGB", (200, 100), (10, 20, 30))
    tiling = {"enabled": True, "grid": [2, 1], "overlap": 0.2}

    off = _FullCropAdapter()
    dets_off, times_off = annotate_image(
        off, image, text="water", tiling=tiling, nms_seam_containment=1.0,
    )
    assert off.calls == 2
    assert len(dets_off) == 2
    assert times_off["nms_seam_containment"] == 1.0

    on = _FullCropAdapter()
    dets_on, times_on = annotate_image(
        on, image, text="water", tiling=tiling, nms_seam_containment=0.15,
    )
    assert len(dets_on) == 1
    assert dets_on[0].bbox == (0.0, 0.0, 200.0, 100.0)
    assert times_on["raw_detections"] == 2
    assert times_on["after_nms"] == 1
