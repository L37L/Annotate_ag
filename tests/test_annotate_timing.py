"""annotate_image 阶段耗时合并（不依赖 torch / GPU）。"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from worker.adapters.base import Detection
from worker.ops.annotate_batch import annotate_image


class _TimingAdapter:
    """每次调用把预设的阶段耗时写进调用方传入的 timings。"""

    def __init__(self, stage: dict, *, cached: bool = False):
        self.stage = stage
        self.cached = cached
        self.calls = 0

    def annotate(self, image, *, text, confidence, label="", cache_key=None,
                 cache_pool="interactive", timings=None):
        self.calls += 1
        if timings is not None:
            for key, value in self.stage.items():
                if key in ("encode_calls", "encode_hits", "grounding_calls"):
                    timings[key] = int(timings.get(key, 0)) + int(value)
                elif key == "encode_cached":
                    timings[key] = bool(value)
                else:
                    timings[key] = round(
                        float(timings.get(key, 0.0)) + float(value), 4,
                    )
            timings["encode_cached"] = self.cached
        w, h = image.size
        return [Detection(
            bbox=(0, 0, w, h), score=0.9,
            mask=np.ones((h, w), dtype=bool), label=text,
        )]


_STAGE = {
    "encode_s": 0.5, "text_s": 0.1, "grounding_s": 0.2,
    "postprocess_s": 0.05, "encode_calls": 1, "encode_hits": 0,
    "grounding_calls": 1,
}


def test_annotate_image_merges_stage_timings():
    adapter = _TimingAdapter(_STAGE)
    image = Image.new("RGB", (100, 80))
    dets, times = annotate_image(adapter, image, text="car")
    assert len(dets) == 1
    assert times["encode_s"] == pytest.approx(0.5)
    assert times["text_s"] == pytest.approx(0.1)
    assert times["grounding_s"] == pytest.approx(0.2)
    assert times["postprocess_s"] == pytest.approx(0.05)
    assert times["encode_calls"] == 1
    assert times["grounding_calls"] == 1
    assert "nms_s" in times and times["nms_s"] >= 0
    assert times["total"] >= 0
    assert times["tiles"] == 1


def test_tiling_accumulates_stage_timings():
    adapter = _TimingAdapter(_STAGE)
    image = Image.new("RGB", (200, 100))
    _dets, times = annotate_image(
        adapter, image, text="water",
        tiling={"enabled": True, "grid": [2, 1], "overlap": 0.2},
    )
    assert adapter.calls == 2
    assert times["tiles"] == 2
    assert times["encode_calls"] == 2
    assert times["grounding_calls"] == 2
    assert times["encode_s"] == pytest.approx(1.0)
    assert times["text_s"] == pytest.approx(0.2)
    assert times["grounding_s"] == pytest.approx(0.4)
    assert "preprocess_s" in times


def test_tiling_any_cache_miss_marks_not_cached():
    adapter = _TimingAdapter(_STAGE, cached=False)
    image = Image.new("RGB", (200, 100))
    _dets, times = annotate_image(
        adapter, image, text="water",
        tiling={"enabled": True, "grid": [2, 1], "overlap": 0.2},
        cache_key="x",
    )
    assert times["encode_cached"] is False
