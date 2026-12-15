"""适配器文本路径：只编码文本，不再提前跑一次 grounding。

不加载 torch / SAM3：把 processor、model、encode、_grounding 全部换成假对象，
只验证调用顺序——防止以后又把 `set_text_prompt`（内部含一次 grounding）加回来。
"""

from __future__ import annotations

import contextlib
import threading

from PIL import Image

from worker.adapters.sam3_adapter import Sam3Adapter


class _Processor:
    def __init__(self):
        self.set_text_calls = 0
        self.reset_calls = 0

    def reset_all_prompts(self, state):
        self.reset_calls += 1

    def set_text_prompt(self, **kwargs):
        self.set_text_calls += 1
        raise AssertionError("不应再调用 set_text_prompt（重复 grounding）")


class _Model:
    pass


def _make_adapter():
    adapter = Sam3Adapter(repo_path="/nonexistent", checkpoint="/nonexistent.pt")
    adapter._loaded = True
    adapter.processor = _Processor()
    adapter.model = _Model()
    adapter.device = "cpu"
    adapter.dtype = "float32"
    adapter._lock = threading.RLock()
    state = {
        "backbone_out": {},
        "original_height": 10,
        "original_width": 10,
        "geometric_prompt": object(),
    }
    calls: dict = {}

    adapter.load = lambda: None
    adapter.encode = lambda image, cache_key=None, cache_pool="interactive": state
    adapter._autocast = lambda: contextlib.nullcontext()

    def fake_encode_text(state_, text, timings=None):
        calls["text"] = text
        state_["backbone_out"]["language_features"] = text
        if timings is not None:
            timings["text_calls"] = int(timings.get("text_calls", 0)) + 1
            timings["text_hits"] = 0

    def fake_grounding(state_, threshold):
        calls["grounding"] = threshold
        calls["grounding_n"] = calls.get("grounding_n", 0) + 1
        return state_

    adapter._encode_text = fake_encode_text
    adapter._grounding = fake_grounding
    adapter._to_detections = lambda state_, label: []
    return adapter, state, calls


def test_annotate_encodes_text_without_set_text_prompt():
    adapter, _state, calls = _make_adapter()
    image = Image.new("RGB", (10, 10))
    assert adapter.annotate(image, text="car", confidence=0.35) == []
    assert calls["text"] == "car"
    assert calls["grounding"] == 0.35
    assert adapter.processor.set_text_calls == 0
    assert adapter.processor.reset_calls == 1
    assert calls["grounding_n"] == 1


def test_annotate_with_boxes_encodes_text_once():
    adapter, _state, calls = _make_adapter()
    adapter._append_boxes_bulk = lambda boxes, state_, **_: calls.update(
        boxes=len(boxes),
    )
    image = Image.new("RGB", (10, 10))
    boxes = [(0.5, 0.5, 0.2, 0.2, True)]
    assert adapter.annotate_with_boxes(image, boxes=boxes, text="boat") == []
    assert calls["text"] == "boat"
    assert calls["boxes"] == 1
    assert calls["grounding"] == 0.5
    assert calls["grounding_n"] == 1
    assert adapter.processor.set_text_calls == 0


def test_annotate_with_boxes_without_text_uses_visual_prompt():
    adapter, _state, calls = _make_adapter()
    adapter._append_boxes_bulk = lambda boxes, state_, **_: None
    adapter._ensure_visual_text = lambda state_, timings=None: calls.update(visual=True)
    image = Image.new("RGB", (10, 10))
    assert adapter.annotate_with_boxes(
        image, boxes=[(0.5, 0.5, 0.2, 0.2, True)],
    ) == []
    assert calls.get("visual") is True
    assert "text" not in calls
    assert calls["grounding"] == 0.5
    assert adapter.processor.set_text_calls == 0


def test_refine_encodes_text_without_set_text_prompt():
    adapter, _state, calls = _make_adapter()
    adapter._append_boxes_bulk = lambda boxes, state_, **_: calls.update(
        boxes=len(boxes),
    )
    image = Image.new("RGB", (10, 10))
    assert adapter.refine(image, points=[(5, 5, 1)], text="car") == []
    assert calls["text"] == "car"
    assert calls["boxes"] == 1
    assert calls["grounding"] == 0.3
    assert calls["grounding_n"] == 1
    assert adapter.processor.set_text_calls == 0


class _FallbackProcessor:
    """只用于 _grounding_fallback 的库实现替身。"""

    def __init__(self, *, broken: bool = False):
        self.calls: list[tuple] = []
        self.broken = broken
        self.confidence_threshold = 0.5

    def set_text_prompt(self, **kwargs):
        raise AssertionError("回退不应再调用 set_text_prompt（文本已编码）")

    def _forward_grounding(self, state):
        if self.broken:
            raise RuntimeError("boom")
        self.calls.append(("fwd",))
        return state


def test_grounding_fallback_runs_library_grounding_once():
    """文本/几何回退都只重跑库的 grounding，不重复编码文本。"""
    adapter, state, _calls = _make_adapter()
    adapter.processor = _FallbackProcessor()
    out = adapter._grounding_fallback(state, 0.35)
    assert adapter.processor.calls == [("fwd",)]
    assert adapter.processor.confidence_threshold == 0.35
    assert out["presence"] is None


def test_grounding_fallback_propagates_library_error():
    """回退也失败时必须上抛（OOM 不能被吞成 0 检出的成功作业）。"""
    import pytest

    adapter, state, _calls = _make_adapter()
    adapter.processor = _FallbackProcessor(broken=True)
    with pytest.raises(RuntimeError, match="boom"):
        adapter._grounding_fallback(state, 0.35)


def test_annotate_with_boxes_empty_input_returns_empty():
    adapter, _state, calls = _make_adapter()
    image = Image.new("RGB", (10, 10))
    assert adapter.annotate_with_boxes(image, boxes=[]) == []
    assert "text" not in calls and "grounding_n" not in calls


def test_append_boxes_fallback_counts_each_grounding(monkeypatch):
    """批量 append 失败后逐框调用会各跑一次 grounding，计数不能漏。"""
    import sys
    import types

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = None
    fake_torch.bool = None

    def _fail(*_args, **_kwargs):
        raise RuntimeError("bad tensor")

    fake_torch.tensor = _fail
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _AppendProcessor:
        def __init__(self):
            self.calls = 0

        def add_geometric_prompt(self, box, is_pos, state):
            self.calls += 1

    adapter, state, _calls = _make_adapter()
    adapter.processor = _AppendProcessor()
    state["backbone_out"]["language_features"] = "visual"
    timings: dict = {}
    adapter._append_boxes_bulk(
        [(0.5, 0.5, 0.2, 0.2, True), (0.3, 0.3, 0.1, 0.1, False)],
        state, timings=timings,
    )
    assert adapter.processor.calls == 2
    assert timings["grounding_calls"] == 2


def test_annotate_reports_one_grounding_call():
    """传入 timings 时，真实 annotate 流程只累计 1 次 grounding。"""
    import worker.adapters.sam3_adapter as mod

    adapter, _state, calls = _make_adapter()
    original = mod._cuda_sync
    mod._cuda_sync = lambda: None
    try:
        timings: dict = {}
        adapter.annotate(Image.new("RGB", (10, 10)), text="car", timings=timings)
    finally:
        mod._cuda_sync = original
    assert timings["grounding_calls"] == 1
    assert "text_s" in timings and "grounding_s" in timings
    assert timings["encode_calls"] == 1
    assert calls["grounding_n"] == 1
