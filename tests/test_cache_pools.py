"""SAM3 适配器的 job/interactive 双特征池与文本 embedding 缓存。

不加载真实模型：processor / backbone 都用假对象，只验证缓存键、缓存池隔离、
换图清理、文本缓存命中与 clone 隔离。
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from worker.adapters.sam3_adapter import Sam3Adapter


class _Processor:
    def __init__(self):
        self.set_image_calls = 0

    def set_image(self, image):
        self.set_image_calls += 1
        return {
            "backbone_out": {"image": object()},
            "original_height": 10,
            "original_width": 10,
        }


def _make_adapter(*, feature_size: int = 1, job_size: int = 1,
                  text_size: int = 2) -> Sam3Adapter:
    adapter = Sam3Adapter(
        repo_path="/nonexistent", checkpoint="/nonexistent.pt",
        feature_cache_size=feature_size,
        job_feature_cache_size=job_size,
        text_cache_size=text_size,
    )
    adapter._loaded = True
    adapter.processor = _Processor()
    adapter._autocast = lambda: contextlib.nullcontext()
    adapter.load = lambda: None
    return adapter


def test_job_cache_hits_same_image_and_key():
    adapter = _make_adapter()
    adapter.encode(object(), "img-a", cache_pool="job")
    adapter.encode(object(), "img-a", cache_pool="job")
    assert adapter.processor.set_image_calls == 1
    assert len(adapter._job_feature_cache) == 1
    assert len(adapter._feature_cache) == 0


def test_job_and_interactive_pools_do_not_evict_each_other():
    adapter = _make_adapter(feature_size=1, job_size=1)
    adapter.encode(object(), "interactive-img", cache_pool="interactive")
    adapter.encode(object(), "job-img", cache_pool="job")
    assert adapter.processor.set_image_calls == 2

    # job 池写入不能挤掉 interactive；反之亦然
    adapter.encode(object(), "interactive-img", cache_pool="interactive")
    adapter.encode(object(), "job-img", cache_pool="job")
    assert adapter.processor.set_image_calls == 2
    assert adapter._encode_cache_hit("interactive-img", "interactive")
    assert adapter._encode_cache_hit("job-img", "job")


def test_clear_job_cache_keeps_interactive_cache():
    adapter = _make_adapter(feature_size=1, job_size=2)
    adapter.encode(object(), "interactive-img", cache_pool="interactive")
    adapter.encode(object(), "job-img", cache_pool="job")
    assert adapter.processor.set_image_calls == 2

    adapter.clear_job_cache()
    assert len(adapter._job_feature_cache) == 0
    assert adapter._encode_cache_hit("interactive-img", "interactive")

    adapter.encode(object(), "job-img", cache_pool="job")
    assert adapter.processor.set_image_calls == 3


def test_release_cache_clears_all_pools():
    adapter = _make_adapter(feature_size=2, job_size=2, text_size=2)
    adapter.encode(object(), "interactive-img", cache_pool="interactive")
    adapter.encode(object(), "job-img", cache_pool="job")
    adapter._text_cache["car"] = {"language_features": object()}

    adapter.release_cache()
    assert not adapter._feature_cache
    assert not adapter._job_feature_cache
    assert not adapter._text_cache


def test_text_cache_hits_and_clones_outputs():
    torch = pytest.importorskip("torch")
    adapter = _make_adapter()

    class _Backbone:
        def __init__(self):
            self.calls: list[str] = []

        def forward_text(self, captions, device):
            self.calls.append(captions[0])
            return {
                "language_features": torch.tensor([[1.0, 2.0]]),
                "language_mask": torch.tensor([True]),
            }

    backbone = _Backbone()
    adapter.model = SimpleNamespace(backbone=backbone)
    adapter.device = "cpu"

    state1 = {"backbone_out": {}}
    timing1: dict = {}
    adapter._encode_text(state1, "car", timing1)
    assert backbone.calls == ["car"]
    assert timing1["text_calls"] == 1
    assert timing1["text_hits"] == 0

    # 修改第一次写回 state 的张量，不能污染缓存
    with torch.inference_mode():
        state1["backbone_out"]["language_features"].fill_(99.0)

    state2 = {"backbone_out": {}}
    timing2: dict = {}
    adapter._encode_text(state2, "car", timing2)
    assert backbone.calls == ["car"]
    assert timing2["text_calls"] == 1
    assert timing2["text_hits"] == 1
    assert timing2["text_cached"] is True
    assert torch.equal(
        state2["backbone_out"]["language_features"],
        torch.tensor([[1.0, 2.0]]),
    )

    state3 = {"backbone_out": {}}
    adapter._encode_text(state3, "person")
    assert backbone.calls == ["car", "person"]


def test_text_cache_disabled_still_encodes():
    torch = pytest.importorskip("torch")
    adapter = _make_adapter(text_size=0)

    class _Backbone:
        def __init__(self):
            self.calls = 0

        def forward_text(self, captions, device):
            self.calls += 1
            return {"language_features": torch.tensor([[1.0]])}

    backbone = _Backbone()
    adapter.model = SimpleNamespace(backbone=backbone)
    adapter.device = "cpu"
    adapter._encode_text({"backbone_out": {}}, "car")
    adapter._encode_text({"backbone_out": {}}, "car")
    assert backbone.calls == 2
    assert not adapter._text_cache
