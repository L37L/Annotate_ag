"""probe / compare_tiling / recommend_params / create_task 的接线测试。

不依赖 GPU：fake worker 返回固定检测，验证阈值扫描、策略建议和
create_task 自动附带复核校准值。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from annotate_ag.agent import tools as tools_module  # noqa: E402
from annotate_ag.agent.tools import ToolContext, ToolRegistry  # noqa: E402


class _Ref:
    def __init__(self, name: str = "a.jpg"):
        self.abs_path = Path("/tmp") / name
        self.rel_path = name


class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _Client:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None):
        return _Resp(self.payload)


class _Vision:
    def available(self):
        return False


class _TextClient:
    """按请求里的 text 返回不同检出，模拟不同提示词的探测结果。"""

    def __init__(self, by_text):
        self.by_text = by_text

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None):
        return _Resp(self.by_text.get((json or {}).get("text"), {"detections": []}))


class _ScoringVision:
    """embedding 假服务：sea 的语义分更高，water 的更低。"""

    def available(self):
        return True

    def score_batch(self, items):
        out = []
        for item in items:
            prompt = item["texts"][0]
            pos = 0.60 if prompt == "sea" else 0.40
            out.append({"scores": [
                {"text": t, "score": pos if i == 0 else 0.10}
                for i, t in enumerate(item["texts"])
            ]})
        return {"available": True, "results": out}


def _patch_probe(monkeypatch, payload):
    monkeypatch.setattr(
        tools_module.storage, "resolve_dir", lambda p: Path("/tmp"),
    )
    monkeypatch.setattr(
        tools_module, "_cached_refs", lambda resolved: [_Ref()],
    )
    monkeypatch.setattr(
        tools_module.storage, "sample_refs_stratified",
        lambda refs, n, seed=0, strata=3: refs,
    )
    monkeypatch.setattr(
        tools_module.httpx, "Client", lambda *a, **kw: _Client(payload),
    )
    monkeypatch.setattr(tools_module, "get_vision_client", lambda: _Vision())
    monkeypatch.setattr(
        tools_module.storage, "sheet_path", lambda name: Path("/tmp/sheet.jpg"),
    )
    from annotate_ag.utils import imageio
    monkeypatch.setattr(imageio, "make_contact_sheet", lambda *a, **kw: None)


def _patch_variant_probe(monkeypatch, by_text, vision=None):
    monkeypatch.setattr(
        tools_module.storage, "resolve_dir", lambda p: Path("/tmp"),
    )
    monkeypatch.setattr(
        tools_module, "_cached_refs", lambda resolved: [_Ref()],
    )
    monkeypatch.setattr(
        tools_module.storage, "sample_refs_stratified",
        lambda refs, n, seed=0, strata=3: refs,
    )
    monkeypatch.setattr(
        tools_module.httpx, "Client", lambda *a, **kw: _TextClient(by_text),
    )
    monkeypatch.setattr(
        tools_module, "get_vision_client", lambda: vision or _Vision(),
    )
    monkeypatch.setattr(
        tools_module.storage, "sheet_path", lambda name: Path("/tmp/sheet.jpg"),
    )
    from annotate_ag.utils import imageio
    monkeypatch.setattr(imageio, "make_contact_sheet", lambda *a, **kw: None)


def _det_payload(n: int) -> dict:
    return {
        "presence": 0.9,
        "detections": [
            {"bbox": [0, 0, 20, 20], "score": 0.5, "mask_index": -1}
            for _ in range(n)
        ],
        "masks": [],
    }


def test_probe_variants_picks_lowest_zero_rate_without_clip(monkeypatch):
    _patch_variant_probe(monkeypatch, {
        "water": _det_payload(2),
        "sea": _det_payload(1),
        "river": _det_payload(0),
    })
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    reg = ToolRegistry(ctx)
    out = reg.execute("probe_variants", {
        "prompt": "water", "variants": ["water", "sea", "river"], "n": 1,
    })
    assert out["ok"] is True
    assert out["recommended"] == "sea"
    assert out["variants"]["river"]["zero_rate"] == 1.0
    assert ("water", False) in ctx.probe_cache
    assert ("sea", False) in ctx.probe_cache
    assert ("river", False) in ctx.probe_cache


def test_probe_variants_prefers_clip_margin(monkeypatch):
    _patch_variant_probe(
        monkeypatch,
        {"water": _det_payload(2), "sea": _det_payload(1)},
        vision=_ScoringVision(),
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    reg = ToolRegistry(ctx)
    out = reg.execute("probe_variants", {
        "prompt": "water", "variants": ["water", "sea"], "n": 1,
        "negatives": ["road", "sidewalk"],
    })
    assert out["ok"] is True
    assert out["recommended"] == "sea"
    assert "margin" in out["reason"]
    assert out["variants"]["sea"]["clip_margin_median"] > \
        out["variants"]["water"]["clip_margin_median"]
    # 负向词进入 probe 统计，供人工审计
    assert ctx.probe_cache[("sea", False)]["clip_negatives"] == ["road", "sidewalk"]


def test_probe_threshold_scan_and_review_calibration(monkeypatch):
    payload = {
        "presence": 0.9,
        "detections": [
            {"bbox": [0, 0, 20, 20], "score": 0.50, "mask_index": -1},
            {"bbox": [0, 0, 10, 10], "score": 0.40, "mask_index": -1},
        ],
        "masks": [],
    }
    _patch_probe(monkeypatch, payload)
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    reg = ToolRegistry(ctx)

    out = reg.execute("probe_prompt", {
        "prompt": "x", "n": 1, "confidence": 0.35,
        "thresholds": [0.35, 0.5],
    })
    assert out["ok"] is True
    assert [r["total_detections"] for r in out["threshold_scan"]] == [2, 1]
    assert out["score_quantiles"]["p10"] is not None
    assert ("x", False) in ctx.probe_cache

    rec = reg.execute("recommend_params", {"prompt": "x"})
    assert rec["ok"] is True
    assert rec["tiling"] is False  # 只有单侧 probe，保守关闭
    assert rec["review_calibration"]["expected_absence_rate"] is not None


def test_create_task_carries_review_calibration(monkeypatch):
    payload = {
        "presence": 0.9,
        "detections": [
            {"bbox": [0, 0, 20, 20], "score": 0.50, "mask_index": -1},
        ],
        "masks": [],
    }
    _patch_probe(monkeypatch, payload)
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    reg = ToolRegistry(ctx)
    assert reg.execute("probe_prompt", {
        "prompt": "x", "n": 1, "confidence": 0.35, "thresholds": [0.35, 0.5],
    })["ok"] is True

    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    out = reg.execute("create_task", {
        "prompt": "x", "class_name": "x", "confidence": 0.5, "tiling": False,
    })
    assert out["ok"] is True
    review = out["spec"]["verification"]["review"]
    assert review["probe_n"] == 1
    assert "expected_absence_rate" in review


def test_restore_probe_cache_from_tool_messages(monkeypatch):
    from annotate_ag.agent import loop as loop_module

    payload = {
        "ok": True, "prompt": "x", "tiling": False, "confidence": 0.35,
        "sampled": 12, "images_with_zero_detection": 4, "zero_rate": 0.333,
        "score_quantiles": {"p10": 0.4}, "box_min_side_quantiles": {"p10": 12},
    }
    rows = [{"name": "probe_prompt", "content": json.dumps(payload)}]
    monkeypatch.setattr(
        loop_module.db, "query_all", lambda *args, **kwargs: rows,
    )
    agent = object.__new__(loop_module.AgentLoop)
    agent.session_id = "s"
    ctx = ToolContext(project_id="p1")
    agent._restore_probe_cache(ctx)
    assert ("x", False) in ctx.probe_cache
    assert ctx.probe_cache[("x", False)]["sampled"] == 12


def _seed_probe(ctx, prompt: str, *, tiling: bool = False, stats: dict | None = None):
    base = {
        "prompt": prompt, "confidence": 0.35, "tiling": tiling,
        "sampled": 12, "images_with_zero_detection": 0, "zero_rate": 0.0,
        "mean_per_image": 1.0, "total_detections": 12,
        "score_quantiles": {"p10": 0.4}, "box_min_side_quantiles": {"p10": 20},
        "threshold_scan": [
            {"threshold": 0.35, "zero_rate": 0.0, "total_detections": 12,
             "mean_per_image": 1.0},
            {"threshold": 0.5, "zero_rate": 0.0, "total_detections": 6,
             "mean_per_image": 0.5},
        ],
    }
    base.update(stats or {})
    ctx.probe_cache[(prompt, bool(tiling))] = base


def test_create_task_rejected_without_probe(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {"prompt": "x", "class_name": "x"})
    assert out["ok"] is False
    assert "probe" in out["error"]


def test_create_task_rejects_tiling_without_compare(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "x", tiling=False)
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "prompt": "x", "class_name": "x", "tiling": True,
    })
    assert out["ok"] is False
    assert "compare_tiling" in out["error"]


def test_create_task_uses_recommendation_when_omitted(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "x", stats={
        "threshold_scan": [
            {"threshold": 0.35, "zero_rate": 0.5, "total_detections": 30,
             "mean_per_image": 2.5},
            {"threshold": 0.5, "zero_rate": 0.05, "total_detections": 10,
             "mean_per_image": 0.83},
        ],
        "images_with_zero_detection": 6,
        "zero_rate": 0.5,
    })
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {"prompt": "x", "class_name": "x"})
    assert out["ok"] is True
    assert out["spec"]["method"]["confidence"] == 0.5
    assert out["spec"]["method"]["tiling"]["enabled"] is False
    assert out["warnings"] == []
    assert out["recommendation"]["confidence"] == 0.5


def test_create_task_records_class_negatives(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "x")
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "prompt": "x", "class_name": "x",
        "negatives": ["road", "sidewalk"],
    })
    assert out["ok"] is True
    assert out["spec"]["classes"][0]["negative_en"] == ["road", "sidewalk"]


def test_create_task_warns_when_confidence_diverges(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "x")
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "prompt": "x", "class_name": "x", "confidence": 0.7,
    })
    assert out["ok"] is True
    assert out["spec"]["method"]["confidence"] == 0.7
    assert out["warnings"] and "0.70" in out["warnings"][0]


def test_compare_tiling_returns_both_modes(monkeypatch):
    payload = {
        "presence": 0.9,
        "detections": [
            {"bbox": [0, 0, 20, 20], "score": 0.50, "mask_index": -1},
        ],
        "masks": [],
    }
    _patch_probe(monkeypatch, payload)
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    reg = ToolRegistry(ctx)
    out = reg.execute("compare_tiling", {
        "prompt": "x", "n": 1, "confidence": 0.35, "thresholds": [0.35, 0.5],
    })
    assert out["ok"] is True
    assert out["off"]["tiling"] is False
    assert out["on"]["tiling"] is True
    assert "enabled" in out["advice"]
    assert ("x", True) in ctx.probe_cache
