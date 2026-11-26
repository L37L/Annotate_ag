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


def _patch_probe(monkeypatch, payload):
    monkeypatch.setattr(
        tools_module.storage, "resolve_dir", lambda p: Path("/tmp"),
    )
    monkeypatch.setattr(
        tools_module, "_cached_refs", lambda resolved: [_Ref()],
    )
    monkeypatch.setattr(
        tools_module.storage, "sample_refs", lambda refs, n, seed=0: refs,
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
