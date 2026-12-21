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

import pytest  # noqa: E402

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
    # 每个变体的统计行都带上自己的拼图，前端可以展示推荐变体。
    assert out["variants"]["sea"]["contact_sheet_url"].startswith("/api/sheets/")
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


def test_create_task_carries_offset_tail_selection(monkeypatch):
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
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [2, 3],
    )
    monkeypatch.setattr(tools_module.repo, "count_images", lambda pid: 5)
    out = reg.execute("create_task", {
        "prompt": "x", "class_name": "x", "confidence": 0.5, "tiling": False,
        "tail": True, "offset": 1, "limit": 2,
    })
    assert out["ok"] is True
    assert out["spec"]["images"]["tail"] is True
    assert out["spec"]["images"]["offset"] == 1
    assert out["spec"]["images"]["limit"] == 2
    assert out["preview"]["image_count"] == 2
    assert out["preview"]["selection"]["total_images"] == 5
    assert out["preview"]["selection"]["tail"] is True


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


def test_create_task_multi_class_plan(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "car", stats={
        "contact_sheet_url": "/api/sheets/car.jpg",
        "images_with_zero_detection": 1,
        "zero_rate": 0.5,
        "box_min_side_quantiles": {"p10": 12},
        "threshold_scan": [
            {"threshold": 0.35, "zero_rate": 0.5,
             "total_detections": 20, "mean_per_image": 1.67},
            {"threshold": 0.5, "zero_rate": 0.05,
             "total_detections": 10, "mean_per_image": 0.83},
        ],
    })
    _seed_probe(ctx, "person", stats={
        "contact_sheet_url": "/api/sheets/person.jpg",
        "images_with_zero_detection": 0,
        "zero_rate": 0.0,
        "box_min_side_quantiles": {"p10": 8},
        "threshold_scan": [
            {"threshold": 0.35, "zero_rate": 0.0,
             "total_detections": 36, "mean_per_image": 3.0},
            {"threshold": 0.5, "zero_rate": 0.4,
             "total_detections": 12, "mean_per_image": 1.0},
        ],
    })
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "classes": [
            {"name": "汽车", "prompt": "car", "synonyms": ["vehicle"]},
            {"name": "行人", "prompt": "person"},
        ],
        "tiling": False,
    })

    assert out["ok"] is True
    assert [c["name"] for c in out["spec"]["classes"]] == ["汽车", "行人"]
    assert [c["name_en"] for c in out["spec"]["classes"]] == ["car", "person"]
    assert out["spec"]["classes"][0]["synonyms_en"] == ["vehicle"]
    assert out["spec"]["method"]["confidence"] == pytest.approx(0.35)
    # 每类用自己的 probe 建议：汽车 0.50 覆盖任务级，行人 0.35 继承
    assert out["spec"]["classes"][0]["confidence"] == pytest.approx(0.5)
    assert "confidence" not in out["spec"]["classes"][1]
    assert out["spec"]["classes"][0]["review"]["probe_n"] == 12
    assert out["spec"]["classes"][1]["review"]["probe_n"] == 12
    assert out["recommendations"]["car"]["confidence"] == pytest.approx(0.5)
    assert out["recommendations"]["person"]["confidence"] == pytest.approx(0.35)
    assert set(out["probes"]) == {"car", "person"}
    assert out["probe_sheets"]["car"] == "/api/sheets/car.jpg"
    assert not any("最小值" in w for w in out["warnings"])

    review = out["spec"]["verification"]["review"]
    # car: (1+1)/(12+2)；person: (0+1)/(12+2)；两类都缺失才零检出
    assert review["expected_absence_rate"] == pytest.approx(0.2041, abs=1e-3)
    # 各自阈值下最近档：car 0.83 + person 3.0
    assert review["expected_mean_per_image"] == pytest.approx(3.83, abs=0.01)
    assert review["small_box_px"] == pytest.approx(8)
    # 各类灰区下界不同，聚合值不写单一全局下界
    assert review["score_gray_floor"] is None


def test_create_task_multi_class_requires_probe_per_class(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "car")
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "classes": [
            {"name": "汽车", "prompt": "car"},
            {"name": "行人", "prompt": "person"},
        ],
        "tiling": False,
    })
    assert out["ok"] is False
    assert "person" in out["error"]


def test_create_task_multi_class_rejects_duplicate_names(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "car")
    _seed_probe(ctx, "person")
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "classes": [
            {"name": "汽车", "prompt": "car"},
            {"name": "汽车", "prompt": "person"},
        ],
        "tiling": False,
    })
    assert out["ok"] is False
    assert "重复" in out["error"]


def test_create_task_multi_class_tiling_needs_compare_for_each(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "car")
    _seed_probe(ctx, "person")
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "classes": [
            {"name": "汽车", "prompt": "car"},
            {"name": "行人", "prompt": "person"},
        ],
        "tiling": True,
    })
    assert out["ok"] is False
    assert "compare_tiling" in out["error"]
    assert "汽车" in out["error"]


def test_create_task_multi_class_mixed_tiling_advice_disables(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    # car：分块把零检出 0.6 降到 0，建议开启
    _seed_probe(ctx, "car", tiling=False, stats={
        "zero_rate": 0.6, "total_detections": 10,
    })
    _seed_probe(ctx, "car", tiling=True, stats={
        "zero_rate": 0.0, "total_detections": 12,
    })
    # person：开关分块统计相同，建议关闭
    _seed_probe(ctx, "person", tiling=False)
    _seed_probe(ctx, "person", tiling=True)
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "classes": [
            {"name": "汽车", "prompt": "car"},
            {"name": "行人", "prompt": "person"},
        ],
    })
    assert out["ok"] is True
    assert out["spec"]["method"]["tiling"]["enabled"] is False
    assert any("部分类别建议开启分块" in w for w in out["warnings"])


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
    # 两张拼图必须是不同文件：同名会让第二张覆盖第一张，
    # 前端两个 URL 指向同一张图。
    assert out["off"]["contact_sheet_url"] != out["on"]["contact_sheet_url"]
    assert "full" in out["off"]["contact_sheet_url"]
    assert "tile" in out["on"]["contact_sheet_url"]
    assert "enabled" in out["advice"]
    assert ("x", True) in ctx.probe_cache


def test_create_task_per_class_confidence_and_nms(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "car")
    _seed_probe(ctx, "person")
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "classes": [
            {
                "name": "汽车", "prompt": "car",
                "confidence": 0.6, "nms_iou": 0.4,
            },
            {"name": "行人", "prompt": "person"},
        ],
        "tiling": False,
    })
    assert out["ok"] is True
    # 兼容值取各类有效阈值的最小值；汽车显式覆盖，行人继承
    assert out["spec"]["method"]["confidence"] == pytest.approx(0.35)
    assert out["spec"]["classes"][0]["confidence"] == pytest.approx(0.6)
    assert out["spec"]["classes"][0]["nms_iou"] == pytest.approx(0.4)
    assert "confidence" not in out["spec"]["classes"][1]
    assert "nms_iou" not in out["spec"]["classes"][1]
    assert any("汽车" in w and "0.60" in w for w in out["warnings"])


def test_create_task_task_level_nms_inherited(monkeypatch):
    monkeypatch.setattr(
        tools_module.task_service, "resolve_image_ids", lambda pid, spec: [1],
    )
    ctx = ToolContext(project_id="p1")
    ctx.draft_spec = {"images": {"source": "/tmp"}}
    _seed_probe(ctx, "car")
    _seed_probe(ctx, "person")
    reg = ToolRegistry(ctx)
    out = reg.execute("create_task", {
        "classes": [
            {"name": "汽车", "prompt": "car"},
            {"name": "行人", "prompt": "person"},
        ],
        "tiling": False,
        "nms_iou": 0.5,
        "nms_containment": 0.7,
        "nms_seam_containment": 0.2,
    })
    assert out["ok"] is True
    method = out["spec"]["method"]
    assert method["nms_iou"] == pytest.approx(0.5)
    assert method["nms_containment"] == pytest.approx(0.7)
    assert method["nms_seam_containment"] == pytest.approx(0.2)
    for cls in out["spec"]["classes"]:
        assert "nms_iou" not in cls
        assert "nms_containment" not in cls
        assert "nms_seam_containment" not in cls
