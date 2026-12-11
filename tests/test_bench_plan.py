"""固定回归评测的流程层测试：抽样、Agent 计划校验、状态比较、历史行、复核过滤。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "scripts", ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import bench_regression as br  # noqa: E402
from annotate_ag.services import repository as repo  # noqa: E402


def _make_dataset(root: Path, n: int = 5):
    images = root / "images"
    gts = root / "gt"
    images.mkdir(parents=True)
    gts.mkdir(parents=True)
    for i in range(n):
        name = f"{i:03d}.png"
        Image.new("RGB", (32, 24), (10 + i, 20, 30)).save(images / name)
        mask = np.zeros((24, 32), np.uint8)
        mask[4:12, 4:16] = 1
        Image.fromarray(mask).save(gts / name)
    return {
        "root": str(root),
        "images_dir": "images",
        "gt_dir": "gt",
        "gt_type": "semantic",
        "sample": 3,
        "min_instance_area": 10,
        "classes": {"water": {"gt_value": 1, "prompt": "water"}},
    }


def test_sample_is_deterministic(tmp_path):
    cfg = {
        "seed": 42,
        "datasets": {"ds": _make_dataset(tmp_path)},
    }
    first = br._sample(cfg)
    second = br._sample(cfg)
    assert first == second
    assert first["ds"]["count"] == 3
    assert len(first["ds"]["images"]) == 3
    assert all((tmp_path / "gt" / f"{Path(n).stem}.png").exists()
               for n in first["ds"]["images"])


def test_choose_answer_prefers_explicit_targets():
    folder = "/data/regression/images/gqyyz"
    assert br._choose_answer(
        {"question": "用哪个文件夹？", "options": []},
        folder=folder, class_name="water", prompt="water",
        default="按你的建议继续。",
    ) == folder
    assert br._choose_answer(
        {"question": "类别名用哪个？", "options": []},
        folder=folder, class_name="water", prompt="water",
        default="按你的建议继续。",
    ) == "water"
    assert br._choose_answer(
        {"question": "置信度阈值？", "options": []},
        folder=folder, class_name="car", prompt="car",
        default="按你的建议继续。",
    ) == "0.35"
    assert br._choose_answer(
        {"question": "怎么处理？", "options": ["继续全部", "只做 10 张"]},
        folder=folder, class_name="car", prompt="car",
        default="按你的建议继续。",
    ) == "继续全部"
    assert br._choose_answer(
        {"question": "还有问题吗？", "options": []},
        folder=folder, class_name="car", prompt="car",
        default="按你的建议继续。",
    ) == "按你的建议继续。"


def test_fix_plan_spec_forces_images_and_keeps_agent_params(tmp_path):
    folder = tmp_path / "images" / "cityscapes"
    folder.mkdir(parents=True)
    original = {
        "intent": "annotate",
        "images": {"source": "/wrong/folder", "limit": 20},
        "classes": [{
            "name": "汽车", "name_en": "car", "synonyms_en": ["vehicle"],
        }],
        "method": {
            "type": "text_prompt", "prompt": "car", "confidence": 0.5,
            "tiling": {"enabled": True}, "precision": "precise",
        },
        "verification": {
            "enabled": True, "level": "basic",
            "review": {"expected_absence_rate": 0.1, "small_box_px": 12,
                       "score_gray_floor": 0.45, "probe_n": 12},
        },
    }
    fixed, notes = br._fix_plan_spec(
        original, pid="p1", folder=folder, class_name="car",
        prompt="car", image_ids=[1, 2, 3],
    )
    assert fixed["images"] == {"source": str(folder), "image_ids": [1, 2, 3]}
    assert fixed["classes"][0]["name"] == "car"
    assert fixed["classes"][0]["name_en"] == "car"
    assert fixed["classes"][0]["synonyms_en"] == ["vehicle"]
    # Agent 的推理参数必须保留
    assert fixed["method"]["confidence"] == 0.5
    assert fixed["method"]["tiling"]["enabled"] is True
    assert fixed["method"]["precision"] == "precise"
    assert fixed["verification"]["review"]["expected_absence_rate"] == 0.1
    assert fixed["verification"]["review"]["probe_n"] == 12
    assert fixed["project_id"] == "p1"
    assert any("图片集已修正" in n for n in notes)


def _compare_cfg():
    return {"tolerances": {
        "recall_drop": 0.02, "iou_drop": 0.01, "review_recall_drop": 0.02,
        "precision_drop": 0.05, "correction_rise": 0.02,
    }}


def _overall(**overrides):
    base = {
        "recall": 0.65, "precision": 0.30, "matched": 2100, "pred": 7000,
        "correction_rate": 0.93,
        "pixel": {"iou": 0.95}, "review": {"recall": 0.2},
    }
    base.update(overrides)
    return base


def test_compare_skips_review_recall_when_policy_version_differs():
    baseline = {
        "overall": _overall(matched=2014, pred=5285, recall=0.62,
                            precision=0.38, correction_rate=0.92,
                            pixel={"iou": 0.95}, review={"recall": 0.08}),
    }
    agg = {"overall": _overall(), "groups": {}}
    out = br._compare(baseline, agg, _compare_cfg())
    assert out["review_comparable"] is False
    assert out["deltas"]["review_recall"] is None
    assert any("复核策略" in w for w in out["warnings"])
    assert out["deltas"]["marginal_precision"] == round(86 / 1715, 4)


def test_compare_marginal_precision_and_policy_version():
    baseline = {
        "review_policy_version": br.REVIEW_POLICY_VERSION,
        "overall": _overall(matched=2014, pred=5285, recall=0.62,
                            precision=0.38, correction_rate=0.92,
                            pixel={"iou": 0.95}, review={"recall": 0.08}),
    }
    agg = {"overall": _overall(), "groups": {}}
    out = br._compare(baseline, agg, _compare_cfg())
    assert out["review_comparable"] is True
    assert out["deltas"]["review_recall"] is not None
    # (2100-2014)/(7000-5285) = 86/1715
    assert out["deltas"]["marginal_precision"] == round(86 / 1715, 4)


def test_baseline_defaults_fill_worker_and_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(br, "ROOT", tmp_path)
    run_dir = tmp_path / "data/benchmarks/r1"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({
        "worker": {"info": {"gpu": "A6000", "dtype": "bfloat16"}},
    }), encoding="utf-8")
    cfg = {"datasets": {"ds": {"classes": {
        "a": {"kind": "thing"}, "w": {"kind": "stuff"},
    }}}}
    baseline = {
        "run_id": "r1",
        "classes": {
            "ds/a": {"gt": 2, "pred": 2, "matched": 2, "perfect": 2,
                     "adjust": 0, "add": 0, "delete": 0},
            "ds/w": {"gt": 3, "pred": 3, "matched": 3, "perfect": 3,
                     "adjust": 0, "add": 0, "delete": 0},
        },
    }
    out = br._baseline_with_defaults(cfg, baseline)
    assert out["worker"]["info"]["gpu"] == "A6000"
    assert out["groups"]["thing"]["gt"] == 2
    assert out["groups"]["stuff"]["gt"] == 3
    assert out["groups"]["thing"]["kind"] == "thing"


def test_render_report_includes_new_sections():
    meta = {
        "run_id": "r1", "date": "2026-11-26 00:00:00", "change": "test",
        "mode": "agent", "git": {"commit": "abc", "dirty_lines": 0},
    }
    agg = {
        "overall": {
            "recall": 0.6, "precision": 0.3, "correction_rate": 0.9,
            "pixel": {"iou": 0.95}, "review": {"hit_rate": 0.6, "recall": 0.2},
            "review_budget": {"0.20": {"recall": 0.3}},
            "severe_error_images": 12, "gt": 10, "pred": 20, "matched": 6,
        },
        "classes": {}, "datasets": {},
        "groups": {"thing": {
            "images": 1, "gt": 10, "recall": 0.6, "precision": 0.3,
            "pixel": {"iou": 0.95}, "severe_error_images": 12,
            "correction_rate": 0.9,
        }},
    }
    comparison = {
        "status": "mixed", "deltas": {"marginal_precision": 0.058},
        "warnings": ["baseline 复核策略版本不同"], "device_mismatch": True,
    }
    report = br._render_report({}, meta, agg, comparison, {})
    assert "严重错误" in report
    assert "复核召回@20%" in report
    assert "thing" in report
    assert "警告" in report
    assert "device_mismatch" in report


def test_device_mismatch_detects_gpu_or_dtype_change():
    baseline = {"worker": {"info": {"gpu": "A6000", "dtype": "bfloat16"}}}
    same = {"worker": {"info": {"gpu": "A6000", "dtype": "bfloat16"}}}
    other = {"worker": {"info": {"gpu": "2080 Ti", "dtype": "float16"}}}
    assert br._device_mismatch(baseline, same) is False
    assert br._device_mismatch(baseline, other) is True
    assert br._device_mismatch(None, same) is None


def test_fix_plan_spec_no_notes_when_plan_already_correct(tmp_path):
    folder = tmp_path / "images" / "gqyyz"
    folder.mkdir(parents=True)
    original = {
        "images": {"source": str(folder)},
        "classes": [{"name": "water", "name_en": "water"}],
        "method": {"prompt": "water", "confidence": 0.35,
                   "tiling": {"enabled": False}, "precision": "standard"},
    }
    fixed, notes = br._fix_plan_spec(
        original, pid="p1", folder=folder, class_name="water",
        prompt="water", image_ids=[7],
    )
    assert fixed["images"]["image_ids"] == [7]
    assert fixed["classes"][0]["name"] == "water"
    assert notes == []


def _agg(recall, iou, review_recall, correction=0.3, precision=0.4):
    return {"overall": {
        "recall": recall, "precision": precision,
        "pixel": {"iou": iou},
        "review": {"recall": review_recall},
        "correction_rate": correction,
    }}


def test_compare_status():
    cfg = {"tolerances": {
        "recall_drop": 0.02, "iou_drop": 0.01, "review_recall_drop": 0.02,
        "precision_drop": 0.05, "correction_rise": 0.02,
    }}
    base = _agg(0.60, 0.90, 0.50)
    base["review_policy_version"] = br.REVIEW_POLICY_VERSION
    assert br._compare(None, _agg(0.6, 0.9, 0.5), cfg)["status"] == "no-baseline"
    assert br._compare(base, _agg(0.63, 0.91, 0.50), cfg)["status"] == "improved"
    assert br._compare(base, _agg(0.55, 0.88, 0.50), cfg)["status"] == "regression"
    assert br._compare(base, _agg(0.60, 0.90, 0.45), cfg)["status"] == "regression"
    assert br._compare(base, _agg(0.605, 0.895, 0.49), cfg)["status"] == "ok"
    # 召回涨但精确率大跌：多检换召回，不能算 improved
    mixed = br._compare(base, _agg(0.63, 0.90, 0.50, precision=0.30), cfg)
    assert mixed["status"] == "mixed"
    assert any("精确率" in r for r in mixed["reasons"])
    # 召回不变但人工修正率明显上升：人工成本变高
    assert br._compare(
        base, _agg(0.60, 0.90, 0.50, correction=0.35), cfg,
    )["status"] == "regression"
    # 修正率明显下降本身就是收益
    assert br._compare(
        base, _agg(0.60, 0.90, 0.50, correction=0.27), cfg,
    )["status"] == "improved"


ORDER = [
    "cityscapes/car", "cityscapes/person", "cityscapes/bicycle",
    "cityscapes/traffic sign", "gqyyz/water", "yz_seg/water",
    "yz_detect/boat", "yz_detect/buoy",
]


def test_existing_agent_task_matches_image_set(monkeypatch):
    """同名同数量的不同数据集任务不能被误复用（gqyyz/water vs yz_seg/water）。"""
    tasks = [
        {"id": "t1", "state": "done", "total": 100,
         "spec_json": {"classes": [{"name": "water"}]}},
        {"id": "t2", "state": "done", "total": 100,
         "spec_json": {"classes": [{"name": "water"}]}},
        {"id": "t3", "state": "done", "total": 100,
         "spec_json": {"classes": [{"name": "water"}]}},
    ]
    ids = {
        "t1": set(range(0, 100)),
        "t2": set(range(100, 200)),
        "t3": set(range(100, 200)),
    }
    monkeypatch.setattr(br, "list_tasks", lambda api, pid: tasks)
    monkeypatch.setattr(br, "task_image_ids", lambda api, tid: ids[tid])
    # 图片集不同：不能复用
    assert br._existing_agent_task(None, "p", "water", set(range(200, 300))) is None
    # 类别不同：不能复用
    assert br._existing_agent_task(None, "p", "boat", set(range(100, 200))) is None
    # 类别 + 图片集相同：复用第一个匹配
    found = br._existing_agent_task(None, "p", "water", set(range(100, 200)))
    assert found is not None and found["id"] == "t2"


def test_record_doc_inserts_history_row(tmp_path, monkeypatch):
    doc = tmp_path / "docs/spec/benchmarks.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "# benchmark\n\n"
        "| 日期 | run_id | 类型 | 变更内容 | car | person | bicycle | traffic sign | "
        "gqyyz water | yz_seg water | boat | buoy | 总召回 | 像素 IoU | 零检出率 | "
        "复核命中率 | 复核召回率 | 修正率 | Agent 计划摘要 | 状态 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "<!-- BENCH_HISTORY_END -->\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(br, "ROOT", tmp_path)
    cfg = {"doc": "docs/spec/benchmarks.md"}
    meta = {"date": "2026-11-26 10:00:00", "run_id": "r1",
            "mode": "agent", "change": "test | change"}
    agg = {
        "overall": {
            "recall": 0.5, "pixel": {"iou": 0.9}, "zero_rate": 0.1,
            "review": {"hit_rate": 0.4, "recall": 0.3},
            "correction_rate": 0.2,
            "timing": {"engine_per_image_s": 1.2345},
        },
        "classes": {key: {"recall": 0.5} for key in ORDER},
    }
    br.record_doc(cfg, meta, agg, {"status": "ok"}, plan_summary="car:conf=0.35")
    text = doc.read_text(encoding="utf-8")
    assert "| 2026-11-26 | `r1` | agent | test / change |" in text
    assert "| 0.500 | 0.900 | 0.100 | 0.400 | 0.300 | 0.200 | 1.234 |" in text
    assert text.index("**ok**") < text.index("<!-- BENCH_HISTORY_END -->")

    # 老任务没有 timing：该列写 "—"，列数不能错位
    agg["overall"]["timing"] = None
    br.record_doc(cfg, meta, agg, {"status": "ok"}, plan_summary="")
    text = doc.read_text(encoding="utf-8")
    assert "| 0.200 | — | — |" in text


def test_review_items_filter_by_task(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    task_a = repo.create_task(project_id, {"classes": [{"name": "water"}]},
                              image_ids=[image_id])
    task_b = repo.create_task(project_id, {"classes": [{"name": "water"}]},
                              image_ids=[image_id])
    repo.upsert_review_item(image_id, task_a["id"], "A", 0.5, {"kind": "x"})
    repo.upsert_review_item(image_id, task_b["id"], "B", 0.5, {"kind": "x"})
    only_a = repo.list_review_items(project_id, task_id=task_a["id"])
    only_b = repo.list_review_items(project_id, task_id=task_b["id"])
    assert [r["reason"] for r in only_a] == ["A"]
    assert [r["reason"] for r in only_b] == ["B"]
    assert len(repo.list_review_items(project_id)) == 2
