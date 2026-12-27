"""固定回归评测的指标口径单测（不依赖 API / GPU）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import bench_metrics as bm  # noqa: E402
from annotate_ag.utils import rle  # noqa: E402


def _box(cx1, cy1, cx2, cy2, name="x"):
    return bm.Instance(class_name=name, bbox=(cx1, cy1, cx2, cy2))


def _rect_mask(h, w, x1, y1, x2, y2):
    m = np.zeros((h, w), bool)
    m[y1:y2, x1:x2] = True
    return m


def test_prf_basic():
    out = bm.prf(8, 2, 2)
    assert out["precision"] == pytest.approx(0.8)
    assert out["recall"] == pytest.approx(0.8)
    assert out["iou"] == pytest.approx(8 / 12, abs=1e-4)
    assert out["f1"] == pytest.approx(0.8)


def test_bbox_and_mask_iou():
    assert bm.bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert bm.bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    # 10x10 与 10x10 错开 5px：交集 50，并集 150
    assert bm.bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    a = _rect_mask(20, 20, 2, 2, 12, 12)
    b = _rect_mask(20, 20, 2, 2, 12, 12)
    assert bm.mask_iou(a, b) == pytest.approx(1.0)
    c = _rect_mask(20, 20, 7, 2, 17, 12)
    assert bm.mask_iou(a, c) == pytest.approx(50 / 150)


def test_match_perfect_adjust_add_delete():
    preds = [
        _box(0, 0, 10, 10),
        _box(20, 0, 28, 10),       # 与 gt(20..30) IoU 0.8 -> adjust
        _box(60, 0, 70, 10),       # 无 GT -> delete
    ]
    gts = [
        _box(0, 0, 10, 10),        # perfect
        _box(20, 0, 30, 10),       # adjust
        _box(40, 0, 50, 10),       # 无预测 -> add
    ]
    m = bm.match_instances(preds, gts, match_iou=0.5, perfect_iou=0.9)
    assert m["perfect"] == 1
    assert m["adjust"] == 1
    assert m["add"] == 1
    assert m["delete"] == 1
    assert m["matched"] == 2


def test_match_threshold_boundary():
    preds = [_box(0, 0, 10, 10)]
    gts = [_box(5, 0, 15, 10)]      # IoU 0.333
    m = bm.match_instances(preds, gts, match_iou=0.5)
    assert m["matched"] == 0 and m["add"] == 1 and m["delete"] == 1
    m2 = bm.match_instances(preds, gts, match_iou=0.3)
    assert m2["matched"] == 1 and m2["adjust"] == 1


def test_match_class_mismatch():
    preds = [_box(0, 0, 10, 10, name="boat")]
    gts = [_box(0, 0, 10, 10, name="buoy")]
    m = bm.match_instances(preds, gts)
    assert m["matched"] == 0 and m["add"] == 1 and m["delete"] == 1


def test_match_one_to_one():
    preds = [_box(0, 0, 10, 10), _box(0, 0, 10, 10)]
    gts = [_box(0, 0, 10, 10)]
    m = bm.match_instances(preds, gts)
    assert m["perfect"] == 1
    assert m["delete"] == 1
    assert m["matched"] == 1


def test_semantic_gt_components_and_min_area():
    gt = np.zeros((120, 200), np.uint8)
    gt[10:30, 10:30] = 1     # 400 px
    gt[60:65, 60:70] = 1     # 50 px
    comps = bm.semantic_gt_components(gt == 1, "water", min_area=120)
    assert len(comps) == 1
    assert comps[0].bbox == (10, 10, 30, 30)
    assert int(comps[0].mask.sum()) == 400
    assert len(bm.semantic_gt_components(gt == 1, "water", min_area=0)) == 2


def test_load_yolo_gt(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text(
        "1 0.5 0.5 0.2 0.2\n"
        "10 0.25 0.25 0.1 0.1\n"
        "9 0.1 0.1 0.1 0.1\n",   # 未映射类别，忽略
        encoding="utf-8",
    )
    gts = bm.load_yolo_gt(label, {1: "boat", 10: "buoy"}, 100, 100)
    assert [g.class_name for g in gts] == ["boat", "buoy"]
    assert gts[0].bbox == pytest.approx((40, 40, 60, 60))
    assert gts[1].bbox == pytest.approx((20, 20, 30, 30))


def test_rasterize_fallbacks():
    shape = (20, 20)
    source = _rect_mask(*shape, 2, 2, 8, 8)
    encoded = rle.encode(source)
    by_mask = bm.rasterize({"mask_index": 0}, [encoded], shape)
    assert by_mask is not None and np.array_equal(by_mask, source)

    by_poly = bm.rasterize(
        {"polygon_json": [[2, 2], [8, 2], [8, 8], [2, 8]]}, [], shape,
    )
    assert by_poly is not None and by_poly[4, 4] and not by_poly[0, 0]

    by_box = bm.rasterize(
        {"bbox_x1": 2, "bbox_y1": 2, "bbox_x2": 8, "bbox_y2": 8}, [], shape,
    )
    # 与现有 eval 脚本一致，bbox 边界按闭区间处理（2..8 含两端 -> 7×7）
    assert by_box is not None and by_box[4, 4] and by_box.sum() == 49

    assert bm.rasterize({}, [], shape) is None


def test_pixel_counts():
    gt = _rect_mask(20, 20, 0, 0, 10, 10)
    pred = _rect_mask(20, 20, 5, 0, 15, 10)
    out = bm.pixel_counts([pred], gt)
    assert out["tp"] == 50
    assert out["fp"] == 50
    assert out["fn"] == 50
    assert out["iou"] == pytest.approx(50 / 150, abs=1e-4)


def test_summarize_rows_and_correction():
    rows = [
        {"gt": 2, "pred": 2, "matched": 2, "perfect": 1, "adjust": 1,
         "add": 0, "delete": 0},
        {"gt": 1, "pred": 2, "matched": 1, "perfect": 1, "adjust": 0,
         "add": 0, "delete": 1},
    ]
    s = bm.summarize_rows(rows)
    assert s["gt"] == 3 and s["pred"] == 4 and s["matched"] == 3
    assert s["perfect"] == 2 and s["adjust"] == 1 and s["delete"] == 1
    assert s["recall"] == pytest.approx(1.0)
    assert s["precision"] == pytest.approx(0.75)
    # (add 0 + delete 1 + adjust 1) / (gt 3 + delete 1)
    assert s["correction_rate"] == pytest.approx(0.5)
    assert s["images_with_gt"] == 2
    assert s["images_zero_pred_with_gt"] == 0
    assert s["zero_rate"] == 0.0


def test_zero_detection_rate():
    rows = [
        {"gt": 2, "pred": 0, "matched": 0, "perfect": 0, "adjust": 0,
         "add": 2, "delete": 0},
        {"gt": 0, "pred": 0, "matched": 0, "perfect": 0, "adjust": 0,
         "add": 0, "delete": 0},
        {"gt": 1, "pred": 1, "matched": 1, "perfect": 1, "adjust": 0,
         "add": 0, "delete": 0},
    ]
    s = bm.summarize_rows(rows)
    assert s["images_with_gt"] == 2
    assert s["images_zero_pred_with_gt"] == 1
    assert s["zero_rate"] == pytest.approx(0.5)


def test_review_metrics():
    task_sets = [
        ({1, 2}, {1, 2, 3}),
        (set(), {4}),
        ({5}, set()),
    ]
    m = bm.review_metrics(task_sets)
    assert m["flagged"] == 3
    assert m["error_images"] == 4
    assert m["hit"] == 2
    assert m["hit_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["recall"] == pytest.approx(0.5)
    assert m["missed_errors"] == 2
    assert m["false_flags"] == 1
    assert bm.review_metrics([])["hit_rate"] is None


def test_summarize_rows_error_severity():
    rows = [
        {"gt": 10, "pred": 10, "matched": 10, "perfect": 10, "adjust": 0,
         "add": 0, "delete": 0},
        {"gt": 10, "pred": 10, "matched": 7, "perfect": 7, "adjust": 0,
         "add": 0, "delete": 3},
        {"gt": 10, "pred": 10, "matched": 9, "perfect": 9, "adjust": 0,
         "add": 0, "delete": 1},
    ]
    s = bm.summarize_rows(
        rows, error_min_instances=2, error_min_fraction=0.0,
    )
    assert s["error_images"] == 2
    assert s["severe_error_images"] == 1
    # fraction 阈值：3/10 也算严重，1/10 不算
    s2 = bm.summarize_rows(
        rows, error_min_instances=1, error_min_fraction=0.2,
    )
    assert s2["severe_error_images"] == 1


def test_review_metrics_at_budget():
    task_items = [
        (
            [(1, 0.9), (2, 0.5), (3, 0.1), (4, 0.0)],
            {1, 3}, 4,
        ),
        (
            [(5, 0.8), (6, 0.2)],
            {6}, 2,
        ),
    ]
    out = bm.review_metrics_at_budget(task_items, [0.25, 0.5, 1.0])
    assert out["0.25"]["flagged"] == 2  # 每个任务各 1 张
    assert out["0.25"]["hit"] == 1     # 只有图 1 是错误图
    assert out["0.25"]["recall"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["0.50"]["flagged"] == 3
    assert out["0.50"]["hit"] == 1
    assert out["1.00"]["flagged"] == 6
    assert out["1.00"]["hit"] == 3
    assert out["1.00"]["recall"] == pytest.approx(1.0)


def test_marginal_precision():
    assert bm.marginal_precision(2124, 2014, 7167, 5285) == pytest.approx(
        110 / 1882, abs=1e-4,
    )
    assert bm.marginal_precision(10, 10, 100, 100) is None
    assert bm.marginal_precision(10, 10, 50, 100) is None


def test_duplicate_pairs_detects_overlap_only_same_class():
    preds = [
        _box(0, 0, 10, 10, name="car"),
        _box(1, 0, 11, 10, name="car"),     # IoU 9/11 > 0.5
        _box(40, 40, 50, 50, name="car"),   # 与上面都不重叠
        _box(1, 0, 11, 10, name="person"),  # 同类名才算重复
    ]
    assert bm.duplicate_pairs(preds) == 1
    assert bm.duplicate_pairs(preds, iou_threshold=0.9) == 0


def test_class_image_metrics_includes_dup_pairs():
    preds = [_box(0, 0, 10, 10, "car"), _box(1, 0, 11, 10, "car")]
    row = bm.class_image_metrics("car", preds, [])
    assert row["pred"] == 2 and row["dup_pairs"] == 1
    s = bm.summarize_rows([row])
    assert s["dup_pairs"] == 1 and s["dup_images"] == 1


def test_merge_summaries():
    a = bm.summarize_rows([
        {"gt": 2, "pred": 2, "matched": 2, "perfect": 2, "adjust": 0,
         "add": 0, "delete": 0,
         "pixel": {"tp": 10, "fp": 0, "fn": 0}},
    ])
    b = bm.summarize_rows([
        {"gt": 1, "pred": 1, "matched": 1, "perfect": 0, "adjust": 1,
         "add": 0, "delete": 0,
         "pixel": {"tp": 5, "fp": 5, "fn": 0}},
    ])
    merged = bm.merge_summaries([a, b], name="all")
    assert merged["gt"] == 3 and merged["matched"] == 3
    assert merged["pixel"]["tp"] == 15 and merged["pixel"]["fp"] == 5
    assert merged["images"] == 2
    assert merged["correction_rate"] == pytest.approx(1 / 3, abs=1e-4)


def _timing(images, engine_s, wall_s, encode_s, text_s, hit_rate, gnd):
    return {
        "images": images, "missing": 0, "engine_s": engine_s,
        "engine_per_image_s": round(engine_s / images, 4),
        "p50_s": None, "p90_s": None,
        "wall_s": wall_s,
        "wall_per_image_s": round(wall_s / images, 4),
        "stages": {"encode_s": encode_s, "text_s": text_s},
        "stage_share": {},
        "encode_cache_hit_rate": hit_rate,
        "grounding_calls_per_image": gnd,
    }


def test_merge_timings_weighted():
    a = _timing(10, 20.0, 30.0, 10.0, 2.0, 0.5, 2.0)
    b = _timing(30, 30.0, 50.0, 12.0, 3.0, 0.0, 1.0)
    merged = bm.merge_timings([a, b, None])
    assert merged["images"] == 40
    assert merged["engine_s"] == pytest.approx(50.0)
    assert merged["engine_per_image_s"] == pytest.approx(1.25)
    assert merged["wall_per_image_s"] == pytest.approx(2.0)
    assert merged["stages"]["encode_s"] == pytest.approx(22.0)
    assert merged["stage_share"]["encode_s"] == pytest.approx(0.44)
    assert merged["encode_cache_hit_rate"] == pytest.approx(0.125)
    assert merged["grounding_calls_per_image"] == pytest.approx(1.25)
    # 合并层不伪造百分位
    assert merged["p50_s"] is None and merged["p90_s"] is None


def test_merge_timings_empty():
    assert bm.merge_timings([None, {}]) is None


def test_merge_summaries_carries_timing():
    a = bm.summarize_rows([{"gt": 1, "pred": 1, "matched": 1}])
    b = bm.summarize_rows([{"gt": 1, "pred": 1, "matched": 1}])
    a["timing"] = _timing(1, 2.0, 3.0, 1.0, 0.2, 1.0, 2.0)
    b["timing"] = _timing(1, 4.0, 5.0, 2.0, 0.4, 0.0, 2.0)
    merged = bm.merge_summaries([a, b], name="all")
    assert merged["timing"]["images"] == 2
    assert merged["timing"]["engine_per_image_s"] == pytest.approx(3.0)


def test_load_voc_gt_maps_names_and_scales(tmp_path):
    xml = tmp_path / "000001.xml"
    xml.write_text(
        """<?xml version="1.0" ?>
<annotation>
  <size><width>1280</width><height>1024</height></size>
  <object>
    <name>person</name>
    <bndbox><xmin>64</xmin><ymin>100</ymin><xmax>128</xmax><ymax>300</ymax></bndbox>
  </object>
  <object>
    <name>car</name>
    <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox>
  </object>
</annotation>""",
        encoding="utf-8",
    )
    # 图片被缩小到一半：框坐标也应同比缩放
    out = bm.load_voc_gt(xml, {"person": "person"}, width=640, height=512)
    assert len(out) == 1
    assert out[0].class_name == "person"
    assert out[0].bbox == pytest.approx((32.0, 50.0, 64.0, 150.0))


def test_feedback_metrics_mix_and_review_rates():
    out = bm.feedback_metrics({
        "missed_detection": 3,
        "false_positive": 1,
        "class_confusion": 2,
        "boundary_adjust": 2,
        "box_adjust": 2,
        "confirmed": 6,
        "marked_fixed": 3,
        "ignored": 1,
        "note": 4,
    })
    assert out["total"] == 24
    assert out["corrections"] == 10
    assert out["review_actions"] == 10
    assert out["correction_mix"]["missed_detection"] == pytest.approx(0.3)
    assert out["correction_mix"]["class_confusion"] == pytest.approx(0.2)
    assert out["review_accept_rate"] == pytest.approx(0.6)
    assert out["review_fix_rate"] == pytest.approx(0.3)
    empty = bm.feedback_metrics({})
    assert empty["corrections"] == 0
    assert empty["review_accept_rate"] is None
