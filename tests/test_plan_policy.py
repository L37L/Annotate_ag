"""probe 驱动的阈值/分块/复核校准策略（纯函数）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from annotate_ag.agent.tools import (  # noqa: E402
    _normalize_thresholds,
    _recommend_confidence,
    _review_calibration,
    _threshold_scan,
    _tiling_advice,
)

POLICY = {
    "min_zero_gain": 0.10,
    "max_det_inflation": 2.0,
    "max_score_drop": 0.10,
    "max_clip_margin_drop": 0.05,
    "max_low_margin_rate_increase": 0.25,
    "max_box_ratio_for_tiling": 0.15,
    "zero_rate_target": 0.10,
    "gray_quantile": 0.10,
    "small_box_quantile": 0.10,
    "gray_band_max": 0.20,
}


def test_normalize_thresholds():
    assert _normalize_thresholds([0.5, 0.35, 0.5, 2.0, -1]) == [0.01, 0.35, 0.5, 1.0]
    assert _normalize_thresholds(None) == []


def test_threshold_scan_counts():
    rows = _threshold_scan(
        [[0.3, 0.5, 0.8], [0.1]], [0.35, 0.5, 0.8],
    )
    assert [r["total_detections"] for r in rows] == [2, 2, 1]
    assert [r["images_with_zero_detection"] for r in rows] == [1, 1, 1]
    assert rows[0]["zero_rate"] == 0.5
    assert rows[0]["mean_per_image"] == 1.0


def test_recommend_confidence_prefers_lowest_that_meets_zero_target():
    stats = {
        "confidence": 0.35,
        "threshold_scan": [
            {"threshold": 0.35, "zero_rate": 0.25, "total_detections": 30, "mean_per_image": 2.5},
            {"threshold": 0.45, "zero_rate": 0.08, "total_detections": 12, "mean_per_image": 1.0},
            {"threshold": 0.55, "zero_rate": 0.08, "total_detections": 6, "mean_per_image": 0.5},
        ],
    }
    out = _recommend_confidence(stats, POLICY)
    assert out["confidence"] == 0.45
    assert "0.45" in out["reason"]


def test_recommend_confidence_falls_back_to_knee():
    stats = {
        "confidence": 0.35,
        "threshold_scan": [
            {"threshold": 0.35, "zero_rate": 0.5, "total_detections": 30},
            {"threshold": 0.45, "zero_rate": 0.4, "total_detections": 28},
            {"threshold": 0.55, "zero_rate": 0.3, "total_detections": 5},
        ],
    }
    out = _recommend_confidence(stats, POLICY)
    assert out["confidence"] == 0.55
    assert "拐点" in out["reason"]


def test_tiling_advice_rejects_detection_inflation():
    off = {
        "total_detections": 6, "zero_rate": 0.5,
        "median_of_medians_score": 0.60, "clip_margin_median": 0.07,
        "low_clip_margin_count": 2, "clip_scored": 6,
    }
    on = {
        "total_detections": 30, "zero_rate": 0.167,
        "median_of_medians_score": 0.477, "clip_margin_median": -0.055,
        "low_clip_margin_count": 8, "clip_scored": 8,
    }
    advice = _tiling_advice(off, on, POLICY)
    assert advice["enabled"] is False
    assert "检出膨胀" in advice["reason"]
    assert advice["metrics"]["det_inflation"] > 4


def test_tiling_advice_accepts_clear_gain_without_inflation():
    off = {
        "total_detections": 20, "zero_rate": 0.30,
        "median_of_medians_score": 0.70, "clip_margin_median": 0.10,
        "low_clip_margin_count": 1, "clip_scored": 20,
    }
    on = {
        "total_detections": 28, "zero_rate": 0.05,
        "median_of_medians_score": 0.66, "clip_margin_median": 0.08,
        "low_clip_margin_count": 2, "clip_scored": 28,
    }
    advice = _tiling_advice(off, on, POLICY)
    assert advice["enabled"] is True
    assert advice["metrics"]["zero_gain"] == 0.25


def test_tiling_advice_rejects_already_large_targets():
    """水面这类大区域：即使零检出有改善，目标本身已够大，分块只会拆碎。"""
    off = {
        "total_detections": 103, "zero_rate": 0.5,
        "median_of_medians_score": 0.90, "clip_margin_median": 0.10,
        "low_clip_margin_count": 1, "clip_scored": 20,
        "box_min_side_ratio_p50": 0.42,
    }
    on = {
        "total_detections": 277, "zero_rate": 0.05,
        "median_of_medians_score": 0.88, "clip_margin_median": 0.08,
        "low_clip_margin_count": 2, "clip_scored": 28,
        "box_min_side_ratio_p50": 0.60,
    }
    advice = _tiling_advice(off, on, POLICY)
    assert advice["enabled"] is False
    assert "目标短边" in advice["reason"]
    assert advice["metrics"]["box_min_side_ratio_p50"] == 0.42


def test_tiling_advice_allows_small_targets():
    off = {
        "total_detections": 20, "zero_rate": 0.30,
        "median_of_medians_score": 0.70, "clip_margin_median": 0.10,
        "low_clip_margin_count": 1, "clip_scored": 20,
        "box_min_side_ratio_p50": 0.04,
    }
    on = {
        "total_detections": 28, "zero_rate": 0.05,
        "median_of_medians_score": 0.66, "clip_margin_median": 0.08,
        "low_clip_margin_count": 2, "clip_scored": 28,
        "box_min_side_ratio_p50": 0.07,
    }
    advice = _tiling_advice(off, on, POLICY)
    assert advice["enabled"] is True
    assert advice["metrics"]["box_min_side_ratio_p50"] == 0.04


def test_review_calibration_uses_probe_distribution():
    stats = {
        "confidence": 0.35,
        "sampled": 12,
        "images_with_zero_detection": 4,
        "zero_rate": 0.333,
        "score_quantiles": {"p10": 0.40, "p25": 0.5},
        "box_min_side_quantiles": {"p10": 12.5, "p25": 20.0},
    }
    cal = _review_calibration(stats, POLICY)
    assert cal["expected_absence_rate"] == round(5 / 14, 4)
    assert cal["small_box_px"] == 12.5
    assert cal["score_gray_floor"] == 0.40
    assert cal["probe_n"] == 12


def test_review_calibration_expected_mean_near_task_threshold():
    stats = {
        "confidence": 0.35,
        "sampled": 12,
        "mean_per_image": 2.0,
        "threshold_scan": [
            {"threshold": 0.35, "zero_rate": 0.1, "mean_per_image": 2.0},
            {"threshold": 0.50, "zero_rate": 0.3, "mean_per_image": 0.8},
        ],
    }
    assert _review_calibration(stats, POLICY, threshold=0.5)[
        "expected_mean_per_image"
    ] == 0.8
    assert _review_calibration(stats, POLICY, threshold=0.35)[
        "expected_mean_per_image"
    ] == 2.0
    # 没有 threshold_scan 时用顶层均值
    assert _review_calibration(
        {"sampled": 12, "mean_per_image": 1.5}, POLICY, threshold=0.5,
    )["expected_mean_per_image"] == 1.5


def test_review_calibration_gray_floor_clamped_and_empty():
    stats = {
        "confidence": 0.35,
        "sampled": 12,
        "images_with_zero_detection": 0,
        "score_quantiles": {"p10": 0.90},
        "box_min_side_quantiles": {},
    }
    cal = _review_calibration(stats, POLICY)
    assert cal["score_gray_floor"] == 0.55  # threshold + gray_band_max
    assert cal["small_box_px"] is None
    empty = _review_calibration({}, POLICY)
    assert empty["expected_absence_rate"] is None
    assert empty["score_gray_floor"] is None
