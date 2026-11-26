"""复核信号的通用化：零检出门控、相对极小目标、灰区分数、clip 补分。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from annotate_ag.services.review_signals import (  # noqa: E402
    basic_signals,
    should_enqueue,
)


def test_zero_detection_gated_by_probe_absence_rate():
    rare = basic_signals(
        [], None, threshold=0.35, written=0,
        calibration={"expected_absence_rate": 0.4},
    )
    assert rare["zero_suspicious"] is False
    assert rare["review_score"] == 0.0
    assert not should_enqueue(rare, 0.5)

    usually_present = basic_signals(
        [], None, threshold=0.35, written=0,
        calibration={"expected_absence_rate": 0.0},
    )
    assert usually_present["zero_suspicious"] is True
    assert usually_present["review_score"] == 0.5
    assert should_enqueue(usually_present, 0.5)


def test_zero_detection_without_calibration_only_when_presence_is_high():
    no_info = basic_signals([], None, threshold=0.35, written=0)
    assert no_info["zero_suspicious"] is False
    assert not should_enqueue(no_info, 0.5)

    high_presence = basic_signals([], 0.8, threshold=0.35, written=0)
    assert high_presence["zero_suspicious"] is True
    assert should_enqueue(high_presence, 0.5)


def test_tiny_is_relative_to_image_and_probe():
    # 4K 图里的 20px 框：相对很小
    big = basic_signals(
        [{"bbox": [0, 0, 20, 20], "score": 0.9}], None, 0.35, 1,
        image_width=4000, image_height=3000,
    )
    assert big["tiny"] == 1
    assert should_enqueue(big, 0.5)

    # 400px 图里的 20px 框：相对正常
    small = basic_signals(
        [{"bbox": [0, 0, 20, 20], "score": 0.9}], None, 0.35, 1,
        image_width=400, image_height=300,
    )
    assert small["tiny"] == 0
    assert not should_enqueue(small, 0.5)

    # probe 说这类目标通常只有 5px 时，20px 不算极小
    calibrated = basic_signals(
        [{"bbox": [0, 0, 20, 20], "score": 0.9}], None, 0.35, 1,
        image_width=4000, image_height=3000,
        calibration={"small_box_px": 5.0},
    )
    assert calibrated["tiny"] == 0


def test_gray_floor_replaces_dead_low_conf():
    dets = [{"bbox": [0, 0, 100, 100], "score": 0.40}]
    gray = basic_signals(
        dets, None, threshold=0.35, written=1,
        calibration={"score_gray_floor": 0.45},
    )
    assert gray["gray"] == 1
    assert gray["review_score"] == 0.5
    assert should_enqueue(gray, 0.5)

    normal = basic_signals(
        dets, None, threshold=0.35, written=1,
        calibration={"score_gray_floor": 0.30},
    )
    assert normal["gray"] == 0

    just_below = basic_signals(
        dets, None, threshold=0.35, written=1,
        calibration={"score_gray_floor": 0.39},
    )
    assert just_below["gray"] == 0


def test_should_enqueue_consumes_threshold():
    dets = [{"bbox": [0, 0, 50, 50], "score": 0.9}]
    signals = basic_signals(
        dets, None, 0.35, 1,
        image_width=1000, image_height=1000,
        calibration={"score_gray_floor": 0.95},
    )
    assert signals["review_score"] == 0.5
    assert should_enqueue(signals, 0.5)
    assert not should_enqueue(signals, 0.6)
    assert not should_enqueue({"review_score": 0.0}, 0.0)


def _fake_det(**kwargs):
    return {"bbox": [0, 0, 50, 50], "score": 0.9, **kwargs}


def test_clip_low_only_counts_scored_detections():
    dets = [
        _fake_det(clip_score=0.10),
        _fake_det(clip_score=0.90),
        _fake_det(clip_score=0.0),
    ]
    signals = basic_signals(dets, None, 0.35, 3, clip_low=0.18)
    assert signals["clip_scored"] == 2
    assert signals["clip_low_count"] == 1
    assert signals["review_score"] == 0.5
    assert "裁剪-概念相似度低" in signals["reason"]
