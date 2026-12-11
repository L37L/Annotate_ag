"""逐类别 confidence / NMS 的 schema、worker 与复核信号。"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

from annotate_ag.schemas import TaskSpec
from annotate_ag.services.review_signals import (
    basic_signals,
    basic_signals_by_class,
)


def _spec(classes=None) -> TaskSpec:
    return TaskSpec.model_validate({
        "project_id": "p1",
        "images": {"source": "/tmp"},
        "classes": classes or [
            {"name": "汽车", "name_en": "car", "confidence": 0.5, "nms_iou": 0.4},
            {"name": "行人", "name_en": "person"},
        ],
        "method": {"confidence": 0.35},
    })


def test_resolved_class_params_falls_back_to_method():
    spec = _spec()
    car, person = spec.classes
    assert spec.resolved_class_params(car) == {
        "confidence": 0.5,
        "nms_iou": 0.4,
        "nms_containment": 0.85,
        "nms_seam_containment": 0.15,
    }
    assert spec.resolved_class_params(person) == {
        "confidence": 0.35,
        "nms_iou": 0.6,
        "nms_containment": 0.85,
        "nms_seam_containment": 0.15,
    }


class _Runtime:
    def get(self, name):
        return object()

    @contextlib.contextmanager
    def inference(self):
        yield

    @contextlib.contextmanager
    def oom_guard(self):
        yield


def _run_job_with_fake_annotate(monkeypatch, spec: TaskSpec):
    from worker import pull
    import worker.ops.annotate_batch as batch

    calls = []

    def fake_annotate(adapter, image, **kwargs):
        calls.append(kwargs)
        return [], {}

    monkeypatch.setattr(batch, "annotate_image", fake_annotate)
    monkeypatch.setattr(batch, "serialize_detections", lambda *a, **kw: ([], []))
    monkeypatch.setattr(
        "annotate_ag.utils.imageio.load_image_rgb",
        lambda path: SimpleNamespace(size=(100, 100)),
    )

    puller = pull.JobPuller.__new__(pull.JobPuller)
    puller.runtime = _Runtime()
    result = puller._run_job("/tmp/x.jpg", spec.model_dump(mode="json"))
    return calls, result


def test_run_job_passes_per_class_params(monkeypatch):
    calls, result = _run_job_with_fake_annotate(monkeypatch, _spec())

    assert calls[0]["confidence"] == 0.5
    assert calls[0]["nms_iou"] == 0.4
    assert calls[1]["confidence"] == 0.35
    assert calls[1]["nms_iou"] == 0.6
    assert result["timings"]["class_params"]["汽车"]["confidence"] == 0.5
    assert result["timings"]["class_params"]["行人"]["confidence"] == 0.35


def test_run_job_synonym_fallback_uses_class_params(monkeypatch):
    spec = _spec([
        {
            "name": "汽车", "name_en": "car",
            "synonyms_en": ["vehicle"],
            "confidence": 0.55,
            "nms_iou": 0.3,
        },
        {"name": "行人", "name_en": "person", "confidence": 0.25},
    ])

    from worker import pull
    import worker.ops.annotate_batch as batch

    calls = []

    def fake_annotate(adapter, image, **kwargs):
        calls.append(kwargs)
        # 第一次（car）零检出，第二次（car 的 synonym）有检出，
        # 第三次（person）零检出。
        if len(calls) == 2:
            return [SimpleNamespace(presence=None)], {}
        return [], {}

    monkeypatch.setattr(batch, "annotate_image", fake_annotate)
    monkeypatch.setattr(batch, "serialize_detections", lambda *a, **kw: ([], []))
    monkeypatch.setattr(
        "annotate_ag.utils.imageio.load_image_rgb",
        lambda path: SimpleNamespace(size=(100, 100)),
    )

    puller = pull.JobPuller.__new__(pull.JobPuller)
    puller.runtime = _Runtime()
    puller._run_job("/tmp/x.jpg", spec.model_dump(mode="json"))

    # car 主调用 + car 同义词兜底：参数必须一致
    assert calls[0]["confidence"] == 0.55
    assert calls[1]["confidence"] == 0.55
    assert calls[0]["nms_iou"] == 0.3
    assert calls[1]["nms_iou"] == 0.3
    # person 用自己的值
    assert calls[2]["confidence"] == 0.25


def test_per_class_signals_use_each_class_calibration():
    detections = [
        {"class_name": "汽车", "bbox": [0, 0, 100, 100], "score": 0.4},
        {"class_name": "行人", "bbox": [0, 0, 100, 100], "score": 0.7},
    ]
    merged = basic_signals_by_class(
        detections,
        thresholds={"汽车": 0.5, "行人": 0.3},
        calibrations={
            "汽车": {"score_gray_floor": 0.45},
            "行人": {"score_gray_floor": 0.2},
        },
    )
    assert merged["per_class"]["汽车"]["gray"] == 1
    assert merged["per_class"]["行人"]["gray"] == 0
    assert merged["review_score"] == 0.5
    assert "汽车" in merged["reason"]


def test_single_class_by_class_matches_basic_signals():
    dets = [{"class_name": "汽车", "bbox": [0, 0, 50, 50], "score": 0.9}]
    cal = {"score_gray_floor": 0.95}
    direct = basic_signals(
        dets, None, 0.35, 1,
        image_width=1000, image_height=1000, calibration=cal,
    )
    merged = basic_signals_by_class(
        dets, thresholds={"汽车": 0.35}, calibrations={"汽车": cal},
        image_width=1000, image_height=1000,
    )
    for key in ("review_score", "reason", "gray", "tiny", "written"):
        assert merged[key] == direct[key]


def test_zero_detection_is_judged_per_class():
    # 汽车零检出且 probe 说该类通常存在 -> 可疑；行人没有校准 -> 不可疑
    merged = basic_signals_by_class(
        [],
        thresholds={"汽车": 0.5, "行人": 0.35},
        calibrations={"汽车": {"expected_absence_rate": 0.0}},
        class_counts={"汽车": 0, "行人": 0},
    )
    assert merged["per_class"]["汽车"]["zero_suspicious"] is True
    assert merged["per_class"]["行人"]["zero_suspicious"] is False
    assert merged["review_score"] == 0.5
    assert "汽车" in merged["reason"]
