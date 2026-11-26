"""复核队列的廉价信号与入队判定。

这里只做确定性计算，不接触数据库和 HTTP：
- ``basic_signals``：由检测结果 + per-task probe 校准值合成复核分；
- ``should_enqueue``：消费 ``verify.review_score_threshold``。

设计约束：**不按类别名写阈值**。per-task 校准值来自
``agent/tools.py`` 的 ``_review_calibration``（probe 的零检出率、框尺寸分位、
分数分位）；缺失时用全局保守默认值。
"""

from __future__ import annotations

from typing import Any

# 单个强信号即可达到默认阈值 0.5；两个弱信号叠加也可以。
_WEIGHT_GRAY = 0.5
_WEIGHT_TINY = 0.5
_WEIGHT_CLIP_LOW = 0.5
_WEIGHT_DEGENERATE = 0.3
_WEIGHT_ZERO = 0.5
_WEIGHT_PRESENCE = 0.2


def _cal(calibration: Any, key: str, default: Any = None) -> Any:
    """兼容 pydantic 模型 / dict / None。"""
    if calibration is None:
        return default
    if isinstance(calibration, dict):
        return calibration.get(key, default)
    return getattr(calibration, key, default)


def _effective_small_box(
    calibration: Any, image_width: int, image_height: int,
    small_box_ratio: float,
) -> float:
    """极小目标阈值：优先用 probe 的框短边低分位，但不超过图像短边的比例。"""
    dims = [int(v) for v in (image_width, image_height) if int(v or 0) > 0]
    cap = max(8.0, small_box_ratio * min(dims)) if dims else 8.0
    calibrated = _cal(calibration, "small_box_px")
    try:
        value = float(calibrated)
    except (TypeError, ValueError):
        value = cap
    if value <= 0:
        value = cap
    return min(value, cap)


def basic_signals(
    detections: list[dict],
    presence: float | None,
    threshold: float,
    written: int,
    *,
    image_width: int = 0,
    image_height: int = 0,
    calibration: Any = None,
    clip_low: float = 0.0,
    small_box_ratio: float = 0.02,
    zero_suspicious_absence_rate: float = 0.2,
) -> dict[str, Any]:
    """合成复核分。

    信号：
    - gray：分数低于 probe 的灰区下界（不是 ``score < task threshold``，
      后者在 adapter 已按阈值过滤后永远不成立）；
    - tiny：框短边小于 probe 的低分位/图像比例；
    - degenerate：长宽比 > 20；
    - clip_low：已补分的标注中 clip 相似度低于全局 ``clip_low``；
    - zero：零检出，但只在 probe 显示该类别“通常存在”时才可疑；
    - presence：SAM3 概念存在性低于 0.3。
    """
    gray_floor = _cal(calibration, "score_gray_floor")
    try:
        gray_floor_f = float(gray_floor) if gray_floor is not None else None
    except (TypeError, ValueError):
        gray_floor_f = None
    small_box = _effective_small_box(
        calibration, image_width, image_height, float(small_box_ratio),
    )

    gray = tiny = degenerate = 0
    clip_scored = clip_low_count = 0
    for d in detections:
        score = float(d.get("score", 0.0) or 0.0)
        if gray_floor_f is not None and score < gray_floor_f:
            gray += 1
        bbox = d.get("bbox") or [0, 0, 0, 0]
        w = float(bbox[2]) - float(bbox[0])
        h = float(bbox[3]) - float(bbox[1])
        if w > 0 and h > 0:
            if min(w, h) < small_box:
                tiny += 1
            if w / max(h, 1e-6) > 20 or h / max(w, 1e-6) > 20:
                degenerate += 1
        clip = float(d.get("clip_score") or 0.0)
        if clip > 0:
            clip_scored += 1
            if clip_low > 0 and clip < clip_low:
                clip_low_count += 1

    absence = _cal(calibration, "expected_absence_rate")
    try:
        absence_f = float(absence) if absence is not None else None
    except (TypeError, ValueError):
        absence_f = None
    if absence_f is not None:
        zero_suspicious = absence_f < float(zero_suspicious_absence_rate)
    else:
        # 没有 probe 校准时，只有 presence 明确说“概念存在”才把零检出错当成可疑
        zero_suspicious = presence is not None and float(presence) >= 0.3

    reasons: list[str] = []
    score = 0.0
    if gray:
        reasons.append(f"{gray} 个灰区分数目标")
        score += _WEIGHT_GRAY
    if tiny:
        reasons.append(f"{tiny} 个极小目标")
        score += _WEIGHT_TINY
    if clip_low_count:
        reasons.append(f"{clip_low_count} 条裁剪-概念相似度低")
        score += _WEIGHT_CLIP_LOW
    if degenerate:
        reasons.append(f"{degenerate} 个异常长宽比")
        score += _WEIGHT_DEGENERATE
    if written == 0 and zero_suspicious:
        reasons.append("零检出（probe 显示该类别通常存在）")
        score += _WEIGHT_ZERO
    elif written == 0:
        reasons.append("零检出（probe 显示该类缺失常见，不强制复核）")
    if presence is not None and float(presence) < 0.3:
        reasons.append(f"概念存在性低({float(presence):.2f})")
        score += _WEIGHT_PRESENCE

    return {
        "review_score": round(min(1.0, score), 3),
        "reason": "、".join(reasons) or "",
        "gray": gray,
        "tiny": tiny,
        "degenerate": degenerate,
        "clip_scored": clip_scored,
        "clip_low_count": clip_low_count,
        "zero": int(written == 0),
        "zero_suspicious": bool(zero_suspicious),
        "expected_absence_rate": absence_f,
        "small_box_px": round(small_box, 2),
        "score_gray_floor": gray_floor_f,
        "written": written,
        "presence": presence,
    }


def should_enqueue(signals: dict[str, Any], threshold: float) -> bool:
    """入队判定：有信号且分数达到配置阈值。"""
    score = float(signals.get("review_score") or 0.0)
    if score <= 0:
        return False
    return score >= max(0.0, float(threshold))
