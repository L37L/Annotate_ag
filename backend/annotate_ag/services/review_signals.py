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
# 数量异常是「多检」的直接证据：城市类误检分数常在 0.9+，灰区信号抓不到，
# 但每图检出数会明显偏离 probe 分布。
_WEIGHT_COUNT_HIGH = 0.5
_WEIGHT_DUP = 0.3


def _box_overlap_stats(
    a: list[float], b: list[float],
) -> tuple[float, float]:
    """(IoU, 包含度)，只算框。"""
    ax1, ay1, ax2, ay2 = (float(v) for v in a[:4])
    bx1, by1, bx2, by2 = (float(v) for v in b[:4])
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    smaller = min(area_a, area_b)
    return (
        inter / union if union > 0 else 0.0,
        inter / smaller if smaller > 0 else 0.0,
    )


def count_duplicate_pairs(
    detections: list[dict], iou_threshold: float = 0.5,
    containment_threshold: float = 0.9,
) -> int:
    """同图内近重复的框对数（IoU 高，或一个小框几乎整个落在另一个里）。

    多检常见形态：同一目标被拆成「整体 + 局部」，IoU 不高但包含度接近 1；
    以及同一位置留下两条几乎一样的框。只统计对数，不做几何修改。

    多类别任务里不同类别的框本来就可能重叠（如车与车窗），因此只在
    同类别内配对；没有类别信息时视为同一组。
    """
    groups: dict[Any, list[list[float]]] = {}
    for d in detections:
        bbox = d.get("bbox")
        if not bbox:
            continue
        key = d.get("class_id", d.get("class_name"))
        groups.setdefault(key, []).append(bbox)

    pairs = 0
    for boxes in groups.values():
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                iou, contain = _box_overlap_stats(boxes[i], boxes[j])
                if iou > iou_threshold or contain > containment_threshold:
                    pairs += 1
    return pairs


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
    count_high_factor: float = 2.0,
    count_high_min_extra: float = 3.0,
    dup_iou: float = 0.5,
) -> dict[str, Any]:
    """合成复核分。

    信号：
    - gray：分数低于 probe 的灰区下界（不是 ``score < task threshold``，
      后者在 adapter 已按阈值过滤后永远不成立）；
    - tiny：框短边小于 probe 的低分位/图像比例；
    - degenerate：长宽比 > 20；
    - clip_low：已补分的标注中 clip 相似度低于全局 ``clip_low``；
    - zero：零检出，但只在 probe 显示该类别“通常存在”时才可疑；
    - presence：SAM3 概念存在性低于 0.3；
    - count_high：检出数远高于 probe 的每图均值（多检的直接证据）；
    - dup_pairs：同图存在近重复框（同一目标被拆成多条）。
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

    expected_mean = _cal(calibration, "expected_mean_per_image")
    try:
        expected_mean_f = (
            float(expected_mean) if expected_mean is not None else None
        )
    except (TypeError, ValueError):
        expected_mean_f = None
    count_high = 0
    if expected_mean_f is not None:
        limit = max(
            float(count_high_factor) * expected_mean_f,
            expected_mean_f + float(count_high_min_extra),
        )
        if written >= limit:
            count_high = 1

    dup_pairs = count_duplicate_pairs(detections, iou_threshold=float(dup_iou))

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
    if count_high:
        reasons.append(
            f"检出数 {written} 远高于探测均值 {expected_mean_f:.1f}/图"
        )
        score += _WEIGHT_COUNT_HIGH
    if dup_pairs:
        reasons.append(f"{dup_pairs} 对近重复检出")
        score += _WEIGHT_DUP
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
        "expected_mean_per_image": expected_mean_f,
        "count_high": count_high,
        "dup_pairs": dup_pairs,
        "small_box_px": round(small_box, 2),
        "score_gray_floor": gray_floor_f,
        "written": written,
        "presence": presence,
    }

def basic_signals_by_class(
    detections: list[dict],
    *,
    thresholds: dict[str, float],
    calibrations: dict[str, Any] | None = None,
    class_presence: dict[str, float] | None = None,
    class_counts: dict[str, int] | None = None,
    primary_name: str = "",
    image_width: int = 0,
    image_height: int = 0,
    **signal_kwargs: Any,
) -> dict[str, Any]:
    """按类别分别计算复核信号，再合成图片级结果。

    - 单类别：与直接调用 ``basic_signals`` 完全一致（额外多一个 per_class 字段）；
    - 多类别：图片复核分取各类最大值，不求和。复核队列是按图片的，
      最可疑的那一类决定是否入队；求和会让多类图片天然超过阈值。
    - 灰区下界/极小目标/每图均值都是逐类统计量，不跨类聚合；
      明细放在 ``per_class``，顶层对应字段置空。
    """
    calibrations = calibrations or {}
    class_presence = class_presence or {}
    class_counts = class_counts or {}

    by_class: dict[str, list[dict]] = {}
    for det in detections:
        name = str(det.get("class_name") or "")
        if name not in thresholds:
            # 未知类别按主类别处理，与 API 落库时的归一化保持一致
            name = primary_name or name
        by_class.setdefault(name, []).append(det)

    names: list[str] = list(thresholds)
    for name in by_class:
        if name and name not in names:
            names.append(name)
    if not names and primary_name:
        names = [primary_name]

    per_class: dict[str, dict[str, Any]] = {}
    for name in names:
        dets = by_class.get(name, [])
        per_class[name] = basic_signals(
            dets,
            class_presence.get(name),
            float(thresholds.get(name, 0.35)),
            int(class_counts.get(name, len(dets))),
            image_width=image_width,
            image_height=image_height,
            calibration=calibrations.get(name),
            **signal_kwargs,
        )

    if len(per_class) == 1:
        only = next(iter(per_class.values()))
        return {**only, "per_class": per_class}
    return _merge_class_signals(per_class)


def _merge_class_signals(per_class: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """把逐类信号合成图片级信号。

    分数取 max；计数类信号求和；阈值类字段无法跨类聚合，置空（明细在 per_class）。
    """
    def _sum(key: str) -> int:
        return sum(int(sig.get(key) or 0) for sig in per_class.values())

    reasons = [
        f"{name}：{sig['reason']}"
        for name, sig in per_class.items()
        if sig.get("reason")
    ]
    written = _sum("written")
    return {
        "review_score": round(
            min(1.0, max(
                float(sig.get("review_score") or 0.0)
                for sig in per_class.values()
            )),
            3,
        ),
        "reason": "；".join(reasons),
        "gray": _sum("gray"),
        "tiny": _sum("tiny"),
        "degenerate": _sum("degenerate"),
        "clip_scored": _sum("clip_scored"),
        "clip_low_count": _sum("clip_low_count"),
        "zero": int(written == 0),
        "zero_suspicious": any(
            bool(sig.get("zero_suspicious")) for sig in per_class.values()
        ),
        "expected_absence_rate": None,
        "expected_mean_per_image": None,
        "count_high": _sum("count_high"),
        "dup_pairs": _sum("dup_pairs"),
        "small_box_px": None,
        "score_gray_floor": None,
        "written": written,
        "presence": None,
        "per_class": per_class,
    }

def should_enqueue(signals: dict[str, Any], threshold: float) -> bool:
    """入队判定：有信号且分数达到配置阈值。"""
    score = float(signals.get("review_score") or 0.0)
    if score <= 0:
        return False
    return score >= max(0.0, float(threshold))
