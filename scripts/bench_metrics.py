"""固定回归评测的指标与 GT 工具（纯函数，不依赖 API / GPU）。

被 `scripts/bench_regression.py` 和 `tests/test_bench_metrics.py` 共用。
语义 GT（Cityscapes / gqyyz / yz_seg）用类别 mask 的连通域作为实例；
检测 GT 中 YZ检测读 YOLO 框、LLVIP 读 Pascal VOC XML 框；预测实例来自
系统 `/api/images/{id}/annotations` 的 mask/polygon/bbox 回退。
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from annotate_ag.utils import rle as rle_utils


@dataclass
class Instance:
    """一个 GT 或预测实例。

    mask 与 bbox 至少有一个；语义 GT 有 mask，YOLO GT 只有 bbox。
    预测通常两者都有，匹配时优先 mask IoU。
    """

    class_name: str
    mask: np.ndarray | None = None
    bbox: tuple[float, float, float, float] | None = None
    score: float = 0.0
    annotation_id: int | None = None

    def iou(self, other: "Instance") -> float:
        if self.mask is not None and other.mask is not None:
            return mask_iou(self.mask, other.mask)
        if self.bbox is not None and other.bbox is not None:
            return bbox_iou(self.bbox, other.bbox)
        return 0.0


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a[:4])
    bx1, by1, bx2, by2 = (float(v) for v in b[:4])
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    inter = int(np.logical_and(a, b).sum())
    if inter <= 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return inter / union if union > 0 else 0.0


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "iou": round(iou, 4),
        "f1": round(f1, 4),
    }


def _resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    if mask.shape == (h, w):
        return mask.astype(bool)
    resized = cv2.resize(
        mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )
    return resized.astype(bool)


def rasterize(
    ann: dict[str, Any], masks: Sequence[dict], shape: tuple[int, int],
) -> np.ndarray | None:
    """把一条标注转成二值 mask：RLE → polygon → bbox 依次回退。"""
    h, w = shape
    mi = int(ann.get("mask_index", -1))
    if 0 <= mi < len(masks):
        try:
            decoded = rle_utils.decode(masks[mi])
            return _resize_mask(np.asarray(decoded, dtype=bool), shape)
        except Exception:  # noqa: BLE001 - 坏 mask 退回 polygon/bbox
            pass
    polygon = ann.get("polygon_json") or ann.get("polygon") or []
    if len(polygon) >= 3:
        out = np.zeros((h, w), np.uint8)
        pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
        cv2.fillPoly(out, [np.round(pts).astype(np.int32)], 1)
        return out.astype(bool)
    x1 = float(ann.get("bbox_x1", 0.0) or 0.0)
    y1 = float(ann.get("bbox_y1", 0.0) or 0.0)
    x2 = float(ann.get("bbox_x2", 0.0) or 0.0)
    y2 = float(ann.get("bbox_y2", 0.0) or 0.0)
    if x2 <= x1 or y2 <= y1:
        return None
    out = np.zeros((h, w), bool)
    out[
        max(0, int(y1)):min(h, int(y2) + 1),
        max(0, int(x1)):min(w, int(x2) + 1),
    ] = True
    return out


def semantic_gt_components(
    gt_mask: np.ndarray, class_name: str, min_area: int = 0,
) -> list[Instance]:
    """把某类别的语义 GT mask 拆成连通域实例（面积小于 min_area 的忽略）。"""
    mask = np.asarray(gt_mask, dtype=bool)
    if not mask.any():
        return []
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )
    out: list[Instance] = []
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        out.append(Instance(
            class_name=class_name,
            mask=(labels == cid),
            bbox=(x, y, x + bw, y + bh),
        ))
    return out


def load_yolo_gt(
    label_path: str | Path, class_map: dict[int, str],
    width: int, height: int,
) -> list[Instance]:
    """读 YOLO detect 标签，返回像素框实例；未映射的 class id 忽略。"""
    out: list[Instance] = []
    if width <= 0 or height <= 0:
        return out
    for line in Path(label_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        name = class_map.get(cid)
        if not name:
            continue
        x1 = max(0.0, (cx - bw / 2.0) * width)
        y1 = max(0.0, (cy - bh / 2.0) * height)
        x2 = min(float(width), (cx + bw / 2.0) * width)
        y2 = min(float(height), (cy + bh / 2.0) * height)
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(Instance(class_name=name, bbox=(x1, y1, x2, y2)))
    return out


def load_voc_gt(
    xml_path: str | Path, class_map: dict[str, str],
    width: int, height: int,
) -> list[Instance]:
    """读 Pascal VOC XML 标注，返回像素框实例（LLVIP 行人框用）。

    ``class_map`` 是 XML 里的 object/name -> 项目类别名；未映射的 object 忽略。
    XML 里的 size 可能与实际图片不同（例如被缩放过的副本），按实际尺寸换算。
    """
    import xml.etree.ElementTree as ET

    out: list[Instance] = []
    try:
        root = ET.parse(str(xml_path)).getroot()
    except (OSError, ET.ParseError):
        return out

    size = root.find("size")
    xw = xh = 0
    if size is not None:
        try:
            xw = int(float(size.findtext("width", "0") or 0))
            xh = int(float(size.findtext("height", "0") or 0))
        except ValueError:
            xw = xh = 0
    sx = (float(width) / xw) if xw > 0 and width > 0 else 1.0
    sy = (float(height) / xh) if xh > 0 and height > 0 else 1.0

    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        mapped = class_map.get(name)
        if not mapped:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        try:
            x1 = float(box.findtext("xmin", "0") or 0) * sx
            y1 = float(box.findtext("ymin", "0") or 0) * sy
            x2 = float(box.findtext("xmax", "0") or 0) * sx
            y2 = float(box.findtext("ymax", "0") or 0) * sy
        except ValueError:
            continue
        x1 = max(0.0, min(x1, float(width)))
        y1 = max(0.0, min(y1, float(height)))
        x2 = max(0.0, min(x2, float(width)))
        y2 = max(0.0, min(y2, float(height)))
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(Instance(class_name=mapped, bbox=(x1, y1, x2, y2)))
    return out


def pred_instances(
    anns: Sequence[dict[str, Any]], masks: Sequence[dict],
    shape: tuple[int, int], class_by_id: dict[int, str], keep_class: str,
) -> list[Instance]:
    """从 API 返回的标注里取出某个类别的预测实例。"""
    out: list[Instance] = []
    for ann in anns:
        cid = int(ann.get("class_id", -1))
        if class_by_id.get(cid) != keep_class:
            continue
        mask = rasterize(ann, masks, shape)
        bbox = (
            float(ann.get("bbox_x1", 0.0) or 0.0),
            float(ann.get("bbox_y1", 0.0) or 0.0),
            float(ann.get("bbox_x2", 0.0) or 0.0),
            float(ann.get("bbox_y2", 0.0) or 0.0),
        )
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            bbox = None  # type: ignore[assignment]
        if mask is None and bbox is None:
            continue
        out.append(Instance(
            class_name=keep_class,
            mask=mask,
            bbox=bbox,  # type: ignore[arg-type]
            score=float(ann.get("score", 0.0) or 0.0),
            annotation_id=int(ann["id"]) if ann.get("id") is not None else None,
        ))
    return out


def match_instances(
    preds: Sequence[Instance], gts: Sequence[Instance],
    match_iou: float = 0.5, perfect_iou: float = 0.9,
) -> dict[str, Any]:
    """同类别贪心一对一匹配。

    返回 add（未匹配 GT）、delete（未匹配预测）、adjust（0.5≤IoU<0.9）、
    perfect（IoU≥0.9）、matched（add+delete 之外的匹配数）。
    """
    pred_by: dict[str, list[Instance]] = defaultdict(list)
    gt_by: dict[str, list[Instance]] = defaultdict(list)
    for p in preds:
        pred_by[p.class_name].append(p)
    for g in gts:
        gt_by[g.class_name].append(g)

    counts = {"perfect": 0, "adjust": 0, "add": 0, "delete": 0, "matched": 0}
    pairs: list[dict[str, Any]] = []
    for cname in set(pred_by) | set(gt_by):
        ps = pred_by.get(cname, [])
        gs = gt_by.get(cname, [])
        candidates: list[tuple[float, int, int]] = []
        for i, p in enumerate(ps):
            for j, g in enumerate(gs):
                iou = p.iou(g)
                if iou > 0:
                    candidates.append((iou, i, j))
        candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
        used_p: set[int] = set()
        used_g: set[int] = set()
        for iou, i, j in candidates:
            if i in used_p or j in used_g:
                continue
            if iou < match_iou:
                continue
            used_p.add(i)
            used_g.add(j)
            state = "perfect" if iou >= perfect_iou else "adjust"
            counts[state] += 1
            counts["matched"] += 1
            pairs.append({
                "class": cname, "iou": round(float(iou), 4), "state": state,
                "pred_index": i, "gt_index": j,
            })
        counts["add"] += len(gs) - len(used_g)
        counts["delete"] += len(ps) - len(used_p)
    return {**counts, "pairs": pairs}


def pixel_counts(
    pred_masks: Sequence[np.ndarray], gt_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """语义数据集的像素级 TP/FP/FN；pred_masks 的并集与 GT 比较。"""
    gt = np.asarray(gt_mask, dtype=bool)
    valid = np.ones_like(gt, bool) if valid_mask is None else np.asarray(valid_mask, bool)
    pred = np.zeros_like(gt, bool)
    for m in pred_masks:
        if m is None:
            continue
        if m.shape != gt.shape:
            m = _resize_mask(np.asarray(m, bool), gt.shape)
        pred |= np.asarray(m, bool)
    tp = int((pred & gt & valid).sum())
    fp = int((pred & ~gt & valid).sum())
    fn = int((~pred & gt & valid).sum())
    return {"tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}


def duplicate_pairs(
    preds: Sequence[Instance], iou_threshold: float = 0.5,
) -> int:
    """同图同类里近重复预测的对数（bbox IoU 超过阈值）。

    这是「多检」的直接度量：NMS 应该消掉大部分重复，但阈值边缘的重复会留下来。
    """
    count = 0
    for i in range(len(preds)):
        a = preds[i]
        if a.bbox is None:
            continue
        for j in range(i + 1, len(preds)):
            b = preds[j]
            if b.bbox is None or a.class_name != b.class_name:
                continue
            if bbox_iou(a.bbox, b.bbox) > iou_threshold:
                count += 1
    return count


def class_image_metrics(
    class_name: str, preds: Sequence[Instance], gts: Sequence[Instance],
    *, match_iou: float = 0.5, perfect_iou: float = 0.9,
    pixel: dict[str, Any] | None = None,
    dup_iou: float = 0.5,
) -> dict[str, Any]:
    """一张图、一个类别的实例/像素指标。"""
    m = match_instances(preds, gts, match_iou=match_iou, perfect_iou=perfect_iou)
    out: dict[str, Any] = {
        "class": class_name,
        "gt": len(gts),
        "pred": len(preds),
        "perfect": m["perfect"],
        "adjust": m["adjust"],
        "add": m["add"],
        "delete": m["delete"],
        "matched": m["matched"],
        "dup_pairs": duplicate_pairs(preds, dup_iou),
    }
    if pixel is not None:
        out["pixel"] = {
            "tp": int(pixel["tp"]), "fp": int(pixel["fp"]), "fn": int(pixel["fn"]),
            "precision": pixel["precision"], "recall": pixel["recall"],
            "iou": pixel["iou"], "f1": pixel["f1"],
        }
    return out


_SUM_KEYS = (
    "gt", "pred", "perfect", "adjust", "add", "delete", "matched", "dup_pairs",
)


def _wrong_count(row: dict[str, Any]) -> int:
    return int(row.get("add", 0)) + int(row.get("delete", 0)) + int(row.get("adjust", 0))


def _severe_threshold(row: dict[str, Any], min_instances: int,
                      min_fraction: float) -> int:
    gt = int(row.get("gt", 0))
    fraction = math.ceil(float(min_fraction) * max(gt, 1))
    return max(int(min_instances), fraction, 1)


def summarize_rows(
    rows: Sequence[dict[str, Any]], *,
    error_min_instances: int = 1,
    error_min_fraction: float = 0.0,
) -> dict[str, Any]:
    """把多张图的同类行汇总成一组指标。

    ``error_images`` 沿用旧口径（任一 add/delete/adjust > 0）；
    ``severe_error_images`` 是新增报告口径，要求错误实例数达到
    ``max(error_min_instances, ceil(error_min_fraction * gt))``。
    两者都不改变 recall/precision/correction 的计算。
    """
    total = {k: sum(int(r.get(k, 0)) for r in rows) for k in _SUM_KEYS}
    images = len(rows)
    images_with_gt = sum(1 for r in rows if int(r.get("gt", 0)) > 0)
    zero_pred = sum(
        1 for r in rows if int(r.get("gt", 0)) > 0 and int(r.get("pred", 0)) == 0
    )
    pixel_rows = [r["pixel"] for r in rows if r.get("pixel")]
    pixel = None
    if pixel_rows:
        tp = sum(int(r["tp"]) for r in pixel_rows)
        fp = sum(int(r["fp"]) for r in pixel_rows)
        fn = sum(int(r["fn"]) for r in pixel_rows)
        pixel = {"tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}
    gt, matched = total["gt"], total["matched"]
    error_images = sum(1 for r in rows if _wrong_count(r) > 0)
    severe_error_images = sum(
        1 for r in rows
        if _wrong_count(r) >= _severe_threshold(
            r, int(error_min_instances), float(error_min_fraction),
        )
    )
    return {
        **total,
        "images": images,
        "images_with_gt": images_with_gt,
        "images_zero_pred_with_gt": zero_pred,
        "zero_rate": round(zero_pred / images_with_gt, 4) if images_with_gt else None,
        "recall": round(matched / gt, 4) if gt else None,
        "precision": (
            round(matched / total["pred"], 4) if total["pred"] else None
        ),
        "correction_rate": correction_rate(total),
        "pixel": pixel,
        "error_images": error_images,
        "severe_error_images": severe_error_images,
        "dup_images": sum(1 for r in rows if int(r.get("dup_pairs", 0)) > 0),
    }


def correction_rate(counts: dict[str, Any]) -> float | None:
    """(add + delete + adjust) / (GT + delete)，相对最终标注集。"""
    gt = int(counts.get("gt", 0))
    delete = int(counts.get("delete", 0))
    add = int(counts.get("add", 0))
    adjust = int(counts.get("adjust", 0))
    denom = gt + delete
    return round((add + delete + adjust) / denom, 4) if denom else None


def merge_timings(
    items: Sequence[dict[str, Any] | None],
) -> dict[str, Any] | None:
    """合并多个任务级 timing（按 images 加权）。

    p50/p90 只在单任务内有意义，合并层不伪造百分位，返回 ``None``；
    ``engine_per_image_s`` 与各阶段占比按类别-图片总数加权。
    """
    valid = [
        t for t in items
        if t and t.get("engine_s") is not None and int(t.get("images") or 0) > 0
    ]
    if not valid:
        return None
    images = sum(int(t.get("images") or 0) for t in valid)
    engine_s = sum(float(t.get("engine_s") or 0.0) for t in valid)
    walls = [float(t["wall_s"]) for t in valid if t.get("wall_s") is not None]
    stage_keys: set[str] = set()
    for t in valid:
        stage_keys.update((t.get("stages") or {}).keys())
    stages = {
        key: round(sum(
            float((t.get("stages") or {}).get(key) or 0.0) for t in valid
        ), 4)
        for key in sorted(stage_keys)
    }
    stage_share: dict[str, float] = {}
    # decode 在 timings.total 之外，占比分母用「引擎 + 解码」
    measured_s = engine_s + float(stages.get("decode_s") or 0.0)
    if measured_s > 0:
        for key, value in stages.items():
            stage_share[key] = round(value / measured_s, 4)
        residual = measured_s - sum(stages.values())
        if residual > 0:
            stage_share["other_s"] = round(residual / measured_s, 4)
    rates = [
        (float(t["encode_cache_hit_rate"]), int(t.get("images") or 0))
        for t in valid if t.get("encode_cache_hit_rate") is not None
    ]
    rate_weight = sum(n for _, n in rates)
    return {
        "images": images,
        "missing": sum(int(t.get("missing") or 0) for t in valid),
        "engine_s": round(engine_s, 4),
        "engine_per_image_s": (
            round(engine_s / images, 4) if images else None
        ),
        "p50_s": None,
        "p90_s": None,
        "wall_s": round(sum(walls), 4) if walls else None,
        "wall_per_image_s": (
            round(sum(walls) / images, 4) if walls and images else None
        ),
        "stages": stages,
        "stage_share": stage_share,
        "encode_cache_hit_rate": (
            round(sum(r * n for r, n in rates) / rate_weight, 4)
            if rate_weight else None
        ),
        "grounding_calls_per_image": (
            round(sum(
                float(t.get("grounding_calls_per_image") or 0.0)
                * int(t.get("images") or 0)
                for t in valid
            ) / images, 4)
            if images else None
        ),
    }


def merge_summaries(
    summaries: Sequence[dict[str, Any]], name: str = "",
) -> dict[str, Any]:
    """把多个 class/dataset summary 合并成上一级 summary。"""
    if not summaries:
        return {"name": name, **_empty_summary()}
    total = {k: sum(int(s.get(k, 0) or 0) for s in summaries) for k in _SUM_KEYS}
    images = sum(int(s.get("images", 0)) for s in summaries)
    images_with_gt = sum(int(s.get("images_with_gt", 0)) for s in summaries)
    zero_pred = sum(int(s.get("images_zero_pred_with_gt", 0)) for s in summaries)
    pixel_items = [s["pixel"] for s in summaries if s.get("pixel")]
    pixel = None
    if pixel_items:
        tp = sum(int(p["tp"]) for p in pixel_items)
        fp = sum(int(p["fp"]) for p in pixel_items)
        fn = sum(int(p["fn"]) for p in pixel_items)
        pixel = {"tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}
    gt, matched = total["gt"], total["matched"]
    return {
        "name": name,
        **total,
        "images": images,
        "images_with_gt": images_with_gt,
        "images_zero_pred_with_gt": zero_pred,
        "zero_rate": round(zero_pred / images_with_gt, 4) if images_with_gt else None,
        "recall": round(matched / gt, 4) if gt else None,
        "precision": (
            round(matched / total["pred"], 4) if total["pred"] else None
        ),
        "correction_rate": correction_rate(total),
        "pixel": pixel,
        "error_images": sum(int(s.get("error_images", 0) or 0) for s in summaries),
        "severe_error_images": sum(
            int(s.get("severe_error_images", 0) or 0) for s in summaries
        ),
        "dup_images": sum(int(s.get("dup_images", 0) or 0) for s in summaries),
        "timing": merge_timings([s.get("timing") for s in summaries]),
    }


def _empty_summary() -> dict[str, Any]:
    return {
        **{k: 0 for k in _SUM_KEYS},
        "images": 0, "images_with_gt": 0, "images_zero_pred_with_gt": 0,
        "zero_rate": None, "recall": None, "precision": None,
        "correction_rate": None, "pixel": None,
        "error_images": 0, "severe_error_images": 0, "dup_images": 0,
        "timing": None,
    }


def review_metrics(
    task_sets: Sequence[tuple[set[int], set[int]]],
) -> dict[str, Any]:
    """复核命中/召回。

    task_sets 的每一项是 (该任务被复核的 image_id 集合, 该任务真有误差的 image_id 集合)。
    按「任务-图片」统计：同一张图在 4 个类别任务里各算一次。
    """
    flagged_total = sum(len(f) for f, _ in task_sets)
    error_total = sum(len(e) for _, e in task_sets)
    hit = sum(len(f & e) for f, e in task_sets)
    return {
        "flagged": flagged_total,
        "error_images": error_total,
        "hit": hit,
        "hit_rate": round(hit / flagged_total, 4) if flagged_total else None,
        "recall": round(hit / error_total, 4) if error_total else None,
        "missed_errors": error_total - hit,
        "false_flags": flagged_total - hit,
    }


def review_metrics_at_budget(
    task_items: Sequence[tuple[Sequence[tuple[int, float]], set[int], int]],
    budgets: Sequence[float],
) -> dict[str, Any]:
    """按固定复核预算（每任务 top X% 图片）算召回。

    task_items 的每一项是：
      ([(image_id, review_score), ...], 该任务真有误差的 image_id 集合, 该任务图片数)。

    复核项按分数从高到低取前 ``ceil(budget * n_images)`` 张；
    同一任务内重复的 image_id 只算一次。结果按「任务-图片」累计。
    """
    out: dict[str, Any] = {}
    for budget in budgets:
        b = max(0.0, min(1.0, float(budget)))
        flagged = hit = error_total = 0
        for items, errors, n_images in task_items:
            if n_images <= 0:
                continue
            k = max(1, int(math.ceil(b * n_images)))
            best: dict[int, float] = {}
            for image_id, score in items:
                iid = int(image_id)
                best[iid] = max(best.get(iid, -1.0), float(score or 0.0))
            chosen = {
                iid for iid, _ in sorted(
                    best.items(), key=lambda kv: (-kv[1], kv[0]),
                )[:k]
            }
            flagged += len(chosen)
            hit += len(chosen & {int(i) for i in errors})
            error_total += len(errors)
        out[f"{b:.2f}"] = {
            "budget": round(b, 3),
            "flagged": flagged,
            "error_images": error_total,
            "hit": hit,
            "hit_rate": round(hit / flagged, 4) if flagged else None,
            "recall": round(hit / error_total, 4) if error_total else None,
        }
    return out


_CORRECTION_KINDS = (
    "missed_detection", "false_positive", "class_confusion",
    "boundary_adjust", "box_adjust",
)


def feedback_metrics(by_kind: Mapping[str, int]) -> dict[str, Any]:
    """把 annotation_feedback 的按 kind 汇总转成可比较的修正/复核指标。

    纯函数，供固定评测与内部报告共用。`correction_mix` 表示人工修正构成；
    `review_accept_rate` 只统计已明确给出复核结论的项（accepted/fixed/ignored）。
    """
    counts = {str(k): max(0, int(v or 0)) for k, v in (by_kind or {}).items()}
    corrections = sum(counts.get(k, 0) for k in _CORRECTION_KINDS)
    reviewed = (
        counts.get("confirmed", 0)
        + counts.get("marked_fixed", 0)
        + counts.get("ignored", 0)
    )
    total = sum(counts.values())
    return {
        "total": total,
        "corrections": corrections,
        "review_actions": reviewed,
        "confirmed": counts.get("confirmed", 0),
        "marked_fixed": counts.get("marked_fixed", 0),
        "ignored": counts.get("ignored", 0),
        "missed_detection": counts.get("missed_detection", 0),
        "false_positive": counts.get("false_positive", 0),
        "class_confusion": counts.get("class_confusion", 0),
        "boundary_adjust": counts.get("boundary_adjust", 0),
        "box_adjust": counts.get("box_adjust", 0),
        "correction_mix": {
            k: round(counts.get(k, 0) / corrections, 4) if corrections else 0.0
            for k in _CORRECTION_KINDS
        },
        "review_accept_rate": (
            round(counts.get("confirmed", 0) / reviewed, 4) if reviewed else None
        ),
        "review_fix_rate": (
            round(counts.get("marked_fixed", 0) / reviewed, 4) if reviewed else None
        ),
    }


def marginal_precision(
    matched_new: int, matched_old: int, pred_new: int, pred_old: int,
) -> float | None:
    """新增预测里真正匹配上的比例：Δmatched / Δpred。

    Δpred<=0 时返回 None。它比总精确率更直接地回答
    “这次改动多出来的检出值不值得”。
    """
    delta_pred = int(pred_new) - int(pred_old)
    if delta_pred <= 0:
        return None
    delta_matched = int(matched_new) - int(matched_old)
    return round(delta_matched / delta_pred, 4)
