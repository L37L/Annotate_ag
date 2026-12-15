"""单图标注执行：文本提示（可含分块放大）+ 结果后处理。

**分块放大（tiling）是本模块最重要的设计**：
SAM3 内部把输入缩放到 1008×1008。一张 4K 图里 20px 的目标，缩进去只剩约 5px，
大概率漏检。水面/USV 场景里小船、小目标很多，这个问题会直接决定可用性。

做法是把图切成带重叠的网格，逐块放大到 1008 再推理，然后把框和 mask 映射回
全图坐标，最后统一做 NMS 去重。代价是推理次数乘以块数，所以默认关闭，
由 Agent 在探测阶段根据「平均图幅 + 检出密度」决定是否开启。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Iterable, Sequence

import numpy as np

from ..adapters.base import Detection

logger = logging.getLogger(__name__)

# 适配器可选上报的阶段耗时；tiling 时按块累加。
_COUNT_KEYS = {
    "encode_calls", "encode_hits", "text_calls", "text_hits",
    "grounding_calls",
}
_STAGE_KEYS = {
    "load_s", "encode_s", "text_s", "grounding_s", "postprocess_s",
}


def _merge_stage(acc: dict[str, Any], stage: dict[str, Any] | None) -> None:
    """把适配器的阶段耗时合并进 annotate_image 的 timings（tiling 时累加）。"""
    if not stage:
        return
    for key, value in stage.items():
        if key in _COUNT_KEYS:
            acc[key] = int(acc.get(key, 0)) + int(value)
        elif key == "encode_cached":
            # 任意一块未命中就按未命中算，避免低估 encoder 成本
            acc[key] = bool(acc.get(key, True)) and bool(value)
        elif key in _STAGE_KEYS and isinstance(value, (int, float)):
            acc[key] = round(float(acc.get(key, 0.0)) + float(value), 4)


# --------------------------------------------------------------------------- #
# 分块
# --------------------------------------------------------------------------- #

def tile_cache_key(
    cache_key: str | None, tile: tuple[int, int, int, int],
) -> str | None:
    """给单个 tile 生成稳定的缓存键。

    多类别任务会为同一张图的不同类别重复走 tiling；坐标相同的 tile 是同一块
    像素，可以复用 backbone 编码。坐标进键里，换网格/重叠不会串用旧特征。
    """
    if not cache_key:
        return None
    x0, y0, x1, y1 = tile
    return f"{cache_key}#tile{x0}_{y0}_{x1}_{y1}"


def make_tiles(width: int, height: int, grid: tuple[int, int] = (2, 2),
               overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """按网格切出带重叠的块，返回 [(x0, y0, x1, y1), ...]。

    重叠是必要的：目标正好跨在切缝上时，没有重叠就会两边都切一半、都检不出来。
    """
    cols, rows = max(1, int(grid[0])), max(1, int(grid[1]))
    tile_w = width / cols
    tile_h = height / rows
    pad_x = int(tile_w * overlap / 2)
    pad_y = int(tile_h * overlap / 2)

    tiles: list[tuple[int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            x0 = max(0, int(c * tile_w) - pad_x)
            y0 = max(0, int(r * tile_h) - pad_y)
            x1 = min(width, int((c + 1) * tile_w) + pad_x)
            y1 = min(height, int((r + 1) * tile_h) + pad_y)
            if x1 - x0 >= 32 and y1 - y0 >= 32:
                tiles.append((x0, y0, x1, y1))
    return tiles


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _box_overlap_stats(
    a: Sequence[float], b: Sequence[float]
) -> tuple[float, float]:
    """返回 (IoU, 包含度)。包含度 = 交集 / 较小框面积。

    嵌套重复（同个目标被拆成整体 + 局部）的 IoU 可能只有 0.3，
    但包含度接近 1；只看 IoU 会把它们都留下。
    """
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * \
        max(0.0, min(ay2, by2) - max(ay1, by1))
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


def _overlap_stats(a: Detection, b: Detection) -> tuple[float, float]:
    """(IoU, 包含度)，有 mask 且形状一致时用 mask 计算。

    性能注意：非分块模式下也会对一次推理的多条结果做 NMS。密集场景可能有
    几十上百条 mask，直接在全分辨率上两两求交会非常慢。这里：
      - 框几乎不重叠时直接返回框指标，不做 mask 运算；
      - mask 超过 256px 时按步长降采样后再求交（判重不需要像素级精度）。
    降采样后如果小目标的 mask 变空，则退回框指标。
    """
    box_iou_v, box_contain = _box_overlap_stats(a.bbox, b.bbox)
    if box_iou_v < 0.05 and box_contain < 0.1:
        return box_iou_v, box_contain
    if a.mask is None or b.mask is None or a.mask.shape != b.mask.shape:
        return box_iou_v, box_contain

    h, w = a.mask.shape
    stride = max(1, int(np.ceil(max(h, w) / 256)))
    am = a.mask[::stride, ::stride] if stride > 1 else a.mask
    bm = b.mask[::stride, ::stride] if stride > 1 else b.mask
    # 小目标降采样后可能整块消失；此时框指标更可靠
    if not am.any() or not bm.any():
        return box_iou_v, box_contain

    inter = np.logical_and(am, bm).sum()
    if inter == 0:
        return 0.0, 0.0
    union = np.logical_or(am, bm).sum()
    smaller = min(int(am.sum()), int(bm.sum()))
    return (
        float(inter) / float(union) if union else 0.0,
        float(inter) / float(smaller) if smaller else 0.0,
    )


def _merge_into(base: Detection, other: Detection) -> None:
    """把重复检出并进 base（就地修改）。

    分块推理时同一个目标在相邻块里各有一份 mask，各自都被裁在块边界上。
    直接丢掉低分那份，保留的 mask 可能缺一块——这正是「边缘不准」的常见来源。
    这里改为取并集：既去重，又把被切掉的边缘补回来。
    """
    if base.mask is not None and other.mask is not None \
            and base.mask.shape == other.mask.shape:
        base.mask = np.logical_or(base.mask, other.mask)
        ys, xs = np.nonzero(base.mask)
        if xs.size:
            base.bbox = (
                float(xs.min()), float(ys.min()),
                float(xs.max() + 1), float(ys.max() + 1),
            )
    else:
        x1 = min(base.bbox[0], other.bbox[0])
        y1 = min(base.bbox[1], other.bbox[1])
        x2 = max(base.bbox[2], other.bbox[2])
        y2 = max(base.bbox[3], other.bbox[3])
        base.bbox = (x1, y1, x2, y2)

    base.score = max(float(base.score), float(other.score))
    merged = int(base.meta.get("merged", 1)) + int(other.meta.get("merged", 1))
    base.meta["merged"] = merged


def _tile_box(det: Detection) -> tuple | None:
    box = det.meta.get("tile_box") if det.meta else None
    if not box:
        return None
    try:
        return tuple(float(v) for v in box[:4])
    except (TypeError, ValueError):
        return None


def _cross_tile(a: Detection, b: Detection) -> bool:
    """两条检出是否来自不同的 tile（同一目标的碎片通常跨块）。"""
    ta, tb = _tile_box(a), _tile_box(b)
    return ta is not None and tb is not None and ta != tb


def nms(
    detections: list[Detection],
    iou_threshold: float = 0.6,
    containment_threshold: float = 0.85,
    merge: bool = True,
    seam_containment: float | None = None,
) -> list[Detection]:
    """按分数从高到低贪心抑制重复检出。

    判重同时看 IoU 与包含度；命中重复时默认把 mask 取并集（merge=True），
    而不是简单丢掉低分那份——后者会留下被分块边界裁掉一角的 mask。

    ``seam_containment`` 是分块专用的补充阈值：不同 tile 的两条检出只要
    mask 有交集、且交集 / 较小 mask 面积超过它，就视为同一目标被切碎。
    大区域（水面）在相邻块里各有一份，IoU 和包含度都低于常规阈值，
    单靠 0.6/0.85 会把一块水面留成 2~4 条。
    """
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        duplicate_of: Detection | None = None
        for k in kept:
            iou, contain = _overlap_stats(det, k)
            duplicated = iou > iou_threshold or contain > containment_threshold
            if (
                not duplicated
                and seam_containment is not None
                and det.mask is not None and k.mask is not None
                and det.mask.shape == k.mask.shape
                and _cross_tile(det, k)
                and contain >= float(seam_containment)
            ):
                duplicated = True
            if duplicated:
                duplicate_of = k
                break
        if duplicate_of is not None:
            if merge:
                _merge_into(duplicate_of, det)
            continue
        kept.append(det)
    return kept


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def annotate_image(
    adapter,
    image,
    *,
    text: str,
    box_prompts: list[tuple[float, float, float, float, bool]] | None = None,
    confidence: float = 0.35,
    label: str = "",
    cache_key: str | None = None,
    cache_pool: str = "interactive",
    tiling: dict[str, Any] | None = None,
    nms_iou: float = 0.6,
    nms_containment: float = 0.85,
    nms_seam_containment: float = 0.15,
    precision: str = "standard",
    refine_crop_count: int = 0,
) -> tuple[list[Detection], dict[str, Any]]:
    """对单张图跑标注。

    Args:
        image: PIL.Image（调用方负责 EXIF 转正）
        tiling: {"enabled": bool, "grid": [c, r], "overlap": float}
        precision: fast | standard | precise。precise 会对每个检出裁剪放大后再分割一次，
            用更多像素换更贴合的边缘（很慢，只建议在用户明确要求时开）。
    Returns:
        (detections, timings)
    """
    t0 = time.time()
    times: dict[str, Any] = {}

    tiling = tiling or {}
    use_tiling = bool(tiling.get("enabled")) and not box_prompts
    width, height = image.size

    if not use_tiling:
        stage: dict[str, Any] = {}
        if box_prompts:
            dets = adapter.annotate_with_boxes(
                image, boxes=box_prompts, text=text,
                confidence=confidence, label=label, cache_key=cache_key,
                cache_pool=cache_pool, timings=stage,
            )
        else:
            dets = adapter.annotate(
                image, text=text, confidence=confidence,
                label=label, cache_key=cache_key, cache_pool=cache_pool,
                timings=stage,
            )
        _merge_stage(times, stage)
        raw = len(dets)
        t_nms = time.perf_counter()
        dets = nms(dets, iou_threshold=nms_iou,
                   containment_threshold=nms_containment, merge=True)
        times["nms_s"] = round(time.perf_counter() - t_nms, 4)
        times.update({
            "tiles": 1,
            "raw_detections": raw,
            "after_nms": len(dets),
        })
    else:
        # ---- 分块放大 ----
        grid = tuple(tiling.get("grid", (2, 2)))
        overlap = float(tiling.get("overlap", 0.2))
        tiles = make_tiles(width, height, grid, overlap)

        all_dets: list[Detection] = []
        for tile in tiles:
            x0, y0, x1, y1 = tile
            t_crop = time.perf_counter()
            crop = image.crop((x0, y0, x1, y1))
            times["preprocess_s"] = round(
                float(times.get("preprocess_s", 0.0))
                + (time.perf_counter() - t_crop), 4,
            )
            stage = {}
            part = adapter.annotate(
                crop, text=text, confidence=confidence, label=label,
                cache_key=tile_cache_key(cache_key, tile),
                cache_pool=cache_pool,
                timings=stage,
            )
            _merge_stage(times, stage)
            for d in part:
                all_dets.append(_remap(
                    d, x0, y0, width, height, tile_box=(x0, y0, x1, y1),
                ))

        t_nms = time.perf_counter()
        dets = nms(
            all_dets, iou_threshold=nms_iou,
            containment_threshold=nms_containment, merge=True,
            seam_containment=nms_seam_containment,
        )
        times["nms_s"] = round(time.perf_counter() - t_nms, 4)
        times.update({
            "tiles": len(tiles),
            "raw_detections": len(all_dets),
            "after_nms": len(dets),
            "nms_seam_containment": nms_seam_containment,
        })

    if precision == "precise" and dets:
        # 对每个检出裁出带边距的小图再跑一次：同一个目标在小图里占的像素更多，
        # mask 边缘更准。默认只精修前 N 个，避免密集场景把耗时放大一个量级。
        dets, crop_times = refine_detection_edges(
            adapter, image, dets,
            text=text, confidence=confidence, label=label,
            max_crops=refine_crop_count or 12,
            nms_iou=nms_iou, nms_containment=nms_containment,
        )
        times.update(crop_times)

    times["total"] = round(time.time() - t0, 3)
    return dets, times


def _crop_match_score(
    original: Detection, candidate: Detection
) -> float:
    """候选检出与原检出的匹配度，用于在裁剪图的多条结果里挑回原来那个目标。"""
    ox1, oy1, ox2, oy2 = original.bbox
    cx1, cy1, cx2, cy2 = candidate.bbox
    inter = max(0.0, min(ox2, cx2) - max(ox1, cx1)) * \
        max(0.0, min(oy2, cy2) - max(oy1, cy1))
    if inter <= 0:
        return 0.0
    orig_area = max(1.0, (ox2 - ox1) * (oy2 - oy1))
    cand_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
    center_inside = (
        ox1 <= (cx1 + cx2) / 2 <= ox2 and oy1 <= (cy1 + cy2) / 2 <= oy2
    )
    return (
        inter / orig_area * 0.55
        + inter / cand_area * 0.35
        + (0.1 if center_inside else 0.0)
    )


def refine_detection_edges(
    adapter,
    image,
    detections: list[Detection],
    *,
    text: str,
    confidence: float,
    label: str,
    max_crops: int = 12,
    margin: float = 0.15,
    nms_iou: float = 0.6,
    nms_containment: float = 0.85,
) -> tuple[list[Detection], dict[str, Any]]:
    """裁剪放大精修：对每个检出裁一块带边距的小图，重新分割后替换几何。

    为什么要这样：SAM3 把整图缩到 1008×1008。一张 4K 图里的船在整图推理时
    只有几百像素，mask 边缘自然粗；裁出它附近的一小块后，同一目标在 1008 输入里
    占的像素多得多，边缘会明显贴合。代价是每个检出多一次 backbone + decoder，
    所以有 max_crops 上限，并且只由 `method.precision='precise'` 触发。
    """
    t0 = time.time()
    width, height = image.size
    out: list[Detection] = []
    refined = 0
    tried = 0

    for det in detections:
        if tried >= max_crops:
            out.append(det)
            continue

        x1, y1, x2, y2 = det.bbox
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        pad_x, pad_y = bw * margin, bh * margin
        cx1 = int(max(0, x1 - pad_x))
        cy1 = int(max(0, y1 - pad_y))
        cx2 = int(min(width, x2 + pad_x))
        cy2 = int(min(height, y2 + pad_y))
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            out.append(det)
            continue

        tried += 1
        crop = image.crop((cx1, cy1, cx2, cy2))
        try:
            part = adapter.annotate(
                crop, text=text, confidence=confidence, label=label,
            )
        except Exception as exc:  # noqa: BLE001 - 精修失败不该让整张图失败
            logger.debug("裁剪精修失败（保留原检出）: %s", exc)
            out.append(det)
            continue

        crop_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
        candidates: list[tuple[float, Detection]] = []
        for cand in part:
            # 裁出来的图里如果只返回「整个裁剪区域」，那多半是没定位到目标
            cw = max(0.0, cand.bbox[2] - cand.bbox[0])
            ch = max(0.0, cand.bbox[3] - cand.bbox[1])
            if cw * ch > crop_area * 0.9:
                continue
            mapped = _remap(cand, cx1, cy1, width, height)
            score = _crop_match_score(det, mapped)
            if score > 0:
                candidates.append((score, mapped))

        if not candidates:
            out.append(det)
            continue

        candidates.sort(key=lambda kv: kv[0], reverse=True)
        best = candidates[0][1]
        # 保留原分数作为「这条标注有多可信」，几何换成更精细的版本
        out.append(Detection(
            bbox=best.bbox,
            score=max(float(det.score), float(best.score)),
            mask=best.mask,
            label=best.label or det.label or label,
            source=det.source,
            presence=det.presence,
            meta={**det.meta, "crop_refined": True},
        ))
        refined += 1

    merged = nms(
        out, iou_threshold=nms_iou,
        containment_threshold=nms_containment, merge=True,
    )
    return merged, {
        "crop_refined": refined,
        "crop_refine_candidates": tried,
        "crop_refine_seconds": round(time.time() - t0, 3),
        "after_crop_refine": len(merged),
    }


def _remap(
    det: Detection, dx: int, dy: int, full_w: int, full_h: int,
    *, tile_box: tuple[int, int, int, int] | None = None,
) -> Detection:
    """把块内坐标映射回全图坐标，并把 mask 贴进全图尺寸的数组。"""
    x1, y1, x2, y2 = det.bbox
    bbox = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    full_mask = None
    if det.mask is not None:
        full_mask = np.zeros((full_h, full_w), dtype=bool)
        mh, mw = det.mask.shape
        # 裁剪到全图范围内（重叠区域可能越界）
        tgt_y0, tgt_x0 = dy, dx
        tgt_y1 = min(full_h, tgt_y0 + mh)
        tgt_x1 = min(full_w, tgt_x0 + mw)
        src_h = tgt_y1 - tgt_y0
        src_w = tgt_x1 - tgt_x0
        if src_h > 0 and src_w > 0:
            full_mask[tgt_y0:tgt_y1, tgt_x0:tgt_x1] = det.mask[:src_h, :src_w]

    meta = {**det.meta, "tile": [dx, dy]}
    if tile_box is not None:
        meta["tile_box"] = [int(v) for v in tile_box]
    return Detection(
        bbox=bbox, score=det.score, mask=full_mask, label=det.label,
        source=det.source, presence=det.presence, meta=meta,
    )


# --------------------------------------------------------------------------- #
# 结果序列化
# --------------------------------------------------------------------------- #

def serialize_detections(
    detections: Iterable[Detection],
    *,
    width: int,
    height: int,
    project_id: str | None = None,
    image_id: int | None = None,
    smooth_level: str = "medium",
    max_points: int = 200,
) -> tuple[list[dict[str, Any]], list[dict]]:
    """Detections -> (标注记录列表, mask RLE 列表)。

    每条标注记录是纯 JSON 可序列化的，可以直接回传给 API 落库：
      - polygon 已抽稀，内联存 DB（列表展示与导出都快）
      - mask 单独返回，由调用方写成每图一个的 RLE 文件
    """
    from annotate_ag.utils import polygons as poly_utils
    from annotate_ag.utils import rle as rle_utils

    records: list[dict[str, Any]] = []
    rles: list[dict] = []

    for det in detections:
        x1, y1, x2, y2 = (float(v) for v in det.bbox)
        # 框裁剪到图像范围内
        x1 = max(0.0, min(x1, float(width - 1)))
        x2 = max(0.0, min(x2, float(width - 1)))
        y1 = max(0.0, min(y1, float(height - 1)))
        y2 = max(0.0, min(y2, float(height - 1)))

        polygon: list[list[float]] = []
        mask_index = -1

        if det.mask is not None:
            try:
                polygon = poly_utils.mask_to_polygon(det.mask, smooth_level)
                polygon = poly_utils.decimate_polygon(polygon, max_points).tolist()
            except Exception as exc:  # noqa: BLE001 - 轮廓提取失败不该丢掉整条标注
                logger.warning("mask 转多边形失败: %s", exc)
                polygon = []
            try:
                rles.append(rle_utils.encode(det.mask))
                mask_index = len(rles) - 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("mask 编码 RLE 失败: %s", exc)

        if x2 <= x1 or y2 <= y1:
            # 框退化但可能有 mask，用 mask 外接框兜底
            if det.mask is not None and det.mask.any():
                ys, xs = np.nonzero(det.mask)
                x1, x2 = float(xs.min()), float(xs.max())
                y1, y2 = float(ys.min()), float(ys.max())
            else:
                continue

        records.append({
            "bbox": [x1, y1, x2, y2],
            "polygon": polygon,
            "mask_index": mask_index,
            "area": float(det.area),
            "score": float(det.score),
            "presence": det.presence,
            "label": det.label,
            "source": det.source,
        })

    return records, rles
