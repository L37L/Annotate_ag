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


# --------------------------------------------------------------------------- #
# 分块
# --------------------------------------------------------------------------- #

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


def nms(detections: list[Detection], iou_threshold: float = 0.6) -> list[Detection]:
    """按分数从高到低贪心抑制重叠框。

    分块推理会让同一个目标在相邻块里被检出多次，必须去重。
    优先用 mask IoU（更准），没有 mask 时退回框 IoU。
    """
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        if any(_overlap(det, k) > iou_threshold for k in kept):
            continue
        kept.append(det)
    return kept


def _overlap(a: Detection, b: Detection) -> float:
    if a.mask is not None and b.mask is not None \
            and a.mask.shape == b.mask.shape:
        inter = np.logical_and(a.mask, b.mask).sum()
        if inter == 0:
            return 0.0
        union = np.logical_or(a.mask, b.mask).sum()
        return float(inter) / float(union) if union else 0.0
    return box_iou(a.bbox, b.bbox)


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
    tiling: dict[str, Any] | None = None,
    nms_iou: float = 0.6,
) -> tuple[list[Detection], dict[str, Any]]:
    """对单张图跑标注。

    Args:
        image: PIL.Image（调用方负责 EXIF 转正）
        tiling: {"enabled": bool, "grid": [c, r], "overlap": float}
    Returns:
        (detections, timings)
    """
    t0 = time.time()
    times: dict[str, Any] = {}

    tiling = tiling or {}
    use_tiling = bool(tiling.get("enabled")) and not box_prompts

    if not use_tiling:
        if box_prompts:
            dets = adapter.annotate_with_boxes(
                image, boxes=box_prompts, text=text,
                confidence=confidence, label=label, cache_key=cache_key,
            )
        else:
            dets = adapter.annotate(
                image, text=text, confidence=confidence,
                label=label, cache_key=cache_key,
            )
        times["total"] = round(time.time() - t0, 3)
        times["tiles"] = 1
        return dets, times

    # ---- 分块放大 ----
    grid = tuple(tiling.get("grid", (2, 2)))
    overlap = float(tiling.get("overlap", 0.2))
    width, height = image.size
    tiles = make_tiles(width, height, grid, overlap)

    all_dets: list[Detection] = []
    for (x0, y0, x1, y1) in tiles:
        crop = image.crop((x0, y0, x1, y1))
        part = adapter.annotate(crop, text=text, confidence=confidence, label=label)
        for d in part:
            all_dets.append(_remap(d, x0, y0, width, height))

    merged = nms(all_dets, iou_threshold=nms_iou)
    times["total"] = round(time.time() - t0, 3)
    times["tiles"] = len(tiles)
    times["raw_detections"] = len(all_dets)
    times["after_nms"] = len(merged)
    return merged, times


def _remap(det: Detection, dx: int, dy: int, full_w: int, full_h: int) -> Detection:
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

    return Detection(
        bbox=bbox, score=det.score, mask=full_mask, label=det.label,
        source=det.source, presence=det.presence,
        meta={**det.meta, "tile": [dx, dy]},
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
