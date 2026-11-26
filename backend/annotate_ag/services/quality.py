"""标注质量检查：重复标注分析/清理，以及边界、极小目标、低置信统计。

为什么单独成模块：
  - 这些判断只依赖数据库里的几何（框/多边形/RLE），不需要 torch，
    所以 API 进程和 Agent 工具都能直接调用；
  - 同一套规则既服务于「人工点一下清理」，也服务于 Agent 的
    `analyze_annotations` / `dedupe_annotations` 工具。

重复的定义有两条（任一命中即视为重复）：
  - IoU 高：两个框/两个 mask 基本重合；
  - 包含度高：交集 / 较小面积很大。嵌套的「整体 + 局部」IoU 往往只有 0.3，
    但包含度接近 1，只看 IoU 会漏掉这类最常见的重复。

**有 mask 时以 mask 几何为准**，框指标只在 mask 缺失/不可比时使用。
框嵌套不等于 mask 嵌套：大水域的框里常套着一块独立小水域，只看框会误判。
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Sequence

import numpy as np

from .. import db
from . import repository as repo

logger = logging.getLogger(__name__)

#: 人工标注优先保留；导入标签高于 auto、低于人工修改。
_SOURCE_RANK = {"manual": 4, "edited": 3, "verified": 4, "imported": 2, "auto": 1}


def _bbox(a: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(a.get("bbox_x1", 0.0)), float(a.get("bbox_y1", 0.0)),
        float(a.get("bbox_x2", 0.0)), float(a.get("bbox_y2", 0.0)),
    )


def _area(a: dict[str, Any]) -> float:
    x1, y1, x2, y2 = _bbox(a)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _priority(a: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(_SOURCE_RANK.get(str(a.get("source", "auto")), 1)),
        float(a.get("score", 0.0)),
        _area(a),
    )


def box_overlap_stats(
    a: Sequence[float], b: Sequence[float]
) -> tuple[float, float]:
    """(IoU, 包含度)。包含度 = 交集 / 较小框面积。"""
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


def _decode_mask(masks: list[dict], index: int) -> np.ndarray | None:
    if not (0 <= index < len(masks)):
        return None
    try:
        from ..utils import rle as rle_utils

        return rle_utils.decode(masks[index])
    except Exception as exc:  # noqa: BLE001
        logger.debug("解码 mask 失败 index=%s: %s", index, exc)
        return None


def mask_overlap_stats(
    a: np.ndarray | None, b: np.ndarray | None
) -> tuple[float, float] | None:
    """mask IoU 与包含度；mask 不可比时返回 ``None``。

    返回 ``None`` 而不是 ``(0, 0)`` 很重要：``(0, 0)`` 表示「两张 mask 确实
    不重叠」，调用方不应再退回框指标；``None`` 才表示「没有 mask 可用」。
    早先把两者混为一谈，导致判重时用 ``max(框, mask)``，框嵌套但 mask
    不相交的合法多实例会被误判成重复（见 pair_overlap_stats）。

    大图先降采样，避免一次分析几千条 mask 时卡住 API。
    """
    if a is None or b is None or a.shape != b.shape:
        return None
    h, w = a.shape
    stride = max(1, int(np.ceil(max(h, w) / 256)))
    am = a[::stride, ::stride] if stride > 1 else a
    bm = b[::stride, ::stride] if stride > 1 else b
    if not am.any() or not bm.any():
        # 小目标降采样后消失：退回全分辨率，保证不漏判
        am, bm = a, b
    inter = int(np.logical_and(am, bm).sum())
    if inter <= 0:
        return 0.0, 0.0
    union = int(np.logical_or(am, bm).sum())
    smaller = min(int(am.sum()), int(bm.sum()))
    return (
        inter / union if union else 0.0,
        inter / smaller if smaller else 0.0,
    )


def pair_overlap_stats(
    box_a: Sequence[float],
    box_b: Sequence[float],
    mask_a: np.ndarray | None = None,
    mask_b: np.ndarray | None = None,
) -> tuple[float, float, str]:
    """判重用的 (IoU, 包含度, 依据)。

    **有 mask 时以 mask 为准**，只有 mask 缺失或不可比时才退回框指标。
    为什么不能取 ``max(框, mask)``：大水域这类目标常出现「大 mask 的框里
    套着另一块独立水域」——框包含度≈1，但两张 mask 完全不相交。取 max
    会把这种合法多实例判成重复，清理时误删。
    """
    mask_stats = mask_overlap_stats(mask_a, mask_b)
    if mask_stats is not None:
        return mask_stats[0], mask_stats[1], "mask"
    iou, contain = box_overlap_stats(box_a, box_b)
    return iou, contain, "box"


# --------------------------------------------------------------------------- #
# 候选图片
# --------------------------------------------------------------------------- #

def _candidate_images(
    project_id: str,
    *,
    task_id: str | None,
    image_ids: Sequence[int] | None,
    limit_images: int,
    scan_all: bool = False,
) -> list[dict[str, Any]]:
    sql = [
        "SELECT i.id, i.rel_path, i.width, i.height, COUNT(a.id) AS annotation_count",
        "FROM image i JOIN annotation a ON a.image_id = i.id AND a.deleted_at IS NULL",
        "WHERE i.project_id = ?",
    ]
    params: list[Any] = [project_id]

    if task_id:
        sql.append("AND i.id IN (SELECT image_id FROM job WHERE task_id = ?)")
        params.append(task_id)

    ids = [int(i) for i in (image_ids or []) if int(i) > 0]
    if ids:
        # 用户明确指定图片时不受「只扫标注数 > 1」的限制
        marks = ",".join("?" for _ in ids)
        sql.append(f"AND i.id IN ({marks})")
        params.extend(ids)
        sql.append("GROUP BY i.id ORDER BY i.id LIMIT ?")
    elif scan_all:
        # 全量质量统计：单标注的图也要计入「贴边/极小/低置信」。
        # 注意这只是不按标注数过滤；没有标注的图本来就不在 JOIN 结果里。
        sql.append("GROUP BY i.id ORDER BY i.id")
        sql.append("LIMIT ?")
    else:
        sql.append("GROUP BY i.id HAVING COUNT(a.id) > 1 ORDER BY COUNT(a.id) DESC, i.id")
        sql.append("LIMIT ?")
    params.append(max(1, min(int(limit_images), 5000)))
    return [dict(r) for r in db.query_all(" ".join(sql), tuple(params))]


# --------------------------------------------------------------------------- #
# 分析 / 清理
# --------------------------------------------------------------------------- #

def analyze(
    project_id: str,
    *,
    task_id: str | None = None,
    image_ids: Sequence[int] | None = None,
    same_class_only: bool = True,
    iou_threshold: float = 0.6,
    containment_threshold: float = 0.85,
    limit_images: int = 200,
    low_confidence: float = 0.35,
    scan_all: bool = False,
) -> dict[str, Any]:
    """扫描重复标注并做质量统计。只读，不修改数据库。

    ``scan_all=False``（旧行为）只扫「标注数 > 1」的图，因为它最初是为判重
    服务的。但这会让「贴边/低置信」统计悄悄只覆盖一部分图片，Agent 很容易
    把 ``images_scanned`` 误读成全项目图片数。需要全项目统计时传 True。
    """
    images = _candidate_images(
        project_id, task_id=task_id, image_ids=image_ids,
        limit_images=limit_images, scan_all=scan_all,
    )

    clusters: list[dict[str, Any]] = []
    removable_ids: set[int] = set()
    annotations_scanned = 0
    border_touching = 0
    tiny = 0
    low_conf = 0
    by_source: dict[str, int] = {}

    for img in images:
        anns = repo.list_annotations(int(img["id"]))
        if not anns:
            continue
        annotations_scanned += len(anns)
        width = float(img.get("width") or 0)
        height = float(img.get("height") or 0)

        # 质量信号（与重复无关，但 Agent 汇报时很有用）
        for a in anns:
            src = str(a.get("source", "auto"))
            by_source[src] = by_source.get(src, 0) + 1
            x1, y1, x2, y2 = _bbox(a)
            if width > 0 and height > 0 and (
                x1 <= 2 or y1 <= 2 or x2 >= width - 2 or y2 >= height - 2
            ):
                border_touching += 1
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                tiny += 1
            if src == "auto" and float(a.get("score", 0.0)) < low_confidence:
                low_conf += 1

        if len(anns) < 2:
            continue

        masks = repo.read_masks(project_id, int(img["id"]))
        decoded: dict[int, np.ndarray] = {}

        pairs: list[dict[str, Any]] = []
        for i in range(len(anns)):
            a = anns[i]
            ax1, ay1, ax2, ay2 = _bbox(a)
            for j in range(i + 1, len(anns)):
                b = anns[j]
                if same_class_only and a.get("class_id") != b.get("class_id"):
                    continue

                b_iou, b_contain = box_overlap_stats(_bbox(a), _bbox(b))
                # 框几乎不重叠时，mask 也不可能高度重合；先跳过，
                # 避免为大量无关 pair 解码全分辨率 mask（这是分析慢的主因）
                if b_iou < 0.05 and b_contain < 0.1:
                    continue

                ma = mb = None
                mi_a = int(a.get("mask_index", -1))
                mi_b = int(b.get("mask_index", -1))
                if mi_a >= 0 and mi_b >= 0 and masks:
                    if mi_a not in decoded:
                        decoded[mi_a] = _decode_mask(masks, mi_a)
                    if mi_b not in decoded:
                        decoded[mi_b] = _decode_mask(masks, mi_b)
                    ma, mb = decoded.get(mi_a), decoded.get(mi_b)

                # 有 mask 就以 mask 为准；只有缺 mask 时才退回框指标。
                iou, contain, basis = pair_overlap_stats(
                    _bbox(a), _bbox(b), ma, mb,
                )

                if iou < iou_threshold and contain < containment_threshold:
                    continue

                keep, drop = (a, b) if _priority(a) >= _priority(b) else (b, a)
                pairs.append({
                    "keep_id": int(keep["id"]),
                    "drop_id": int(drop["id"]),
                    "class_id": keep.get("class_id"),
                    "iou": round(iou, 3),
                    "containment": round(contain, 3),
                    "basis": basis,
                    "keep_score": round(float(keep.get("score", 0.0)), 3),
                    "drop_score": round(float(drop.get("score", 0.0)), 3),
                    "keep_source": keep.get("source"),
                    "drop_source": drop.get("source"),
                })

        if not pairs:
            continue

        # 同一簇里保留一条最优，其余全部可删
        parent: dict[int, int] = {}

        def find(x: int) -> int:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for p in pairs:
            union(p["keep_id"], p["drop_id"])

        by_root: dict[int, list[int]] = {}
        for p in pairs:
            for aid in (p["keep_id"], p["drop_id"]):
                by_root.setdefault(find(aid), [])
                if aid not in by_root[find(aid)]:
                    by_root[find(aid)].append(aid)

        ann_by_id = {int(a["id"]): a for a in anns}
        for ids in by_root.values():
            members = [ann_by_id[i] for i in ids if i in ann_by_id]
            if len(members) < 2:
                continue
            keep = max(members, key=_priority)
            drop_ids = [int(m["id"]) for m in members if m["id"] != keep["id"]]
            removable_ids.update(drop_ids)
            clusters.append({
                "image_id": int(img["id"]),
                "rel_path": img.get("rel_path", ""),
                "keep_id": int(keep["id"]),
                "keep_source": keep.get("source"),
                "keep_score": round(float(keep.get("score", 0.0)), 3),
                "drop_ids": drop_ids,
                "pairs": [p for p in pairs if p["drop_id"] in drop_ids],
            })

    return {
        "project_id": project_id,
        "task_id": task_id,
        "scope": {
            "scan_all": bool(scan_all),
            "images_scanned": len(images),
            "limit_images": int(limit_images),
            "note": (
                "全项目质量统计（含只有 1 条标注的图）"
                if scan_all else
                "只扫描了「标注数 > 1」的图片；贴边/低置信数字不代表全项目"
            ),
        },
        "images_scanned": len(images),
        "annotations_scanned": annotations_scanned,
        "images_with_duplicates": len({c["image_id"] for c in clusters}),
        "duplicate_groups": len(clusters),
        "removable": len(removable_ids),
        "removable_ids": sorted(removable_ids),
        "clusters": clusters[:100],
        "truncated_clusters": max(0, len(clusters) - 100),
        "quality": {
            "border_touching": border_touching,
            "tiny": tiny,
            "low_confidence": low_conf,
            "by_source": by_source,
        },
        "thresholds": {
            "same_class_only": same_class_only,
            "iou": iou_threshold,
            "containment": containment_threshold,
            "low_confidence": low_confidence,
        },
        "recommendation": _recommendation(
            len(removable_ids), border_touching, tiny, low_conf
        ),
    }


def _recommendation(
    removable: int, border: int, tiny: int, low_conf: int
) -> str:
    parts: list[str] = []
    if removable:
        parts.append(
            f"发现 {removable} 条重复标注，建议先 dry_run 查看再清理；"
            "人工标注会优先保留。"
        )
    if border:
        parts.append(
            f"{border} 条标注贴到图片边缘，可能是目标被裁断或框越界，"
            "可对这些图开 tiling 或让人工确认。"
        )
    if tiny:
        parts.append(f"{tiny} 条极小目标，分块放大（tiling）通常能改善。")
    if low_conf:
        parts.append(
            f"{low_conf} 条自动标注置信度偏低；若集中在少数图片，"
            "可降低阈值重跑或改提示词。"
        )
    return " ".join(parts) or "没有发现明显的重复或边缘/小目标风险。"


def dedupe(
    project_id: str,
    *,
    task_id: str | None = None,
    image_ids: Sequence[int] | None = None,
    same_class_only: bool = True,
    iou_threshold: float = 0.6,
    containment_threshold: float = 0.85,
    limit_images: int = 200,
    dry_run: bool = True,
) -> dict[str, Any]:
    """按分析结果软删除重复标注。dry_run=True 时只返回将要删除的内容。"""
    result = analyze(
        project_id,
        task_id=task_id,
        image_ids=image_ids,
        same_class_only=same_class_only,
        iou_threshold=iou_threshold,
        containment_threshold=containment_threshold,
        limit_images=limit_images,
    )
    ids = list(result["removable_ids"])
    removed = 0
    if not dry_run:
        for annotation_id in ids:
            try:
                if repo.soft_delete_annotation(int(annotation_id)):
                    removed += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("软删除重复标注 %s 失败: %s", annotation_id, exc)
    result["dry_run"] = dry_run
    result["removed"] = removed
    return result


def analyze_images(
    project_id: str,
    image_ids: Iterable[int],
    **kwargs: Any,
) -> dict[str, Any]:
    """只分析指定的几张图（供前端「本图整理」用）。"""
    return analyze(project_id, image_ids=list(image_ids), **kwargs)
