"""导入标签 vs 新推理：创建对比任务、匹配、逐实例决策。

候选与 baseline 的几何都只用于后端计算；前端详情只拿 polygon/bbox。
"""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
from collections import Counter
from typing import Any, Sequence

import numpy as np

from .. import db
from ..config import get_config
from ..schemas import ClassSpec, TaskSpec
from ..utils import polygons as poly_utils
from ..utils import rle as rle_utils
from . import comparison_store, import_store, repository as repo, storage
from . import quality
from .tasks import TaskError, create_annotation_task

_MAX_REVISION_ITEMS = 100

logger = logging.getLogger(__name__)


class ComparisonError(ValueError):
    pass


class ComparisonConflict(ValueError):
    """状态冲突（已处理/任务未结束/已关闭）。"""


class ComparisonStale(ValueError):
    """baseline 已被改动/删除。"""


_DIFF_ORDER = {"added": 0, "missing": 1, "class_changed": 2, "modified": 3, "unchanged": 4}
_ACTIONS = {
    "modified": {"adopt_new", "keep_original", "keep_both"},
    "class_changed": {"adopt_new", "keep_original", "keep_both"},
    "added": {"adopt_new", "ignore"},
    "missing": {"keep_original", "delete_baseline"},
    "unchanged": set(),
}


def _classes(project_id: str, class_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
    wanted = {int(c) for c in class_ids}
    return {int(c["id"]): c for c in repo.list_classes(project_id)
            if int(c["id"]) in wanted}


def _name_index(classes: dict[int, dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for cid, c in classes.items():
        for name in (c.get("name"), c.get("name_en"), *(c.get("synonyms_json") or [])):
            n = str(name or "").strip().casefold()
            if n:
                out.setdefault(n, int(cid))
    return out


# --------------------------------------------------------------------------- #
# 创建
# --------------------------------------------------------------------------- #

def create_comparison(project_id: str, *, import_id: str | None, name: str,
                      scope: str, class_ids: Sequence[int], spec: TaskSpec,
                      match_iou: float = 0.5,
                      unchanged_iou: float = 0.8) -> dict[str, Any]:
    project = repo.get_project(project_id)
    if project is None:
        raise ComparisonError(f"项目不存在：{project_id}")
    if scope not in ("baseline", "all"):
        raise ComparisonError("scope 只能是 baseline 或 all")
    if not (0.0 <= float(match_iou) <= float(unchanged_iou) <= 1.0):
        raise ComparisonError("阈值必须满足 0 <= match_iou <= unchanged_iou <= 1")
    wanted = list(dict.fromkeys(int(c) for c in class_ids))
    if not wanted:
        raise ComparisonError("至少选择一个对比类别")
    classes = _classes(project_id, wanted)
    missing = [cid for cid in wanted if cid not in classes]
    if missing:
        raise ComparisonError(f"这些类别不属于项目：{missing}")

    imp = None
    if import_id:
        imp = import_store.get_import(import_id)
        if imp is None or imp["project_id"] != project_id:
            raise ComparisonError(f"导入批次不存在：{import_id}")
        if imp["state"] != "active":
            raise ComparisonConflict(f"导入批次不是 active（当前 {imp['state']}）")
    if scope == "baseline":
        if imp is None:
            raise ComparisonError("scope=baseline 时必须指定导入批次")
        image_ids = import_store.list_import_image_ids(imp["id"])
    else:
        image_ids = [int(r["id"]) for r in repo.list_images(project_id, limit=1_000_000)]
    if not image_ids:
        raise ComparisonError("对比图片集为空：请确认导入批次匹配到了图片")
    cap = int(get_config().get("tasks.max_images_per_task", 200000))
    if len(image_ids) > cap:
        raise ComparisonError(f"图片数 {len(image_ids)} 超过单任务上限 {cap}")

    class_specs = [
        ClassSpec(
            name=str(classes[cid]["name"]),
            name_en=str(classes[cid].get("name_en") or classes[cid]["name"]),
            synonyms_en=list(classes[cid].get("synonyms_json") or []),
            color=str(classes[cid].get("color") or "#22d3ee"),
        )
        for cid in wanted
    ]
    spec = spec.model_copy(deep=True)
    spec.project_id = project_id
    spec.classes = class_specs
    spec.images = None

    comp = comparison_store.create_comparison(
        project_id, import_id=imp["id"] if imp else None,
        name=name or "、".join(c.name for c in class_specs),
        scope=scope, class_ids=wanted,
        match_iou=float(match_iou), unchanged_iou=float(unchanged_iou),
    )
    try:
        task = create_annotation_task(
            project_id, spec, name=f"对比：{comp['name']}", image_ids=image_ids,
            comparison_id=comp["id"],
        )
    except Exception as exc:  # noqa: BLE001
        comparison_store.update_comparison(
            comp["id"], state="failed", error=str(exc)[:2000]
        )
        raise ComparisonError(f"创建对比任务失败：{exc}") from exc
    comparison_store.update_comparison(
        comp["id"], task_id=task["id"], state="running"
    )
    return get_comparison(comp["id"])  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# 匹配
# --------------------------------------------------------------------------- #

def _decode_mask(masks: Sequence[dict], index: int) -> np.ndarray | None:
    if not (0 <= int(index) < len(masks)):
        return None
    try:
        return rle_utils.decode(masks[int(index)])
    except Exception:  # noqa: BLE001
        return None


def _mask_for_ann(ann: dict[str, Any], masks: Sequence[dict],
                  height: int, width: int) -> np.ndarray | None:
    mask = _decode_mask(masks, int(ann.get("mask_index", -1)))
    if mask is not None:
        return mask
    polygon = ann.get("polygon_json") or ann.get("polygon") or []
    if len(polygon) >= 3:
        return poly_utils.polygon_to_mask(polygon, height, width)
    return None


def _box(ann: dict[str, Any]) -> tuple[float, float, float, float]:
    return (float(ann.get("bbox_x1", 0.0)), float(ann.get("bbox_y1", 0.0)),
            float(ann.get("bbox_x2", 0.0)), float(ann.get("bbox_y2", 0.0)))


def match_image(project_id: str, image_id: int, *, baseline: Sequence[dict[str, Any]],
                candidates: Sequence[dict[str, Any]],
                baseline_masks: Sequence[dict], candidate_masks: Sequence[dict],
                match_iou: float, unchanged_iou: float) -> list[dict[str, Any]]:
    img = repo.get_image(image_id)
    if img is None:
        return []
    height, width = int(img["height"]), int(img["width"])
    b_masks = {int(a["id"]): _mask_for_ann(a, baseline_masks, height, width)
               for a in baseline}
    c_masks = {int(c["id"]): _mask_for_ann(c, candidate_masks, height, width)
               for c in candidates}

    pairs: list[tuple[bool, float, dict, dict, str]] = []
    for a in baseline:
        ba = _box(a)
        for c in candidates:
            bc = _box(c)
            box_iou, contain = quality.box_overlap_stats(ba, bc)
            if box_iou <= 0 and contain <= 0:
                continue
            iou, _, kind = quality.pair_overlap_stats(
                ba, bc, b_masks.get(int(a["id"])), c_masks.get(int(c["id"]))
            )
            if iou <= 0:
                continue
            if kind == "mask" and (
                b_masks.get(int(a["id"])) is None or c_masks.get(int(c["id"])) is None
            ):
                kind = "polygon"
            pairs.append((int(a["class_id"]) == int(c["class_id"]), float(iou), a, c, kind))

    used_b: set[int] = set()
    used_c: set[int] = set()
    items: list[dict[str, Any]] = []

    def take(same_class: bool) -> None:
        group = [p for p in pairs if p[0] is same_class]
        group.sort(key=lambda p: (-p[1], int(p[2]["id"]), int(p[3]["id"])))
        for _, iou, a, c, kind in group:
            if int(a["id"]) in used_b or int(c["id"]) in used_c:
                continue
            if iou < match_iou:
                continue
            used_b.add(int(a["id"]))
            used_c.add(int(c["id"]))
            if not same_class:
                dtype = "class_changed"
            elif iou >= unchanged_iou:
                dtype = "unchanged"
            else:
                dtype = "modified"
            items.append({
                "diff_type": dtype, "iou": iou, "iou_kind": kind,
                "baseline_annotation_id": int(a["id"]),
                "baseline_class_id": int(a["class_id"]),
                "baseline_bbox": list(_box(a)),
                "baseline_polygon": a.get("polygon_json") or [],
                "baseline_updated_at": a.get("updated_at"),
                "candidate_id": int(c["id"]),
                "state": "unchanged" if dtype == "unchanged" else "pending",
            })

    take(True)
    take(False)

    for a in baseline:
        if int(a["id"]) in used_b:
            continue
        items.append({
            "diff_type": "missing", "iou": 0.0, "iou_kind": "bbox",
            "baseline_annotation_id": int(a["id"]),
            "baseline_class_id": int(a["class_id"]),
            "baseline_bbox": list(_box(a)),
            "baseline_polygon": a.get("polygon_json") or [],
            "baseline_updated_at": a.get("updated_at"),
            "candidate_id": None, "state": "pending",
        })
    for c in candidates:
        if int(c["id"]) in used_c:
            continue
        items.append({
            "diff_type": "added", "iou": 0.0, "iou_kind": "bbox",
            "baseline_annotation_id": None, "baseline_class_id": None,
            "baseline_bbox": [], "baseline_polygon": [],
            "baseline_updated_at": None,
            "candidate_id": int(c["id"]), "state": "pending",
        })
    return items


def _load_baseline(project_id: str, comp: dict[str, Any],
                   image_id: int) -> list[dict[str, Any]]:
    class_ids = {int(c) for c in (comp.get("class_ids_json") or [])}
    return [
        a for a in repo.list_annotations(image_id)
        if a["source"] != "auto" and int(a["class_id"]) in class_ids
    ]


def _reason(items: Sequence[dict[str, Any]]) -> str:
    c = Counter(i["diff_type"] for i in items if i["state"] == "pending")
    parts = []
    if c.get("added"):
        parts.append(f"新增 {c['added']}")
    if c.get("missing"):
        parts.append(f"缺失 {c['missing']}")
    if c.get("modified"):
        parts.append(f"修改 {c['modified']}")
    if c.get("class_changed"):
        parts.append(f"类别变化 {c['class_changed']}")
    return "数据集对比：" + ("、".join(parts) if parts else "有差异")


def _refresh_review(comp: dict[str, Any], image_id: int,
                    items: Sequence[dict[str, Any]]) -> None:
    task_id = comp.get("task_id")
    if not task_id:
        return
    pending = [i for i in items if i["state"] == "pending"]
    if pending:
        repo.upsert_review_item(
            image_id, task_id, _reason(items),
            min(1.0, 0.5 + 0.05 * len(pending)),
            {
                "kind": "comparison",
                "comparison_id": comp["id"],
                "diff_counts": dict(Counter(i["diff_type"] for i in pending)),
                "pending_count": len(pending),
            },
        )
    else:
        changed = any(i["state"] in ("adopted", "kept_both", "deleted_baseline")
                      for i in items)
        repo.resolve_review_for_task(image_id, task_id,
                                     "fixed" if changed else "accepted")


# --------------------------------------------------------------------------- #
# worker 结果落库
# --------------------------------------------------------------------------- #

def process_result(task: dict[str, Any], image_id: int, *,
                   detections: Sequence[dict[str, Any]],
                   masks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    comp_id = task.get("comparison_id")
    if not comp_id:
        raise ComparisonError("任务没有 comparison_id")
    comp = comparison_store.get_comparison(str(comp_id))
    if comp is None:
        raise ComparisonError(f"对比不存在：{comp_id}")
    if comp["state"] in ("ready", "reviewing", "closed", "cancelled", "failed"):
        raise ComparisonConflict(f"对比已结束（{comp['state']}），拒绝迟到结果")
    project_id = str(task["project_id"])
    class_ids = [int(c) for c in (comp.get("class_ids_json") or [])]
    classes = _classes(project_id, class_ids)
    name_to_id = _name_index(classes)
    primary = class_ids[0] if len(class_ids) == 1 else None

    existing = comparison_store.list_items(comp["id"], image_id)
    if any(i["state"] not in ("pending", "unchanged") for i in existing):
        return {"duplicate": True, "items": len(existing)}

    candidate_rows: list[dict[str, Any]] = []
    skipped_unknown = 0
    for det in detections:
        bbox = det.get("bbox") or []
        if len(bbox) < 4:
            continue
        cname = str(det.get("class_name") or "")
        cid = name_to_id.get(cname.strip().casefold())
        if cid is None:
            if primary is not None:
                cid = primary
            else:
                skipped_unknown += 1
                continue
        if int(cid) not in class_ids:
            skipped_unknown += 1
            continue
        mi = int(det.get("mask_index", -1))
        if mi < 0 or mi >= len(masks):
            mi = -1
        candidate_rows.append({
            "class_id": int(cid), "bbox": [float(v) for v in bbox[:4]],
            "polygon": det.get("polygon") or [],
            "mask_index": mi, "area": float(det.get("area", 0.0)),
            "score": float(det.get("score", 0.0)),
            "clip_score": float(det.get("clip_score", 0.0)),
            "prompt": str(det.get("label", "")),
        })

    with repo.locked_image(project_id, image_id):
        comparison_store.delete_image_artifacts(comp["id"], image_id)
        storage.write_json_atomic(
            storage.comparison_mask_file(project_id, comp["id"], image_id),
            list(masks),
        )
        comparison_store.add_candidates(comp["id"], image_id, candidate_rows)
        candidates = comparison_store.list_candidates(comp["id"], image_id)
        baseline = _load_baseline(project_id, comp, image_id)
        baseline_masks = repo.read_masks(project_id, image_id)
        items = match_image(
            project_id, image_id, baseline=baseline, candidates=candidates,
            baseline_masks=baseline_masks, candidate_masks=list(masks),
            match_iou=float(comp["match_iou"]),
            unchanged_iou=float(comp["unchanged_iou"]),
        )
        for item in items:
            comparison_store.add_item(comp["id"], image_id, item)
        stored = comparison_store.list_items(comp["id"], image_id)
        _refresh_review(comp, image_id, stored)

    comparison_store.update_comparison(
        comp["id"], stats_json=comparison_store.stats(comp["id"])
    )
    return {
        "candidates": len(candidates),
        "items": len(items),
        "pending": sum(1 for i in items if i["state"] == "pending"),
        "skipped_unknown": skipped_unknown,
    }


# --------------------------------------------------------------------------- #
# 详情
# --------------------------------------------------------------------------- #

def _live_annotations(image_id: int) -> dict[int, dict[str, Any]]:
    return {int(a["id"]): a for a in repo.list_annotations(image_id, include_deleted=True)}


def _compact_masks(
    masks: Sequence[dict], used: set[int],
) -> tuple[list[dict], dict[int, int]]:
    """只保留当前差异实际引用的 mask，并返回旧下标 -> 新下标映射。

    详情是只读展示，裁剪不影响决策接口（那里仍读完整 mask 文件）。
    """
    remap: dict[int, int] = {}
    kept: list[dict] = []
    for old in sorted(used):
        if 0 <= old < len(masks):
            remap[old] = len(kept)
            kept.append(masks[old])
    return kept, remap


def _remap_item_masks(items: Sequence[dict[str, Any]], side: str,
                      remap: dict[int, int]) -> None:
    for item in items:
        obj = item.get(side)
        if not obj:
            continue
        old = obj.get("mask_index")
        if old is None:
            continue
        obj["mask_index"] = remap.get(int(old))


def image_detail(comparison_id: str, image_id: int) -> dict[str, Any]:
    comparison_store.reset_stuck_items(comparison_id)
    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        raise ComparisonError(f"对比不存在：{comparison_id}")
    comp = dict(comp)
    comp["stats"] = comparison_store.stats(comparison_id)
    img = repo.get_image(image_id)
    if img is None or img["project_id"] != comp["project_id"]:
        raise ComparisonError("图片不属于该对比/项目")
    items = comparison_store.list_items(comparison_id, image_id)
    if not items:
        raise ComparisonError("这张图没有对比结果")
    candidates = {int(c["id"]): c for c in comparison_store.list_candidates(comparison_id, image_id)}
    classes = {int(c["id"]): c for c in repo.list_classes(comp["project_id"])}
    live = _live_annotations(image_id)
    # 复核页要能看 mask；baseline 在项目 mask 文件里，候选在 comparison 自己的
    # masks 文件里。两者都可能不存在（老数据/bbox-only），前端按空数组降级。
    baseline_masks = repo.read_masks(str(comp["project_id"]), image_id)
    candidate_masks = _comparison_masks(str(comp["project_id"]), comparison_id, image_id) or []

    out_items = []
    stale_any = False
    for item in items:
        live_base = live.get(int(item["baseline_annotation_id"])) if item["baseline_annotation_id"] else None
        deleted = bool(item["baseline_annotation_id"]) and (
            live_base is None or live_base.get("deleted_at") is not None
        )
        stale = bool(
            live_base is not None
            and item.get("baseline_updated_at") is not None
            and abs(float(live_base.get("updated_at") or 0) - float(item["baseline_updated_at"])) > 1e-6
        )
        if item["state"] in ("pending", "adopting") and (stale or deleted):
            stale_any = True
        base_cid = item.get("baseline_class_id")
        base_cls = classes.get(int(base_cid)) if base_cid is not None else None
        cand = candidates.get(int(item["candidate_id"])) if item["candidate_id"] else None
        cand_cls = classes.get(int(cand["class_id"])) if cand else None
        out_items.append({
            "item_id": int(item["id"]),
            "diff_type": item["diff_type"],
            "iou": float(item["iou"]),
            "iou_kind": item["iou_kind"],
            "state": item["state"],
            "baseline": {
                "annotation_id": item["baseline_annotation_id"],
                "class_id": base_cid,
                "class_name": base_cls["name"] if base_cls else "?",
                "color": base_cls["color"] if base_cls else "#888888",
                "bbox": item["baseline_bbox_json"] or [],
                "polygon": item["baseline_polygon_json"] or [],
                "mask_index": (
                    int(live_base["mask_index"])
                    if live_base and live_base.get("mask_index") is not None
                    else None
                ),
                "deleted": deleted,
                "stale": stale,
            } if item["baseline_annotation_id"] else None,
            "candidate": {
                "candidate_id": int(cand["id"]),
                "class_id": int(cand["class_id"]),
                "class_name": cand_cls["name"] if cand_cls else "?",
                "color": cand_cls["color"] if cand_cls else "#888888",
                "bbox": [cand["bbox_x1"], cand["bbox_y1"], cand["bbox_x2"], cand["bbox_y2"]],
                "polygon": cand["polygon_json"] or [],
                "mask_index": int(cand.get("mask_index", -1)),
                "score": float(cand["score"]),
            } if cand else None,
        })
    out_items.sort(key=lambda i: (
        0 if i["state"] in ("pending", "adopting") else 1,
        _DIFF_ORDER.get(i["diff_type"], 9), i["item_id"],
    ))

    # 详情只返回当前差异用到的 mask。项目 mask 文件和候选 mask 文件里
    # 可能还留着历史标注/未参与本次对比的条目，全量返回会让响应从
    # 几十 KB 膨胀到几 MB。
    baseline_used = {
        int(it["baseline"]["mask_index"]) for it in out_items
        if it["baseline"] and it["baseline"].get("mask_index") is not None
    }
    candidate_used = {
        int(it["candidate"]["mask_index"]) for it in out_items
        if it["candidate"] and it["candidate"].get("mask_index") is not None
    }
    baseline_masks, baseline_remap = _compact_masks(baseline_masks, baseline_used)
    candidate_masks, candidate_remap = _compact_masks(candidate_masks, candidate_used)
    _remap_item_masks(out_items, "baseline", baseline_remap)
    _remap_item_masks(out_items, "candidate", candidate_remap)

    pending = sum(1 for i in out_items if i["state"] in ("pending", "adopting"))
    return {
        "comparison": comp,
        "image": {k: img[k] for k in ("id", "rel_path", "width", "height")},
        "items": out_items,
        "baseline_masks": baseline_masks,
        "candidate_masks": candidate_masks,
        "pending_count": pending,
        "stale": stale_any,
    }


# --------------------------------------------------------------------------- #
# 决策
# --------------------------------------------------------------------------- #

def _comparison_masks(project_id: str, comparison_id: str,
                     image_id: int) -> list[dict] | None:
    """读一次候选 mask 文件，供整批决策共用。"""
    path = storage.comparison_mask_file(project_id, comparison_id, image_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        logger.warning("读取候选 mask 失败 %s", path)
        return None


def _candidate_rle(masks: Sequence[dict] | None, candidate: dict[str, Any],
                   image: dict[str, Any] | None) -> dict | None:
    """从已加载的候选 mask 列表取 RLE；没有 mask 时用 polygon 栅格化。"""
    if masks is not None:
        idx = int(candidate.get("mask_index", -1))
        if 0 <= idx < len(masks):
            return masks[idx]
    polygon = candidate.get("polygon_json") or []
    if len(polygon) >= 3 and image is not None:
        mask = poly_utils.polygon_to_mask(
            polygon, int(image["height"]), int(image["width"])
        )
        return rle_utils.encode(mask)
    return None


def _insert_annotation(conn, *, image_id: int, candidate: dict[str, Any],
                       mask_index: int) -> int:
    ts = db.now()
    cur = conn.execute(
        "INSERT INTO annotation (image_id, class_id, bbox_x1, bbox_y1, bbox_x2, "
        "bbox_y2, polygon_json, mask_index, area, score, clip_score, source, "
        "model, prompt, version, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'edited', 'sam3', ?, 1, ?, ?)",
        (
            int(image_id), int(candidate["class_id"]),
            float(candidate["bbox_x1"]), float(candidate["bbox_y1"]),
            float(candidate["bbox_x2"]), float(candidate["bbox_y2"]),
            json.dumps(candidate.get("polygon_json") or [], ensure_ascii=False),
            int(mask_index), float(candidate.get("area", 0.0)),
            float(candidate.get("score", 0.0)), float(candidate.get("clip_score", 0.0)),
            str(candidate.get("prompt", "")), ts, ts,
        ),
    )
    return int(cur.lastrowid)


def _plan_action(item: dict[str, Any], action: str, *,
                 live: dict[int, dict[str, Any]],
                 image: dict[str, Any] | None,
                 masks: list[dict],
                 candidate_masks: Sequence[dict] | None,
                 candidates: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """计算一条差异的处理结果；不写库、不写文件。

    masks 是项目 mask 列表（就地追加），调用方最后统一写一次文件。
    """
    baseline_id = item.get("baseline_annotation_id")
    live_base = live.get(int(baseline_id)) if baseline_id else None
    if live_base is not None and live_base.get("deleted_at") is not None:
        live_base = None

    if action in ("keep_original", "ignore"):
        if (action == "keep_original"
                and item["diff_type"] in ("modified", "class_changed")
                and baseline_id and live_base is None):
            raise ComparisonStale("原标注已被删除，无法保留；请改选采用新标注")
        return {"state": "ignored" if action == "ignore" else "kept_original",
                "delete_baseline": None, "insert": None}

    if action == "delete_baseline":
        return {
            "state": "deleted_baseline",
            "delete_baseline": int(baseline_id) if live_base is not None else None,
            "insert": None,
        }

    if action not in ("adopt_new", "keep_both"):
        raise ComparisonError(f"未知动作：{action}")
    candidate = (
        candidates.get(int(item["candidate_id"]))
        if item.get("candidate_id") else None
    )
    if candidate is None:
        raise ComparisonStale("这条差异没有候选标注，不能采用新标注")
    if action == "keep_both" and live_base is None:
        raise ComparisonStale("原标注已被删除，无法“两者都留”；请选择采用新标注")

    rle = _candidate_rle(candidate_masks, candidate, image)
    mask_index = -1
    if rle is not None:
        mask_index = len(masks)
        masks.append(rle)
    return {
        "state": "kept_both" if action == "keep_both" else "adopted",
        "delete_baseline": int(baseline_id) if action == "adopt_new" and baseline_id else None,
        "insert": (candidate, mask_index),
    }


def _resolve_items(comp: dict[str, Any], image_id: int,
                   jobs: Sequence[tuple[dict[str, Any], str]]) -> list[dict[str, Any]]:
    """批量处理同一张图上的差异。

    性能要点（对比逐条 resolve）：
      - 候选 mask / 项目 mask 各读一次，整批只写一次 mask 文件；
      - 所有标注插入、baseline 软删、差异状态更新在**一个事务**里；
      - 复核收尾、图片状态、统计都只做一次。
    返回内部结果（失败项带 exc），由调用方决定对外表达。
    """
    if not jobs:
        return []
    from . import annotation_history as history

    project_id = str(comp["project_id"])
    comp_id = str(comp["id"])
    merged: list[dict[str, Any]] = []
    with repo.locked_image(project_id, image_id):
        claimed = comparison_store.claim_items([int(i["id"]) for i, _ in jobs])
        live = {
            int(a["id"]): a
            for a in repo.list_annotations(image_id, include_deleted=True)
        }
        image = repo.get_image(image_id)
        adopt_jobs = [
            (i, a) for i, a in jobs
            if int(i["id"]) in claimed and a in ("adopt_new", "keep_both")
        ]
        candidates = (
            {int(c["id"]): c
             for c in comparison_store.list_candidates(comp_id, image_id)}
            if adopt_jobs else {}
        )
        candidate_masks = (
            _comparison_masks(project_id, comp_id, image_id) if adopt_jobs else None
        )
        masks = repo.read_masks(project_id, image_id) if adopt_jobs else []

        plans: list[tuple[dict[str, Any], dict[str, Any] | None, Exception | None]] = []
        appended = False
        for item, action in jobs:
            item_id = int(item["id"])
            if item_id not in claimed:
                merged.append({"item_id": item_id, "state": "conflict"})
                continue
            try:
                plan = _plan_action(
                    item, action, live=live, image=image, masks=masks,
                    candidate_masks=candidate_masks, candidates=candidates,
                )
            except (ComparisonError, ComparisonStale) as exc:
                plans.append((item, None, exc))
            else:
                if plan["insert"] is not None and plan["insert"][1] >= 0:
                    appended = True
                plans.append((item, plan, None))

        if appended:
            # 先写 mask 再提交 DB：崩溃最多留下无人引用的 mask（可清理），
            # 不会出现标注指向不存在的 mask。
            repo.write_masks(project_id, image_id, masks)

        ts = db.now()
        adopted_any = False
        annotation_changed = False
        before_snapshot = history.snapshot_image_rows(
            [a for a in live.values() if a.get("deleted_at") is None]
        )
        action_log: list[dict[str, Any]] = []
        with db.transaction() as conn:
            for item, plan, exc in plans:
                item_id = int(item["id"])
                if plan is None:
                    conn.execute(
                        "UPDATE comparison_item SET state = 'pending' WHERE id = ?",
                        (item_id,),
                    )
                    merged.append({
                        "item_id": item_id, "state": "failed",
                        "error": str(exc), "exc": exc,
                    })
                    continue
                annotation_changed = (
                    annotation_changed
                    or plan["delete_baseline"] is not None
                    or plan["insert"] is not None
                )
                action_log.append({
                    "item_id": item_id,
                    "state": plan["state"],
                    "deleted_annotation_id": plan["delete_baseline"],
                })
                if plan["delete_baseline"] is not None:
                    conn.execute(
                        "UPDATE annotation SET deleted_at = ?, updated_at = ? "
                        "WHERE id = ? AND deleted_at IS NULL",
                        (ts, ts, int(plan["delete_baseline"])),
                    )
                new_id = None
                if plan["insert"] is not None:
                    candidate, mask_index = plan["insert"]
                    new_id = _insert_annotation(
                        conn, image_id=image_id, candidate=candidate,
                        mask_index=mask_index,
                    )
                conn.execute(
                    "UPDATE comparison_item SET state = ?, "
                    "resolved_annotation_id = ?, resolved_at = ? WHERE id = ?",
                    (plan["state"], new_id, ts, item_id),
                )
                if plan["state"] in ("adopted", "kept_both"):
                    adopted_any = True
                merged.append({"item_id": item_id, "state": plan["state"]})

            if annotation_changed:
                after_snapshot = history.build_image_snapshot_conn(conn, image_id)
                history.record_image_revision_conn(
                    conn, image_id, "comparison_adopt",
                    before_snapshot, after_snapshot,
                    actor="comparison", task_id=comp.get("task_id"),
                    meta={
                        "comparison_id": comp_id,
                        "items": action_log[:_MAX_REVISION_ITEMS],
                    },
                    derive_feedback=True,
                )
        if adopted_any:
            repo.set_image_status(image_id, "manual")
        if any(m["state"] != "conflict" for m in merged):
            stored = comparison_store.list_items(comp_id, image_id)
            _refresh_review(comp, image_id, stored)
    return merged


def _public_results(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "exc"} for r in results]


def _refresh_comparison_stats(comp: dict[str, Any]) -> dict[str, Any]:
    """一次统计 + 一次更新，返回带最新 stats 的视图。"""
    stats = comparison_store.stats(str(comp["id"]))
    state = "reviewing" if comp["state"] == "ready" else comp["state"]
    comparison_store.update_comparison(
        str(comp["id"]), stats_json=stats, state=state,
    )
    view = dict(comp)
    view["state"] = state
    return _comparison_view(view, stats)


def resolve_item(comparison_id: str, item_id: int, action: str) -> dict[str, Any]:
    comparison_store.reset_stuck_items(comparison_id)
    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        raise ComparisonError(f"对比不存在：{comparison_id}")
    item = comparison_store.get_item(item_id)
    if item is None or item["comparison_id"] != comparison_id:
        raise ComparisonError(f"对比项不存在：{item_id}")
    if action not in _ACTIONS.get(str(item["diff_type"]), set()):
        raise ComparisonError(
            f"{item['diff_type']} 不支持动作 {action}，可选 "
            f"{sorted(_ACTIONS.get(str(item['diff_type']), []))}"
        )
    image_id = int(item["image_id"])
    results = _resolve_items(comp, image_id, [(item, action)])
    result = results[0] if results else {"state": "conflict"}
    if result["state"] == "conflict":
        raise ComparisonConflict("这条差异已被处理，请刷新")
    if result["state"] == "failed":
        raise result["exc"]
    view = _refresh_comparison_stats(comp)
    pending = comparison_store.count_items(comparison_id, image_id, state="pending")
    return {
        "ok": True, "state": result["state"], "pending": pending,
        "comparison": view,
        "counts": repo.review_counts(str(comp["project_id"])),
        "review_resolved": pending == 0,
    }


def _bulk_jobs(items: Sequence[dict[str, Any]], action: str, *,
               missing_keep: bool = False) -> tuple[
                   list[tuple[dict[str, Any], str]], list[dict[str, Any]]]:
    """把批量动作映射到每条差异的合法动作。

    - keep_original / ignore：added 忽略，其余保留原；
    - adopt_new：有候选的采用新；missing 没有候选，默认跳过（留给人单独决定）。
      对比收尾（missing_keep=True）时把 missing 记为保留原，保证能关闭。
    """
    jobs: list[tuple[dict[str, Any], str]] = []
    skipped: list[dict[str, Any]] = []
    for item in items:
        if action == "adopt_new":
            if item["candidate_id"]:
                mapped: str | None = "adopt_new"
            elif missing_keep and item["diff_type"] == "missing":
                mapped = "keep_original"
            else:
                mapped = None
        elif action in ("keep_original", "ignore"):
            mapped = "ignore" if item["diff_type"] == "added" else "keep_original"
        else:
            mapped = str(action)
        if not mapped:
            skipped.append({"item_id": int(item["id"]), "state": "skipped"})
        else:
            jobs.append((item, mapped))
    return jobs, skipped


def _resolve_image_quiet(comp: dict[str, Any], image_id: int, action: str,
                         *, missing_keep: bool = False) -> list[dict[str, Any]]:
    """处理一张图上的所有待处理项，不做统计/对比状态更新（收尾循环用）。"""
    items = comparison_store.list_items(str(comp["id"]), image_id, only_pending=True)
    jobs, skipped = _bulk_jobs(items, action, missing_keep=missing_keep)
    return skipped + _resolve_items(comp, image_id, jobs)


def resolve_all(comparison_id: str, image_id: int, action: str) -> dict[str, Any]:
    comparison_store.reset_stuck_items(comparison_id)
    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        raise ComparisonError(f"对比不存在：{comparison_id}")
    if action not in ("adopt_new", "keep_original", "ignore"):
        raise ComparisonError(f"不支持的批量动作：{action}")
    results = _resolve_image_quiet(comp, image_id, action)
    view = _refresh_comparison_stats(comp)
    pending = comparison_store.count_items(comparison_id, image_id, state="pending")
    return {
        "results": _public_results(results),
        "pending": pending,
        "comparison": view,
        "counts": repo.review_counts(str(comp["project_id"])),
        "review_resolved": pending == 0,
    }


# --------------------------------------------------------------------------- #
# 状态 / 列表 / 收尾
# --------------------------------------------------------------------------- #

def _comparison_view(comp: dict[str, Any], stats: dict[str, Any]) -> dict[str, Any]:
    """对外视图：comparison 行 + 最新统计 + 任务进度。"""
    view = dict(comp)
    view["stats"] = stats
    view["stats_json"] = stats
    if view.get("task_id"):
        task = repo.get_task(str(view["task_id"]))
        if task:
            view["task"] = {
                "id": task["id"], "state": task["state"],
                "progress": repo.task_progress(task["id"]),
            }
    return view


def get_comparison(comparison_id: str) -> dict[str, Any] | None:
    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        return None
    return _comparison_view(comp, comparison_store.stats(comparison_id))


def list_comparisons(project_id: str) -> list[dict[str, Any]]:
    out = []
    for comp in comparison_store.list_comparisons(project_id):
        comp["stats"] = comparison_store.stats(comp["id"])
        out.append(comp)
    return out


def sync_task_state(task_id: str) -> None:
    task = repo.get_task(task_id)
    if not task or not task.get("comparison_id"):
        return
    comp = comparison_store.get_comparison(str(task["comparison_id"]))
    if comp is None:
        return
    if comp["state"] == "closed":
        # 对比已收尾（可能已删除候选）；迟到的任务状态事件不能再改它
        return
    state = str(task["state"])
    if state in ("done", "partial"):
        comparison_store.update_comparison(
            comp["id"], state="ready", finished_at=db.now(),
            stats_json=comparison_store.stats(comp["id"]),
        )
    elif state == "cancelled":
        comparison_store.update_comparison(
            comp["id"], state="cancelled", finished_at=db.now()
        )
    elif state == "failed":
        comparison_store.update_comparison(
            comp["id"], state="failed", finished_at=db.now()
        )
    elif state in ("pending", "running") and comp["state"] in ("created", "failed"):
        comparison_store.update_comparison(comp["id"], state="running", error="")


def finalize(comparison_id: str,
             pending_action: str = "keep_original") -> dict[str, Any]:
    """收尾对比：按 `pending_action` 处理未决差异，删候选、留差异记录。

    `pending_action`：
      - keep_original（默认）：未处理的 added 忽略、其余保留原标注；
      - adopt_new：有候选的采用新推理，missing 保留原标注。
    """
    comparison_store.reset_stuck_items(comparison_id)
    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        raise ComparisonError(f"对比不存在：{comparison_id}")
    if comp["state"] == "closed":
        return get_comparison(comparison_id)  # type: ignore[return-value]
    if pending_action not in ("keep_original", "adopt_new"):
        raise ComparisonError("pending_action 只能是 keep_original 或 adopt_new")
    if not comp.get("task_id"):
        raise ComparisonConflict("对比任务还没创建完")
    task = repo.get_task(str(comp["task_id"]))
    if task and task["state"] in ("pending", "running"):
        raise ComparisonConflict("对比任务还在运行，请先取消或等待完成")
    # 逐图批量收尾：每张图只写一次 mask、一个事务
    for image_id in comparison_store.list_item_image_ids(comparison_id):
        if comparison_store.count_items(comparison_id, image_id, state="pending"):
            _resolve_image_quiet(comp, image_id, pending_action, missing_keep=True)
    remaining = comparison_store.count_items(comparison_id, state="pending")
    if remaining:
        raise ComparisonConflict(f"还有 {remaining} 条差异未处理，无法收尾")
    if comp.get("task_id"):
        repo.resolve_review_items_for_task(str(comp["task_id"]), "accepted")

    # 删候选、留差异记录：先断开 item 引用，再删候选行与候选 mask 文件。
    # 采用新推理写进 annotation 的标注不受影响，工作台/导出只看到最终结果。
    project_id = str(comp["project_id"])
    comparison_store.clear_candidate_refs(comparison_id)
    comparison_store.delete_candidates(comparison_id)
    with contextlib.suppress(Exception):
        shutil.rmtree(storage.comparison_dir(project_id, comparison_id), ignore_errors=True)

    stats = comparison_store.stats(comparison_id)
    finished_at = db.now()
    comparison_store.update_comparison(
        comparison_id, state="closed", finished_at=finished_at, stats_json=stats,
    )
    view = dict(comp)
    view["state"] = "closed"
    view["finished_at"] = finished_at
    return _comparison_view(view, stats)


def cancel(comparison_id: str) -> dict[str, Any]:
    from .tasks import cancel_task

    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        raise ComparisonError(f"对比不存在：{comparison_id}")
    if comp["state"] == "closed":
        raise ComparisonConflict("对比已收尾，不能取消")
    if comp.get("task_id"):
        try:
            cancel_task(str(comp["task_id"]))
        except TaskError:
            pass
    for image_id in comparison_store.list_item_image_ids(comparison_id):
        repo.resolve_review_for_task(image_id, str(comp.get("task_id") or ""), "ignored")
    comparison_store.update_comparison(
        comparison_id, state="cancelled", finished_at=db.now()
    )
    return get_comparison(comparison_id)  # type: ignore[return-value]


def retry(comparison_id: str) -> dict[str, Any]:
    from .tasks import retry_failed

    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        raise ComparisonError(f"对比不存在：{comparison_id}")
    if comp["state"] in ("closed", "reviewing"):
        raise ComparisonConflict("对比已收尾，不能重试；请新建一次对比")
    if comparison_store.count_items(comparison_id) and any(
        i["state"] not in ("pending", "unchanged")
        for i in comparison_store.list_items(comparison_id)
    ):
        raise ComparisonConflict("已有决策结果，不能重试；请新建一次对比")
    if not comp.get("task_id"):
        raise ComparisonConflict("对比任务还没创建完")
    retry_failed(str(comp["task_id"]))
    comparison_store.update_comparison(
        comparison_id, state="running", error="", finished_at=None
    )
    return get_comparison(comparison_id)  # type: ignore[return-value]


def recompute(comparison_id: str) -> dict[str, Any]:
    comparison_store.reset_stuck_items(comparison_id)
    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        raise ComparisonError(f"对比不存在：{comparison_id}")
    items = comparison_store.list_items(comparison_id)
    if any(i["state"] not in ("pending", "unchanged") for i in items):
        raise ComparisonConflict("已有决策结果，不能重新计算")
    for image_id in comparison_store.list_item_image_ids(comparison_id):
        candidates = comparison_store.list_candidates(comparison_id, image_id)
        comparison_store.delete_image_items(comparison_id, image_id)
        if not candidates:
            continue
        baseline = _load_baseline(str(comp["project_id"]), comp, image_id)
        with repo.locked_image(str(comp["project_id"]), image_id):
            candidate_masks = []
            path = storage.comparison_mask_file(
                str(comp["project_id"]), comparison_id, image_id
            )
            if path.exists():
                try:
                    candidate_masks = json.loads(path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    candidate_masks = []
            new_items = match_image(
                str(comp["project_id"]), image_id, baseline=baseline,
                candidates=candidates,
                baseline_masks=repo.read_masks(str(comp["project_id"]), image_id),
                candidate_masks=candidate_masks,
                match_iou=float(comp["match_iou"]),
                unchanged_iou=float(comp["unchanged_iou"]),
            )
            for item in new_items:
                comparison_store.add_item(comparison_id, image_id, item)
            stored = comparison_store.list_items(comparison_id, image_id)
            _refresh_review(comp, image_id, stored)
    comparison_store.update_comparison(
        comparison_id, stats_json=comparison_store.stats(comparison_id)
    )
    return get_comparison(comparison_id)  # type: ignore[return-value]


def delete(comparison_id: str) -> dict[str, Any]:
    comp = comparison_store.get_comparison(comparison_id)
    if comp is None:
        raise ComparisonError(f"对比不存在：{comparison_id}")
    if comp["state"] not in ("closed", "cancelled", "failed"):
        raise ComparisonConflict("只能删除已关闭/取消/失败的对比")
    project_id = str(comp["project_id"])
    comparison_store.delete_comparison_rows(comparison_id)
    if comp.get("task_id"):
        repo.update_task(str(comp["task_id"]), comparison_id=None)
    with contextlib.suppress(Exception):
        shutil.rmtree(storage.comparison_dir(project_id, comparison_id), ignore_errors=True)
    return {"ok": True}
