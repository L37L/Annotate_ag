"""阶段 2 影子路由：类别硬过滤 -> embedding 域打分 -> probe 实测。

只写路由运行记录、候选推荐和 model_eval_run，**从不修改项目模型绑定**。
后台用 API 进程内单线程执行；probe 复用 worker /probe 的真实推理与模型切换。
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import threading
import time
from typing import Any

import numpy as np

from .. import db
from . import model_registry as mr
from . import repository as repo
from .vision import VisionClient

logger = logging.getLogger(__name__)

SEED = 42
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(4, 20))
DEFAULT_THRESHOLDS = {
    "sample_images": 32,
    "probe_max_images": 50,
    "probe_min_images": 10,
    "semantic_margin_min": 0.0,
    "semantic_top1_min": 0.5,
    "probe_gain_min": 0.02,
    "probe_drop_max": 0.01,
    "min_labeled_for_bind": 40,
    "trigger_label_delta": 30,
    "cooldown_seconds": 600,
    "boundary_low": 0.01,
}
COMPETING_DOMAINS = [
    "nighttime infrared thermal camera image with pedestrians",
    "daytime urban street driving scene with cars bicycles and pedestrians",
    "a view of water surface",
    "boats and buoys floating on the water",
]

_QUEUE_LOCK = threading.Lock()
_THREAD: threading.Thread | None = None
_WAKE = threading.Event()


def _cfg_val(cfg, key: str, default):
    return cfg.get(f"model_memory.router.{key}", cfg.get(f"model_memory.{key}", default))


def get_setting(key: str, default: Any = None) -> Any:
    row = db.query_one("SELECT value_json FROM model_memory_setting WHERE key=?", (key,))
    if row is None:
        return default
    try:
        return json.loads(row["value_json"])
    except Exception:
        return default


def set_setting(key: str, value: Any) -> None:
    db.execute(
        """
        INSERT INTO model_memory_setting (key, value_json, updated_at) VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,
            updated_at=excluded.updated_at
        """,
        (key, json.dumps(value), db.now()),
    )


def global_auto_route_enabled(cfg=None) -> bool:
    override = get_setting("auto_route", None)
    if override is not None:
        return bool(override)
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    return bool(cfg.get("model_memory.auto_route", False))


def project_auto_route_enabled(project_id: str) -> bool:
    row = db.query_one("SELECT settings_json FROM project WHERE id=?", (project_id,))
    if row is None:
        return False
    try:
        settings = json.loads(row["settings_json"] or "{}")
    except Exception:
        settings = {}
    return bool(settings.get("auto_route_enabled", True))


def set_project_auto_route(project_id: str, enabled: bool) -> bool:
    row = db.query_one("SELECT settings_json FROM project WHERE id=?", (project_id,))
    if row is None:
        raise ValueError(f"项目不存在: {project_id}")
    try:
        settings = json.loads(row["settings_json"] or "{}")
    except Exception:
        settings = {}
    settings["auto_route_enabled"] = bool(enabled)
    db.execute("UPDATE project SET settings_json=?, updated_at=? WHERE id=?",
               (json.dumps(settings, ensure_ascii=False), db.now(), project_id))
    return bool(enabled)


def auto_route_allowed(project_id: str, cfg=None) -> bool:
    return global_auto_route_enabled(cfg) and project_auto_route_enabled(project_id)


def _settings(cfg) -> dict[str, Any]:
    out = {k: _cfg_val(cfg, k, v) for k, v in DEFAULT_THRESHOLDS.items()}
    out["enabled"] = bool(cfg.get("model_memory.router.enabled", True))
    out["worker_base"] = str(cfg.get("worker.internal_base", "http://127.0.0.1:9101")).rstrip("/")
    return out


# --------------------------------------------------------------------------- #
# 后台执行器
# --------------------------------------------------------------------------- #

def _worker_loop() -> None:
    while True:
        _WAKE.wait(timeout=5.0)
        _WAKE.clear()
        while True:
            row = db.query_one(
                "SELECT id FROM routing_run WHERE state='queued' ORDER BY id LIMIT 1"
            )
            if row is None:
                break
            try:
                process_run(int(row["id"]))
            except Exception:  # noqa: BLE001 - 标记失败，继续下一个
                logger.exception("影子路由 %s 执行失败", row["id"])


def _ensure_thread() -> None:
    global _THREAD
    with _QUEUE_LOCK:
        if _THREAD is None or not _THREAD.is_alive():
            _THREAD = threading.Thread(target=_worker_loop, name="model-router", daemon=True)
            _THREAD.start()


def resume_pending() -> None:
    """API 重启后把中断的 running 任务放回队列并恢复执行。"""
    db.execute("UPDATE routing_run SET state='queued', stage='' WHERE state='running'")
    if db.query_one("SELECT id FROM routing_run WHERE state='queued' LIMIT 1"):
        _ensure_thread()
        _WAKE.set()


def create_run(project_id: str, trigger: str = "manual") -> dict[str, Any]:
    if db.query_one("SELECT id FROM project WHERE id=?", (project_id,)) is None:
        raise ValueError(f"项目不存在: {project_id}")
    rid = db.insert("routing_run", {
        "project_id": project_id, "trigger": trigger,
        "state": "queued", "created_at": db.now(),
    })
    return get_run(rid)  # type: ignore[return-value]


def enqueue_async(project_id: str, trigger: str = "manual") -> int | None:
    try:
        if not mr.model_memory_enabled():
            return None
        # 影子路由 probe 目前只支持图片项目；视频项目的模型自动绑定走训练闸门
        row = db.query_one("SELECT media_type FROM project WHERE id=?", (project_id,))
        if row is not None and str(row["media_type"] or "image") != "image":
            return None
        from ..config import get_config

        if not _settings(get_config())["enabled"]:
            return None
        active = db.query_one(
            "SELECT id FROM routing_run WHERE project_id=? AND state IN ('queued','running') "
            "ORDER BY id LIMIT 1", (project_id,),
        )
        if active is not None:
            return int(active["id"])
        run = create_run(project_id, trigger)
        _ensure_thread()
        _WAKE.set()
        return int(run["id"])
    except Exception:  # noqa: BLE001 - 影子路由失败不影响建项目/任务
        logger.warning("投递影子路由失败 project=%s", project_id, exc_info=True)
        return None


def labeled_image_count(project_id: str) -> int:
    row = db.query_one(
        """
        SELECT COUNT(DISTINCT i.id) AS n
          FROM image i
          LEFT JOIN annotation a ON a.image_id = i.id AND a.deleted_at IS NULL
         WHERE i.project_id = ?
           AND (i.status = 'verified'
                OR a.source IN ('manual','edited','verified','imported'))
        """,
        (project_id,),
    )
    return int(row["n"] or 0) if row else 0


def maybe_enqueue_on_labels(project_id: str) -> int | None:
    """标注/复核/导入变化后检查：标签新增达到门槛且过了冷却再投复评。"""
    try:
        from ..config import get_config

        cfg = get_config()
        if not mr.model_memory_enabled() or not _settings(cfg)["enabled"]:
            return None
        if not auto_route_allowed(project_id, cfg):
            return None
        settings = _settings(cfg)
        count = labeled_image_count(project_id)
        last = db.query_one(
            "SELECT id, created_at, result_json FROM routing_run WHERE project_id=? "
            "AND state='done' ORDER BY id DESC LIMIT 1", (project_id,),
        )
        last_count = 0
        last_at = 0.0
        if last is not None:
            last_at = float(last["created_at"] or 0)
            try:
                last_count = int(json.loads(last["result_json"] or "{}").get("labeled_count", 0))
            except Exception:
                last_count = 0
        if count - last_count < int(settings["trigger_label_delta"]):
            return None
        if time.time() - last_at < float(settings["cooldown_seconds"]):
            return None
        return enqueue_async(project_id, trigger="label_growth")
    except Exception:  # noqa: BLE001 - 不影响标注主流程
        logger.warning("检查标签触发的影子路由失败 project=%s", project_id, exc_info=True)
        return None


def scan_label_growth() -> None:
    """启动时补齐：有标签但未到最新计数的项目投一次（忽略冷却）。"""
    try:
        from ..config import get_config

        cfg = get_config()
        if not mr.model_memory_enabled() or not global_auto_route_enabled(cfg):
            return
        rows = db.query_all("SELECT id FROM project")
        for row in rows:
            pid = row["id"]
            if not project_auto_route_enabled(pid):
                continue
            count = labeled_image_count(pid)
            last = db.query_one(
                "SELECT result_json FROM routing_run WHERE project_id=? AND state='done' "
                "ORDER BY id DESC LIMIT 1", (pid,),
            )
            last_count = 0
            if last is not None:
                try:
                    last_count = int(json.loads(last["result_json"] or "{}").get("labeled_count", 0))
                except Exception:
                    last_count = 0
            if count >= int(_settings(cfg)["min_labeled_for_bind"]) and count - last_count >= 30:
                enqueue_async(pid, trigger="startup_resume")
    except Exception:  # noqa: BLE001
        logger.warning("启动扫描标签增长失败", exc_info=True)


def get_run(run_id: int) -> dict[str, Any] | None:
    row = db.query_one("SELECT * FROM routing_run WHERE id=?", (run_id,))
    if row is None:
        return None
    run = db.row_to_dict(row, json_fields=["result_json"]) or {}
    cands = db.rows_to_dicts(db.query_all(
        "SELECT * FROM routing_candidate WHERE run_id=? ORDER BY id", (run_id,)
    ), json_fields=["details_json"])
    for c in cands:
        details = c.get("details_json") if isinstance(c.get("details_json"), dict) else {}
        for k, v in details.items():
            c.setdefault(k, v)
    run["candidates"] = cands
    return run


def list_runs(project_id: str, limit: int = 20) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT id FROM routing_run WHERE project_id=? ORDER BY id DESC LIMIT ?",
        (project_id, limit),
    )
    return [get_run(int(r["id"])) for r in rows]  # type: ignore[misc]


def latest_recommendation(project_id: str) -> dict[str, Any] | None:
    row = db.query_one(
        "SELECT id FROM routing_run WHERE project_id=? AND state='done' ORDER BY id DESC LIMIT 1",
        (project_id,),
    )
    return get_run(int(row["id"])) if row else None


# --------------------------------------------------------------------------- #
# 路由打分
# --------------------------------------------------------------------------- #

def _norm_terms(project_classes: list[dict[str, Any]]) -> set[str]:
    out = set()
    for c in project_classes:
        for v in (c.get("name"), c.get("name_en")):
            if v:
                out.add(str(v).strip().lower())
        try:
            syn = json.loads(c.get("synonyms_json") or "[]")
        except Exception:
            syn = []
        for v in syn:
            if v:
                out.add(str(v).strip().lower())
    return out


def _class_ok(manifest: dict[str, Any], project_terms: set[str]) -> bool:
    model_classes = {str(c).strip().lower() for c in (manifest.get("classes") or [])}
    return bool(project_terms & model_classes)


def _model_domain_text(manifest: dict[str, Any]) -> str:
    if manifest.get("domain_text"):
        return str(manifest["domain_text"])
    tags = " ".join(str(t) for t in (manifest.get("domain_tags") or []))
    classes = " ".join(str(c) for c in (manifest.get("classes") or []))
    return f"{tags} scene with {classes}".strip() or "generic object detection scene"


def _domain_score(vision: VisionClient, image_paths: list[str], model_text: str) -> dict[str, Any]:
    texts = [model_text, *COMPETING_DOMAINS]
    items = [{"image_path": p, "texts": texts} for p in image_paths]
    data = vision.score_batch(items)
    if not data.get("available", True):
        raise RuntimeError(f"vision /score_batch 不可用: {data}")
    results = data.get("results") or []
    margins, model_scores, top1 = [], [], 0
    for res in results:
        by_text = {str(s["text"]): float(s["score"]) for s in (res.get("scores") or [])}
        ms = by_text.get(model_text, -1.0)
        other = max((by_text.get(t, -1.0) for t in COMPETING_DOMAINS), default=-1.0)
        model_scores.append(ms)
        margins.append(ms - other)
        if ms >= other:
            top1 += 1
    n = len(results)
    return {
        "n": n,
        "embedding_score": round(float(np.mean(model_scores)), 4) if n else 0.0,
        "margin": round(float(np.mean(margins)), 4) if n else 0.0,
        "top1_rate": round(top1 / n, 4) if n else 0.0,
        "model_text": model_text,
    }


# --------------------------------------------------------------------------- #
# probe 指标（bbox-only，IoU=0.5 贪心，AP50 101 点）
# --------------------------------------------------------------------------- #

def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    aa = np.maximum(0, a[:, 2] - a[:, 0]) * np.maximum(0, a[:, 3] - a[:, 1])
    ab = np.maximum(0, b[:, 2] - b[:, 0]) * np.maximum(0, b[:, 3] - b[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _summary(preds: list[list[tuple[np.ndarray, float]]],
             gts: list[np.ndarray]) -> dict[str, Any]:
    n_gt = int(sum(len(g) for g in gts))
    thr_rows = {}
    for thr in THRESHOLDS:
        tp = fp = 0
        for pred, gt in zip(preds, gts):
            used = np.zeros(len(gt), dtype=bool)
            for box, score in sorted(pred, key=lambda x: -x[1]):
                if score < thr:
                    continue
                ious = _iou(box[None, :], gt)[0] if len(gt) else np.zeros(0)
                cand = np.where((~used) & (ious >= 0.5))[0]
                if cand.size:
                    used[cand[int(np.argmax(ious[cand]))]] = True
                    tp += 1
                else:
                    fp += 1
        rec = tp / n_gt if n_gt else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        thr_rows[thr] = {
            "recall": rec, "precision": prec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        }
    records: list[tuple[float, int]] = []
    for pred, gt in zip(preds, gts):
        used = np.zeros(len(gt), dtype=bool)
        for box, score in sorted(pred, key=lambda x: -x[1]):
            ious = _iou(box[None, :], gt)[0] if len(gt) else np.zeros(0)
            cand = np.where((~used) & (ious >= 0.5))[0]
            if cand.size:
                used[cand[int(np.argmax(ious[cand]))]] = True
                records.append((score, 1))
            else:
                records.append((score, 0))
    if n_gt <= 0 or not records:
        ap50 = 0.0
    else:
        records.sort(key=lambda x: -x[0])
        tps = np.cumsum([r[1] for r in records])
        fps = np.cumsum([1 - r[1] for r in records])
        rec = tps / n_gt
        prec = tps / np.maximum(tps + fps, 1e-9)
        ap50 = 0.0
        for r in np.linspace(0, 1, 101):
            p = prec[rec >= r]
            ap50 += float(p.max()) if p.size else 0.0
        ap50 /= 101.0
    best_thr, best_f1 = 0.35, -1.0
    for thr, row in thr_rows.items():
        if row["f1"] > best_f1:
            best_thr, best_f1 = thr, row["f1"]
    return {
        "ap50": round(ap50, 4), "best_f1": round(best_f1, 4),
        "best_threshold": best_thr,
        "default_f1": round(thr_rows.get(0.35, {}).get("f1", 0.0), 4),
    }


def _f1_at(preds: list[list[tuple[np.ndarray, float]]],
            gts: list[np.ndarray], thr: float) -> tuple[float, float, float]:
    tp = fp = n_gt = 0
    for pred, gt in zip(preds, gts):
        n_gt += len(gt)
        used = np.zeros(len(gt), dtype=bool)
        for box, score in sorted(pred, key=lambda x: -x[1]):
            if score < thr:
                continue
            ious = _iou(box[None, :], gt)[0] if len(gt) else np.zeros(0)
            cand = np.where((~used) & (ious >= 0.5))[0]
            if cand.size:
                used[cand[int(np.argmax(ious[cand]))]] = True
                tp += 1
            else:
                fp += 1
    rec = tp / n_gt if n_gt else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return rec, prec, f1


def _calibrate_threshold(preds, gts) -> tuple[float, float]:
    best_thr, best_f1 = 0.35, -1.0
    for thr in THRESHOLDS:
        _, _, f1 = _f1_at(preds, gts, thr)
        if f1 > best_f1:
            best_thr, best_f1 = float(thr), float(f1)
    return best_thr, round(best_f1, 4)


def _eval_fixed(preds, gts, thr: float) -> dict[str, float]:
    """固定阈值 F1 + 与阈值无关的 AP50。"""
    _, _, f1 = _f1_at(preds, gts, thr)
    ap = _summary(preds, gts)["ap50"]
    return {"ap50": float(ap), "f1": round(float(f1), 4), "threshold": float(thr)}


def _split_calib_val(records: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
    """按图片/序列分组拆分，避免同组泄漏到校准与验收两边。"""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        groups.setdefault(str(r.get("group") or r.get("image_id")), []).append(i)
    keys = sorted(groups)
    rng = random.Random(f"{SEED}:split:{len(records)}:{','.join(keys)[:200]}")
    rng.shuffle(keys)
    calib: list[int] = []
    val: list[int] = []
    for g in keys:
        target = calib if len(calib) <= len(val) else val
        target.extend(groups[g])
    # 只要两边都有样本即可；数量不足由调用侧按总标签数判断
    return sorted(calib), sorted(val)


def _probe_dataset(project_id: str, class_name: str, max_n: int) -> tuple[list[dict[str, Any]], list[np.ndarray], list[dict[str, Any]]]:
    rows = db.query_all(
        """
        SELECT DISTINCT i.id, i.abs_path, i.rel_path
          FROM image i
          JOIN annotation a ON a.image_id = i.id
          JOIN class_label c ON c.id = a.class_id
         WHERE i.project_id = ? AND a.deleted_at IS NULL
           AND lower(c.name) = lower(?)
           AND (i.status = 'verified' OR a.source IN ('manual','edited','verified','imported'))
         ORDER BY i.id
        """,
        (project_id, class_name),
    )
    if len(rows) > max_n:
        rng = random.Random(f"{SEED}:probe:{project_id}:{class_name}")
        rows = sorted(rng.sample(list(rows), max_n), key=lambda r: r["id"])
    images, gts, records = [], [], []
    for row in rows:
        anns = db.query_all(
            """
            SELECT a.bbox_x1, a.bbox_y1, a.bbox_x2, a.bbox_y2
              FROM annotation a JOIN class_label c ON c.id=a.class_id
             WHERE a.image_id=? AND a.deleted_at IS NULL AND lower(c.name)=lower(?)
            """,
            (row["id"], class_name),
        )
        images.append({"image_path": row["abs_path"], "prompt": class_name})
        gts.append(np.asarray(
            [[a["bbox_x1"], a["bbox_y1"], a["bbox_x2"], a["bbox_y2"]] for a in anns],
            dtype=np.float32,
        ).reshape(-1, 4))
        stem = str(row["rel_path"] or row["abs_path"])
        group = stem.rsplit("_", 1)[0] if "_" in stem else stem
        records.append({"image_id": row["id"], "group": group})
    return images, gts, records


def _call_probe(worker_base: str, model_id: str, images: list[dict[str, Any]]) -> dict[str, Any]:
    import httpx

    r = httpx.post(
        f"{worker_base}/probe",
        json={"model_id": model_id, "images": images},
        timeout=600.0,
    )
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def process_run(run_id: int) -> dict[str, Any]:
    from ..config import get_config

    cfg = get_config()
    settings = _settings(cfg)
    row = db.query_one("SELECT * FROM routing_run WHERE id=?", (run_id,))
    if row is None:
        raise ValueError("routing_run 不存在")
    project_id = row["project_id"]
    proj = db.query_one("SELECT media_type FROM project WHERE id=?", (project_id,))
    if proj is not None and str(proj["media_type"] or "image") != "image":
        result = {"project_id": project_id, "binding_changed": False,
                  "skipped": "shadow_router_image_only"}
        db.execute(
            "UPDATE routing_run SET state='done', stage='skipped', result_json=?, "
            "finished_at=? WHERE id=?",
            (json.dumps(result, ensure_ascii=False), db.now(), run_id),
        )
        return result
    db.execute("UPDATE routing_run SET state='running', started_at=?, stage='start' WHERE id=?",
               (db.now(), run_id))
    result: dict[str, Any] = {"project_id": project_id, "binding_changed": False}
    try:
        classes = repo.list_classes(project_id)
        if not classes:
            raise RuntimeError("项目没有类别")
        class_name = classes[0]["name"]
        terms = _norm_terms(classes)
        labeled_count = labeled_image_count(project_id)
        result.update({"class_name": class_name, "labeled_count": labeled_count,
                       "min_labeled_for_bind": int(settings["min_labeled_for_bind"])})

        db.execute("UPDATE routing_run SET stage='sample' WHERE id=?", (run_id,))
        all_images = repo.list_images(project_id, limit=5000)
        sample_n = int(settings["sample_images"])
        rng = random.Random(f"{SEED}:sample:{project_id}")
        paths = [im["abs_path"] for im in (rng.sample(all_images, sample_n) if len(all_images) > sample_n else all_images)]
        result["sample_images"] = len(paths)

        db.execute("UPDATE routing_run SET stage='embedding' WHERE id=?", (run_id,))
        artifacts = [a for a in mr.list_artifacts()
                     if a["model_id"] != mr.BASE_MODEL_ID
                     and a["status"] in ("adopted", "candidate")]
        vision = VisionClient(cfg)
        candidates = []
        for art in artifacts:
            manifest = mr.load_manifest(mr.registry_root_from_config(cfg), art["model_id"])
            item = {
                "model_id": art["model_id"],
                "class_ok": _class_ok(manifest, terms),
                "model_status": art["status"],
                "provisional": bool(manifest.get("provisional", False)),
            }
            item["auto_eligible"] = (
                art["status"] == "adopted" and not item["provisional"]
            )
            src = manifest.get("source") or {}
            owner = src.get("project_id")
            is_shared = manifest.get("scope") == "shared"
            item["scope"] = "shared" if is_shared else "project"
            if not is_shared and owner and owner != project_id:
                item.update({"decision": "rejected_scope",
                             "reason": "项目私有模型不能用于其他项目"})
                candidates.append(item)
                continue
            if is_shared and owner and owner != project_id:
                overlap = mr.shared_overlap(art["model_id"], project_id, cfg=cfg)
                if overlap["overlap"]:
                    item.update({
                        "decision": "rejected_overlap",
                        "reason": (f"与来源项目数据重叠 sha={overlap['sha_overlap']} "
                                   f"group={overlap['group_overlap']}"),
                        "overlap": overlap,
                    })
                    candidates.append(item)
                    continue
            if not item["class_ok"]:
                item.update({"decision": "rejected_class", "reason": "模型类别不覆盖项目类别"})
                candidates.append(item)
                continue
            try:
                score = _domain_score(vision, paths, _model_domain_text(manifest)) if paths else {}
            except Exception as exc:  # noqa: BLE001
                score = {"embedding_score": None, "margin": None, "top1_rate": None,
                         "error": str(exc)}
            item.update(score)
            item["semantic_pass"] = bool(
                item.get("margin") is not None
                and float(item["margin"]) > float(settings["semantic_margin_min"])
                and float(item.get("top1_rate") or 0.0) >= float(settings["semantic_top1_min"])
            )
            item["decision"] = "pending"
            candidates.append(item)

        # 已复核/导入标签按图片/序列分组，拆校准集 / 验收集
        probe_images, gts, probe_records = _probe_dataset(
            project_id, class_name, int(settings["probe_max_images"])
        )
        result["probe_images"] = len(probe_images)
        can_calibrate = len(probe_images) >= int(settings["min_labeled_for_bind"])
        calib_idx: list[int] = []
        val_idx: list[int] = []
        if can_calibrate:
            calib_idx, val_idx = _split_calib_val(probe_records)
            can_calibrate = bool(calib_idx and val_idx)
            result["calib_images"] = len(calib_idx)
            result["val_images"] = len(val_idx)

        base_preds = None
        base_summary_full = None
        base_calib_thr = 0.35
        base_val_metrics = None
        if probe_images:
            db.execute("UPDATE routing_run SET stage='probe' WHERE id=?", (run_id,))
            base_resp = _call_probe(settings["worker_base"], mr.BASE_MODEL_ID, probe_images)
            base_preds = [
                [(np.asarray(b["box"], dtype=np.float32), float(b["score"]))
                 for b in r.get("boxes", [])]
                for r in base_resp.get("results", [])
            ]
            base_summary_full = _summary(base_preds, gts)
            result["base_probe"] = {**base_summary_full, "model_id": base_resp.get("model_id")}
            if can_calibrate:
                bc = [base_preds[i] for i in calib_idx]
                bg = [gts[i] for i in calib_idx]
                base_calib_thr, _ = _calibrate_threshold(bc, bg)
                base_val_metrics = _eval_fixed(
                    [base_preds[i] for i in val_idx], [gts[i] for i in val_idx], base_calib_thr
                )
                result["base_val"] = base_val_metrics

        for item in candidates:
            if not item.get("class_ok"):
                continue
            if not probe_images:
                item.update({"decision": "recommended_unverified",
                             "reason": "无已复核标签，未做 probe"})
                continue
            try:
                resp = _call_probe(settings["worker_base"], item["model_id"], probe_images)
                if resp.get("fallback") or resp.get("model_id") != item["model_id"]:
                    item.update({"decision": "rejected_load_fallback",
                                 "reason": "worker 加载候选失败，回退基座"})
                    continue
                preds = [
                    [(np.asarray(b["box"], dtype=np.float32), float(b["score"]))
                     for b in r.get("boxes", [])]
                    for r in resp.get("results", [])
                ]
                if can_calibrate:
                    cc = [preds[i] for i in calib_idx]
                    cg = [gts[i] for i in calib_idx]
                    cand_thr, cand_calib_f1 = _calibrate_threshold(cc, cg)
                    val_m = _eval_fixed(
                        [preds[i] for i in val_idx], [gts[i] for i in val_idx], cand_thr
                    )
                    d_ap = val_m["ap50"] - float(base_val_metrics["ap50"])
                    d_f1 = val_m["f1"] - float(base_val_metrics["f1"])
                    item.update({
                        "probe_ap50": val_m["ap50"], "probe_f1": val_m["f1"],
                        "probe_threshold": cand_thr, "calibrated_threshold": cand_thr,
                        "calib_f1": cand_calib_f1,
                        "delta_ap50": round(d_ap, 4), "delta_f1": round(d_f1, 4),
                        "probe_default_f1": _summary(preds, gts)["default_f1"],
                    })
                    gain = max(d_ap, d_f1)
                    passed = (d_ap >= float(settings["probe_gain_min"])
                              or d_f1 >= float(settings["probe_gain_min"])) \
                        and d_f1 >= -float(settings["probe_drop_max"])
                    boundary = (not passed and gain >= float(settings["boundary_low"])
                                and d_f1 >= -float(settings["probe_drop_max"]))
                    if passed:
                        decision = "would_adopt" if item["auto_eligible"] else "recommended_candidate_only"
                    elif boundary:
                        decision = "boundary"
                    else:
                        decision = "rejected_probe"
                    item.update({
                        "decision": decision,
                        "reason": f"验收集 ΔAP50={d_ap:+.4f} ΔF1={d_f1:+.4f}",
                    })
                    passed_flag = bool(passed and item["auto_eligible"])
                    db.insert("model_eval_run", {
                        "model_id": item["model_id"], "project_id": project_id,
                        "class_name": class_name,
                        "probe_ids_json": json.dumps([i["image_path"] for i in probe_images]),
                        "ap50": val_m["ap50"], "f1": val_m["f1"],
                        "threshold": cand_thr, "passed": int(passed_flag),
                        "details_json": json.dumps({
                            "mode": "calibrate_validate_split",
                            "delta_ap50": d_ap, "delta_f1": d_f1,
                            "calib_images": len(calib_idx), "val_images": len(val_idx),
                        }, ensure_ascii=False),
                        "created_at": db.now(),
                    })
                else:
                    m = _summary(preds, gts)
                    d_ap = m["ap50"] - float(base_summary_full["ap50"])
                    d_f1 = m["best_f1"] - float(base_summary_full["best_f1"])
                    passed = (d_ap >= float(settings["probe_gain_min"])
                              or d_f1 >= float(settings["probe_gain_min"])) \
                        and d_f1 >= -float(settings["probe_drop_max"])
                    item.update({
                        "probe_ap50": m["ap50"], "probe_f1": m["best_f1"],
                        "probe_threshold": m["best_threshold"],
                        "probe_default_f1": m["default_f1"],
                        "delta_ap50": round(d_ap, 4), "delta_f1": round(d_f1, 4),
                        "decision": ("recommended_insufficient_labels" if passed
                                     else "rejected_probe"),
                        "reason": f"标签不足 {int(settings['min_labeled_for_bind'])} 张，"
                                  f"未做校准/验收拆分；ΔAP50={d_ap:+.4f} ΔF1={d_f1:+.4f}",
                    })
            except Exception as exc:  # noqa: BLE001
                item.update({"decision": "probe_error", "reason": str(exc)})

        # 选择自动绑定候选：已采用且非 provisional 的 would_adopt 中增益最大
        eligible_pass = [c for c in candidates
                         if c.get("decision") == "would_adopt" and c.get("auto_eligible")]
        eligible_pass.sort(key=lambda c: -max(float(c.get("delta_ap50", -9)),
                                              float(c.get("delta_f1", -9))))
        chosen = eligible_pass[0] if eligible_pass else None
        order = {"would_adopt": 0, "recommended_candidate_only": 1,
                 "recommended_insufficient_labels": 2, "recommended_unverified": 2,
                 "boundary": 2, "rejected_probe": 3, "rejected_load_fallback": 3,
                 "probe_error": 3, "rejected_domain": 4, "rejected_class": 5,
                 "rejected_scope": 5, "rejected_overlap": 5}
        candidates.sort(key=lambda c: (
            order.get(c.get("decision", ""), 6),
            -(c.get("margin") if c.get("margin") is not None else -99),
        ))

        auto_allowed = auto_route_allowed(project_id, cfg)
        auto_binding = {"allowed": auto_allowed, "applied": False}
        current = mr.get_binding(project_id, class_name) or mr.get_binding(project_id, "*")
        current_model = current["model_id"] if current else mr.BASE_MODEL_ID
        if auto_allowed and chosen is not None:
            reason = (f"auto probe gate {chosen['model_id']} "
                      f"ΔAP50={chosen.get('delta_ap50')} ΔF1={chosen.get('delta_f1')} "
                      f"threshold={chosen['calibrated_threshold']}")
            binding = mr.bind_model(
                project_id, chosen["model_id"], class_name=class_name,
                threshold=float(chosen["calibrated_threshold"]),
                source="auto", reason=reason,
                fallback_model_id=mr.BASE_MODEL_ID, cfg=cfg,
            )
            auto_binding.update({
                "applied": True, "model_id": binding["model_id"],
                "threshold": binding["threshold"], "reason": reason,
                "changed": binding["model_id"] != current_model
                or abs(float(binding["threshold"]) - float(current["threshold"])) > 1e-9,
            })
            result["binding_changed"] = auto_binding["changed"]
        elif auto_allowed and current_model != mr.BASE_MODEL_ID:
            # 仅处理确定性失败：模型缺失/retired/类别不覆盖/加载回退/明确有害
            cur_cand = next((c for c in candidates if c["model_id"] == current_model), None)
            deterministic_fail = (
                cur_cand is None
                or not cur_cand.get("class_ok")
                or cur_cand.get("decision") == "rejected_load_fallback"
                or (cur_cand.get("decision") == "rejected_probe"
                    and float(cur_cand.get("delta_f1", 0)) < -0.01)
            )
            if deterministic_fail:
                why = "auto deterministic fallback: model missing/class failed/load fallback/rejected"
                binding = mr.bind_model(
                    project_id, mr.BASE_MODEL_ID, class_name=class_name,
                    threshold=mr.DEFAULT_THRESHOLD, source="auto", reason=why,
                    fallback_model_id=mr.BASE_MODEL_ID, cfg=cfg,
                )
                auto_binding.update({"applied": True, "model_id": mr.BASE_MODEL_ID,
                                     "threshold": binding["threshold"], "reason": why,
                                     "changed": True, "fallback": True})
                result["binding_changed"] = True
        elif chosen is not None:
            auto_binding["skipped_reason"] = "auto route disabled (global or project)"
        result["auto_binding"] = auto_binding
        result["shadow"] = not auto_binding.get("applied", False)

        for c in candidates:
            db.insert("routing_candidate", {
                "run_id": run_id, "model_id": c["model_id"],
                "class_ok": int(bool(c.get("class_ok"))),
                "embedding_score": c.get("embedding_score"),
                "margin": c.get("margin"), "top1_rate": c.get("top1_rate"),
                "semantic_pass": int(bool(c.get("semantic_pass"))),
                "probe_ap50": c.get("probe_ap50"), "probe_f1": c.get("probe_f1"),
                "probe_threshold": c.get("probe_threshold"),
                "decision": c.get("decision", "insufficient_evidence"),
                "reason": c.get("reason", ""),
                "details_json": json.dumps(c, ensure_ascii=False, default=str),
            })
        recommended = chosen or next(
            (c for c in candidates if c.get("decision") in
             ("recommended_candidate_only", "recommended_insufficient_labels",
              "recommended_unverified")), None)
        result.update({
            "recommended_model_id": recommended["model_id"] if recommended else None,
            "recommended_decision": recommended.get("decision") if recommended else "base_fallback",
            "candidates": candidates,
        })
        db.execute(
            "UPDATE routing_run SET state='done', stage='done', result_json=?, finished_at=? WHERE id=?",
            (json.dumps(result, ensure_ascii=False, default=str), db.now(), run_id),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("路由任务失败 run=%s", run_id)
        db.execute(
            "UPDATE routing_run SET state='failed', error=?, finished_at=? WHERE id=?",
            (str(exc), db.now(), run_id),
        )
    return get_run(run_id) or {}
