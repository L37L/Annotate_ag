"""阶段 4 修正：项目级多类训练队列、按类闸门与自动绑定。

API 进程只做 DB 队列与状态展示，不加载 torch；训练由独立 runner
（scripts/model_training_runner.py，drop 环境）调用 process_run 执行。
一次训练使用项目内整图已确认的全部类别 bbox 产出一个多类 delta，
上线时按类别 gate，通过类别绑定同一 model_id。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import db
from . import model_registry as mr
from . import model_router as router_mod
from . import repository as repo
from . import training_data as td

logger = logging.getLogger(__name__)

ACTIVE_STATES = ("queued", "running")
DEFAULT_TRAINING = {
    "enabled": True,
    "min_images": 100,
    "min_manual_images": 20,
    "min_val_images": 10,
    "min_gate_images": 20,
    "min_class_val_boxes": 3,
    "min_class_gate_boxes": 5,
    "cooldown_seconds": 3600,
    "max_daily_runs": 10,
    "max_daily_gpu_minutes": 240,
    "epochs": 10,
    "lr": 8e-5,
    "wd": 0.1,
    "warmup": 20,
    "cooldown_steps": 20,
    "timescale": 20,
    "device": "cuda:0",
    "gate_gain_min": 0.02,
    "gate_drop_max": 0.01,
    "retention_days": 30,
    # 视频项目：从已确认轨道帧中最多抽取多少帧训练；相邻帧按时间段分组划分
    "max_video_frames": 200,
    "video_group_frames": 8,
}


def training_settings(cfg=None) -> dict[str, Any]:
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    out = {}
    for k, v in DEFAULT_TRAINING.items():
        out[k] = cfg.get(f"model_memory.training.{k}", v)
    out["enabled"] = bool(out["enabled"])
    out["worker_base"] = str(cfg.get("worker.internal_base", "http://127.0.0.1:9101")).rstrip("/")
    root = cfg.get("model_memory.training.work_root", "")
    if not root:
        root = str(cfg.data_root / "experiments" / "model_training")
    out["work_root"] = str(root)
    return out


# --------------------------------------------------------------------------- #
# 开关
# --------------------------------------------------------------------------- #

def global_auto_train_enabled(cfg=None) -> bool:
    override = router_mod.get_setting("auto_train", None)
    if override is not None:
        return bool(override)
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    return bool(cfg.get("model_memory.auto_train", False))


def set_global_auto_train(enabled: bool) -> None:
    router_mod.set_setting("auto_train", bool(enabled))


def project_auto_train_enabled(project_id: str) -> bool:
    row = db.query_one("SELECT settings_json FROM project WHERE id=?", (project_id,))
    if row is None:
        return False
    try:
        settings = json.loads(row["settings_json"] or "{}")
    except Exception:
        settings = {}
    return bool(settings.get("auto_train_enabled", True))


def set_project_auto_train(project_id: str, enabled: bool) -> bool:
    row = db.query_one("SELECT settings_json FROM project WHERE id=?", (project_id,))
    if row is None:
        raise ValueError(f"项目不存在: {project_id}")
    try:
        settings = json.loads(row["settings_json"] or "{}")
    except Exception:
        settings = {}
    settings["auto_train_enabled"] = bool(enabled)
    db.execute("UPDATE project SET settings_json=?, updated_at=? WHERE id=?",
               (json.dumps(settings, ensure_ascii=False), db.now(), project_id))
    return bool(enabled)


def auto_train_allowed(project_id: str, cfg=None) -> bool:
    return global_auto_train_enabled(cfg) and project_auto_train_enabled(project_id)


# --------------------------------------------------------------------------- #
# 运行记录与队列
# --------------------------------------------------------------------------- #

_RUN_JSON_FIELDS = ("config_json", "metrics_json", "classes_json", "progress_json")
_EPOCH_STEP_RE = re.compile(r"\[epoch (\d+) (\d+)/(\d+)\]")
_EPOCH_DONE_RE = re.compile(r"\[epoch (\d+) done\]")
_PRECOMPUTE_RE = re.compile(r"\[precompute\] (\d+)/(\d+)")
_TRAIN_START_RE = re.compile(r"开始训练任务 (\d+)")


def _synthetic_progress(run: dict[str, Any]) -> dict[str, Any]:
    """终态任务没有 progress_json 时（旧 runner）补齐一个可展示的进度。"""
    state = str(run.get("state") or "")
    if state == "done":
        gate = (run.get("metrics_json") or {}).get("gate") or {}
        passed = gate.get("passed_classes") or []
        classes = run.get("classes_json") or []
        message = "训练完成"
        if classes:
            message += f" · 通过 {len(passed)}/{len(classes)} 类"
        return {
            "phase": "done", "percent": 100.0, "message": message,
            "source": "state",
        }
    if state == "failed":
        return {
            "phase": "failed", "percent": 0.0,
            "message": run.get("error") or "训练失败",
            "source": "state",
        }
    return {}


def _parse_runner_log_progress(run: dict[str, Any]) -> dict[str, Any]:
    """仅用于旧 runner（没有写 progress_json）的在途任务：从 runner 日志解析进度。"""
    if str(run.get("state") or "") != "running":
        return {}
    try:
        from ..config import get_config

        log_path = Path(get_config().data_root) / "logs" / "training_runner.log"
        if not log_path.exists():
            return {}
        with log_path.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            text = fh.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return {}
    run_id = int(run.get("id") or 0)
    starts = [(m.start(), int(m.group(1))) for m in _TRAIN_START_RE.finditer(text)]
    if starts:
        if starts[-1][1] != run_id:
            return {}
        text = text[starts[-1][0]:]
    config = run.get("config_json") or {}
    epochs = max(1, int(config.get("epochs") or 1))
    counts = config.get("selection_counts") or config.get("counts") or {}
    log_train_n = int(counts.get("train") or 0)

    candidates: list[tuple[int, str, re.Match[str]]] = []
    for m in _PRECOMPUTE_RE.finditer(text):
        candidates.append((m.start(), "precompute", m))
    for m in _EPOCH_STEP_RE.finditer(text):
        candidates.append((m.start(), "step", m))
    for m in _EPOCH_DONE_RE.finditer(text):
        candidates.append((m.start(), "epoch_done", m))
    if not candidates:
        return {}
    _, kind, match = max(candidates, key=lambda item: item[0])
    if kind == "precompute":
        done, total = int(match.group(1)), max(1, int(match.group(2)))
        pct = 5.0 + 15.0 * min(1.0, done / total)
        return {
            "phase": "precompute", "percent": round(pct, 1),
            "precompute_done": done, "precompute_total": total,
            "message": f"特征预计算 {done}/{total}",
            "source": "runner_log", "updated_at": time.time(),
        }
    if kind == "epoch_done":
        epoch = int(match.group(1))
        n = max(1, log_train_n)
        total_steps = max(1, n * epochs)
        step = min(total_steps, (epoch + 1) * n)
        pct = 20.0 + 72.0 * min(1.0, step / total_steps)
        return {
            "phase": "training", "percent": round(pct, 1),
            "step": step, "total_steps": total_steps,
            "epoch": min(epoch + 1, epochs), "epochs": epochs,
            "message": f"第 {min(epoch + 1, epochs)}/{epochs} 轮已完成",
            "source": "runner_log", "updated_at": time.time(),
        }
    epoch, done, n = int(match.group(1)), int(match.group(2)), max(1, int(match.group(3)))
    total_steps = max(1, n * epochs)
    step = min(total_steps, epoch * n + done)
    pct = 20.0 + 72.0 * min(1.0, step / total_steps)
    return {
        "phase": "training", "percent": round(pct, 1),
        "step": step, "total_steps": total_steps,
        "epoch": min(epoch + 1, epochs), "epochs": epochs,
        "message": (f"训练 第 {min(epoch + 1, epochs)}/{epochs} 轮 · "
                    f"{step}/{total_steps} 步"),
        "source": "runner_log", "updated_at": time.time(),
    }


def _normalize_run(run: dict[str, Any] | None) -> dict[str, Any] | None:
    if run is None:
        return None
    progress = run.get("progress_json")
    if not isinstance(progress, dict) or not progress:
        progress = _parse_runner_log_progress(run) or _synthetic_progress(run)
    run["progress"] = progress
    return run


def get_run(run_id: int) -> dict[str, Any] | None:
    row = db.query_one("SELECT * FROM training_run WHERE id=?", (run_id,))
    return _normalize_run(db.row_to_dict(row, json_fields=_RUN_JSON_FIELDS))


def list_runs(project_id: str, limit: int = 20) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT * FROM training_run WHERE project_id=? ORDER BY id DESC LIMIT ?",
        (project_id, limit),
    )
    return [r for r in (
        _normalize_run(row)
        for row in db.rows_to_dicts(rows, json_fields=_RUN_JSON_FIELDS)
    ) if r is not None]


def latest_run(project_id: str, class_name: str | None = None) -> dict[str, Any] | None:
    row = db.query_one(
        "SELECT * FROM training_run WHERE project_id=? ORDER BY id DESC LIMIT 1",
        (project_id,),
    )
    return _normalize_run(db.row_to_dict(row, json_fields=_RUN_JSON_FIELDS))


def _active_run(project_id: str, class_name: str | None = None) -> dict[str, Any] | None:
    row = db.query_one(
        "SELECT * FROM training_run WHERE project_id=? "
        "AND state IN ('queued','running') ORDER BY id LIMIT 1",
        (project_id,),
    )
    return _normalize_run(db.row_to_dict(row, json_fields=_RUN_JSON_FIELDS))


def _daily_usage(now: float | None = None) -> tuple[int, float]:
    now = now or time.time()
    day_start = now - (now % 86400)
    row = db.query_one(
        "SELECT COUNT(*) AS n, COALESCE(SUM(COALESCE(finished_at, ?) - "
        "COALESCE(started_at, created_at)), 0) AS secs FROM training_run "
        "WHERE state IN ('running','done','failed') AND created_at >= ?",
        (now, day_start),
    )
    if not row:
        return 0, 0.0
    return int(row["n"] or 0), float(row["secs"] or 0.0)


def _model_id_for(project_id: str, fingerprint: str) -> str:
    tag = hashlib.sha1(f"{project_id}:{fingerprint}".encode()).hexdigest()[:10]
    return mr.validate_model_id(f"tr-{tag}-model")


def _already_trained(project_id: str, fingerprint: str) -> bool:
    row = db.query_one(
        "SELECT id FROM training_run WHERE project_id=? "
        "AND data_fingerprint=? AND state='done' LIMIT 1",
        (project_id, fingerprint),
    )
    if row is not None:
        return True
    for art in mr.list_artifacts():
        src = art.get("source_json") or {}
        if (art.get("model_id") != mr.BASE_MODEL_ID
                and art.get("status") != "retired"
                and src.get("data_fingerprint") == fingerprint):
            return True
    return False


def _validate_selection(selection: dict[str, Any], cfg, *, auto: bool) -> tuple[bool, str]:
    settings = training_settings(cfg)
    is_video = str(selection.get("media_type") or "image") == "video"
    unit = "帧" if is_video else "张"
    positives = sum(int(v) for v in selection.get("positive_counts", {}).values())
    need = int(settings["min_images"] if auto else settings["min_manual_images"])
    if not selection.get("classes"):
        if is_video:
            return False, "没有可训练的已确认轨道（需人工确认/导入的轨道）"
        return False, "没有可训练的已确认标注（需人工确认/导入的 bbox）"
    if positives < need:
        return False, f"已确认{unit}不足：{positives} < {need}"
    pc = selection.get("positive_counts", {})
    if pc.get("train", 0) <= 0 or pc.get("val", 0) <= 0:
        return False, "训练/验证集没有足够正样本，无法训练"
    if pc.get("gate", 0) < int(settings["min_gate_images"]):
        return False, (f"独立 gate 验收集正样本不足：{pc.get('gate', 0)} < "
                       f"{int(settings['min_gate_images'])}")
    return True, ""


def request_run(
    project_id: str,
    class_name: str | None = None,
    *,
    trigger: str = "manual",
    cfg=None,
    force: bool = False,
) -> dict[str, Any]:
    """创建项目级多类训练任务（去重/门槛/冷却），返回 created/run/reason。"""
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    settings = training_settings(cfg)
    if db.query_one("SELECT id FROM project WHERE id=?", (project_id,)) is None:
        raise ValueError(f"项目不存在: {project_id}")
    classes = repo.list_classes(project_id)
    if not classes:
        return {"created": False, "run": None, "reason": "项目没有类别"}
    active = _active_run(project_id)
    if active:
        return {"created": False, "run": active, "reason": "已有排队/运行中的训练任务"}
    auto = trigger != "manual"
    if auto:
        if not auto_train_allowed(project_id, cfg):
            return {"created": False, "run": None, "reason": "auto_train 未开启"}
        last = latest_run(project_id)
        if last is not None and time.time() - float(last["created_at"] or 0) < float(settings["cooldown_seconds"]):
            return {"created": False, "run": None, "reason": "训练冷却期"}
        n_today, secs_today = _daily_usage()
        if n_today >= int(settings["max_daily_runs"]):
            return {"created": False, "run": None, "reason": "达到每日训练次数上限"}
        if secs_today >= float(settings["max_daily_gpu_minutes"]) * 60:
            return {"created": False, "run": None, "reason": "达到每日 GPU 时间上限"}

    try:
        selection = td.select_project_dataset(
            project_id,
            min_gate=int(settings["min_gate_images"]),
            min_val=int(settings["min_val_images"]),
            max_frames=int(settings.get("max_video_frames", 200)),
            group_frames=int(settings.get("video_group_frames", 8)),
        )
    except ValueError as exc:
        return {"created": False, "run": None, "reason": str(exc)}
    fp = selection["data_fingerprint"]
    ok, reason = _validate_selection(selection, cfg, auto=auto)
    if not ok and not force:
        return {"created": False, "run": None, "reason": reason,
                "eligible_images": sum(selection.get("positive_counts", {}).values()),
                "data_fingerprint": fp}
    if not ok and force and not selection.get("classes"):
        return {"created": False, "run": None, "reason": reason, "data_fingerprint": fp}
    if _already_trained(project_id, fp):
        return {"created": False, "run": None, "reason": "相同数据指纹已训练过",
                "data_fingerprint": fp}

    class_names = [c["name"] for c in selection["classes"]]
    media_type = str(selection.get("media_type") or "image")
    config = {
        "prompt_source": "name_en", "modality": "bbox-only",
        "media_type": media_type,
        "classes": class_names,
        "prompt_map": selection.get("prompts", {}),
        "min_images": int(settings["min_images"] if auto else settings["min_manual_images"]),
        "min_gate_images": int(settings["min_gate_images"]),
        "epochs": int(settings["epochs"]), "lr": float(settings["lr"]),
        "wd": float(settings["wd"]), "seed": td.SEED,
        "selection_counts": selection["counts"],
        "positive_counts": selection["positive_counts"],
        "class_counts": selection["class_counts"],
        "excluded_auto_images": selection["excluded_auto_images"],
        "excluded_auto_annotations": selection["excluded_auto_annotations"],
        "accepted_auto_annotations": selection["accepted_auto_annotations"],
    }
    rid = db.insert("training_run", {
        "project_id": project_id, "class_name": "*",
        "classes_json": json.dumps(class_names, ensure_ascii=False),
        "state": "queued", "trigger": trigger, "data_fingerprint": fp,
        "config_json": json.dumps(config, ensure_ascii=False),
        "created_at": db.now(),
    })
    return {"created": True, "run": get_run(rid), "reason": ""}


def shared_match_for(project_id: str, class_names: list[str], cfg=None) -> list[dict[str, Any]]:
    """目标项目可复用的共享模型：媒体类型一致、覆盖类别、未退役、无数据重叠。"""
    required = {str(c).lower() for c in class_names if c}
    if not required:
        return []
    project_media = td.project_media_type(project_id)
    out = []
    for art in mr.shared_models(cfg=cfg):
        src_media = str((art.get("source_json") or {}).get("media_type") or "image")
        if src_media != project_media:
            continue
        cls = {str(c).lower() for c in (art.get("classes_json") or [])}
        if not required.issubset(cls):
            continue
        if mr.shared_overlap(art["model_id"], project_id, cfg=cfg)["overlap"]:
            continue
        out.append(art)
    return out


def maybe_enqueue_on_labels(project_id: str, cfg=None) -> dict[str, Any]:
    """标注/复核/导入/轨道确认后：已确认样本达到门槛自动排队；图片项目有共享模型时优先复用。"""
    try:
        if cfg is None:
            from ..config import get_config

            cfg = get_config()
        settings = training_settings(cfg)
        if (not mr.model_memory_enabled(cfg) or not settings["enabled"]
                or not auto_train_allowed(project_id, cfg)):
            return {}
        counts = td.confirmed_image_counts(project_id)
        is_video = str(counts.get("media_type") or td.project_media_type(project_id)) == "video"
        unit = "帧" if is_video else "张"
        confirmed = int(counts["confirmed_images"])
        if confirmed < int(settings["min_images"]):
            return {"action": "skipped", "reason": f"已确认{unit} {confirmed}/{int(settings['min_images'])} {unit}"}
        classes = [name for name, n in (counts["per_class"] or {}).items() if n > 0]
        # 影子路由目前只支持图片项目；视频训练成果直接走训练闸门评估与绑定
        if not is_video and shared_match_for(project_id, classes, cfg=cfg):
            rid = router_mod.enqueue_async(project_id, trigger="shared_reuse")
            return {"action": "reuse_shared", "routing_run_id": rid,
                    "classes": classes}
        res = request_run(project_id, trigger="label_growth", cfg=cfg)
        return {"action": "train" if res["created"] else "skipped",
                "reason": res["reason"], "run": res["run"], "classes": classes}
    except Exception:  # noqa: BLE001 - 不影响标注主流程
        logger.warning("检查自动训练失败 project=%s", project_id, exc_info=True)
        return {}


def scan_for_training(cfg=None) -> None:
    """启动时补齐：关闭冷却限制但保留已确认图片门槛与去重。"""
    try:
        if cfg is None:
            from ..config import get_config

            cfg = get_config()
        if not global_auto_train_enabled(cfg):
            return
        min_images = int(training_settings(cfg)["min_images"])
        for row in db.query_all("SELECT id FROM project"):
            pid = row["id"]
            if not project_auto_train_enabled(pid):
                continue
            counts = td.confirmed_image_counts(pid)
            if int(counts["confirmed_images"]) >= min_images:
                request_run(pid, trigger="startup_resume", cfg=cfg)
    except Exception:  # noqa: BLE001
        logger.warning("启动扫描自动训练失败", exc_info=True)


# --------------------------------------------------------------------------- #
# 多类闸门评估（val 校准阈值，gate 验收集按类别定结论）
# --------------------------------------------------------------------------- #

def _probe_per_class(
    worker_base: str,
    model_id: str,
    rows: list[dict[str, Any]],
    classes: list[dict[str, Any]],
) -> dict[str, list[list[tuple[np.ndarray, float]]]]:
    out: dict[str, list[list[tuple[np.ndarray, float]]]] = {
        c["name"]: [[] for _ in rows] for c in classes
    }
    if not rows or not classes:
        return out
    items, meta = [], []
    for c in classes:
        for idx, r in enumerate(rows):
            items.append({"image_path": r["image_path"], "prompt": c["prompt"]})
            meta.append((c["name"], idx))
    resp = router_mod._call_probe(worker_base, model_id, items)
    if resp.get("fallback") or resp.get("model_id") != model_id:
        raise RuntimeError(f"worker 加载 {model_id} 失败（fallback={resp.get('fallback')}）")
    results = resp.get("results") or []
    if len(results) != len(items):
        raise RuntimeError(f"worker probe 返回数量不匹配: {len(results)} != {len(items)}")
    for res, (cname, idx) in zip(results, meta):
        out[cname][idx] = [
            (np.asarray(b["box"], dtype=np.float32), float(b["score"]))
            for b in res.get("boxes", [])
        ]
    return out


def _gts(rows: list[dict[str, Any]], class_name: str) -> list[np.ndarray]:
    out = []
    for r in rows:
        boxes = (r.get("gt_by_class") or {}).get(class_name) or []
        out.append(np.asarray(boxes, dtype=np.float32).reshape(-1, 4))
    return out


def evaluate_candidate_gate(
    project_id: str,
    dataset_manifest: dict[str, Any],
    candidate_model_id: str,
    cfg=None,
) -> dict[str, Any]:
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    settings = training_settings(cfg)
    base = settings["worker_base"]
    classes = list(dataset_manifest.get("classes") or [])
    val_rows = dataset_manifest.get("val_eval") or []
    gate_rows = dataset_manifest.get("gate") or []
    if not classes or not val_rows or not gate_rows:
        raise RuntimeError("训练数据缺少类别或 val/gate 验收集")
    all_rows = list(val_rows) + list(gate_rows)
    n_val = len(val_rows)

    base_preds_all = _probe_per_class(base, mr.BASE_MODEL_ID, all_rows, classes)
    cand_preds_all = _probe_per_class(base, candidate_model_id, all_rows, classes)
    min_val_boxes = int(settings["min_class_val_boxes"])
    min_gate_boxes = int(settings["min_class_gate_boxes"])
    gain_min = float(settings["gate_gain_min"])
    drop_max = float(settings["gate_drop_max"])

    class_results: dict[str, dict[str, Any]] = {}
    for c in classes:
        cname = c["name"]
        b_preds = base_preds_all[cname]
        c_preds = cand_preds_all[cname]
        b_val, c_val = b_preds[:n_val], c_preds[:n_val]
        b_gate, c_gate = b_preds[n_val:], c_preds[n_val:]
        val_gts = _gts(val_rows, cname)
        gate_gts = _gts(gate_rows, cname)
        val_boxes = int(sum(len(g) for g in val_gts))
        gate_boxes = int(sum(len(g) for g in gate_gts))
        val_pos_imgs = int(sum(1 for g in val_gts if len(g)))
        gate_pos_imgs = int(sum(1 for g in gate_gts if len(g)))
        if val_boxes < min_val_boxes or gate_boxes < min_gate_boxes:
            class_results[cname] = {
                "class_name": cname, "prompt": c["prompt"],
                "decision": "insufficient", "passed": False,
                "threshold": 0.35, "base_threshold": 0.35,
                "val_boxes": val_boxes, "gate_boxes": gate_boxes,
                "val_images_with_pos": val_pos_imgs,
                "gate_images_with_pos": gate_pos_imgs,
                "delta_ap50": 0.0, "delta_f1": 0.0,
                "reason": (f"验收集样本不足（val 框 {val_boxes}/{min_val_boxes}，"
                           f"gate 框 {gate_boxes}/{min_gate_boxes}），不自动绑定"),
            }
            continue
        base_thr, _ = router_mod._calibrate_threshold(b_val, val_gts)
        cand_thr, cand_calib_f1 = router_mod._calibrate_threshold(c_val, val_gts)
        base_m = router_mod._eval_fixed(b_gate, gate_gts, base_thr)
        cand_m = router_mod._eval_fixed(c_gate, gate_gts, cand_thr)
        d_ap = cand_m["ap50"] - base_m["ap50"]
        d_f1 = cand_m["f1"] - base_m["f1"]
        passed = (d_ap >= gain_min or d_f1 >= gain_min) and d_f1 >= -drop_max
        class_results[cname] = {
            "class_name": cname, "prompt": c["prompt"],
            "decision": "adopted" if passed else "rejected",
            "passed": bool(passed),
            "threshold": float(cand_thr), "base_threshold": float(base_thr),
            "candidate": cand_m, "base": base_m,
            "delta_ap50": round(float(d_ap), 4),
            "delta_f1": round(float(d_f1), 4),
            "cand_calib_f1": float(cand_calib_f1),
            "val_boxes": val_boxes, "gate_boxes": gate_boxes,
            "val_images_with_pos": val_pos_imgs,
            "gate_images_with_pos": gate_pos_imgs,
            "reason": f"gate ΔAP50={d_ap:+.4f} ΔF1={d_f1:+.4f}",
        }
    evaluated = [r for r in class_results.values()
                 if r.get("candidate") and r.get("base")]
    macro_ap = float(np.mean([r["candidate"]["ap50"] for r in evaluated])) if evaluated else 0.0
    macro_delta = float(np.mean([r["delta_ap50"] for r in evaluated])) if evaluated else 0.0
    passed_classes = [name for name, r in class_results.items() if r["passed"]]
    return {
        "passed": bool(passed_classes),
        "passed_classes": passed_classes,
        "classes": class_results,
        "class_order": [c["name"] for c in classes],
        "val_images": len(val_rows), "gate_images": len(gate_rows),
        "gain_min": gain_min, "drop_max": drop_max,
        "min_class_val_boxes": min_val_boxes,
        "min_class_gate_boxes": min_gate_boxes,
        "macro_ap50": round(macro_ap, 4),
        "macro_delta_ap50": round(macro_delta, 4),
    }


# --------------------------------------------------------------------------- #
# 执行（仅 runner 调用）
# --------------------------------------------------------------------------- #

def _write_run_progress(run_id: int, payload: dict[str, Any]) -> None:
    try:
        db.execute(
            "UPDATE training_run SET progress_json=? WHERE id=?",
            (json.dumps(payload, ensure_ascii=False), run_id),
        )
    except Exception:  # noqa: BLE001
        logger.warning("写入训练进度失败 run=%s", run_id, exc_info=True)


def _default_trainer(
    work: Path,
    prompt: str,
    config: dict[str, Any],
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """在 drop 环境里直接调用 exp_sam3_llvip_finetune.train()（多类）。"""
    import importlib.util
    import argparse

    script = Path(__file__).resolve().parents[3] / "scripts" / "exp_sam3_llvip_finetune.py"
    spec = importlib.util.spec_from_file_location("exp_sam3_llvip_finetune", script)
    exp = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(exp)
    exp.PROMPT = prompt
    exp.setup_sam3()
    args = argparse.Namespace(
        device=str(config.get("device", "cuda:0")),
        epochs=int(config.get("epochs", 10)),
        lr=float(config.get("lr", 8e-5)),
        wd=float(config.get("wd", 0.1)),
        warmup=int(config.get("warmup", 20)),
        cooldown=int(config.get("cooldown_steps", 20)),
        timescale=int(config.get("timescale", 20)),
        limit_train=None, val_limit=None,
        progress_callback=progress,
    )
    exp.train(args, work)
    best = work / "checkpoints" / "best.pt"
    if not best.exists():
        best = work / "checkpoints" / "last.pt"
    if not best.exists():
        raise RuntimeError("训练完成但没有产出 delta checkpoint")
    return best


def process_run(
    run_id: int,
    cfg=None,
    trainer: Callable[[Path, str, dict[str, Any]], Path] | None = None,
) -> dict[str, Any]:
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    settings = training_settings(cfg)
    row = db.query_one("SELECT * FROM training_run WHERE id=?", (run_id,))
    if row is None:
        raise ValueError("training_run 不存在")
    if row["state"] not in ACTIVE_STATES:
        return get_run(run_id) or {}
    if row["state"] == "queued":
        db.execute(
            "UPDATE training_run SET state='running', started_at=? WHERE id=? AND state='queued'",
            (db.now(), run_id),
        )
    _write_run_progress(run_id, {
        "phase": "preparing", "percent": 1.0,
        "message": "准备训练数据", "updated_at": time.time(),
    })
    project_id = row["project_id"]
    work = Path(settings["work_root"]) / f"run-{run_id}"
    started = time.time()
    progress_state: dict[str, Any] = {"last_at": 0.0, "last": {}}
    try:
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        manifest = td.build_dataset(
            project_id, work,
            min_gate=int(settings["min_gate_images"]),
            min_val=int(settings["min_val_images"]),
            max_frames=int(settings.get("max_video_frames", 200)),
            group_frames=int(settings.get("video_group_frames", 8)),
        )
        classes = [c["name"] for c in manifest["classes"]]
        prompt_map = dict(manifest.get("prompt_map") or {})
        first_prompt = manifest["classes"][0]["prompt"]
        model_id = _model_id_for(project_id, manifest["data_fingerprint"])
        epochs = int(settings["epochs"])
        total_steps = max(1, int(manifest["counts"]["train"]) * epochs)
        warmup = int(settings["warmup"])
        cooldown_steps = int(settings["cooldown_steps"])
        if total_steps <= warmup + 1:
            warmup = max(0, min(warmup, total_steps // 4))
        train_cfg = {
            "epochs": epochs, "lr": float(settings["lr"]),
            "wd": float(settings["wd"]), "warmup": warmup,
            "cooldown_steps": cooldown_steps,
            "timescale": max(int(settings["timescale"]), warmup + 1),
            "device": str(settings["device"]),
        }
        db.execute(
            "UPDATE training_run SET manifest_path=?, classes_json=?, config_json=? WHERE id=?",
            (str(work / "dataset_manifest.json"),
             json.dumps(classes, ensure_ascii=False),
             json.dumps({**(json.loads(row["config_json"] or "{}")), **train_cfg,
                         "classes": classes, "prompt_map": prompt_map},
                        ensure_ascii=False), run_id),
        )

        def report_progress(info: dict[str, Any], *, force: bool = False) -> None:
            now = time.time()
            if not force and now - float(progress_state["last_at"] or 0.0) < 1.5:
                return
            phase = str(info.get("phase") or "")
            out: dict[str, Any] = {"phase": phase}
            if phase == "precompute":
                done = max(0, int(info.get("done") or 0))
                total = max(1, int(info.get("total") or 1))
                out.update({
                    "precompute_done": done, "precompute_total": total,
                    "percent": round(5.0 + 15.0 * min(1.0, done / total), 1),
                    "message": f"特征预计算 {done}/{total}",
                })
            elif phase in ("training", "validating"):
                step = max(0, int(info.get("step") or 0))
                total = max(1, int(info.get("total") or total_steps))
                epoch = max(0, int(info.get("epoch") or 0))
                epoch_show = min(epoch + 1, epochs)
                pct = 20.0 + 72.0 * min(1.0, step / total)
                if phase == "validating":
                    msg = f"验证评估 第 {epoch_show}/{epochs} 轮"
                else:
                    msg = f"训练 第 {epoch_show}/{epochs} 轮 · {step}/{total} 步"
                out.update({
                    "step": step, "total_steps": total,
                    "epoch": epoch_show, "epochs": epochs,
                    "percent": round(pct, 1), "message": msg,
                })
                if info.get("val_ap50") is not None:
                    out["val_ap50"] = info.get("val_ap50")
            else:
                fallback_pct = float(
                    info.get("percent")
                    or (progress_state["last"] or {}).get("percent")
                    or 0.0
                )
                out.update({
                    "percent": round(max(0.0, min(100.0, fallback_pct)), 1),
                    "message": str(info.get("message") or ""),
                })
            out["updated_at"] = now
            progress_state["last_at"] = now
            progress_state["last"] = out
            _write_run_progress(run_id, out)

        report_progress({
            "phase": "preparing", "percent": 5.0,
            "message": (f"数据已准备：train {manifest['counts'].get('train', 0)} / "
                        f"val {manifest['counts'].get('val', 0)} / "
                        f"gate {manifest['counts'].get('gate', 0)} 张"),
        }, force=True)
        if trainer is None:
            best = _default_trainer(work, first_prompt, train_cfg, progress=report_progress)
        else:
            best = trainer(work, first_prompt, train_cfg)
        report_progress({
            "phase": "finalizing", "percent": 93.0,
            "message": "注册模型并评估闸门",
        }, force=True)
        best = Path(best)
        if not best.exists():
            raise RuntimeError(f"trainer 未产出 checkpoint: {best}")

        media_type = str(manifest.get("media_type") or "image")
        source_fields: dict[str, Any] = {
            "project_id": project_id,
            "media_type": media_type,
            "classes": classes,
            "class_names": classes,
            "data_fingerprint": manifest["data_fingerprint"],
            "training_run_id": run_id,
            "prompt_map": prompt_map,
            "prompt_fallback_used": bool(manifest.get("prompt_fallback_used")),
            "counts": manifest["counts"],
            "positive_counts": manifest["positive_counts"],
            "class_counts": manifest["class_counts"],
        }
        if media_type == "video":
            video_rows = db.query_all(
                "SELECT id, sha1, rel_path, abs_path FROM video WHERE project_id=?",
                (project_id,),
            )
            wanted_videos = set(int(v) for v in (manifest.get("video_ids") or []))
            selected_videos = [
                r for r in video_rows
                if not wanted_videos or int(r["id"]) in wanted_videos
            ]
            video_shas = sorted({
                str(r["sha1"]) for r in selected_videos if r["sha1"]
            })
            video_paths = sorted({
                str(r["abs_path"] or r["rel_path"]) for r in selected_videos
                if r["abs_path"] or r["rel_path"]
            })
            # 视频源标识加入分组：跨项目共享同一视频源即可判定数据重叠
            groups = sorted(
                set(manifest.get("groups") or [])
                | {f"video:{p}" for p in video_paths}
            )
            # image_shas/groups 是共享重叠检测的通用字段
            image_shas = video_shas
            source_fields.update({
                "video_ids": list(manifest.get("video_ids") or []),
                "video_shas": video_shas,
                "video_paths": video_paths,
                "media_shas": video_shas,
                "track_ids": list(manifest.get("track_ids") or []),
                "frame_indices": list(manifest.get("frame_indices") or []),
                "confirmed_frames": int(manifest.get("confirmed_frames") or 0),
                "confirmed_tracks": int(manifest.get("confirmed_tracks") or 0),
            })
        else:
            rows = db.query_all(
                "SELECT id, sha1, rel_path FROM image WHERE project_id=?", (project_id,)
            )
            image_shas = sorted({str(r["sha1"]) for r in rows if r["sha1"]})
            groups = sorted({td.group_key(str(r["rel_path"])) for r in rows})
        source_fields.update({"image_shas": image_shas, "groups": groups})
        root = mr.registry_root_from_config(cfg)
        delta_fields = {
            "classes": classes,
            "prompt_map": prompt_map,
            "calibrated_thresholds": {},
            "metrics": {"data_fingerprint": manifest["data_fingerprint"],
                        "media_type": media_type},
            "status": "candidate", "scope": "project",
            "source": source_fields,
            "backbone_frozen": True,
        }
        if model_id == mr.BASE_MODEL_ID or (root / "models" / model_id).exists():
            raise RuntimeError(f"模型已存在或非法: {model_id}")
        mr.import_delta(root, model_id, best, delta_fields)
        report_progress({
            "phase": "evaluating", "percent": 95.0,
            "message": "评估各类别闸门",
        }, force=True)

        gate = evaluate_candidate_gate(project_id, manifest, model_id, cfg=cfg)
        passed_classes = list(gate.get("passed_classes") or [])
        model_status = "adopted" if passed_classes else "candidate"
        thresholds = {
            cname: float(gate["classes"][cname]["threshold"])
            for cname in passed_classes
        }
        upd = mr.update_manifest(root, model_id, {
            "status": model_status,
            "calibrated_thresholds": thresholds,
            "metrics": {
                "media_type": media_type,
                "data_fingerprint": manifest["data_fingerprint"],
                "gate": gate,
                "class_gate": gate["classes"],
                "train": manifest["counts"],
                "class_counts": manifest["class_counts"],
            },
            "provisional": False,
        })
        mr.sync_artifact(upd)
        db.execute("UPDATE training_run SET model_id=? WHERE id=?", (model_id, run_id))
        report_progress({
            "phase": "binding", "percent": 98.0,
            "message": "写入各类别绑定结果",
        }, force=True)

        eval_ids: dict[str, int] = {}
        gate_rel_paths = manifest.get("splits", {}).get("gate", [])
        for cname in gate.get("class_order", classes):
            gr = gate["classes"][cname]
            cand_m = gr.get("candidate") or {}
            eval_ids[cname] = db.insert("model_eval_run", {
                "model_id": model_id, "project_id": project_id, "class_name": cname,
                "probe_ids_json": json.dumps(gate_rel_paths),
                "ap50": float(cand_m.get("ap50") or 0.0),
                "f1": float(cand_m.get("f1") or 0.0),
                "threshold": float(gr.get("threshold") or 0.35),
                "passed": int(bool(gr.get("passed"))),
                "details_json": json.dumps({"mode": "train_gate_multiclass", **gr},
                                           ensure_ascii=False),
                "created_at": db.now(),
            })

        binding_info: dict[str, Any] = {}
        auto_allowed = router_mod.auto_route_allowed(project_id, cfg)
        for cname in gate.get("class_order", classes):
            gr = gate["classes"][cname]
            if not gr.get("passed"):
                if gr.get("decision") == "insufficient":
                    binding_info[cname] = {"applied": False, "skipped_reason": gr["reason"]}
                elif gr.get("decision") == "rejected":
                    binding_info[cname] = {"applied": False,
                                           "skipped_reason": "gate 未通过，保持原绑定"}
                continue
            if not auto_allowed:
                binding_info[cname] = {
                    "applied": False,
                    "skipped_reason": "auto_route 未开启（全局或项目）",
                }
                continue
            reason = (f"auto training gate {model_id} class={cname} "
                      f"ΔAP50={gr['delta_ap50']} ΔF1={gr['delta_f1']} "
                      f"threshold={gr['threshold']}")
            binding = mr.bind_model(
                project_id, model_id, class_name=cname,
                threshold=float(gr["threshold"]), source="auto", reason=reason,
                fallback_model_id=mr.BASE_MODEL_ID, cfg=cfg,
            )
            binding_info[cname] = {
                "applied": True, "model_id": binding["model_id"],
                "threshold": binding["threshold"], "reason": reason,
            }

        metrics = {
            "gate": gate, "binding": binding_info, "eval_run_ids": eval_ids,
            "media_type": media_type,
            "data_fingerprint": manifest["data_fingerprint"],
            "classes": classes, "prompt_map": prompt_map,
            "counts": manifest["counts"],
            "positive_counts": manifest["positive_counts"],
            "class_counts": manifest["class_counts"],
            "excluded_auto_images": manifest["excluded_auto_images"],
            "excluded_auto_annotations": manifest["excluded_auto_annotations"],
            "accepted_auto_annotations": manifest["accepted_auto_annotations"],
            "duration_s": round(time.time() - started, 2),
        }
        done_progress = {
            "phase": "done", "percent": 100.0,
            "message": (f"训练完成 · 通过 {len(passed_classes)}/{len(classes)} 类"),
            "updated_at": time.time(),
        }
        db.execute(
            "UPDATE training_run SET state='done', gate_passed=?, metrics_json=?, "
            "progress_json=?, finished_at=? WHERE id=?",
            (int(bool(passed_classes)), json.dumps(metrics, ensure_ascii=False),
             json.dumps(done_progress, ensure_ascii=False), db.now(), run_id),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("训练任务失败 run=%s", run_id)
        last_progress = progress_state["last"] if isinstance(
            progress_state.get("last"), dict) else {}
        failed_progress = {
            "phase": "failed",
            "percent": float(last_progress.get("percent") or 0.0),
            "message": str(exc)[:200],
            "error": str(exc),
            "updated_at": time.time(),
        }
        db.execute(
            "UPDATE training_run SET state='failed', error=?, progress_json=?, "
            "finished_at=? WHERE id=?",
            (str(exc), json.dumps(failed_progress, ensure_ascii=False),
             db.now(), run_id),
        )
    return get_run(run_id) or {}


def training_state(project_id: str, cfg=None) -> dict[str, Any]:
    """前端模型卡片用：项目级已确认样本（图片张/视频帧）、覆盖类别与最近训练结果。"""
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    settings = training_settings(cfg)
    media_type = td.project_media_type(project_id)
    is_video = media_type == "video"
    unit = "帧" if is_video else "张"
    counts = td.confirmed_image_counts(project_id)
    confirmed = int(counts["confirmed_images"])
    selection: dict[str, Any] | None = None
    select_error = ""
    try:
        selection = td.select_project_dataset(
            project_id,
            min_gate=int(settings["min_gate_images"]),
            min_val=int(settings["min_val_images"]),
            max_frames=int(settings.get("max_video_frames", 200)),
            group_frames=int(settings.get("video_group_frames", 8)),
        )
    except ValueError as exc:
        select_error = str(exc)
    covered = [c["name"] for c in (selection or {}).get("classes", [])]
    latest = latest_run(project_id)
    active = _active_run(project_id)
    if active is not None:
        status = "training" if active["state"] == "running" else "queued"
        reason = ""
    elif select_error:
        status, reason = "not_ready", select_error
    elif confirmed < int(settings["min_images"]):
        status = "not_ready"
        reason = f"已确认 {confirmed}/{int(settings['min_images'])} {unit}"
    else:
        status = "ready"
        reason = ("达到自动训练门槛" if auto_train_allowed(project_id, cfg)
                  else "auto_train 未开启，可手动训练")
    ok_manual, manual_reason = False, ""
    if select_error:
        manual_reason = select_error
    elif selection is None or not selection.get("classes"):
        manual_reason = ("没有可训练的已确认轨道" if is_video
                         else "没有可训练的已确认标注")
    elif confirmed < int(settings["min_manual_images"]):
        manual_reason = (
            f"已确认 {confirmed} {unit}，手动训练至少需要 "
            f"{int(settings['min_manual_images'])} {unit}"
        )
    else:
        ok_manual, manual_reason = _validate_selection(selection, cfg, auto=False)
    class_rows = []
    for cls in repo.list_classes(project_id):
        name = cls["name"]
        cc = (selection or {}).get("class_counts", {}).get(name, {}) if selection else {}
        class_rows.append({
            "class_name": name,
            "confirmed_images": int((counts["per_class"] or {}).get(name, 0)),
            "confirmed_frames": int((counts["per_class"] or {}).get(name, 0)),
            "covered": name in covered,
            "train_images": int(cc.get("train", 0)),
            "val_images": int(cc.get("val", 0)),
            "gate_images": int(cc.get("gate", 0)),
        })
    return {
        "project_id": project_id,
        "media_type": media_type,
        "confirmed_unit": unit,
        "enabled": bool(settings["enabled"]),
        "auto_train": {
            "global_enabled": global_auto_train_enabled(cfg),
            "project_enabled": project_auto_train_enabled(project_id),
        },
        "global_auto_route": router_mod.global_auto_route_enabled(cfg),
        "confirmed_images": confirmed,
        "confirmed_frames": int(counts.get("confirmed_frames", confirmed)),
        "confirmed_tracks": int(counts.get("confirmed_tracks") or 0),
        "min_images": int(settings["min_images"]),
        "min_manual_images": int(settings["min_manual_images"]),
        "max_video_frames": int(settings.get("max_video_frames", 200)),
        "video_group_frames": int(settings.get("video_group_frames", 8)),
        "covered_classes": covered,
        "status": status,
        "reason": reason,
        "can_manual": bool(ok_manual),
        "manual_reason": manual_reason if not ok_manual else "",
        "counts": (selection or {}).get("counts", {}),
        "positive_counts": (selection or {}).get("positive_counts", {}),
        "class_counts": (selection or {}).get("class_counts", {}),
        "data_fingerprint": (selection or {}).get("data_fingerprint", ""),
        "warnings": (selection or {}).get("warnings", []),
        "classes": class_rows,
        "active_run": active,
        "latest_run": latest,
    }


def training_hint(project_id: str, cfg=None) -> dict[str, Any]:
    """项目是否达到可微调条件（供前端提示；与 Agent start_training 口径一致）。"""
    state = training_state(project_id, cfg)
    fp = str(state.get("data_fingerprint") or "")
    already = bool(fp and _already_trained(project_id, fp))
    active = state.get("active_run")
    ready = bool(state.get("can_manual")) and not active and not already
    active_compact = None
    if active:
        active_compact = {"id": active.get("id"), "state": active.get("state")}
    confirmed = int(state.get("confirmed_images") or 0)
    unit = str(state.get("confirmed_unit") or "张")
    if ready:
        message = (f"已确认 {confirmed} {unit}，已达到模型微调条件，"
                   "可询问 Agent 开始模型微调")
    elif active:
        message = f"模型微调任务 #{active.get('id')} 正在排队/训练中"
    elif already:
        message = "当前已确认数据已完成微调；补充或修正标注后可再次训练"
    else:
        message = str(state.get("manual_reason") or state.get("reason") or "")
    return {
        "project_id": project_id,
        "media_type": state.get("media_type") or "image",
        "confirmed_unit": unit,
        "ready": ready,
        "confirmed_images": confirmed,
        "confirmed_frames": int(state.get("confirmed_frames") or confirmed),
        "confirmed_tracks": int(state.get("confirmed_tracks") or 0),
        "min_manual_images": int(state.get("min_manual_images") or 0),
        "min_images": int(state.get("min_images") or 0),
        "max_video_frames": int(state.get("max_video_frames") or 0),
        "covered_classes": state.get("covered_classes") or [],
        "can_manual": bool(state.get("can_manual")),
        "already_trained": already,
        "active_run": active_compact,
        "message": message,
        "reason": str(state.get("manual_reason") or state.get("reason") or ""),
    }
