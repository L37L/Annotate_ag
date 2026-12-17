"""阶段 4：自动训练队列、训练任务状态、上线闸门与自动绑定。

API 进程只做 DB 队列与状态展示，不加载 torch；真正的训练由独立 runner
（scripts/model_training_runner.py，drop 环境）调用 process_run 执行。
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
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

def get_run(run_id: int) -> dict[str, Any] | None:
    row = db.query_one("SELECT * FROM training_run WHERE id=?", (run_id,))
    return db.row_to_dict(row, json_fields=["config_json", "metrics_json"])


def list_runs(project_id: str, limit: int = 20) -> list[dict[str, Any]]:
    rows = db.query_all(
        "SELECT * FROM training_run WHERE project_id=? ORDER BY id DESC LIMIT ?",
        (project_id, limit),
    )
    return db.rows_to_dicts(rows, json_fields=["config_json", "metrics_json"])


def latest_run(project_id: str, class_name: str | None = None) -> dict[str, Any] | None:
    if class_name:
        row = db.query_one(
            "SELECT * FROM training_run WHERE project_id=? AND class_name=? "
            "ORDER BY id DESC LIMIT 1", (project_id, class_name),
        )
    else:
        row = db.query_one(
            "SELECT * FROM training_run WHERE project_id=? ORDER BY id DESC LIMIT 1",
            (project_id,),
        )
    return db.row_to_dict(row, json_fields=["config_json", "metrics_json"])


def _active_run(project_id: str, class_name: str) -> dict[str, Any] | None:
    row = db.query_one(
        "SELECT * FROM training_run WHERE project_id=? AND class_name=? "
        "AND state IN ('queued','running') ORDER BY id LIMIT 1",
        (project_id, class_name),
    )
    return db.row_to_dict(row, json_fields=["config_json", "metrics_json"])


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


def _model_id_for(project_id: str, class_name: str, fingerprint: str) -> str:
    import hashlib

    tag = hashlib.sha1(f"{project_id}:{class_name}:{fingerprint}".encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "-", class_name.lower()).strip("-") or "class"
    return mr.validate_model_id(f"tr-{tag}-{slug[:24]}")


def _already_trained(project_id: str, class_name: str, fingerprint: str) -> bool:
    row = db.query_one(
        "SELECT id FROM training_run WHERE project_id=? AND class_name=? "
        "AND data_fingerprint=? AND state='done' LIMIT 1",
        (project_id, class_name, fingerprint),
    )
    if row is not None:
        return True
    for art in mr.list_artifacts():
        src = art.get("source_json") or {}
        if (art.get("model_id") != mr.BASE_MODEL_ID and art.get("status") != "retired"
                and src.get("data_fingerprint") == fingerprint
                and str(src.get("class_name", "")).lower() == class_name.lower()):
            return True
    return False


def request_run(
    project_id: str,
    class_name: str | None = None,
    *,
    trigger: str = "manual",
    cfg=None,
    force: bool = False,
) -> dict[str, Any]:
    """创建训练任务（去重/门槛/冷却），返回 created/run/reason。"""
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    settings = training_settings(cfg)
    if db.query_one("SELECT id FROM project WHERE id=?", (project_id,)) is None:
        raise ValueError(f"项目不存在: {project_id}")
    classes = repo.list_classes(project_id)
    if not classes:
        return {"created": False, "run": None, "reason": "项目没有类别"}
    if class_name:
        cls = next((c for c in classes if c["name"].lower() == class_name.lower()), None)
        if cls is None:
            raise ValueError(f"类别不存在: {class_name}")
        class_name = cls["name"]
    else:
        class_name = classes[0]["name"]

    active = _active_run(project_id, class_name)
    if active:
        return {"created": False, "run": active, "reason": "已有排队/运行中的训练任务"}
    auto = trigger != "manual"
    if auto:
        if not auto_train_allowed(project_id, cfg):
            return {"created": False, "run": None, "reason": "auto_train 未开启"}
        last = latest_run(project_id, class_name)
        if last is not None and time.time() - float(last["created_at"] or 0) < float(settings["cooldown_seconds"]):
            return {"created": False, "run": None, "reason": "训练冷却期"}
        n_today, secs_today = _daily_usage()
        if n_today >= int(settings["max_daily_runs"]):
            return {"created": False, "run": None, "reason": "达到每日训练次数上限"}
        if secs_today >= float(settings["max_daily_gpu_minutes"]) * 60:
            return {"created": False, "run": None, "reason": "达到每日 GPU 时间上限"}

    selection = td.select_dataset(
        project_id, class_name,
        min_gate=int(settings["min_gate_images"]),
        min_val=int(settings["min_val_images"]),
    )
    fp = selection["data_fingerprint"]
    positives = sum(selection["positive_counts"].values())
    need = int(settings["min_images"] if auto else settings["min_manual_images"])
    if positives < need and not force:
        return {"created": False, "run": None,
                "reason": f"可用标注图不足：{positives} < {need}",
                "eligible_images": positives, "data_fingerprint": fp}
    if (selection["positive_counts"]["train"] <= 0
            or selection["positive_counts"]["val"] <= 0
            or selection["positive_counts"]["gate"] < int(settings["min_gate_images"])):
        return {"created": False, "run": None,
                "reason": "训练/验证/gate 任一集合正样本不足",
                "data_fingerprint": fp, "counts": selection["counts"],
                "positive_counts": selection["positive_counts"]}
    if _already_trained(project_id, class_name, fp):
        return {"created": False, "run": None, "reason": "相同数据指纹已训练过",
                "data_fingerprint": fp}

    config = {
        "prompt_source": "name_en", "modality": "bbox-only",
        "min_images": need, "min_gate_images": int(settings["min_gate_images"]),
        "epochs": int(settings["epochs"]), "lr": float(settings["lr"]),
        "wd": float(settings["wd"]), "seed": td.SEED,
        "selection_counts": selection["counts"],
        "positive_counts": selection["positive_counts"],
        "excluded_auto_annotations": selection["excluded_auto_annotations"],
    }
    rid = db.insert("training_run", {
        "project_id": project_id, "class_name": class_name,
        "state": "queued", "trigger": trigger, "data_fingerprint": fp,
        "config_json": json.dumps(config, ensure_ascii=False),
        "created_at": db.now(),
    })
    return {"created": True, "run": get_run(rid), "reason": ""}


def shared_match_for(project_id: str, class_name: str, cfg=None) -> list[dict[str, Any]]:
    """目标项目可复用的共享模型（类别匹配、未退役、无数据重叠）。"""
    out = []
    for art in mr.shared_models(cfg=cfg):
        cls = {str(c).lower() for c in (art.get("classes_json") or [])}
        if class_name.lower() not in cls:
            continue
        if mr.shared_overlap(art["model_id"], project_id, cfg=cfg)["overlap"]:
            continue
        out.append(art)
    return out


def maybe_enqueue_on_labels(project_id: str, cfg=None) -> list[dict[str, Any]]:
    """标注/复核/导入后：单类达到 min_images 自动排队；有共享模型时优先复用。"""
    try:
        if cfg is None:
            from ..config import get_config

            cfg = get_config()
        settings = training_settings(cfg)
        if (not mr.model_memory_enabled(cfg) or not settings["enabled"]
                or not auto_train_allowed(project_id, cfg)):
            return []
        counts = td.labeled_image_counts(project_id)
        out = []
        for cls in repo.list_classes(project_id):
            name = cls["name"]
            if int(counts.get(name, 0)) < int(settings["min_images"]):
                continue
            if shared_match_for(project_id, name, cfg=cfg):
                rid = router_mod.enqueue_async(project_id, trigger="shared_reuse")
                out.append({"class_name": name, "action": "reuse_shared",
                            "routing_run_id": rid})
                continue
            res = request_run(project_id, name, trigger="label_growth", cfg=cfg)
            out.append({"class_name": name, "action": "train" if res["created"] else "skipped",
                        "reason": res["reason"], "run": res["run"]})
        return out
    except Exception:  # noqa: BLE001 - 不影响标注主流程
        logger.warning("检查自动训练失败 project=%s", project_id, exc_info=True)
        return []


def scan_for_training(cfg=None) -> None:
    """启动时补齐：关闭冷却限制但保留 100 张门槛与去重。"""
    try:
        if cfg is None:
            from ..config import get_config

            cfg = get_config()
        if not global_auto_train_enabled(cfg):
            return
        for row in db.query_all("SELECT id FROM project"):
            pid = row["id"]
            if not project_auto_train_enabled(pid):
                continue
            counts = td.labeled_image_counts(pid)
            min_images = int(training_settings(cfg)["min_images"])
            for cls in repo.list_classes(pid):
                if int(counts.get(cls["name"], 0)) >= min_images:
                    request_run(pid, cls["name"], trigger="startup_resume", cfg=cfg)
    except Exception:  # noqa: BLE001
        logger.warning("启动扫描自动训练失败", exc_info=True)


# --------------------------------------------------------------------------- #
# 闸门评估（val 校准阈值，gate 验收集定结论）
# --------------------------------------------------------------------------- #

def _preds(resp: dict[str, Any]) -> list[list[tuple[np.ndarray, float]]]:
    return [
        [(np.asarray(b["box"], dtype=np.float32), float(b["score"]))
         for b in r.get("boxes", [])]
        for r in resp.get("results", [])
    ]


def _probe_rows(worker_base: str, model_id: str, rows: list[dict[str, Any]],
                prompt: str) -> tuple[list, list[np.ndarray]]:
    images = [{"image_path": r["image_path"], "prompt": prompt} for r in rows]
    gts = [np.asarray(r.get("gt") or [], dtype=np.float32).reshape(-1, 4) for r in rows]
    resp = router_mod._call_probe(worker_base, model_id, images)
    if resp.get("fallback") or resp.get("model_id") != model_id:
        raise RuntimeError(f"worker 加载 {model_id} 失败（fallback={resp.get('fallback')}）")
    return _preds(resp), gts


def evaluate_candidate_gate(
    class_name: str,
    dataset_manifest: dict[str, Any],
    candidate_model_id: str,
    cfg=None,
) -> dict[str, Any]:
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    settings = training_settings(cfg)
    base = settings["worker_base"]
    prompt = str(dataset_manifest.get("prompt") or class_name)
    val_rows = dataset_manifest.get("val_eval") or []
    gate_rows = dataset_manifest.get("gate") or []
    if not val_rows or not gate_rows:
        raise RuntimeError("训练数据缺少 val/gate 验收集")
    if sum(len(r.get("gt") or []) for r in gate_rows) <= 0:
        raise RuntimeError("gate 验收集没有标注框")

    base_val_preds, val_gts = _probe_rows(base, mr.BASE_MODEL_ID, val_rows, prompt)
    cand_val_preds, _ = _probe_rows(base, candidate_model_id, val_rows, prompt)
    base_gate_preds, gate_gts = _probe_rows(base, mr.BASE_MODEL_ID, gate_rows, prompt)
    cand_gate_preds, _ = _probe_rows(base, candidate_model_id, gate_rows, prompt)

    base_thr, _ = router_mod._calibrate_threshold(base_val_preds, val_gts)
    cand_thr, cand_calib_f1 = router_mod._calibrate_threshold(cand_val_preds, val_gts)
    base_metrics = router_mod._eval_fixed(base_gate_preds, gate_gts, base_thr)
    cand_metrics = router_mod._eval_fixed(cand_gate_preds, gate_gts, cand_thr)
    d_ap = cand_metrics["ap50"] - base_metrics["ap50"]
    d_f1 = cand_metrics["f1"] - base_metrics["f1"]
    gain_min = float(settings["gate_gain_min"])
    drop_max = float(settings["gate_drop_max"])
    passed = (d_ap >= gain_min or d_f1 >= gain_min) and d_f1 >= -drop_max
    return {
        "passed": bool(passed),
        "class_name": class_name,
        "candidate_model_id": candidate_model_id,
        "threshold": float(cand_thr),
        "base_threshold": float(base_thr),
        "candidate": cand_metrics,
        "base": base_metrics,
        "delta_ap50": round(float(d_ap), 4),
        "delta_f1": round(float(d_f1), 4),
        "cand_calib_f1": float(cand_calib_f1),
        "val_images": len(val_rows), "gate_images": len(gate_rows),
        "gate_boxes": int(sum(len(r.get("gt") or []) for r in gate_rows)),
        "gain_min": gain_min, "drop_max": drop_max,
    }


# --------------------------------------------------------------------------- #
# 执行（仅 runner 调用）
# --------------------------------------------------------------------------- #

def _default_trainer(work: Path, prompt: str, config: dict[str, Any]) -> Path:
    """在 drop 环境里直接调用 exp_sam3_llvip_finetune.train()。"""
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
    now = db.now()
    if row["state"] == "queued":
        cur = db.execute(
            "UPDATE training_run SET state='running', started_at=? WHERE id=? AND state='queued'",
            (now, run_id),
        )
    project_id = row["project_id"]
    class_name = row["class_name"]
    work = Path(settings["work_root"]) / f"run-{run_id}"
    started = time.time()
    try:
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        manifest = td.build_dataset(
            project_id, class_name, work,
            min_gate=int(settings["min_gate_images"]),
            min_val=int(settings["min_val_images"]),
        )
        prompt = manifest["prompt"]
        model_id = _model_id_for(project_id, class_name, manifest["data_fingerprint"])
        epochs = int(settings["epochs"])
        total_steps = max(1, int(manifest["counts"]["train"]) * epochs)
        warmup = int(settings["warmup"])
        cooldown_steps = int(settings["cooldown_steps"])
        # 小数据集/少 epoch 时总步数可能不大于 warmup，scheduler 会除零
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
            "UPDATE training_run SET manifest_path=?, config_json=? WHERE id=?",
            (str(work / "dataset_manifest.json"),
             json.dumps({**(json.loads(row["config_json"] or "{}")), **train_cfg,
                         "prompt": prompt}, ensure_ascii=False), run_id),
        )
        best = (trainer or _default_trainer)(work, prompt, train_cfg)
        best = Path(best)
        if not best.exists():
            raise RuntimeError(f"trainer 未产出 checkpoint: {best}")

        # 训练数据指纹与重叠检测所需元数据（共享 API 输出时脱敏）
        rows = db.query_all(
            "SELECT id, sha1, rel_path FROM image WHERE project_id=?", (project_id,)
        )
        image_shas = sorted({str(r["sha1"]) for r in rows if r["sha1"]})
        groups = sorted({td.group_key(str(r["rel_path"])) for r in rows})
        root = mr.registry_root_from_config(cfg)
        delta_fields = {
            "classes": [class_name],
            "prompt_map": {class_name: prompt},
            "calibrated_thresholds": {},
            "metrics": {"train": {"val_ap50": None}, "data_fingerprint": manifest["data_fingerprint"]},
            "status": "candidate", "scope": "project",
            "source": {
                "project_id": project_id, "class_name": class_name,
                "data_fingerprint": manifest["data_fingerprint"],
                "training_run_id": run_id, "prompt": prompt,
                "prompt_fallback_used": bool(manifest.get("prompt_fallback_used")),
                "counts": manifest["counts"],
                "positive_counts": manifest["positive_counts"],
                "image_shas": image_shas, "groups": groups,
            },
            "backbone_frozen": True,
        }
        if model_id == mr.BASE_MODEL_ID or (root / "models" / model_id).exists():
            raise RuntimeError(f"模型已存在或非法: {model_id}")
        artifact_manifest = mr.import_delta(root, model_id, best, delta_fields)
        db.execute("UPDATE training_run SET model_id=? WHERE id=?", (model_id, run_id))

        gate = evaluate_candidate_gate(class_name, manifest, model_id, cfg=cfg)
        passed = bool(gate["passed"])
        adopted = "adopted" if passed else "candidate"
        # 先把阈值/指标/状态写回模型 manifest 与 DB
        upd = mr.update_manifest(root, model_id, {
            "status": adopted,
            "calibrated_thresholds": {class_name: float(gate["threshold"])},
            "metrics": {
                "data_fingerprint": manifest["data_fingerprint"],
                "gate": gate,
                "train": manifest["counts"],
            },
            "provisional": False,
        })
        mr.sync_artifact(upd)

        eval_id = db.insert("model_eval_run", {
            "model_id": model_id, "project_id": project_id, "class_name": class_name,
            "probe_ids_json": json.dumps(manifest.get("splits", {}).get("gate", [])),
            "ap50": gate["candidate"]["ap50"], "f1": gate["candidate"]["f1"],
            "threshold": gate["threshold"], "passed": int(passed),
            "details_json": json.dumps({"mode": "train_gate", **gate}, ensure_ascii=False),
            "created_at": db.now(),
        })

        binding_info: dict[str, Any] = {"applied": False}
        if passed and router_mod.auto_route_allowed(project_id, cfg):
            reason = (f"auto training gate {model_id} ΔAP50={gate['delta_ap50']} "
                      f"ΔF1={gate['delta_f1']} threshold={gate['threshold']}")
            binding = mr.bind_model(
                project_id, model_id, class_name=class_name,
                threshold=float(gate["threshold"]), source="auto", reason=reason,
                fallback_model_id=mr.BASE_MODEL_ID, cfg=cfg,
            )
            binding_info = {"applied": True, "model_id": binding["model_id"],
                            "threshold": binding["threshold"], "reason": reason}
        elif passed:
            binding_info["skipped_reason"] = "auto_route 未开启（全局或项目）"

        metrics = {
            "gate": gate, "binding": binding_info, "eval_run_id": eval_id,
            "data_fingerprint": manifest["data_fingerprint"],
            "prompt": prompt, "counts": manifest["counts"],
            "positive_counts": manifest["positive_counts"],
            "excluded_auto_annotations": manifest["excluded_auto_annotations"],
            "duration_s": round(time.time() - started, 2),
        }
        db.execute(
            "UPDATE training_run SET state='done', gate_passed=?, metrics_json=?, "
            "finished_at=? WHERE id=?",
            (int(passed), json.dumps(metrics, ensure_ascii=False), db.now(), run_id),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("训练任务失败 run=%s", run_id)
        db.execute(
            "UPDATE training_run SET state='failed', error=?, finished_at=? WHERE id=?",
            (str(exc), db.now(), run_id),
        )
    return get_run(run_id) or {}


def training_state(project_id: str, cfg=None) -> dict[str, Any]:
    """前端模型卡片用：可训练计数、开关、最近训练结果。"""
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    settings = training_settings(cfg)
    counts = td.labeled_image_counts(project_id)
    classes = []
    for cls in repo.list_classes(project_id):
        name = cls["name"]
        n = int(counts.get(name, 0))
        latest = latest_run(project_id, name)
        active = _active_run(project_id, name)
        if active is not None:
            status = "training" if active["state"] == "running" else "queued"
            reason = ""
        elif n < int(settings["min_images"]):
            status = "not_ready"
            reason = f"已标注 {n}/{int(settings['min_images'])} 张"
        else:
            status = "ready"
            reason = "达到自动训练门槛" if auto_train_allowed(project_id, cfg) else "auto_train 未开启，可手动触发"
        classes.append({
            "class_name": name, "eligible_images": n,
            "min_images": int(settings["min_images"]),
            "status": status, "reason": reason,
            "active_run": active, "latest_run": latest,
        })
    return {
        "project_id": project_id,
        "enabled": bool(settings["enabled"]),
        "auto_train": {
            "global_enabled": global_auto_train_enabled(cfg),
            "project_enabled": project_auto_train_enabled(project_id),
        },
        "global_auto_route": router_mod.global_auto_route_enabled(cfg),
        "classes": classes,
        "latest_run": latest_run(project_id),
    }
