#!/usr/bin/env python
"""阶段 4 修正集成冒烟：合成 3 类导入 COCO -> 统一导入 -> 多类训练 runner ->
safetensors 注册 -> 真实按类 probe 闸门。

在 drop 环境执行：
  /home/ddc/miniconda3/envs/drop/bin/python scripts/exp_model_memory_training_smoke.py
产出 data/experiments/model_memory_training/smoke_report.json。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "backend", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import yaml  # noqa: E402

RUN_ROOT = ROOT / "data/experiments/model_memory_training"
TEMP = RUN_ROOT / "smoke_run"
REPORT = RUN_ROOT / "smoke_report.json"
PORT = 9211


def _pick_cuda() -> int:
    import torch

    best, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best, best_free = i, free
    return best


def _prepare_config(cuda_index: int) -> Path:
    if TEMP.exists():
        shutil.rmtree(TEMP)
    cfg_root = TEMP / "cfgroot"
    (cfg_root / "configs").mkdir(parents=True)
    raw = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    data = TEMP / "data"
    data.mkdir(parents=True)
    raw["paths"]["project_root"] = str(TEMP)
    raw["paths"]["data_root"] = str(data)
    raw["paths"]["allowed_roots"] = [str(TEMP)]
    raw["paths"]["hf_home"] = str(TEMP / "cache/hf")
    raw["paths"]["torch_home"] = str(TEMP / "cache/torch")
    raw["app"]["port"] = 8399
    raw["worker"]["devices"] = [str(cuda_index)]
    raw["worker"]["pull_enabled"] = False
    raw["worker"]["base_port"] = PORT
    raw["worker"]["internal_base"] = f"http://127.0.0.1:{PORT}"
    raw["model_memory"]["registry_root"] = str(TEMP / "registry")
    raw["model_memory"]["auto_route"] = True
    raw["model_memory"]["auto_train"] = False
    tr = raw["model_memory"]["training"]
    tr["work_root"] = str(TEMP / "work")
    tr["epochs"] = 1
    tr["warmup"] = 1
    tr["cooldown_steps"] = 1
    tr["timescale"] = 10
    tr["device"] = f"cuda:{cuda_index}"
    tr["min_manual_images"] = 10
    tr["min_val_images"] = 3
    tr["min_gate_images"] = 3
    tr["min_class_val_boxes"] = 1
    tr["min_class_gate_boxes"] = 1
    tr["cooldown_seconds"] = 10
    (cfg_root / "configs/default.yaml").write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg_root


def _make_synthetic_dataset(temp: Path) -> tuple[Path, Path]:
    import numpy as np
    from PIL import Image, ImageDraw

    ds = temp / "synth_dataset"
    img_dir = ds / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = ds / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    classes = [("rectangle", "rectangle"), ("circle", "circle"), ("triangle", "triangle")]
    coco = {
        "images": [], "annotations": [],
        "categories": [
            {"id": i + 1, "name": prompt, "class_name": name}
            for i, (name, prompt) in enumerate(classes)
        ],
    }
    img_id = 1
    ann_id = 1
    for cls_idx, (cname, _prompt) in enumerate(classes):
        for split, n in (("train", 6), ("val", 2), ("test", 2)):
            for i in range(n):
                name = f"{cname}_{split}_{i}.png"
                arr = rng.integers(20, 70, size=(128, 128, 3), dtype=np.uint8)
                img = Image.fromarray(arr)
                d = ImageDraw.Draw(img)
                x1 = int(rng.integers(10, 45)); y1 = int(rng.integers(10, 45))
                x2 = min(126, x1 + int(rng.integers(40, 55)))
                y2 = min(126, y1 + int(rng.integers(40, 55)))
                if cls_idx == 0:
                    d.rectangle([x1, y1, x2, y2], fill=(245, 245, 245))
                elif cls_idx == 1:
                    d.ellipse([x1, y1, x2, y2], fill=(230, 40, 40))
                else:
                    d.polygon([(x1, y2), ((x1 + x2) // 2, y1), (x2, y2)],
                              fill=(40, 80, 230))
                img.save(img_dir / name)
                coco["images"].append({
                    "id": img_id, "file_name": f"images/{name}",
                    "width": 128, "height": 128, "split": split,
                })
                coco["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": cls_idx + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0,
                    "segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]],
                })
                img_id += 1
                ann_id += 1
    coco_path = ann_dir / "instances_synth.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    return ds, coco_path


def _start_worker(cfg_root: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["ANNOTATE_AG_CONFIG_ROOT"] = str(cfg_root)
    env["PYTHONPATH"] = f"{ROOT / 'backend'}:{ROOT}"
    log = open(RUN_ROOT / "smoke_worker.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "worker.server", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    import httpx

    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"worker 提前退出，见 {RUN_ROOT / 'smoke_worker.log'}")
        try:
            r = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2.0)
            if r.status_code == 200:
                return proc
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("worker 启动超时")


def main() -> int:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    report: dict = {"started_at": time.time()}
    worker = None
    try:
        cuda = _pick_cuda()
        report["cuda_index"] = cuda
        cfg_root = _prepare_config(cuda)
        ds, _coco_path = _make_synthetic_dataset(TEMP)
        project_root = TEMP / "project_images"
        project_root.mkdir(parents=True, exist_ok=True)
        os.environ["ANNOTATE_AG_CONFIG_ROOT"] = str(cfg_root)
        from annotate_ag import db
        from annotate_ag.config import get_config
        from annotate_ag.services import dataset_import, model_registry as mr
        from annotate_ag.services import model_training as mt
        from annotate_ag.services import repository as repo
        from annotate_ag.services import training_data as td

        cfg = get_config()
        db.init_db()
        mr.ensure_base(cfg)
        project = repo.create_project("smoke_multiclass", str(project_root))
        classes = [("rectangle", "rectangle"), ("circle", "circle"),
                   ("triangle", "triangle")]
        class_ids = {}
        for cname, name_en in classes:
            c = repo.add_class(project["id"], name=cname, name_en=name_en)
            class_ids[cname] = int(c["id"])
        mr.ensure_default_binding(project["id"], cfg)

        pre = dataset_import.preview(project["id"], ds)
        report["import_preview"] = {
            "mode": pre["mode"], "dataset": pre["dataset"],
            "annotations": pre["annotations"],
            "classes": [r["key"] for r in pre.get("classes", [])],
        }
        res = dataset_import.run(
            project["id"], ds,
            class_map={f"coco:{i + 1}": {"class_id": class_ids[c[0]]}
                       for i, c in enumerate(classes)},
            name="smoke unified import",
        )
        imp_stats = (res.get("import") or {}).get("stats") or {}
        report["import_run"] = {
            "mode": res["mode"], "new_images": res["new_images"],
            "annotations": imp_stats.get("annotations"),
            "splits": imp_stats.get("splits"),
        }
        sel = td.select_project_dataset(project["id"], min_gate=3, min_val=3)
        report["selection"] = {
            "classes": [c["name"] for c in sel["classes"]],
            "prompt_map": sel["prompts"],
            "counts": sel["counts"], "positive_counts": sel["positive_counts"],
            "class_counts": sel["class_counts"],
            "fingerprint": sel["data_fingerprint"],
            "excluded_auto_images": sel["excluded_auto_images"],
        }
        req = mt.request_run(project["id"], trigger="manual", cfg=cfg)
        report["request"] = {"created": req["created"], "reason": req["reason"],
                             "run_id": (req.get("run") or {}).get("id")}
        if not req["created"]:
            raise RuntimeError(f"训练任务创建失败: {req.get('reason')}")
        run_id = req["run"]["id"]

        worker = _start_worker(cfg_root)
        env = os.environ.copy()
        env["ANNOTATE_AG_CONFIG_ROOT"] = str(cfg_root)
        env["PYTHONPATH"] = f"{ROOT / 'backend'}:{ROOT}"
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/model_training_runner.py"), "--once"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=1800,
        )
        report["runner"] = {"returncode": proc.returncode,
                            "elapsed_s": round(time.time() - t0, 1),
                            "stdout_tail": proc.stdout[-1500:],
                            "stderr_tail": proc.stderr[-2500:]}
        run = mt.get_run(run_id)
        metrics = run.get("metrics_json") or {}
        gate = metrics.get("gate") or {}
        report["training_run"] = {
            "state": run["state"], "gate_passed": run["gate_passed"],
            "model_id": run["model_id"], "error": run["error"],
            "classes": run.get("classes_json"),
            "gate": {
                "passed_classes": gate.get("passed_classes"),
                "macro_ap50": gate.get("macro_ap50"),
                "macro_delta_ap50": gate.get("macro_delta_ap50"),
                "classes": {
                    k: {kk: v.get(kk) for kk in
                        ("decision", "threshold", "delta_ap50", "delta_f1",
                         "gate_boxes", "val_boxes", "reason")}
                    for k, v in (gate.get("classes") or {}).items()
                },
            },
            "binding": metrics.get("binding"),
        }
        if run["state"] == "done":
            manifest = mr.load_manifest(mr.registry_root_from_config(cfg), run["model_id"])
            delta = mr.registry_root_from_config(cfg) / manifest["delta_path"]
            report["artifact"] = {
                "model_id": manifest["model_id"], "status": manifest["status"],
                "scope": manifest["scope"], "delta_path": str(delta),
                "delta_exists": delta.exists(),
                "delta_bytes": delta.stat().st_size if delta.exists() else 0,
                "is_safetensors": delta.suffix == ".safetensors",
                "classes": manifest["classes"],
                "prompt_map": manifest["prompt_map"],
                "thresholds": manifest["calibrated_thresholds"],
                "class_gate": {
                    k: v.get("decision")
                    for k, v in (manifest.get("metrics", {}).get("class_gate") or {}).items()
                },
            }
            report["bindings"] = [
                mr.get_binding(project["id"], c)
                for c in ("rectangle", "circle", "triangle")
            ]
            report["bindings_for_task"] = mr.bindings_for_task(
                project["id"], ["rectangle", "circle", "triangle"])
            evs = db.query_all(
                "SELECT class_name, passed FROM model_eval_run WHERE model_id=?",
                (run["model_id"],))
            report["eval_runs"] = [dict(e) for e in evs]
        report["ok"] = bool(
            run["state"] == "done"
            and report.get("artifact", {}).get("delta_exists")
            and report["import_run"]["new_images"] == 30
            and report["import_run"]["annotations"] == 30
            and len(report.get("selection", {}).get("classes", [])) == 3
        )
    except Exception as exc:  # noqa: BLE001
        report["ok"] = False
        report["error"] = repr(exc)
    finally:
        if worker is not None:
            worker.terminate()
            try:
                worker.wait(timeout=15)
            except Exception:
                worker.kill()
        report["finished_at"] = time.time()
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                          encoding="utf-8")
    print(json.dumps({k: report.get(k) for k in
                      ("ok", "error", "import_preview", "import_run", "selection",
                       "training_run", "artifact", "bindings")},
                     ensure_ascii=False, indent=2, default=str))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
