"""Oracle evaluation and GPU-free replay for stage 0."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from . import core, suite

ORACLE_MODELS = ["M0-base", "M1-visible-person", "M2-infrared-person",
                 "M3-other-domain-person", "M4a-bad-small", "M4b-bad-noise"]


def _model_info(model_id: str) -> tuple[str | None, str]:
    if model_id == "M0-base":
        return None, "person"
    manifest = core.read_json(core.OUT / "zoo/models" / model_id / "manifest.json")
    delta = manifest.get("delta_path")
    return delta, manifest.get("prompt_map", {}).get("person", "person")


def evaluate_model(model_id: str, projects: dict[str, dict[str, Any]], device: str,
                   only: set[str] | None = None) -> None:
    torch = core.exp.torch_modules()
    torch.cuda.set_device(device)
    dev = torch.device(device)
    delta, _ = _model_info(model_id)
    t_load = time.time()
    model = core.exp.build_model(device=device, eval_mode=True, enable_segmentation=False)
    if delta:
        core.exp.load_delta(model, Path(delta))
    model.eval()
    transform = core.exp.make_eval_transform(torch)
    find_stage = core.exp.make_find_stage(device, torch)
    text_cache: dict[str, dict[str, Any]] = {}
    pred_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    pred_dir = core.OUT / "oracle/predictions" / model_id
    met_dir = core.OUT / "oracle/metrics" / model_id
    print(f"[oracle] {model_id} loaded in {time.time() - t_load:.1f}s", flush=True)
    for pid, proj in sorted(projects.items()):
        if only and pid not in only:
            continue
        pred_path = pred_dir / f"{pid}.json"
        met_path = met_dir / f"{pid}.json"
        if pred_path.exists() and met_path.exists():
            continue
        prompt = proj.get("prompt", "person")
        if prompt not in text_cache:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                text_cache[prompt] = {
                    k: v.detach()
                    for k, v in model.backbone.forward_text([prompt], device=dev).items()
                    if torch.is_tensor(v)
                }
        text_out = text_cache[prompt]
        preds: dict[int, list[tuple[np.ndarray, float]]] = {}
        t0 = time.time()
        for i, im in enumerate(proj["images"]):
            key = (im["image_path"], prompt)
            if key not in pred_cache:
                img = core.load_rgb(im["image_path"])
                pred_cache[key] = core.exp._predict_one(
                    model, transform, text_out, img, device, find_stage, torch
                )
            boxes, scores = pred_cache[key]
            preds[i] = [(boxes[j], float(scores[j])) for j in range(len(scores))]
        elapsed = time.time() - t0
        names = [im["name"] for im in proj["images"]]
        core.write_predictions(pred_path, model_id, pid, names, preds)
        payload = core.read_json(pred_path)
        pred_in, gt = core.predictions_to_summary_input(payload, proj["images"])
        m = core.metrics_summary(pred_in, gt)
        m.update({"model_id": model_id, "project_id": pid,
                  "split": proj.get("split"), "group": proj.get("group"),
                  "elapsed_s": round(elapsed, 2),
                  "ms_per_image": round(1000 * elapsed / max(1, len(names)), 1),
                  "protocol": payload["protocol"]})
        core.write_json(met_path, m)
        print(f"[oracle] {model_id} x {pid}: n={len(names)} AP50={m['ap50']} "
              f"bestF1={m['best_f1']}@{m['best_threshold']} {elapsed:.1f}s", flush=True)
    del model
    torch.cuda.empty_cache()


def build_matrix() -> dict[str, Any]:
    cells = []
    for met in sorted((core.OUT / "oracle/metrics").glob("*/*.json")):
        m = core.read_json(met)
        cells.append({k: m.get(k) for k in (
            "model_id", "project_id", "split", "group", "test_images", "gt_total",
            "ap50", "best_threshold", "best_f1", "default_f1", "elapsed_s",
            "ms_per_image", "protocol")})
    matrix = {"seed": core.SEED, "models": ORACLE_MODELS,
              "oracle_rule": "P1-P4 full; P5-P8 fixed seeded subsets in project manifests",
              "n_cells": len(cells), "cells": cells}
    core.write_json(core.OUT / "oracle/matrix.json", matrix)
    return matrix


def replay_cell(model_id: str, project_id: str) -> dict[str, Any]:
    proj = core.read_json(core.OUT / "projects" / project_id / "manifest.json")
    payload = core.read_json(core.OUT / "oracle/predictions" / model_id / f"{project_id}.json")
    pred_in, gt = core.predictions_to_summary_input(payload, proj["images"])
    return core.metrics_summary(pred_in, gt)


def replay_check() -> dict[str, Any]:
    rows = []
    for met in sorted((core.OUT / "oracle/metrics").glob("*/*.json")):
        m = core.read_json(met)
        re = replay_cell(m["model_id"], m["project_id"])
        ok = (abs(re["ap50"] - m["ap50"]) < 1e-9
              and abs(re["best_f1"] - m["best_f1"]) < 1e-9)
        rows.append({"model_id": m["model_id"], "project_id": m["project_id"],
                     "ap50": re["ap50"], "best_f1": re["best_f1"], "matches": ok})
    return {"n": len(rows), "all_match": all(r["matches"] for r in rows), "rows": rows}
