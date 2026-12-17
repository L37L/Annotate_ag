#!/usr/bin/env python
"""阶段 2 离线路由实验：在阶段 0 套件上验证影子路由方法。

用 oracle 矩阵当真值，比较 类别过滤 / 类别+embedding / 类别+probe /
类别+embedding+probe 的有害采用率、regret、可获益召回与回退正确率。
embedding 调视觉服务并缓存；probe 直接抽样已保存 predictions，不跑 GPU。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import httpx  # noqa: E402

from model_memory_validation import core as s0  # noqa: E402

BASE = ROOT / "data/experiments/model_memory_validation"
OUT = ROOT / "data/experiments/model_memory_router"
VISION = "http://127.0.0.1:9102"
MODELS = ["M1-visible-person", "M2-infrared-person", "M3-other-domain-person",
          "M4a-bad-small", "M4b-bad-noise"]
BASE_ID = "M0-base"
COMPETING = [
    "nighttime infrared thermal camera image with pedestrians",
    "daytime urban street driving scene with cars bicycles and pedestrians",
    "a view of water surface",
    "boats and buoys floating on the water",
]
KS = (10, 30, 50)
GAIN = 0.02
HARM = 0.02


def _models_meta() -> dict[str, dict[str, Any]]:
    out = {}
    for mid in MODELS:
        m = s0.read_json(BASE / "zoo/models" / mid / "manifest.json")
        tags = " ".join(m.get("domain_tags") or [])
        classes = " ".join(m.get("classes") or [])
        out[mid] = {
            "classes": [str(c).lower() for c in m.get("classes") or []],
            "text": f"{tags} scene with {classes}".strip(),
        }
    return out


def _projects() -> dict[str, dict[str, Any]]:
    return {p.parent.name: s0.read_json(p)
            for p in sorted((BASE / "projects").glob("*/manifest.json"))}


def embed() -> dict[str, Any]:
    path = OUT / "embeddings.json"
    if path.exists():
        return s0.read_json(path)
    meta = _models_meta()
    projects = _projects()
    result: dict[str, Any] = {}
    texts = [meta[m]["text"] for m in MODELS] + COMPETING
    client = httpx.Client(timeout=180.0)
    t0 = time.time()
    for pi, (pid, proj) in enumerate(sorted(projects.items())):
        imgs = s0.stratified_sample(proj["images"], 32, f"router-embed:{pid}")
        paths = [im["image_path"] for im in imgs]
        margins: dict[str, list[float]] = {m: [] for m in MODELS}
        top1: dict[str, int] = {m: 0 for m in MODELS}
        for i in range(0, len(paths), 16):
            chunk = paths[i:i + 16]
            r = client.post(f"{VISION}/score_batch", json={
                "items": [{"image_path": p, "texts": texts} for p in chunk],
            })
            r.raise_for_status()
            data = r.json()
            for res in data.get("results", []):
                by = {s["text"]: float(s["score"]) for s in res.get("scores", [])}
                other = max(by.get(t, -1.0) for t in COMPETING)
                for m in MODELS:
                    ms = by.get(meta[m]["text"], -1.0)
                    margins[m].append(ms - other)
                    if ms >= other:
                        top1[m] += 1
        result[pid] = {
            m: {
                "margin": round(float(np.mean(margins[m])), 4) if margins[m] else 0.0,
                "top1_rate": round(top1[m] / max(1, len(paths)), 4),
                "n": len(paths),
            } for m in MODELS
        }
        print(f"[embed] {pi + 1}/{len(projects)} {pid} {time.time() - t0:.0f}s", flush=True)
    s0.write_json(path, {"models": meta, "projects": result, "texts": texts})
    return s0.read_json(path)


def _probe_metrics(project_id: str, model_id: str, k: int, trial: int,
                   cache: dict) -> dict[str, float] | None:
    key = (project_id, model_id, k, trial)
    if key in cache:
        return cache[key]
    proj = s0.read_json(BASE / "projects" / project_id / "manifest.json")
    imgs = proj["images"]
    if len(imgs) == 0:
        return None
    kk = min(k, len(imgs))
    rng = random.Random(f"{s0.SEED}:probe:{project_id}:{k}:{trial}")
    idx = sorted(rng.sample(range(len(imgs)), kk))
    payload = s0.read_json(BASE / "oracle/predictions" / model_id / f"{project_id}.json")
    preds, gt = {}, {}
    for j, ii in enumerate(idx):
        im = imgs[ii]
        gt[j] = np.asarray(im["gt"], dtype=np.float32).reshape(-1, 4)
        preds[j] = [(np.asarray(r["box"], dtype=np.float32), float(r["score"]))
                    for r in payload["predictions"].get(im["name"], [])]
    m = s0.metrics_summary(preds, gt)
    out = {"ap50": float(m["ap50"]), "best_f1": float(m["best_f1"]),
           "best_threshold": float(m["best_threshold"])}
    cache[key] = out
    return out


def _probe_pass(project_id: str, model_id: str, k: int, trial: int, cache) -> dict[str, Any]:
    b = _probe_metrics(project_id, BASE_ID, k, trial, cache)
    c = _probe_metrics(project_id, model_id, k, trial, cache)
    if b is None or c is None:
        return {"pass": False, "reason": "no labels"}
    dap = c["ap50"] - b["ap50"]
    df1 = c["best_f1"] - b["best_f1"]
    passed = (dap >= GAIN or df1 >= GAIN) and df1 >= -0.01
    return {"pass": bool(passed), "dap": round(dap, 4), "df1": round(df1, 4),
            "ap50": c["ap50"], "f1": c["best_f1"]}


def analyze() -> dict[str, Any]:
    emb = embed()
    projects = _projects()
    meta = _models_meta()
    split = s0.read_json(BASE / "splits/router_split.json")
    oracle = {}
    for mid in [BASE_ID, *MODELS]:
        for pid in projects:
            f = BASE / "oracle/metrics" / mid / f"{pid}.json"
            if f.exists():
                oracle[(pid, mid)] = s0.read_json(f)
    cache: dict = {}

    def evaluate(project_id: str, method: str, cfg: dict) -> dict[str, Any]:
        proj = projects[project_id]
        vocab = proj.get("class_vocabulary") or {}
        terms = {str(proj.get("class_name", "")).lower()}
        terms.add(str(vocab.get("name", "")).lower())
        terms.add(str(vocab.get("name_en", "")).lower())
        terms.update(str(x).lower() for x in (vocab.get("synonyms") or []))
        terms.discard("")
        class_ok = [m for m in MODELS if terms & set(meta[m]["classes"])]
        if not class_ok:
            return {"chosen": BASE_ID, "reason": "no_class_candidate"}
        if method == "class_only":
            return {"chosen": class_ok[0], "reason": "first_class_candidate"}
        margins = emb["projects"].get(project_id, {})
        if method in ("embedding", "embedding_probe"):
            ranked = sorted(class_ok, key=lambda m: -float(margins.get(m, {}).get("margin", -9)))
            sem = [m for m in ranked
                   if float(margins.get(m, {}).get("margin", -9)) > cfg["margin_min"]
                   and float(margins.get(m, {}).get("top1_rate", 0)) >= cfg["top1_min"]]
            if not sem:
                return {"chosen": BASE_ID, "reason": "semantic_reject"}
            if method == "embedding":
                return {"chosen": sem[0], "reason": "embedding_top1"}
            cands = sem
        else:
            cands = class_ok
        k = cfg["probe_k"]
        passed = []
        for m in cands:
            p = _probe_pass(project_id, m, k, 0, cache)
            if p["pass"]:
                passed.append((m, p))
        if not passed:
            return {"chosen": BASE_ID, "reason": "probe_reject"}
        passed.sort(key=lambda x: -(x[1]["dap"] + x[1]["df1"]))
        return {"chosen": passed[0][0], "reason": "probe_pass", "probe": passed[0][1]}

    def summarize(method: str, cfg: dict, pids: list[str]) -> dict[str, Any]:
        harmful = adopted = beneficial = fallback_correct = n_nonpositive = 0
        regrets, rows = [], []
        for pid in pids:
            base = oracle.get((pid, BASE_ID))
            if not base:
                continue
            best_avail = [oracle[(pid, m)]["ap50"] for m in MODELS if (pid, m) in oracle]
            oracle_best = max([base["ap50"], *best_avail]) if best_avail else base["ap50"]
            d = evaluate(pid, method, cfg)
            chosen = d["chosen"]
            choice = oracle.get((pid, chosen), base)
            gain = choice["ap50"] - base["ap50"]
            if chosen != BASE_ID:
                adopted += 1
                if gain < -HARM:
                    harmful += 1
                if gain >= GAIN:
                    beneficial += 1
            positive = any((oracle[(pid, m)]["ap50"] - base["ap50"]) >= GAIN
                           for m in MODELS if (pid, m) in oracle)
            if not positive:
                n_nonpositive += 1
                if chosen == BASE_ID or gain >= -HARM:
                    fallback_correct += 1
            regrets.append(oracle_best - choice["ap50"])
            rows.append({"project": pid, "chosen": chosen, "reason": d["reason"],
                         "gain_ap50": round(gain, 4), "oracle_best": round(oracle_best, 4)})
        n = len(rows)
        return {
            "n_projects": n,
            "adopted": adopted,
            "harmful_adoptions": harmful,
            "harmful_rate": round(harmful / n, 4) if n else 0.0,
            "beneficial_adoptions": beneficial,
            "n_nonpositive_projects": n_nonpositive,
            "fallback_correct_rate": round(fallback_correct / n_nonpositive, 4) if n_nonpositive else 1.0,
            "regret_median": round(float(np.median(regrets)), 4) if regrets else 0.0,
            "regret_p90": round(float(np.percentile(regrets, 90)), 4) if regrets else 0.0,
            "rows": rows,
        }

    default_cfg = {"margin_min": 0.0, "top1_min": 0.5, "probe_k": 30}
    methods = ["class_only", "embedding", "probe", "embedding_probe"]
    report: dict[str, Any] = {
        "seed": s0.SEED,
        "truth": "stage0 oracle full-project AP50/F1",
        "thresholds": {"gain": GAIN, "harm": HARM},
        "default_cfg": default_cfg,
        "results": {},
        "probe_k_curve": {},
    }
    for m in methods:
        report["results"][m] = {
            "dev": summarize(m, default_cfg, split["dev"]),
            "test": summarize(m, default_cfg, split["test"]),
        }
    for k in KS:
        cfg = {**default_cfg, "probe_k": k}
        report["probe_k_curve"][str(k)] = {
            "embedding_probe_dev": summarize("embedding_probe", cfg, split["dev"]),
            "embedding_probe_test": summarize("embedding_probe", cfg, split["test"]),
        }
    # dev 上简单调 margin/top1（优先有害=0，再最大化有益采用）
    best = None
    for margin_min in (-0.05, 0.0, 0.05):
        for top1_min in (0.3, 0.5, 0.7):
            cfg = {**default_cfg, "margin_min": margin_min, "top1_min": top1_min}
            dev = summarize("embedding_probe", cfg, split["dev"])
            score = (-dev["harmful_adoptions"], dev["beneficial_adoptions"],
                     dev["fallback_correct_rate"], -dev["regret_median"])
            if best is None or score > best[0]:
                best = (score, cfg, dev)
    report["dev_tuned_cfg"] = best[1]
    report["dev_tuned_test"] = summarize("embedding_probe", best[1], split["test"])
    s0.write_json(OUT / "router_report.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["embed", "analyze", "all"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "embed":
        embed()
    else:
        r = analyze()
        for m, x in r["results"].items():
            for sp in ("dev", "test"):
                v = x[sp]
                print(f"{m:18s} {sp:4s} n={v['n_projects']} harm={v['harmful_adoptions']}"
                      f" beneficial={v['beneficial_adoptions']}"
                      f" regret_med={v['regret_median']} fallback={v['fallback_correct_rate']}")


if __name__ == "__main__":
    main()
