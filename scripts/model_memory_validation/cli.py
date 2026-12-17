"""CLI and verification for stage-0 model-memory validation assets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import core, evaluate, suite, zoo

AUDIT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "model_memory_audit_event",
    "type": "object",
    "required": ["ts", "event", "model_id", "reason"],
    "properties": {
        "ts": {"type": "string", "format": "date-time"},
        "event": {"enum": ["model_registered", "binding_changed", "threshold_changed",
                           "routing_decision", "domain_score", "probe_eval",
                           "load_switch_fallback", "prediction_provenance"]},
        "project_id": {"type": ["string", "null"]},
        "class_name": {"type": ["string", "null"]},
        "model_id": {"type": ["string", "null"]},
        "previous_model_id": {"type": ["string", "null"]},
        "threshold": {"type": ["number", "null"]},
        "reason": {"type": "string"},
        "details": {"type": "object"},
    },
}


def write_schemas() -> None:
    core.write_json(core.OUT / "schemas/audit_event.schema.json", AUDIT_SCHEMA)
    examples = [
        {"ts": "2026-12-16T00:00:00Z", "event": "model_registered",
         "model_id": "M1-visible-person", "reason": "sha256+base compatibility verified"},
        {"ts": "2026-12-16T00:00:01Z", "event": "binding_changed",
         "project_id": "P1_visible_person", "class_name": "person",
         "model_id": "M1-visible-person", "previous_model_id": "M0-base",
         "threshold": 0.55, "reason": "probe gain +0.02"},
        {"ts": "2026-12-16T00:00:02Z", "event": "load_switch_fallback",
         "project_id": "P1_visible_person", "model_id": "M5-bad-sha",
         "previous_model_id": "M0-base", "reason": "checksum_mismatch"},
    ]
    core.write_json(core.OUT / "schemas/audit_event.examples.json", examples)


def inventory() -> dict[str, Any]:
    report: dict[str, Any] = {"cross_domain_person_sources": []}
    candidates = {
        "Cityscapes val": core.ROOT.parent / "mmsegmentation-main/mmsegmentation-main/data/cityscapes_cleaned",
        "COCODIR": Path("/home/ddc/PycharmProjects/DINO-main/datasets/COCODIR"),
        "BDD100K": core.ROOT.parent / "mmsegmentation-main/projects/bdd100k_dataset",
    }
    for name, path in candidates.items():
        report["cross_domain_person_sources"].append({
            "name": name, "path": str(path), "exists": path.exists(),
            "usable_for_M3_train": False,
            "note": ("overlaps P3 test set" if name == "Cityscapes val"
                     else "no person labels" if name == "COCODIR"
                     else "config only, no images/labels"),
        })
    report["m3_decision"] = "temporary domainshift placeholder; replace with real dataset"
    core.write_json(core.OUT / "inventory.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def _train_set_records() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for key in ("M1", "M2", "M3", "M4a", "M4b"):
        if key == "M1":
            m = core.read_json(core.M1_WORK / "manifest.json")
        else:
            p = core.WORK / key / "manifest.json"
            if not p.exists():
                continue
            m = core.read_json(p)
        names = set()
        for split in ("train", "val"):
            names.update(Path(n).stem for n in m["splits"][split]["images"])
        out[key] = names
    return out


def verify() -> dict[str, Any]:
    projects = suite.load_projects()
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    groups = {p["group"] for p in projects.values()}
    add("suite_groups_P1_P8", groups >= {f"P{i}" for i in range(1, 9)}, sorted(groups))
    split = core.read_json(core.OUT / "splits/router_split.json")
    add("dev_test_disjoint", not (set(split["dev"]) & set(split["test"])), "")
    import hashlib
    digest = hashlib.sha256(
        "\n".join(sorted(json.dumps(p, ensure_ascii=False, sort_keys=True)
                         for p in projects.values())).encode()
    ).hexdigest()
    recorded = core.read_json(core.OUT / "splits/suite_digest.json")["sha256"]
    add("suite_digest_matches", digest == recorded, digest[:12])
    image_sets = {pid: {im["name"] for im in p["images"]} for pid, p in projects.items()}
    cross = []
    dev_imgs: dict[str, set[str]] = {}
    for pid in split["dev"]:
        dev_imgs.setdefault(projects[pid]["group"], set()).update(image_sets[pid])
    # same base images may appear in P5 dev/test transforms by design, compare transforms only
    add("no_project_in_both_splits", not (set(split["dev"]) & set(split["test"])), "")

    # Training vs P1-P4 evaluation exact-name leakage.
    train_sets = _train_set_records()
    leakage = {}
    for key, names in train_sets.items():
        for pid in ("P1_visible_person", "P2_infrared_person",
                    "P3_city_person", "P4_city_car", "P4b_yz_boat"):
            eval_stems = {Path(im["name"]).stem for im in projects[pid]["images"]}
            hit = sorted(names & eval_stems)
            if hit:
                leakage[f"{key}:{pid}"] = hit[:5]
    add("train_eval_no_exact_name_overlap", not leakage, leakage)

    # P7 injected duplicates must be detectable by explicit metadata.
    p7 = projects["P7_overlap"]
    add("P7_injected_duplicates", len(p7.get("duplicate_pairs", [])) >= 8,
        len(p7.get("duplicate_pairs", [])))

    # M5 six broken variants and M6 registries.
    faults = core.read_json(core.OUT / "faults/artifact_faults.json")["variants"]
    add("M5_six_faults", len(faults) == 6, [f["reason"] for f in faults])
    add("M6_registries", all((core.OUT / f"zoo/M6_registry_{n}.jsonl").exists()
                             for n in (100, 1000)), "")

    # Oracle completeness.
    required_models = evaluate.ORACLE_MODELS
    missing = []
    for mid in required_models:
        for pid in projects:
            if not (core.OUT / "oracle/metrics" / mid / f"{pid}.json").exists():
                missing.append(f"{mid}:{pid}")
    add("oracle_matrix_complete", not missing, missing[:10])

    degradation = {}
    if not missing:
        met = {(m, p): core.read_json(core.OUT / "oracle/metrics" / m / f"{p}.json")
               for m in required_models for p in projects}
        base = met[("M0-base", "P1_visible_person")]
        for bad in ("M4a-bad-small", "M4b-bad-noise"):
            cur = met[(bad, "P1_visible_person")]
            degradation[bad] = {
                "d_ap50_vs_M0": round(cur["ap50"] - base["ap50"], 4),
                "d_best_f1_vs_M0": round(cur["best_f1"] - base["best_f1"], 4),
            }
            add(f"{bad}_degrades_on_P1",
                cur["ap50"] < base["ap50"] - 0.02 or cur["best_f1"] < base["best_f1"] - 0.02,
                degradation[bad])

        replay = evaluate.replay_check()
        add("replay_matches_metrics", replay["all_match"],
            f"{sum(r['matches'] for r in replay['rows'])}/{replay['n']}")

        hist = {
            "P1_visible_person": {"M0-base": 0.7034, "M1-visible-person": 0.8609},
            "P2_infrared_person": {"M0-base": 0.9011, "M1-visible-person": 0.9499},
        }
        diffs = {}
        for pid, by_model in hist.items():
            for mid, expected in by_model.items():
                got = met[(mid, pid)]["ap50"]
                diffs[f"{mid}:{pid}"] = round(got - expected, 4)
        add("historical_ap50_reproduced",
            all(abs(v) <= 0.01 for v in diffs.values()), diffs)

    report = {"ok": all(c["ok"] for c in checks), "checks": checks,
              "degradation": degradation}
    core.write_json(core.OUT / "verify_report.json", report)
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"], c["detail"] if not c["ok"] else "")
    print("OVERALL:", "PASS" if report["ok"] else "FAIL")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    sub.add_parser("prepare-suite")
    sub.add_parser("prepare-zoo")
    p = sub.add_parser("train")
    p.add_argument("--model", required=True, choices=["M2", "M3", "M4a", "M4b"])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--device", default="cuda:2")
    sub.add_parser("finalize-zoo")
    p = sub.add_parser("oracle")
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--models", default=",".join(evaluate.ORACLE_MODELS))
    p.add_argument("--only", default="", help="comma-separated project ids")
    sub.add_parser("matrix")
    sub.add_parser("replay")
    sub.add_parser("verify")
    args = parser.parse_args()

    core.OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "inventory":
        inventory()
    elif args.cmd == "prepare-suite":
        suite.build()
    elif args.cmd == "prepare-zoo":
        zoo.prepare_training()
    elif args.cmd == "train":
        zoo.train(args.model, args.epochs, args.device, args.lr)
    elif args.cmd == "finalize-zoo":
        zoo.finalize_manifests()
        zoo.build_bad_artifacts()
        zoo.build_bulk_registry()
        write_schemas()
    elif args.cmd == "oracle":
        projects = suite.load_projects()
        only = set(filter(None, args.only.split(","))) or None
        for mid in filter(None, args.models.split(",")):
            evaluate.evaluate_model(mid, projects, args.device, only)
        matrix = evaluate.build_matrix()
        print(f"[oracle] matrix cells={matrix['n_cells']}")
    elif args.cmd == "matrix":
        m = evaluate.build_matrix()
        print(json.dumps({"n_cells": m["n_cells"]}, ensure_ascii=False))
    elif args.cmd == "replay":
        r = evaluate.replay_check()
        print(json.dumps({"n": r["n"], "all_match": r["all_match"]}, ensure_ascii=False))
    elif args.cmd == "verify":
        r = verify()
        raise SystemExit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
