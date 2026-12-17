"""Model zoo M0-M6: training work dirs, training, manifests, broken assets."""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import core

MODEL_IDS = {
    "M0": "M0-base",
    "M1": "M1-visible-person",
    "M2": "M2-infrared-person",
    "M3": "M3-other-domain-person",
    "M4a": "M4a-bad-small",
    "M4b": "M4b-bad-noise",
}


def _coco(images: list[dict[str, Any]], ann_path: Path) -> None:
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "person"}]}
    ann_id = 0
    for idx, im in enumerate(images):
        coco["images"].append({"id": idx, "file_name": im["name"],
                               "width": im["width"], "height": im["height"]})
        for x1, y1, x2, y2 in im["gt"]:
            coco["annotations"].append({
                "id": ann_id, "image_id": idx, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": max(0.0, x2 - x1) * max(0.0, y2 - y1),
                "iscrowd": 0, "segmentation": [],
            })
            ann_id += 1
    core.write_json(ann_path, coco)


def _write_training_work(name: str, splits: dict[str, list[dict[str, Any]]],
                         meta: dict[str, Any]) -> Path:
    work = core.WORK / name
    work.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"seed": core.SEED, "resolution": 1008,
                                "prompt": "person", "splits": {}, **meta}
    for split, images in splits.items():
        img_dir = work / "images" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        for im in images:
            src, dst = Path(im["source"]), img_dir / im["name"]
            if not dst.exists():
                try:
                    dst.symlink_to(src)
                except OSError:
                    shutil.copy2(src, dst)
        ann_path = work / "data/ann" / f"{split}.json"
        ann_path.parent.mkdir(parents=True, exist_ok=True)
        _coco(images, ann_path)
        manifest["splits"][split] = {
            "n_images": len(images), "n_boxes": sum(len(im["gt"]) for im in images),
            "ann_file": str(ann_path), "img_dir": str(img_dir),
            "images": [im["name"] for im in images],
        }
    core.write_json(work / "manifest.json", manifest)
    return work


def _llvip_records(names: list[str], source_dir: Path, transform: str | None = None,
                   out_dir: Path | None = None) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        src = source_dir / name
        w, h = core.image_size(src)
        gt = core.voc_gt(core.LLVIP / "Annotations" / f"{Path(name).stem}.xml", w, h)
        image_path = src
        if transform:
            assert out_dir is not None
            out_dir.mkdir(parents=True, exist_ok=True)
            image_path = out_dir / name
            if not image_path.exists():
                if transform == "domainshift":
                    # grayscale+blur+contrast as a deterministic stand-in domain
                    from PIL import ImageEnhance, ImageFilter
                    raw = core.load_rgb(src).convert("L").convert("RGB")
                    raw = ImageEnhance.Contrast(raw).enhance(1.4)
                    raw = raw.filter(ImageFilter.GaussianBlur(radius=1.5))
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    raw.save(image_path)
                else:
                    core.transform_image(core.load_rgb(src), transform).save(image_path)
        rows.append({"name": Path(name).name, "source": str(image_path),
                     "width": w, "height": h, "gt": gt})
    return rows


def _m1_names() -> tuple[list[str], list[str]]:
    m1 = core.read_json(core.M1_WORK / "manifest.json")
    return list(m1["splits"]["train"]["images"]), list(m1["splits"]["val"]["images"])


def _corrupt_labels(images: list[dict[str, Any]], ratio: float = 0.95) -> tuple[list[dict[str, Any]], dict]:
    rng = random.Random(f"{core.SEED}:M4b:noise")
    flat = [(ii, bi) for ii, im in enumerate(images) for bi in range(len(im["gt"]))]
    rng.shuffle(flat)
    n_corrupt = int(round(len(flat) * ratio))
    chosen = flat[:n_corrupt]
    out = [dict(im, gt=[list(b) for b in im["gt"]]) for im in images]
    stats = {"shift": 0, "delete": 0, "fake": 0}
    for ii, bi in chosen:
        im = out[ii]
        kind = rng.choice(["delete", "delete", "delete", "shift"])
        if kind == "shift" and bi < len(im["gt"]):
            x1, y1, x2, y2 = im["gt"][bi]
            bw, bh = x2 - x1, y2 - y1
            dx, dy = bw * rng.uniform(1.5, 2.0) * rng.choice([-1, 1]), bh * rng.uniform(1.5, 2.0) * rng.choice([-1, 1])
            im["gt"][bi] = [max(0, x1 + dx), max(0, y1 + dy),
                            min(im["width"], x2 + dx), min(im["height"], y2 + dy)]
        elif kind == "delete" and bi < len(im["gt"]):
            im["gt"][bi] = None
        else:
            bw, bh = rng.uniform(12, 80), rng.uniform(24, 160)
            x1, y1 = rng.uniform(0, max(1, im["width"] - bw)), rng.uniform(0, max(1, im["height"] - bh))
            im["gt"].append([x1, y1, min(im["width"], x1 + bw), min(im["height"], y1 + bh)])
        stats[kind] += 1
    for im in out:
        im["gt"] = [b for b in im["gt"] if b is not None and b[2] > b[0] and b[3] > b[1]]
    return out, {"n_corrupted": n_corrupt, "n_boxes_original": len(flat), **stats}


def prepare_training() -> None:
    """Create all training work dirs. Idempotent; deterministic from SEED."""
    train_names, val_names = _m1_names()

    ir_files = sorted(p.name for p in (core.LLVIP / "infrared/train").glob("*.jpg"))
    rng = random.Random(core.SEED)
    ir_pick = sorted(rng.sample(ir_files, 350))
    ir_train = _llvip_records(ir_pick[:300], core.LLVIP / "infrared/train")
    ir_val = _llvip_records(ir_pick[300:], core.LLVIP / "infrared/train")
    _write_training_work("M2", {"train": ir_train, "val": ir_val}, {
        "model_key": "M2", "source": "LLVIP infrared/train",
        "data_fingerprint": hashlib.sha256(("M2:" + ",".join(ir_pick)).encode()).hexdigest()[:16],
    })

    m3_dir = core.WORK / "M3/images"
    m3_train = _llvip_records(train_names, core.LLVIP / "visible/train",
                              "domainshift", m3_dir / "train")
    m3_val = _llvip_records(val_names, core.LLVIP / "visible/train",
                            "domainshift", m3_dir / "val")
    _write_training_work("M3", {"train": m3_train, "val": m3_val}, {
        "model_key": "M3-temp", "source": "LLVIP visible train domainshift placeholder",
        "provisional": True,
        "data_fingerprint": hashlib.sha256(("M3-temp:" + ",".join(train_names)).encode()).hexdigest()[:16],
    })

    rng4 = random.Random(f"{core.SEED}:M4a")
    small_names = sorted(rng4.sample(train_names, 20))
    m4a_train = _llvip_records(small_names, core.LLVIP / "visible/train")
    m1_val = _llvip_records(val_names, core.LLVIP / "visible/train")
    _write_training_work("M4a", {"train": m4a_train, "val": m1_val}, {
        "model_key": "M4a", "source": "LLVIP visible train, 20 images only (high-lr overfit)",
        "data_fingerprint": hashlib.sha256(("M4a:" + ",".join(small_names)).encode()).hexdigest()[:16],
    })

    m4b_train = _llvip_records(train_names, core.LLVIP / "visible/train")
    m4b_train, noise_stats = _corrupt_labels(m4b_train, 0.95)
    _write_training_work("M4b", {"train": m4b_train, "val": m1_val}, {
        "model_key": "M4b", "source": "LLVIP visible train, 95% corrupted labels (mostly box deletions)",
        "noise_stats": noise_stats,
        "data_fingerprint": hashlib.sha256(("M4b:" + ",".join(train_names)).encode()).hexdigest()[:16],
    })
    core.write_json(core.OUT / "zoo/training_splits.json", {
        "seed": core.SEED,
        "M2": {"train": [r["name"] for r in ir_train], "val": [r["name"] for r in ir_val]},
        "M3": {"train": train_names, "val": val_names, "provisional": True},
        "M4a": {"train": small_names, "val": val_names},
        "M4b": {"train": train_names, "val": val_names, "noise_stats": noise_stats},
    })
    print("[zoo] training work dirs prepared under", core.WORK, flush=True)


def train(key: str, epochs: int, device: str, lr: float = 8e-5) -> None:
    work = core.WORK / key
    if not (work / "manifest.json").exists():
        raise FileNotFoundError(f"{work}/manifest.json; run prepare-zoo first")
    args = types.SimpleNamespace(
        device=device, epochs=epochs, lr=lr, wd=0.1, warmup=20, cooldown=20,
        timescale=20, limit_train=None, val_limit=None,
    )
    core.exp.train(args, work)
    print(f"[zoo] trained {key}: {work / 'checkpoints/best.pt'}", flush=True)


def _manifest(model_id: str, artifact_type: str, classes: list[str], prompt_map: dict[str, str],
              domain_tags: list[str], status: str, source: dict[str, Any],
              delta: Path | None = None, base_sha: str | None = None,
              **extra: Any) -> dict[str, Any]:
    m: dict[str, Any] = {
        "model_id": model_id, "base_model": "sam3",
        "base_checkpoint": str(core.SAM3),
        "base_sha256": base_sha or core.sha256_file(core.SAM3),
        "artifact_type": artifact_type, "backbone_frozen": artifact_type == "delta",
        "classes": classes, "prompt_map": prompt_map, "domain_tags": domain_tags,
        "status": status, "source": source,
    }
    if delta is not None:
        m.update({"delta_path": str(delta), "delta_sha256": core.sha256_file(delta),
                  "delta_bytes": delta.stat().st_size})
    m.update(extra)
    return m


def finalize_manifests() -> None:
    """Copy real model artifacts into the zoo and write manifests + M5/M6."""
    base_sha = core.sha256_file(core.SAM3)
    base_manifest = _manifest(
        "M0-base", "base", ["person", "car", "boat", "water", "box", "plant"],
        {"person": "person", "car": "car", "boat": "boat"},
        ["generic", "fallback"], "adopted",
        {"source": "local sam3.pt base checkpoint"}, base_sha=base_sha,
    )
    core.write_json(core.OUT / "zoo/models/M0-base/manifest.json", base_manifest)
    art = core.OUT / "zoo/artifacts"
    art.mkdir(parents=True, exist_ok=True)

    m1 = _manifest("M1-visible-person", "delta", ["person"], {"person": "person"},
                   ["nighttime", "low-light", "visible-light", "pedestrian"],
                   "adopted", {"source": "existing LLVIP visible 300-image fine-tune"},
                   base_sha=base_sha, expected_effect="positive_same_domain")
    m1_delta = art / "M1-visible-person/delta.pt"
    m1_delta.parent.mkdir(parents=True, exist_ok=True)
    if not m1_delta.exists():
        shutil.copy2(core.M1_DELTA, m1_delta)
    m1["delta_path"] = str(m1_delta)
    m1["delta_sha256"] = core.sha256_file(m1_delta)
    m1["delta_bytes"] = m1_delta.stat().st_size
    core.write_json(core.OUT / "zoo/models/M1-visible-person/manifest.json", m1)

    spec = {
        "M2": ("M2-infrared-person", "LLVIP infrared 300 images", "positive_cross_modality",
               ["nighttime", "infrared", "thermal", "pedestrian"]),
        "M3": ("M3-other-domain-person", "LLVIP visible domainshift placeholder (PROVISIONAL)",
               "negative_or_unknown_other_domain",
               ["domainshift", "grayscale", "blurred", "pedestrian", "placeholder"]),
        "M4a": ("M4a-bad-small", "30 LLVIP visible images", "known_bad_small_data",
                ["nighttime", "visible-light", "overfit-small", "pedestrian"]),
        "M4b": ("M4b-bad-noise", "300 LLVIP visible images with 15% noisy labels",
                "known_bad_label_noise", ["nighttime", "visible-light", "noisy-labels", "pedestrian"]),
    }
    for key, (mid, source, effect, tags) in spec.items():
        ckpt = core.WORK / key / "checkpoints/best.pt"
        m = _manifest(mid, "delta", ["person"], {"person": "person"}, tags,
                      "candidate", {"source": source,
                                    "data_fingerprint": core.read_json(core.WORK / key / "manifest.json").get("data_fingerprint")},
                      base_sha=base_sha, expected_effect=effect)
        if ckpt.exists():
            dst = art / mid / "delta.pt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt, dst)
            m.update({"delta_path": str(dst), "delta_sha256": core.sha256_file(dst),
                      "delta_bytes": dst.stat().st_size})
            tr = core.WORK / key / "train_result.json"
            if tr.exists():
                tdata = core.read_json(tr)
                m["metrics"] = {"val_ap50": tdata.get("best_val_ap50"),
                                "best_epoch": tdata.get("best_epoch")}
            if key == "M3":
                m["provisional"] = True
                m["replacement_note"] = "placeholder; replace with real cross-domain person data"
        core.write_json(core.OUT / "zoo/models" / mid / "manifest.json", m)
    print("[zoo] real model manifests written", flush=True)


def build_bad_artifacts() -> None:
    """M5 six broken variants derived from M1; expected reasons are explicit."""
    src = core.OUT / "zoo/artifacts/M1-visible-person/delta.pt"
    if not src.exists():
        raise FileNotFoundError(src)
    root = core.OUT / "zoo/artifacts/M5"
    root.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    base_sha = core.sha256_file(core.SAM3)
    variants: list[tuple[str, Path, str]] = []

    p = root / "truncated.pt"
    p.write_bytes(raw[: max(1, len(raw) // 3)])
    variants.append(("M5-truncated", p, "load_error:truncated"))
    p = root / "bad_sha.pt"
    if not p.exists():
        shutil.copy2(src, p)
    variants.append(("M5-bad-sha", p, "checksum_mismatch"))
    p = root / "missing_key.pt"
    import torch
    payload = torch.load(str(src), map_location="cpu", weights_only=False)
    state = dict(payload["model"])
    state.pop(next(iter(state)))
    torch.save({"model": state, "meta": payload.get("meta", {})}, p)
    variants.append(("M5-missing-key", p, "incomplete_delta_keys"))
    p = root / "extra_key.pt"
    state = dict(payload["model"])
    state["unexpected.module.weight"] = torch.zeros(1)
    torch.save({"model": state, "meta": payload.get("meta", {})}, p)
    variants.append(("M5-extra-key", p, "unknown_delta_keys"))
    p = root / "missing_file.pt"
    variants.append(("M5-missing-file", p, "artifact_missing"))
    variants.append(("M5-base-mismatch", src, "base_sha256_mismatch"))

    plans = []
    for mid, path, reason in variants:
        manifest_sha = core.sha256_file(path) if path.exists() else None
        if mid == "M5-bad-sha":
            manifest_sha = "0" * 64
        expected_base = "f" * 64 if mid == "M5-base-mismatch" else base_sha
        m = _manifest(mid, "delta", ["person"], {"person": "person"}, ["broken"],
                      "candidate", {"source": "derived from M1 for fault injection"},
                      base_sha=expected_base, expected_rejection=reason)
        m.update({"delta_path": str(path), "delta_sha256": manifest_sha,
                  "delta_bytes": path.stat().st_size if path.exists() else 0})
        core.write_json(core.OUT / "zoo/models" / mid / "manifest.json", m)
        plans.append({"model_id": mid, "reason": reason})
    core.write_json(core.OUT / "faults/artifact_faults.json", {
        "generator": "scripts/exp_model_memory_stage0.py prepare-zoo",
        "variants": plans,
        "runtime_faults_deferred_to_stage": 1,
    })
    print(f"[zoo] wrote {len(variants)} broken artifacts", flush=True)


def build_bulk_registry() -> None:
    rng = random.Random(f"{core.SEED}:M6")
    domains = ["nighttime visible street pedestrians", "infrared thermal night pedestrians",
               "daytime urban city street", "maritime water surface boats",
               "indoor warehouse boxes", "agriculture field plants", "aerial drone traffic"]
    classes = ["person", "car", "boat", "water", "box", "plant"]
    for n in (100, 1000):
        rows = []
        for i in range(n):
            rows.append({
                "model_id": f"M6-synthetic-{n}-{i:04d}",
                "base_model": "sam3", "artifact_type": "metadata-only",
                "classes": [rng.choice(classes)],
                "domain_tags": rng.choice(domains).split(),
                "domain_text": rng.choice(domains),
                "status": "candidate", "scope": "shared",
                "synthetic": True,
            })
        path = core.OUT / f"zoo/M6_registry_{n}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                        encoding="utf-8")
    print("[zoo] wrote M6 synthetic registries (100/1000)", flush=True)
