"""Shared helpers for stage-0 model-memory validation assets.

All metrics and inference reuse `scripts/exp_sam3_llvip_finetune.py`, so the
oracle matrix has the same bbox-only protocol as the experiments in
docs/ops/model_memory_weight_management.md.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
for _p in (SCRIPTS, ROOT / "backend"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_metrics as bm  # noqa: E402
import exp_sam3_llvip_finetune as exp  # noqa: E402

OUT = ROOT / "data/experiments/model_memory_validation"
WORK = Path("/home/ddc/experiments/annotate_ag_model_memory")
LLVIP = Path("/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP")
SAM3 = exp.SAM3_CKPT
M1_DELTA = Path("/home/ddc/experiments/annotate_ag_sam3_llvip/checkpoints/best.pt")
M1_WORK = Path("/home/ddc/experiments/annotate_ag_sam3_llvip")
SEED = 42
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(4, 20))  # 0.20..0.95
DEFAULT_THRESHOLD = 0.35
TRANSFORMS = ("darken", "brighten", "blur", "downsample", "grayscale", "jpeg")
DEV_TRANSFORMS = ("darken", "blur", "jpeg")
TEST_TRANSFORMS = ("brighten", "downsample", "grayscale")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def runtime_entries() -> dict[str, list[dict[str, Any]]]:
    manifest = read_json(ROOT / "data/regression_v1/manifest.json")
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["entries"]:
        by_ds.setdefault(entry["dataset"], []).append(entry)
    return by_ds


def voc_gt(xml_path: Path, width: int, height: int) -> list[list[float]]:
    return [
        [round(float(v), 2) for v in box]
        for box in exp.voc_boxes(xml_path, width, height)
    ]


def _instances_to_boxes(instances: list[bm.Instance]) -> list[list[float]]:
    out = []
    for inst in instances:
        if inst.bbox is None:
            continue
        x1, y1, x2, y2 = inst.bbox
        if x2 > x1 and y2 > y1:
            out.append([round(float(x1), 2), round(float(y1), 2),
                        round(float(x2), 2), round(float(y2), 2)])
    return out


def group_key(name: str) -> str:
    """Scene/sequence grouping key (never split one group across roles)."""
    stem = Path(name).stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def load_base_projects() -> dict[str, dict[str, Any]]:
    """P1-P4 image lists with GT, identical to the matching experiment."""
    runtime = runtime_entries()
    projects: dict[str, dict[str, Any]] = {}

    used = set()
    m1 = read_json(M1_WORK / "manifest.json")
    for split in ("train", "val", "test"):
        used.update(m1["splits"][split]["images"])
    visible_train = sorted((LLVIP / "visible/train").glob("*.jpg"))
    remaining = [p for p in visible_train if p.name not in used]
    rng = random.Random(SEED)
    heldout = sorted(p.name for p in rng.sample(remaining, 848))
    images = []
    for name in heldout:
        p = LLVIP / "visible/train" / name
        w, h = image_size(p)
        images.append({"name": name, "image_path": str(p), "width": w, "height": h,
                       "gt": voc_gt(LLVIP / "Annotations" / f"{p.stem}.xml", w, h),
                       "group": group_key(name)})
    projects["P1_visible_person"] = {
        "group": "P1", "class_name": "person", "prompt": "person",
        "description": "LLVIP low-light visible night street surveillance pedestrians",
        "images": images,
    }

    images = []
    for entry in runtime["llvip"]:
        name = Path(entry["rel_path"]).name
        p = LLVIP / "infrared/test" / name
        w, h = image_size(p)
        images.append({"name": name, "image_path": str(p), "width": w, "height": h,
                       "gt": voc_gt(LLVIP / "Annotations" / f"{p.stem}.xml", w, h),
                       "group": group_key(name)})
    projects["P2_infrared_person"] = {
        "group": "P2", "class_name": "person", "prompt": "person",
        "description": "LLVIP infrared thermal night camera pedestrians",
        "images": images,
    }

    cs_rows = []
    for entry in runtime["cityscapes"]:
        p = Path(entry["image_path"])
        w, h = image_size(p)
        gt = np.array(Image.open(entry["gt_path"]))
        if gt.ndim == 3:
            gt = gt[..., 0]
        by_cls = {}
        for cls in ("person", "car"):
            value = int(entry["classes"][cls])
            comps = bm.semantic_gt_components(
                gt == value, cls, int(entry.get("min_instance_area", 0))
            )
            by_cls[cls] = _instances_to_boxes(comps)
        cs_rows.append({"name": p.name, "image_path": str(p), "width": w, "height": h,
                        "gt_by_class": by_cls, "group": group_key(p.name)})
    for cls, pid in (("person", "P3_city_person"), ("car", "P4_city_car")):
        images = [
            {"name": r["name"], "image_path": r["image_path"], "width": r["width"],
             "height": r["height"], "gt": r["gt_by_class"][cls], "group": r["group"]}
            for r in cs_rows
        ]
        projects[pid] = {
            "group": "P3" if cls == "person" else "P4", "class_name": cls,
            "prompt": cls,
            "description": f"Cityscapes daytime urban street scene, {cls} class",
            "images": images,
        }

    images = []
    for entry in runtime["yz_detect"]:
        p = Path(entry["image_path"])
        w, h = image_size(p)
        insts = bm.load_yolo_gt(entry["gt_path"], {1: "boat"}, w, h)
        images.append({"name": p.name, "image_path": str(p), "width": w, "height": h,
                       "gt": _instances_to_boxes(insts), "group": group_key(p.name)})
    projects["P4b_yz_boat"] = {
        "group": "P4", "class_name": "boat", "prompt": "boat",
        "description": "YZ maritime detection, boat class", "images": images,
    }
    return projects


def transform_image(img: Image.Image, kind: str) -> Image.Image:
    img = img.convert("RGB")
    if kind == "darken":
        return ImageEnhance.Brightness(img).enhance(0.4)
    if kind == "brighten":
        return ImageEnhance.Brightness(img).enhance(1.6)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if kind == "downsample":
        w, h = img.size
        small = img.resize((max(8, w // 4), max(8, h // 4)), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    if kind == "grayscale":
        return img.convert("L").convert("RGB")
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=20)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(kind)


def load_rgb(path: str | Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def stratified_sample(images: list[dict[str, Any]], k: int, seed_key: str) -> list[dict[str, Any]]:
    """Fixed sample that includes empty images whenever the source has them."""
    empties = [im for im in images if not im["gt"]]
    nonempty = [im for im in images if im["gt"]]
    rng = random.Random(f"{SEED}:{seed_key}")
    n_empty = min(len(empties), k // 4)
    picked = rng.sample(empties, n_empty) if n_empty else []
    rest = [im for im in nonempty]
    rng.shuffle(rest)
    picked += rest[: max(0, k - len(picked))]
    return sorted(picked, key=lambda im: im["name"])


def make_images(project: dict[str, Any], project_id: str, out_root: Path,
                split: str, description: str | None = None) -> dict[str, Any]:
    manifest = dict(project)
    manifest.update({"project_id": project_id, "split": split})
    if description is not None:
        manifest["description"] = description
    manifest["images"] = [dict(im) for im in project["images"]]
    return manifest


def find_box_variant(images: list[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    out = []
    for im in images:
        boxes = []
        for x1, y1, x2, y2 in im["gt"]:
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            height = y2 - y1
            if variant == "person_strict_small_excluded" and (area < 400 or height < 24):
                continue
            if variant == "person_tall_only" and height < 40:
                continue
            boxes.append([x1, y1, x2, y2])
        row = dict(im)
        row["gt"] = boxes
        out.append(row)
    return out


def write_predictions(path: Path, model_id: str, project_id: str,
                      names: list[str], preds: dict[int, list[tuple[np.ndarray, float]]]) -> None:
    payload = {
        "model_id": model_id,
        "project_id": project_id,
        "protocol": "bbox-only/nms-iou0.6-containment0.85/iou0.5-greedy/ap50-101pt",
        "predictions": {
            names[i]: [{"box": [float(v) for v in box], "score": float(score)}
                       for box, score in preds.get(i, [])]
            for i in range(len(names))
        },
    }
    write_json(path, payload)


def predictions_to_summary_input(pred_payload: dict[str, Any],
                                 images: list[dict[str, Any]]):
    preds_by_img: dict[int, list[tuple[np.ndarray, float]]] = {}
    gt_by_img: dict[int, np.ndarray] = {}
    for idx, im in enumerate(images):
        gt_by_img[idx] = np.asarray(im["gt"], dtype=np.float32).reshape(-1, 4)
        rows = pred_payload["predictions"].get(im["name"], [])
        preds_by_img[idx] = [
            (np.asarray(r["box"], dtype=np.float32), float(r["score"])) for r in rows
        ]
    return preds_by_img, gt_by_img


def metrics_summary(preds, gt) -> dict[str, Any]:
    m = exp.summarize_predictions(preds, gt, thresholds=THRESHOLDS)
    best_thr, best_f1 = None, -1.0
    for thr, row in m["thresholds"].items():
        if row["f1"] > best_f1:
            best_thr, best_f1 = thr, row["f1"]
    m["best_threshold"] = best_thr
    m["best_f1"] = best_f1
    m["default_f1"] = m["thresholds"].get(f"{DEFAULT_THRESHOLD:.2f}", {}).get("f1", 0.0)
    return m


def dataset_manifest(project_id: str, split: str, images: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "project_id": project_id,
        "split": split,
        "seed": SEED,
        "eval_images": len(images),
        "positive_images": sum(1 for im in images if im["gt"]),
        "empty_images": sum(1 for im in images if not im["gt"]),
    }
