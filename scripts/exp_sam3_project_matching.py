#!/usr/bin/env python
"""实验：检验“项目权重自动匹配”方法能否把 LLVIP 微调 SAM3 用到合适的数据上。

背景：
  - `scripts/exp_sam3_llvip_finetune.py` 在 LLVIP visible/train 的 300 张官方
    标注上微调了 SAM3 的检测头（delta 权重，person 提示词），在同分布
    LLVIP visible/test 848 张上 AP50 0.8608 -> 0.9246。
  - `docs/ops/model_memory_weight_management.md` 提出新建项目自动选权重的
    分层方法：类别硬过滤 -> 文本/图像语义召回（Qwen3-VL-Embedding） ->
    小样本 probe 实测 -> 证据不足回退基座。

本实验把已微调的 SAM3 delta 当成一个“项目级候选权重”，在多个候选数据集
上验证这套匹配方法是否真的能把权重路由到能涨点的数据上：
  1. llvip_visible_heldout：LLVIP visible/train 中未参与训练/验证的 848 张
     新图（同数据集、同可见光域、person）—— 预期真匹配；
  2. llvip_ir_test：LLVIP infrared/test 848 张红外图（同场景、同 night
     person 标签，但模态不同）—— 检验“同场景跨模态”是否算匹配；
  3. cityscapes_person：Cityscapes val 400 张白天城市 RGB 图，person 类
     —— 类别匹配但域不同；
  4. cityscapes_car / yz_boat：类别不匹配的对照（非 person）；
  5. gqyyz/water、yz_seg/water、yz_buoy：只做类别过滤/域打分展示，不做
     bbox 评测（分割 stuff 类不适合 bbox 指标）。

匹配层：
  - 类别硬过滤：模型 manifest classes 是否覆盖任务类别；
  - 域语义召回：用本机 vision_server 的 Qwen3-VL-Embedding-2B，
    对候选项目抽样图与“模型训练域 / 其他域”文本描述打分，比较 margin 与
    top1 命中率；
  - probe 实测：每个候选项目抽 30 张带官方标签的 probe 图，用 base 与
    delta 实际跑 AP50/最佳阈值 F1，按门槛决定是否采用 delta；
  - 同时用全量数据的真实增益作为 ground truth，统计 probe 判定准确率。

用法（drop 环境）：
  python scripts/exp_sam3_project_matching.py prepare
  python scripts/exp_sam3_project_matching.py match
  python scripts/exp_sam3_project_matching.py eval --tag both
  python scripts/exp_sam3_project_matching.py analyze

结果写到 data/experiments/sam3_matching/，工作目录
/home/ddc/experiments/annotate_ag_sam3_matching。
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

import httpx
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "backend", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_metrics as bm  # noqa: E402
import exp_sam3_llvip_finetune as exp  # noqa: E402

LLVIP = Path("/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP")
YOLO_TRAIN_MANIFEST = Path(
    "/home/ddc/experiments/annotate_ag_sam3_llvip/manifest.json"
)
DELTA_DEFAULT = Path(
    "/home/ddc/experiments/annotate_ag_sam3_llvip/checkpoints/best.pt"
)
WORK_DEFAULT = Path("/home/ddc/experiments/annotate_ag_sam3_matching")
OUT_DEFAULT = ROOT / "data/experiments/sam3_matching"
VISION_URL = "http://127.0.0.1:9102"
SEED = 42
HELDOUT_N = 848
MATCH_SAMPLE_N = 32
PROBE_SIZES = (10, 20, 30, 50)
PROBE_TRIALS = 30
PROBE_DECISION_SIZE = 30
GATE_MARGIN = 0.02  # AP50 或校准最佳 F1 至少绝对 +2 点才建议启用 delta

MODEL = {
    "model_id": "sam3-llvip-visible-person-delta-v1",
    "base_model": "sam3",
    "base_checkpoint": str(exp.SAM3_CKPT),
    "delta": str(DELTA_DEFAULT),
    "prompt": "person",
    "classes": ["person"],
    "domain_tags": [
        "nighttime",
        "low-light",
        "visible-light camera",
        "street surveillance",
        "pedestrian",
        "LLVIP visible",
    ],
    "train_dataset": "LLVIP visible/train (300 train + 50 val)",
}

# 打分类文本：前两条是模型训练域描述，其余是竞争域描述。
DOMAIN_TEXTS: list[tuple[str, str]] = [
    ("model", "nighttime visible-light street surveillance photo with pedestrians"),
    ("model", "low-light visible camera night street scene with walking people"),
    ("ir", "nighttime infrared thermal camera image with pedestrians"),
    ("urban_day", "daytime urban street driving scene with cars, bicycles and pedestrians"),
    ("water", "a view of water surface"),
    ("maritime", "boats and buoys floating on the water"),
]

# 需要做匹配打分的项目（eval=True 的才做 base/delta 真实标注评测）。
PROJECTS: list[dict[str, Any]] = [
    {
        "name": "llvip_visible_heldout",
        "display": "LLVIP visible train 留出 848（同域新图）",
        "dataset": "llvip_visible_heldout",
        "class_name": "person",
        "prompt": "person",
        "description": "LLVIP visible low-light night street surveillance pedestrians",
        "eval": True,
    },
    {
        "name": "llvip_ir_test",
        "display": "LLVIP infrared test 848（同场景红外）",
        "dataset": "llvip_ir_test",
        "class_name": "person",
        "prompt": "person",
        "description": "LLVIP infrared thermal night camera pedestrians",
        "eval": True,
    },
    {
        "name": "cityscapes_person",
        "display": "Cityscapes val person（白天城市 RGB）",
        "dataset": "cityscapes",
        "class_name": "person",
        "prompt": "person",
        "description": "Cityscapes daytime urban street scene, person class",
        "eval": True,
    },
    {
        "name": "cityscapes_car",
        "display": "Cityscapes val car（类别不匹配对照）",
        "dataset": "cityscapes",
        "class_name": "car",
        "prompt": "car",
        "description": "Cityscapes daytime urban street scene, car class",
        "eval": True,
    },
    {
        "name": "yz_boat",
        "display": "YZ 检测 boat（类别/域都不匹配对照）",
        "dataset": "yz_detect",
        "class_name": "boat",
        "prompt": "boat",
        "description": "YZ maritime detection, boat class",
        "eval": True,
    },
    {
        "name": "gqyyz_water",
        "display": "gqyyz water（仅匹配打分）",
        "dataset": "gqyyz",
        "class_name": "water",
        "prompt": "water",
        "description": "gqyyz water segmentation",
        "eval": False,
    },
    {
        "name": "yz_seg_water",
        "display": "yz_seg water（仅匹配打分）",
        "dataset": "yz_seg",
        "class_name": "water",
        "prompt": "water",
        "description": "yz_seg water segmentation",
        "eval": False,
    },
    {
        "name": "yz_buoy",
        "display": "YZ 检测 buoy（仅匹配打分）",
        "dataset": "yz_detect",
        "class_name": "buoy",
        "prompt": "buoy",
        "description": "YZ maritime detection, buoy class",
        "eval": False,
    },
]


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #

def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _runtime_entries() -> dict[str, list[dict[str, Any]]]:
    manifest = _read_json(ROOT / "data/regression_v1/manifest.json")
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["entries"]:
        by_ds.setdefault(entry["dataset"], []).append(entry)
    return by_ds


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def _voc_gt_for(xml_path: Path, width: int, height: int) -> list[list[float]]:
    return [
        [round(float(v), 2) for v in box]
        for box in exp.voc_boxes(xml_path, width, height)
    ]


def _instances_to_boxes(instances: list[bm.Instance]) -> list[list[float]]:
    out: list[list[float]] = []
    for inst in instances:
        if inst.bbox is None:
            continue
        x1, y1, x2, y2 = inst.bbox
        if x2 > x1 and y2 > y1:
            out.append([round(float(x1), 2), round(float(y1), 2),
                        round(float(x2), 2), round(float(y2), 2)])
    return out


# --------------------------------------------------------------------------- #
# prepare：候选数据集与 GT
# --------------------------------------------------------------------------- #

def prepare(work: Path, out: Path) -> None:
    del out
    work.mkdir(parents=True, exist_ok=True)
    runtime = _runtime_entries()
    used_manifest = _read_json(YOLO_TRAIN_MANIFEST)
    used_names = set()
    for split_name in ("train", "val", "test"):
        used_names.update(used_manifest["splits"][split_name]["images"])
    visible_train = sorted((LLVIP / "visible/train").glob("*.jpg"))
    remaining = [p for p in visible_train if p.name not in used_names]
    if len(remaining) < HELDOUT_N:
        raise RuntimeError(f"visible/train 剩余图不足 {HELDOUT_N}: {len(remaining)}")
    rng = random.Random(SEED)
    heldout_names = sorted(p.name for p in rng.sample(remaining, HELDOUT_N))

    candidates: dict[str, dict[str, Any]] = {}

    # 1) LLVIP visible 留出
    images = []
    for name in heldout_names:
        p = LLVIP / "visible/train" / name
        w, h = _image_size(p)
        boxes = _voc_gt_for(LLVIP / "Annotations" / f"{p.stem}.xml", w, h)
        images.append({
            "name": name, "image_path": str(p), "width": w, "height": h, "gt": boxes,
        })
    candidates["llvip_visible_heldout"] = {
        "class_name": "person",
        "prompt": "person",
        "display": "LLVIP visible train 留出 848（同域新图）",
        "description": "LLVIP visible low-light night street surveillance pedestrians",
        "images": images,
    }
    print(
        f"[prepare] llvip_visible_heldout: {len(images)} images, "
        f"{sum(len(x['gt']) for x in images)} gt boxes",
        flush=True,
    )

    # 2) LLVIP infrared test（与 visible/test 同一批文件名和官方框）
    images = []
    for entry in runtime["llvip"]:
        name = Path(entry["rel_path"]).name
        p = LLVIP / "infrared/test" / name
        w, h = _image_size(p)
        boxes = _voc_gt_for(LLVIP / "Annotations" / f"{p.stem}.xml", w, h)
        images.append({
            "name": name, "image_path": str(p), "width": w, "height": h, "gt": boxes,
        })
    candidates["llvip_ir_test"] = {
        "class_name": "person",
        "prompt": "person",
        "display": "LLVIP infrared test 848（同场景红外）",
        "description": "LLVIP infrared thermal night camera pedestrians",
        "images": images,
    }
    print(
        f"[prepare] llvip_ir_test: {len(images)} images, "
        f"{sum(len(x['gt']) for x in images)} gt boxes",
        flush=True,
    )

    # 3/4) Cityscapes person/car（语义 mask 连通域矩形框，同回归集 GT 口径）
    cs_entries = runtime["cityscapes"]
    cs_rows: list[dict[str, Any]] = []
    for entry in cs_entries:
        p = Path(entry["image_path"])
        w, h = _image_size(p)
        gt = np.array(Image.open(entry["gt_path"]))
        if gt.ndim == 3:
            gt = gt[..., 0]
        boxes_by_class: dict[str, list[list[float]]] = {}
        for cls in ("person", "car"):
            value = int(entry["classes"][cls])
            comps = bm.semantic_gt_components(
                gt == value, cls, int(entry.get("min_instance_area", 0))
            )
            boxes_by_class[cls] = _instances_to_boxes(comps)
        cs_rows.append({
            "name": p.name,
            "image_path": str(p),
            "width": w,
            "height": h,
            "gt_by_class": boxes_by_class,
        })
    for cls in ("person", "car"):
        name = f"cityscapes_{cls}"
        images = [
            {
                "name": row["name"],
                "image_path": row["image_path"],
                "width": row["width"],
                "height": row["height"],
                "gt": row["gt_by_class"][cls],
            }
            for row in cs_rows
        ]
        candidates[name] = {
            "class_name": cls,
            "prompt": cls,
            "display": f"Cityscapes val {cls}（白天城市 RGB）",
            "description": f"Cityscapes daytime urban street scene, {cls} class",
            "images": images,
        }
        print(
            f"[prepare] {name}: {len(images)} images, "
            f"{sum(len(x['gt']) for x in images)} gt boxes",
            flush=True,
        )

    # 5) YZ 检测 boat（YOLO 框）
    yz_entries = runtime["yz_detect"]
    images = []
    for entry in yz_entries:
        p = Path(entry["image_path"])
        w, h = _image_size(p)
        insts = bm.load_yolo_gt(entry["gt_path"], {1: "boat"}, w, h)
        images.append({
            "name": p.name,
            "image_path": str(p),
            "width": w,
            "height": h,
            "gt": _instances_to_boxes(insts),
        })
    candidates["yz_boat"] = {
        "class_name": "boat",
        "prompt": "boat",
        "display": "YZ 检测 boat（类别/域都不匹配对照）",
        "description": "YZ maritime detection, boat class",
        "images": images,
    }
    print(
        f"[prepare] yz_boat: {len(images)} images, "
        f"{sum(len(x['gt']) for x in images)} gt boxes",
        flush=True,
    )

    # 匹配打分项目（含不参与 bbox 评测的水类/浮标，及训练域参考样本）
    matching_projects: list[dict[str, Any]] = []
    for proj in PROJECTS:
        name = proj["name"]
        if name in candidates:
            paths = [im["image_path"] for im in candidates[name]["images"]]
        else:
            entry = runtime[proj["dataset"]][0]
            # 用该数据集回归清单里的图（非该 class 专属也没关系，域由图像决定）
            paths = [str(e["image_path"]) for e in runtime[proj["dataset"]]]
        sample_rng = random.Random(f"{SEED}:match:{name}")
        k = min(MATCH_SAMPLE_N, len(paths))
        sample = sample_rng.sample(paths, k)
        matching_projects.append({
            "name": name,
            "role": "target",
            "class_name": proj["class_name"],
            "prompt": proj["prompt"],
            "description": proj["description"],
            "images": sample,
        })
    # 参考：真正训练图 16 张（用于看模型训练域在 embedding 打分上的分布）
    train_manifest = used_manifest["splits"]["train"]
    ref_names = sorted(train_manifest["images"])
    ref_rng = random.Random(f"{SEED}:match:train_ref")
    ref_paths = [
        str(LLVIP / "visible/train" / n)
        for n in ref_rng.sample(ref_names, min(MATCH_SAMPLE_N, len(ref_names)))
    ]
    matching_projects.append({
        "name": "llvip_visible_train_ref",
        "role": "reference",
        "class_name": "person",
        "prompt": "person",
        "description": "LLVIP visible training reference images",
        "images": ref_paths,
    })

    manifest = {
        "seed": SEED,
        "heldout_n": HELDOUT_N,
        "model": MODEL,
        "candidates": candidates,
        "matching_projects": matching_projects,
        "domain_texts": [{"label": label, "text": text} for label, text in DOMAIN_TEXTS],
    }
    _write_json(work / "manifest.json", manifest)
    print(f"[prepare] manifest -> {work / 'manifest.json'}", flush=True)


# --------------------------------------------------------------------------- #
# match：类别过滤 + embedding 域语义打分
# --------------------------------------------------------------------------- #

def _score_images(
    client: httpx.Client, paths: list[str], texts: list[str], vision_url: str,
    batch: int = 16,
) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        payload = {
            "items": [{"image_path": p, "texts": texts} for p in chunk],
        }
        r = client.post(f"{vision_url}/score_batch", json=payload, timeout=180.0)
        r.raise_for_status()
        data = r.json()
        if not data.get("available", True):
            raise RuntimeError(f"vision /score_batch 不可用: {data}")
        results = data.get("results") or []
        if len(results) != len(chunk):
            raise RuntimeError(
                f"score_batch 返回数量不符: {len(results)} != {len(chunk)}"
            )
        for res in results:
            row = {
                str(item["text"]): float(item["score"])
                for item in (res.get("scores") or [])
            }
            out.append(row)
        print(f"  [match] {min(i + batch, len(paths))}/{len(paths)} images", flush=True)
    return out


def _aggregate_scores(rows: list[dict[str, float]], texts: list[str]) -> dict[str, Any]:
    positive = {t for label, t in DOMAIN_TEXTS if label == "model"}
    margins: list[float] = []
    best_others: list[float] = []
    model_scores: list[float] = []
    top1_model = 0
    top1_labels: dict[str, int] = {}
    per_text: dict[str, list[float]] = {label: [] for label, _ in DOMAIN_TEXTS}
    for row in rows:
        model_s = max((row.get(t, -1.0) for t in positive), default=-1.0)
        other_items = [(label, row.get(t, -1.0)) for label, t in DOMAIN_TEXTS
                       if label != "model"]
        other_label, other_s = max(other_items, key=lambda x: x[1]) if other_items else ("none", -1.0)
        margin = model_s - other_s
        model_scores.append(model_s)
        best_others.append(other_s)
        margins.append(margin)
        if model_s >= other_s:
            top1_model += 1
            top1_labels["model"] = top1_labels.get("model", 0) + 1
        else:
            top1_labels[other_label] = top1_labels.get(other_label, 0) + 1
        for label, text in DOMAIN_TEXTS:
            per_text[label].append(row.get(text, 0.0))

    def mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    def std(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        m = mean(vals)
        return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))

    return {
        "n": len(rows),
        "mean_model_score": round(mean(model_scores), 4),
        "mean_best_other_score": round(mean(best_others), 4),
        "mean_margin": round(mean(margins), 4),
        "std_margin": round(std(margins), 4),
        "min_margin": round(min(margins), 4) if margins else 0.0,
        "max_margin": round(max(margins), 4) if margins else 0.0,
        "top1_model_rate": round(top1_model / len(rows), 4) if rows else 0.0,
        "top1_labels": top1_labels,
        "mean_score_by_label": {
            label: round(mean(vals), 4) for label, vals in per_text.items()
        },
    }


def match(work: Path, out: Path, vision_url: str = VISION_URL) -> None:
    manifest = _read_json(work / "manifest.json")
    texts = [item["text"] for item in manifest["domain_texts"]]
    results: dict[str, Any] = {}
    t0 = time.time()
    with httpx.Client() as client:
        for proj in manifest["matching_projects"]:
            name = proj["name"]
            paths = proj["images"]
            print(f"[match] {name}: scoring {len(paths)} images", flush=True)
            rows = _score_images(client, paths, texts, vision_url)
            agg = _aggregate_scores(rows, texts)
            results[name] = {
                "role": proj.get("role", "target"),
                "class_name": proj["class_name"],
                "description": proj["description"],
                "aggregate": agg,
                "per_image_margins": [
                    round(max(row.get(t, -1.0) for label, t in DOMAIN_TEXTS if label == "model")
                          - max(row.get(t, -1.0) for label, t in DOMAIN_TEXTS if label != "model"), 4)
                    for row in rows
                ],
            }
    ref = results.get("llvip_visible_train_ref", {}).get("aggregate", {})
    # 以训练域参考样本的 margin 下限作为语义匹配参考（更透明：同时保存原值）
    ref_mean = float(ref.get("mean_margin", 0.0))
    ref_std = float(ref.get("std_margin", 0.0))
    ref_floor = ref_mean - 2.0 * ref_std
    for name, item in results.items():
        agg = item["aggregate"]
        semantic_pass = bool(
            agg["mean_margin"] > 0 and agg["top1_model_rate"] >= 0.5
        )
        item["semantic_pass"] = semantic_pass if item.get("role") != "reference" else None
        item["strong_domain_match"] = bool(
            agg["mean_margin"] >= ref_floor and agg["top1_model_rate"] >= 0.5
        ) if item.get("role") != "reference" else None
    payload = {
        "vision_url": vision_url,
        "embedding_model": "Qwen3-VL-Embedding-2B",
        "texts": manifest["domain_texts"],
        "reference": {"mean_margin": ref_mean, "std_margin": ref_std,
                      "floor_mean_minus_2std": round(ref_floor, 4)},
        "projects": results,
        "elapsed_s": round(time.time() - t0, 2),
    }
    _write_json(out / "matching_scores.json", payload)
    print(f"[match] done in {time.time() - t0:.1f}s -> {out / 'matching_scores.json'}",
          flush=True)


# --------------------------------------------------------------------------- #
# eval：base / delta 在候选数据集上的真实标注评测
# --------------------------------------------------------------------------- #

def _load_text_out(model, prompt: str, device: str, torch) -> dict[str, Any]:
    dev = torch.device(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return {
            k: v.detach()
            for k, v in model.backbone.forward_text([prompt], device=dev).items()
            if torch.is_tensor(v)
        }


def _eval_candidate(
    model,
    candidate_name: str,
    info: dict[str, Any],
    *,
    device: str,
    transform=None,
    text_out_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    torch = exp.torch_modules()
    model.eval()
    if transform is None:
        transform = exp.make_eval_transform(torch)
    if text_out_cache is None:
        text_out_cache = {}
    prompt = str(info["prompt"])
    if prompt not in text_out_cache:
        text_out_cache[prompt] = _load_text_out(model, prompt, device, torch)
    text_out = text_out_cache[prompt]
    find_stage = exp.make_find_stage(device, torch)
    images = info["images"]
    preds_by_img: dict[int, list[tuple[np.ndarray, float]]] = {}
    gt_by_img: dict[int, np.ndarray] = {}
    t0 = time.time()
    for i, item in enumerate(images):
        path = Path(item["image_path"])
        gt = np.asarray(item.get("gt") or [], dtype=np.float32).reshape(-1, 4)
        gt_by_img[i] = gt
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        boxes, scores = exp._predict_one(
            model, transform, text_out, img, device, find_stage, torch
        )
        preds_by_img[i] = [
            (boxes[j], float(scores[j])) for j in range(len(scores))
        ]
        if (i + 1) % 100 == 0 or i + 1 == len(images):
            print(
                f"  [eval] {candidate_name}: {i + 1}/{len(images)} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
    elapsed = time.time() - t0
    summary = exp.summarize_predictions(preds_by_img, gt_by_img)
    predictions = {
        str(i): [
            [round(float(b[0]), 2), round(float(b[1]), 2),
             round(float(b[2]), 2), round(float(b[3]), 2),
             round(float(score), 5)]
            for b, score in preds_by_img.get(i, [])
        ]
        for i in range(len(images))
    }
    return {
        "candidate": candidate_name,
        "display": info.get("display", candidate_name),
        "class_name": info["class_name"],
        "prompt": prompt,
        "images": len(images),
        "elapsed_s": round(elapsed, 2),
        "images_per_s": round(len(images) / elapsed, 3) if elapsed else 0.0,
        "gt_total": summary["gt_total"],
        "ap50": summary["ap50"],
        "thresholds": summary["thresholds"],
        "predictions": predictions,
        "image_names": [item["name"] for item in images],
        "image_sizes": [[item["width"], item["height"]] for item in images],
    }


def eval_command(
    args: argparse.Namespace, work: Path, out: Path
) -> None:
    torch = exp.torch_modules()
    manifest = _read_json(work / "manifest.json")
    candidates = manifest["candidates"]
    eval_names = [p["name"] for p in PROJECTS if p["eval"]]
    tags = ["base", "delta"] if args.tag == "both" else [args.tag]
    device = args.device
    t_build0 = time.time()
    model = exp.build_model(device=device, eval_mode=True, enable_segmentation=False)
    build_s = time.time() - t_build0
    print(
        f"[eval] model built in {build_s:.1f}s, device={torch.cuda.get_device_name(torch.device(device))}, tags={tags}",
        flush=True,
    )
    transform = exp.make_eval_transform(torch)
    text_out_cache: dict[str, Any] = {}

    def run_tag(tag: str) -> None:
        if tag == "delta":
            delta_path = Path(args.delta or manifest["model"]["delta"])
            t0 = time.time()
            exp.load_delta(model, delta_path)
            print(f"[eval] delta loaded in {time.time() - t0:.1f}s: {delta_path}", flush=True)
        out_data: dict[str, Any] = {}
        for name in eval_names:
            info = dict(candidates[name])
            info["prompt"] = next(
                p["prompt"] for p in PROJECTS if p["name"] == name
            )
            print(f"[eval] {tag} -> {name}", flush=True)
            res = _eval_candidate(
                model,
                name,
                info,
                device=device,
                transform=transform,
                text_out_cache=text_out_cache,
            )
            res["model_tag"] = tag
            res["model_id"] = manifest["model"]["model_id"]
            res["build_s"] = round(build_s, 2)
            if tag == "delta":
                res["delta"] = args.delta or manifest["model"]["delta"]
            else:
                res["delta"] = None
            _write_json(out / f"eval_{tag}_{name}.json", res)
            out_data[name] = {
                "display": res["display"],
                "prompt": res["prompt"],
                "class_name": res["class_name"],
                "images": res["images"],
                "gt_total": res["gt_total"],
                "elapsed_s": res["elapsed_s"],
                "images_per_s": res["images_per_s"],
                "ap50": res["ap50"],
                "thresholds": res["thresholds"],
            }
            print(
                f"[eval] {tag} {name}: AP50={res['ap50']:.4f} "
                f"elapsed={res['elapsed_s']:.1f}s -> {out / f'eval_{tag}_{name}.json'}",
                flush=True,
            )
        _write_json(
            out / f"eval_{tag}.json",
            {
                "model_tag": tag,
                "model_id": manifest["model"]["model_id"],
                "delta": (args.delta or manifest["model"]["delta"]) if tag == "delta" else None,
                "device": torch.cuda.get_device_name(torch.device(device)),
                "build_s": round(build_s, 2),
                "candidates": out_data,
            },
        )

    for tag in tags:
        run_tag(tag)


# --------------------------------------------------------------------------- #
# analyze：全量增益、probe 模拟、分层匹配判定
# --------------------------------------------------------------------------- #

def _pred_rows_to_arrays(
    rows: list[list[float]],
) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    arr = np.asarray(rows, dtype=np.float32)
    return arr[:, :4], arr[:, 4]


def _precompute_image_stats(
    preds_by_img: dict[int, list[tuple[np.ndarray, float]]],
    gt_by_img: dict[int, np.ndarray],
    thresholds: tuple[float, ...],
) -> dict[int, dict[str, Any]]:
    """每张图预计算各阈值命中数与 AP 记录，供快速 probe 模拟。"""
    out: dict[int, dict[str, Any]] = {}
    thr_keys = [f"{t:.2f}" for t in thresholds]
    for img_id, gts in gt_by_img.items():
        allp = sorted(preds_by_img.get(img_id, []), key=lambda x: x[1], reverse=True)
        pboxes_all = np.asarray(
            [p[0] for p in allp], dtype=np.float32
        ).reshape(-1, 4)
        scores_all = np.asarray([p[1] for p in allp], dtype=np.float32)
        # AP50 记录：与 exp.summarize_predictions 相同的全量贪心匹配
        used = np.zeros(len(gts), dtype=bool)
        records: list[tuple[float, int]] = []
        for box, score in zip(pboxes_all, scores_all):
            ious = (
                exp._boxes_iou(box[None, :], gts)[0]
                if len(gts) else np.zeros(0, dtype=np.float32)
            )
            cand = np.where((~used) & (ious >= 0.5))[0]
            if cand.size:
                j = cand[int(np.argmax(ious[cand]))]
                used[j] = True
                records.append((float(score), 1))
            else:
                records.append((float(score), 0))
        per_thr: dict[str, dict[str, int]] = {}
        for key, thr in zip(thr_keys, thresholds):
            mask = scores_all >= thr
            pboxes = pboxes_all[mask]
            matched = exp._greedy_match(pboxes, gts)
            per_thr[key] = {
                "gt": int(len(gts)),
                "pred": int(len(pboxes)),
                "matched": int(matched),
                "zero": int(len(gts) > 0 and len(pboxes) == 0),
            }
        out[img_id] = {
            "gt": int(len(gts)),
            "records": records,
            "thresholds": per_thr,
        }
    return out


def _metrics_from_image_stats(
    stats: dict[int, dict[str, Any]],
    indices: list[int] | range,
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    n_images = len(list(indices))
    idxs = list(indices)
    n_gt = sum(stats[i]["gt"] for i in idxs)
    thr_metrics: dict[str, Any] = {}
    for thr in thresholds:
        key = f"{thr:.2f}"
        gt = pred = matched = zero = 0
        for i in idxs:
            t = stats[i]["thresholds"][key]
            gt += t["gt"]
            pred += t["pred"]
            matched += t["matched"]
            zero += t["zero"]
        rec = matched / gt if gt else 0.0
        prec = matched / pred if pred else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        thr_metrics[key] = {
            "gt": gt,
            "pred": pred,
            "matched": matched,
            "add": gt - matched,
            "delete": pred - matched,
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "zero_rate": round(zero / n_images, 4) if n_images else 0.0,
        }
    records: list[tuple[float, int]] = []
    for i in idxs:
        records.extend(stats[i]["records"])
    ap50 = exp._ap50_from_records(records, n_gt)
    best_key = max(
        thr_metrics, key=lambda k: (thr_metrics[k]["f1"], thr_metrics[k]["precision"])
    ) if thr_metrics else None
    best = thr_metrics[best_key] if best_key else None
    return {
        "images": n_images,
        "gt_total": n_gt,
        "ap50": ap50,
        "best_threshold": best_key,
        "best_f1": best["f1"] if best else 0.0,
        "best_recall": best["recall"] if best else 0.0,
        "best_precision": best["precision"] if best else 0.0,
        "thresholds": thr_metrics,
    }


def _gate_accept(base_m: dict[str, Any], delta_m: dict[str, Any]) -> dict[str, Any]:
    d_ap = delta_m["ap50"] - base_m["ap50"]
    d_f1 = delta_m["best_f1"] - base_m["best_f1"]
    # 门槛：AP50 或校准后最佳 F1 至少 +2 点，且校准 F1 不能明显下滑（>1 点）
    accept = bool(
        (d_ap >= GATE_MARGIN or d_f1 >= GATE_MARGIN)
        and delta_m["best_f1"] >= base_m["best_f1"] - 0.01
    )
    return {
        "accept": accept,
        "delta_ap50": round(d_ap, 4),
        "delta_best_f1": round(d_f1, 4),
    }


def _recompute_metrics(
    res: dict[str, Any],
    manifest_cand: dict[str, Any],
    thresholds: tuple[float, ...],
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    gt_by_img: dict[int, np.ndarray] = {}
    for i, item in enumerate(manifest_cand["images"]):
        gt_by_img[i] = np.asarray(item.get("gt") or [], dtype=np.float32).reshape(-1, 4)
    preds_raw = res.get("predictions") or {}
    preds_by_img: dict[int, list[tuple[np.ndarray, float]]] = {}
    for i in range(len(manifest_cand["images"])):
        rows = preds_raw.get(str(i)) or []
        boxes, scores = _pred_rows_to_arrays(rows)
        preds_by_img[i] = [
            (boxes[j], float(scores[j])) for j in range(len(scores))
        ]
    stats = _precompute_image_stats(preds_by_img, gt_by_img, thresholds)
    metrics = _metrics_from_image_stats(stats, range(len(manifest_cand["images"])), thresholds)
    # 校验与 eval 存盘 summary 一致
    saved = {
        "ap50": res.get("ap50"),
        "gt_total": res.get("gt_total"),
        "best_f1": max(
            (m.get("f1", 0.0) for m in (res.get("thresholds") or {}).values()),
            default=0.0,
        ),
    }
    if saved["ap50"] is not None and abs(saved["ap50"] - metrics["ap50"]) > 0.001:
        print(
            f"[analyze] WARNING {res.get('candidate')} {res.get('model_tag')} "
            f"AP50 mismatch saved={saved['ap50']} recomputed={metrics['ap50']}",
            flush=True,
        )
    return metrics, stats


def analyze(work: Path, out: Path) -> None:
    manifest = _read_json(work / "manifest.json")
    matching = _read_json(out / "matching_scores.json") if (out / "matching_scores.json").exists() else {}
    thresholds = exp.THRESHOLDS
    model_classes = set(manifest["model"]["classes"])
    report_candidates: dict[str, Any] = {}
    for proj in PROJECTS:
        if not proj["eval"]:
            continue
        name = proj["name"]
        base_res = _read_json(out / f"eval_base_{name}.json")
        delta_res = _read_json(out / f"eval_delta_{name}.json")
        mc = manifest["candidates"][name]
        base_m, base_stats = _recompute_metrics(base_res, mc, thresholds)
        delta_m, delta_stats = _recompute_metrics(delta_res, mc, thresholds)
        gate_full = _gate_accept(base_m, delta_m)
        n_img = len(mc["images"])
        # 固定 seed 的 30 张 probe 决策
        rng = random.Random(f"{SEED}:probe:{name}")
        fixed_idx = sorted(rng.sample(range(n_img), min(PROBE_DECISION_SIZE, n_img)))
        base_probe = _metrics_from_image_stats(base_stats, fixed_idx, thresholds)
        delta_probe = _metrics_from_image_stats(delta_stats, fixed_idx, thresholds)
        fixed_decision = _gate_accept(base_probe, delta_probe)

        # 不同 probe 大小、多次随机抽样的决策稳定性
        probe_stats: dict[str, Any] = {}
        for k in PROBE_SIZES:
            if n_img < k:
                continue
            trials = []
            trial_rng = random.Random(f"{SEED}:trials:{name}:{k}")
            for _ in range(PROBE_TRIALS):
                idx = trial_rng.sample(range(n_img), k)
                bm_probe = _metrics_from_image_stats(base_stats, idx, thresholds)
                dm_probe = _metrics_from_image_stats(delta_stats, idx, thresholds)
                dec = _gate_accept(bm_probe, dm_probe)
                trials.append({
                    "accept": dec["accept"],
                    "delta_ap50": dec["delta_ap50"],
                    "delta_best_f1": dec["delta_best_f1"],
                    "base_ap50": bm_probe["ap50"],
                    "delta_probe_ap50": dm_probe["ap50"],
                    "base_best_f1": bm_probe["best_f1"],
                    "delta_probe_best_f1": dm_probe["best_f1"],
                })
            acc = sum(1 for t in trials if t["accept"]) / len(trials)
            ap_ds = sorted(t["delta_ap50"] for t in trials)
            f1_ds = sorted(t["delta_best_f1"] for t in trials)
            probe_stats[str(k)] = {
                "trials": len(trials),
                "accept_rate": round(acc, 4),
                "mean_delta_ap50": round(sum(ap_ds) / len(ap_ds), 4),
                "p10_delta_ap50": ap_ds[len(ap_ds) // 10],
                "p90_delta_ap50": ap_ds[min(len(ap_ds) - 1, len(ap_ds) * 9 // 10)],
                "mean_delta_best_f1": round(sum(f1_ds) / len(f1_ds), 4),
                "p10_delta_best_f1": f1_ds[len(f1_ds) // 10],
                "p90_delta_best_f1": f1_ds[min(len(f1_ds) - 1, len(f1_ds) * 9 // 10)],
            }

        match_info = (matching.get("projects") or {}).get(name) or {}
        agg = match_info.get("aggregate") or {}
        class_pass = proj["class_name"] in model_classes
        semantic_pass = match_info.get("semantic_pass")
        strong_domain = match_info.get("strong_domain_match")
        # 带标签时最终建议：类别通过 + probe 接受；无标签备选：类别通过 + 语义通过
        recommend_with_labels = bool(class_pass and fixed_decision["accept"])
        recommend_embedding_only = bool(class_pass and semantic_pass)
        report_candidates[name] = {
            "display": proj["display"],
            "class_name": proj["class_name"],
            "prompt": proj["prompt"],
            "images": n_img,
            "gt_total": base_m["gt_total"],
            "class_filter_pass": class_pass,
            "embedding": {
                "mean_model_score": agg.get("mean_model_score"),
                "mean_best_other_score": agg.get("mean_best_other_score"),
                "mean_margin": agg.get("mean_margin"),
                "top1_model_rate": agg.get("top1_model_rate"),
                "semantic_pass": semantic_pass,
                "strong_domain_match": strong_domain,
            },
            "base": {
                "ap50": base_m["ap50"],
                "best_threshold": base_m["best_threshold"],
                "best_f1": base_m["best_f1"],
                "best_recall": base_m["best_recall"],
                "best_precision": base_m["best_precision"],
                "f1_at_035": base_m["thresholds"]["0.35"]["f1"],
                "zero_rate_at_best": base_m["thresholds"][base_m["best_threshold"]]["zero_rate"],
            },
            "delta": {
                "ap50": delta_m["ap50"],
                "best_threshold": delta_m["best_threshold"],
                "best_f1": delta_m["best_f1"],
                "best_recall": delta_m["best_recall"],
                "best_precision": delta_m["best_precision"],
                "f1_at_035": delta_m["thresholds"]["0.35"]["f1"],
                "zero_rate_at_best": delta_m["thresholds"][delta_m["best_threshold"]]["zero_rate"],
            },
            "full_delta_vs_base": gate_full,
            "full_delta_detail": {
                "delta_ap50": round(delta_m["ap50"] - base_m["ap50"], 4),
                "delta_best_f1": round(delta_m["best_f1"] - base_m["best_f1"], 4),
                "delta_f1_at_035": round(
                    delta_m["thresholds"]["0.35"]["f1"]
                    - base_m["thresholds"]["0.35"]["f1"], 4
                ),
            },
            "probe_fixed_30": {
                "indices": fixed_idx,
                "base_ap50": base_probe["ap50"],
                "delta_ap50": delta_probe["ap50"],
                "base_best_f1": base_probe["best_f1"],
                "delta_best_f1": delta_probe["best_f1"],
                "decision": fixed_decision,
            },
            "probe_simulation": probe_stats,
            "recommend_with_labels": recommend_with_labels,
            "recommend_embedding_only": recommend_embedding_only,
            "routing_correct_with_labels": bool(recommend_with_labels == gate_full["accept"]),
            "routing_correct_embedding_only": bool(recommend_embedding_only == gate_full["accept"]),
        }
        print(
            f"[analyze] {name}: base AP50={base_m['ap50']:.4f} bestF1={base_m['best_f1']:.4f} "
            f"| delta AP50={delta_m['ap50']:.4f} bestF1={delta_m['best_f1']:.4f} "
            f"| full_gain={gate_full['accept']} probe30={fixed_decision['accept']} "
            f"embed={semantic_pass} class={class_pass}",
            flush=True,
        )

    # 汇总统计
    eval_names = list(report_candidates)
    pos_truth = [n for n in eval_names if report_candidates[n]["full_delta_vs_base"]["accept"]]
    neg_truth = [n for n in eval_names if not report_candidates[n]["full_delta_vs_base"]["accept"]]
    probe_accuracy_by_size: dict[str, Any] = {}
    for k in PROBE_SIZES:
        vals = []
        for n in eval_names:
            truth = report_candidates[n]["full_delta_vs_base"]["accept"]
            row = report_candidates[n]["probe_simulation"].get(str(k))
            if not row:
                continue
            acc = row["accept_rate"] if truth else 1.0 - row["accept_rate"]
            vals.append(acc)
        probe_accuracy_by_size[str(k)] = (
            round(sum(vals) / len(vals), 4) if vals else None
        )
    summary = {
        "true_positive_candidates": pos_truth,
        "true_negative_candidates": neg_truth,
        "with_labels_routing_accuracy": round(
            sum(1 for n in eval_names if report_candidates[n]["routing_correct_with_labels"])
            / len(eval_names), 4
        ) if eval_names else 0.0,
        "embedding_only_routing_accuracy": round(
            sum(1 for n in eval_names if report_candidates[n]["routing_correct_embedding_only"])
            / len(eval_names), 4
        ) if eval_names else 0.0,
        "class_only_routing_accuracy": round(
            sum(
                1 for n in eval_names
                if report_candidates[n]["class_filter_pass"]
                == report_candidates[n]["full_delta_vs_base"]["accept"]
            ) / len(eval_names), 4
        ) if eval_names else 0.0,
        "probe_accuracy_by_size": probe_accuracy_by_size,
        "gate": {
            "margin": GATE_MARGIN,
            "rule": "delta AP50 或校准最佳 F1 至少 +2 点，且校准最佳 F1 不下降超过 1 点",
            "probe_size": PROBE_DECISION_SIZE,
            "probe_trials": PROBE_TRIALS,
        },
        "matching_reference": matching.get("reference"),
        "model": manifest["model"],
    }
    payload = {
        "summary": summary,
        "candidates": report_candidates,
        "non_eval_matching": {
            p["name"]: {
                "class_filter_pass": p["class_name"] in model_classes,
                "embedding": ((matching.get("projects") or {}).get(p["name"]) or {}).get("aggregate"),
                "semantic_pass": ((matching.get("projects") or {}).get(p["name"]) or {}).get("semantic_pass"),
            }
            for p in PROJECTS if not p["eval"]
        },
        "matching_projects_all": matching.get("projects"),
    }
    _write_json(out / "analysis.json", payload)
    print(f"[analyze] summary -> {out / 'analysis.json'}", flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "match", "eval", "analyze"])
    parser.add_argument("--work", type=Path, default=WORK_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--tag", choices=["base", "delta", "both"], default="both")
    parser.add_argument("--delta", type=str, default=str(DELTA_DEFAULT))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--vision-url", type=str, default=VISION_URL)
    args = parser.parse_args()
    work = args.work
    out = args.out
    if args.command == "prepare":
        prepare(work, out)
    elif args.command == "match":
        match(work, out, args.vision_url)
    elif args.command == "eval":
        eval_command(args, work, out)
    elif args.command == "analyze":
        analyze(work, out)


if __name__ == "__main__":
    main()
