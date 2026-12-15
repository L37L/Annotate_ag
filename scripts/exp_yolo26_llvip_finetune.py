#!/usr/bin/env python
"""实验：用一批官方标注微调 YOLO26n，在更多新图上测微调前后效果。

协议：
  - 数据：LLVIP visible 官方 Person 框（VOC XML）。
  - 已复核训练数据：从 visible/train 固定随机抽 350 张官方标注（300 train +
    50 val），当作已复核数据用于微调。
  - 新标注测试集：固定回归集 regression_v1 里的 LLVIP visible/test 848 张
    （848 > 350，且与 visible/train 划分无重叠）。
  - 微调前：官方 COCO 预训练 yolo26n.pt（只取 person 类）。
  - 微调后：同一权重在 350 张上微调得到的 best.pt。
  - 统一用 IoU=0.5 一对一贪心匹配，汇报固定置信度下的 P/R/F1 与 AP50。

用法（drop 环境）：
  python scripts/exp_yolo26_llvip_finetune.py prepare
  python scripts/exp_yolo26_llvip_finetune.py eval --weights BEFORE --tag before
  python scripts/exp_yolo26_llvip_finetune.py train --epochs 40
  python scripts/exp_yolo26_llvip_finetune.py eval --weights AFTER --tag after
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
LLVIP = Path("/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP")
WEIGHTS_DEFAULT = Path("/media/ddc/新加卷/hys/ljf/drop/yolo26n.pt")
MANIFEST = ROOT / "benchmarks/regression_v1.json"
WORK_DEFAULT = Path("/home/ddc/experiments/annotate_ag_yolo26_llvip")
OUT_DEFAULT = ROOT / "data/experiments/yolo26_llvip"
SEED = 42
TRAIN_N = 300
VAL_N = 50
THRESHOLDS = (0.1, 0.25, 0.35, 0.5)


# --------------------------------------------------------------------------- #
# 数据准备
# --------------------------------------------------------------------------- #

def voc_boxes(xml_path: Path, img_w: int, img_h: int) -> list[tuple[float, float, float, float]]:
    root = ET.parse(str(xml_path)).getroot()
    size = root.find("size")
    xw = xh = 0
    if size is not None:
        xw = int(float(size.findtext("width", "0") or 0))
        xh = int(float(size.findtext("height", "0") or 0))
    sx = img_w / xw if xw > 0 else 1.0
    sy = img_h / xh if xh > 0 else 1.0
    out = []
    for obj in root.findall("object"):
        if (obj.findtext("name") or "").strip() != "person":
            continue
        b = obj.find("bndbox")
        if b is None:
            continue
        x1 = max(0.0, min(img_w, float(b.findtext("xmin", "0") or 0) * sx))
        y1 = max(0.0, min(img_h, float(b.findtext("ymin", "0") or 0) * sy))
        x2 = max(0.0, min(img_w, float(b.findtext("xmax", "0") or 0) * sx))
        y2 = max(0.0, min(img_h, float(b.findtext("ymax", "0") or 0) * sy))
        if x2 > x1 and y2 > y1:
            out.append((x1, y1, x2, y2))
    return out


def yolo_line(box: tuple[float, float, float, float], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def test_names() -> list[str]:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return list(data["datasets"]["llvip"]["images"])


def _copy_one(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)


def prepare(work: Path, train_n: int, val_n: int) -> None:
    images_root = work / "data"
    ann = LLVIP / "Annotations"
    train_files = sorted((LLVIP / "visible/train").glob("*.jpg"))
    rng = random.Random(SEED)
    picked = sorted(rng.sample(train_files, train_n + val_n))
    tr = picked[:train_n]
    va = picked[train_n:train_n + val_n]
    te = [LLVIP / "visible/test" / name for name in test_names()]
    splits = {"train": tr, "val": va, "test": te}

    for split, files in splits.items():
        img_dir = images_root / "images" / split
        lbl_dir = images_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        # 清掉旧文件，避免重复运行叠加
        for old in list(img_dir.glob("*")) + list(lbl_dir.glob("*")):
            old.unlink()
        jobs = []
        for src in files:
            with Image.open(src) as im:
                w, h = im.size
            boxes = voc_boxes(ann / f"{src.stem}.xml", w, h)
            labels_txt = "\n".join(yolo_line(b, w, h) for b in boxes)
            (lbl_dir / f"{src.stem}.txt").write_text(
                labels_txt + ("\n" if labels_txt else ""), encoding="utf-8"
            )
            jobs.append((src, img_dir / src.name))
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(lambda ab: _copy_one(*ab), jobs))
        print(f"[prepare] {split}: {len(files)} images, {sum(1 for _ in (lbl_dir).glob('*.txt'))} labels")
    yaml = images_root / "data.yaml"
    yaml.write_text(
        f"path: {images_root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n  0: person\n",
        encoding="utf-8",
    )
    manifest = {
        "seed": SEED,
        "train_n": len(tr),
        "val_n": len(va),
        "test_n": len(te),
        "train": [p.name for p in tr],
        "val": [p.name for p in va],
        "test": [p.name for p in te],
        "data_yaml": str(yaml),
    }
    (work / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[prepare] data yaml -> {yaml}")


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #

def train(work: Path, weights: Path, epochs: int, batch: int, device: str) -> Path:
    import os
    os.environ.setdefault("YOLO_OFFLINE", "1")
    from ultralytics import YOLO

    yaml = work / "data/data.yaml"
    out_project = work / "runs"
    model = YOLO(str(weights))
    result = model.train(
        data=str(yaml),
        epochs=epochs,
        patience=max(10, epochs // 2),
        imgsz=640,
        batch=batch,
        device=device,
        workers=8,
        cache="ram",
        amp=False,
        seed=SEED,
        deterministic=True,
        pretrained=True,
        cos_lr=True,
        close_mosaic=10,
        val=True,
        plots=False,
        save=True,
        project=str(out_project),
        name="yolo26n_llvip_reviewed350",
        exist_ok=True,
        verbose=True,
    )
    save_dir = Path(getattr(result, "save_dir", out_project / "yolo26n_llvip_reviewed350"))
    best = save_dir / "weights/best.pt"
    print(f"[train] best.pt -> {best} (exists={best.exists()})")
    return best


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #

def bbox_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def greedy_match(preds: np.ndarray, gts: np.ndarray) -> int:
    """按 preds 给定顺序贪心一对一匹配，IoU>=0.5 算匹配。"""
    if len(preds) == 0 or len(gts) == 0:
        return 0
    ious = bbox_iou(preds, gts)
    used = np.zeros(len(gts), dtype=bool)
    matched = 0
    for i in range(len(preds)):
        cand = np.where((~used) & (ious[i] >= 0.5))[0]
        if cand.size:
            j = cand[int(np.argmax(ious[i, cand]))]
            used[j] = True
            matched += 1
    return matched


def ap50_from_records(records: list[tuple[float, int]], n_gt: int) -> float:
    """records: [(score, is_tp)]，按分数全局排序算 101 点 AP50。"""
    if n_gt <= 0 or not records:
        return 0.0
    records = sorted(records, key=lambda x: x[0], reverse=True)
    tps = np.cumsum([r[1] for r in records])
    fps = np.cumsum([1 - r[1] for r in records])
    rec = tps / n_gt
    prec = tps / np.maximum(tps + fps, 1e-9)
    # 101 点插值（COCO 风格）
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        p = prec[rec >= r]
        ap += float(p.max()) if p.size else 0.0
    return round(ap / 101.0, 4)


def evaluate(
    work: Path,
    weights: Path,
    tag: str,
    conf_low: float,
    imgsz: int,
    device: str,
    batch: int,
    out_dir: Path,
) -> dict[str, Any]:
    import os
    os.environ.setdefault("YOLO_OFFLINE", "1")
    from ultralytics import YOLO

    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    test_files = manifest["test"]
    img_dir = work / "data/images/test"
    ann = LLVIP / "Annotations"
    gts_by_stem: dict[str, np.ndarray] = {}
    for name in test_files:
        stem = Path(name).stem
        with Image.open(img_dir / name) as im:
            w, h = im.size
        b = voc_boxes(ann / f"{stem}.xml", w, h)
        gts_by_stem[stem] = np.asarray(b, dtype=np.float32).reshape(-1, 4)

    model = YOLO(str(weights))
    preds_by_stem: dict[str, list[tuple[np.ndarray, float]]] = {}
    t0 = time.time()
    for start in range(0, len(test_files), batch):
        batch_files = [str(img_dir / n) for n in test_files[start:start + batch]]
        results = model.predict(
            batch_files,
            imgsz=imgsz,
            conf=conf_low,
            iou=0.7,
            classes=[0],
            device=device,
            batch=batch,
            verbose=False,
            max_det=300,
        )
        for name, r in zip(test_files[start:start + batch], results):
            stem = Path(name).stem
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                preds_by_stem[stem] = []
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            scores = boxes.conf.detach().cpu().numpy().astype(np.float32)
            preds_by_stem[stem] = [(xyxy[i], float(scores[i])) for i in range(len(scores))]
    elapsed = time.time() - t0

    # 固定阈值指标 + AP50 记录
    threshold_metrics: dict[str, Any] = {}
    n_gt_total = sum(len(v) for v in gts_by_stem.values())
    for thr in THRESHOLDS:
        if thr < conf_low:
            continue
        gt_total = pred_total = matched_total = zero_pred = 0
        for stem in test_files:
            s = Path(stem).stem
            gts = gts_by_stem[s]
            allp = sorted(preds_by_stem.get(s, []), key=lambda x: x[1], reverse=True)
            pboxes = np.asarray([p[0] for p in allp if p[1] >= thr], dtype=np.float32).reshape(-1, 4)
            m = greedy_match(pboxes, gts)
            gt_total += len(gts)
            pred_total += len(pboxes)
            matched_total += m
            if len(gts) > 0 and len(pboxes) == 0:
                zero_pred += 1
        rec = matched_total / gt_total if gt_total else 0.0
        prec = matched_total / pred_total if pred_total else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        threshold_metrics[f"{thr:.2f}"] = {
            "gt": gt_total, "pred": pred_total, "matched": matched_total,
            "add": gt_total - matched_total, "delete": pred_total - matched_total,
            "recall": round(rec, 4), "precision": round(prec, 4),
            "f1": round(f1, 4), "zero_rate": round(zero_pred / len(test_files), 4),
        }

    # AP50：每图按 score 降序贪心匹配，记录每个预测 TP/FP，再全局算 AP
    records: list[tuple[float, int]] = []
    for name in test_files:
        s = Path(name).stem
        gts = gts_by_stem[s]
        preds = sorted(preds_by_stem.get(s, []), key=lambda x: x[1], reverse=True)
        used = np.zeros(len(gts), dtype=bool)
        for box, score in preds:
            ious = bbox_iou(box[None, :], gts)[0] if len(gts) else np.zeros(0, np.float32)
            cand = np.where((~used) & (ious >= 0.5))[0]
            if cand.size:
                j = cand[int(np.argmax(ious[cand]))]
                used[j] = True
                records.append((score, 1))
            else:
                records.append((score, 0))
    ap50 = ap50_from_records(records, n_gt_total)

    result = {
        "tag": tag,
        "weights": str(weights),
        "test_images": len(test_files),
        "gt_total": n_gt_total,
        "conf_low": conf_low,
        "imgsz": imgsz,
        "iou_nms": 0.7,
        "elapsed_s": round(elapsed, 2),
        "images_per_s": round(len(test_files) / elapsed, 2) if elapsed > 0 else None,
        "ap50": ap50,
        "thresholds": threshold_metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{tag}.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("wrote", out_path)
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("prepare", "train", "eval"))
    ap.add_argument("--work", default=str(WORK_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--weights", default="")
    ap.add_argument("--tag", default="model")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf-low", type=float, default=0.01)
    ap.add_argument("--device", default="0")
    ap.add_argument("--train-n", type=int, default=TRAIN_N)
    ap.add_argument("--val-n", type=int, default=VAL_N)
    args = ap.parse_args()
    work = Path(args.work)
    out_dir = Path(args.out_dir)
    if args.command == "prepare":
        prepare(work, args.train_n, args.val_n)
    elif args.command == "train":
        weights = Path(args.weights) if args.weights else WEIGHTS_DEFAULT
        train(work, weights, args.epochs, args.batch, args.device)
    else:
        if not args.weights:
            raise SystemExit("eval 需要 --weights")
        evaluate(
            work, Path(args.weights), args.tag, args.conf_low,
            args.imgsz, args.device, args.batch, out_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
