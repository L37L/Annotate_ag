#!/usr/bin/env python
"""实验：用 LLVIP 已复核官方标注微调 SAM3，并在更多新图上对比微调前后效果。

协议与 `scripts/exp_yolo26_llvip_finetune.py` 对齐：
  - 已复核训练数据：LLVIP visible/train 固定随机抽 350 张（seed=42），
    前 300 张 train、后 50 张 val（用 val 选最优 epoch / 观察收敛）；
  - 新标注测试集：`benchmarks/regression_v1.json` 中 LLVIP visible/test 848 张
    （848 > 300，且与 visible/train 无重叠）；
  - 训练类别/提示词：person（文本提示）；
  - 指标：IoU=0.5 一对一贪心匹配，固定阈值 P/R/F1 与 AP50。

SAM3 微调方式（本次测试的成本/收益折中）：
  - 冻结 vision backbone + language backbone（807.8M 参数）；
  - 训练 transformer encoder/decoder、geometry encoder、dot-product scoring
    （30.4M 参数，约占 3.6%）；
  - 训练图先按评测一致的 1008x1008 预处理并缓存最后一层视觉特征
    （1,256,72,72）与位置编码，训练时不再跑 backbone，单步 ~0.4s；
  - 保存的 delta 权重只含 30.4M 可训练参数，评测时先加载基础 `sam3.pt`
    再覆盖 delta。
  - 官方 SAM3 ViT 的 fused MLP 只在 `no_grad` 下可用，本脚本在运行时把
    训练态替换为等价的 linear+GELU，不改动 sam3-main 源码。

用法（drop 环境，无需手工设置 PYTHONPATH，脚本会注入 sam3-main 路径）：
  python scripts/exp_sam3_llvip_finetune.py prepare
  python scripts/exp_sam3_llvip_finetune.py train --epochs 10
  python scripts/exp_sam3_llvip_finetune.py eval --tag before
  python scripts/exp_sam3_llvip_finetune.py eval --delta WORK/checkpoints/best.pt --tag after
  python scripts/exp_sam3_llvip_finetune.py bench
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
SAM3_ROOT = Path("/media/ddc/新加卷/hys/ljf/sam3-main")
SAM3_CKPT = SAM3_ROOT / "sam3.pt"
SAM3_BPE = SAM3_ROOT / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
LLVIP = Path("/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP")
YOLO_DATA = Path("/home/ddc/experiments/annotate_ag_yolo26_llvip/data")
MANIFEST = ROOT / "benchmarks/regression_v1.json"
WORK_DEFAULT = Path("/home/ddc/experiments/annotate_ag_sam3_llvip")
OUT_DEFAULT = ROOT / "data/experiments/sam3_llvip"
SEED = 42
TRAIN_N = 300
VAL_N = 50
RESOLUTION = 1008
PROMPT = "person"
THRESHOLDS = (0.1, 0.25, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
CONF_LOW = 0.01


# --------------------------------------------------------------------------- #
# 环境 / SAM3 导入
# --------------------------------------------------------------------------- #

def setup_sam3() -> None:
    """注入 sam3-main 路径、pkg_resources 替身和训练态 fused MLP 回退。"""
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    for p in (SAM3_ROOT, ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        import importlib.util

        def resource_filename(package_or_requirement, resource_name):
            spec = importlib.util.find_spec(str(package_or_requirement))
            if spec is None or not spec.submodule_search_locations:
                raise ModuleNotFoundError(package_or_requirement)
            return str(Path(next(iter(spec.submodule_search_locations))) / resource_name)

        shim = types.ModuleType("pkg_resources")
        shim.resource_filename = resource_filename  # type: ignore[attr-defined]
        sys.modules["pkg_resources"] = shim

    import torch
    import torch.nn.functional as F

    import sam3.model.vitdet as vitdet
    import sam3.perflib.fused as fused

    if getattr(fused, "_exp_train_patch", False):
        return
    orig_addmm_act = fused.addmm_act

    def addmm_act(activation, linear, mat1):
        if torch.is_grad_enabled():
            y = linear(mat1)
            if activation in (torch.nn.GELU, F.gelu):
                return F.gelu(y)
            if activation in (torch.nn.ReLU, F.relu):
                return F.relu(y)
            return activation()(y)
        return orig_addmm_act(activation, linear, mat1)

    fused.addmm_act = addmm_act
    vitdet.addmm_act = addmm_act
    fused._exp_train_patch = True  # type: ignore[attr-defined]


def torch_modules():
    setup_sam3()
    import torch
    return torch


def build_model(device: str, eval_mode: bool, enable_segmentation: bool = False):
    torch = torch_modules()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.utils.misc import copy_data_to_device  # noqa: F401

    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_sam3_image_model(
        bpe_path=str(SAM3_BPE),
        device="cuda",  # model_builder 只认精确 "cuda"，当前卡已由 set_device 指定
        eval_mode=eval_mode,
        checkpoint_path=str(SAM3_CKPT),
        load_from_HF=False,
        enable_segmentation=enable_segmentation,
    )
    return model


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


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare(work: Path) -> None:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    test_names = list(data["datasets"]["llvip"]["images"])
    train_files = sorted((LLVIP / "visible/train").glob("*.jpg"))
    rng = random.Random(SEED)
    picked = sorted(rng.sample(train_files, TRAIN_N + VAL_N))
    splits = {
        "train": picked[:TRAIN_N],
        "val": picked[TRAIN_N:TRAIN_N + VAL_N],
        "test": [LLVIP / "visible/test" / n for n in test_names],
    }
    ann_dir = work / "data/ann"
    ann_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "seed": SEED,
        "resolution": RESOLUTION,
        "prompt": PROMPT,
        "splits": {},
    }
    for split, files in splits.items():
        img_dir = work / "images" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": PROMPT}],
        }
        ann_id = 0
        for idx, src in enumerate(files):
            src = Path(src)
            dst = img_dir / src.name
            if not dst.exists():
                cand = YOLO_DATA / "images" / split / src.name
                _link_or_copy(cand if cand.exists() else src, dst)
            with Image.open(dst) as im:
                w, h = im.size
            boxes = voc_boxes(LLVIP / "Annotations" / f"{src.stem}.xml", w, h)
            coco["images"].append(
                {"id": idx, "file_name": src.name, "width": w, "height": h}
            )
            for x1, y1, x2, y2 in boxes:
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": idx,
                        "category_id": 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                        "iscrowd": 0,
                        "segmentation": [],
                    }
                )
                ann_id += 1
        ann_path = ann_dir / f"{split}.json"
        ann_path.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
        manifest["splits"][split] = {
            "n_images": len(coco["images"]),
            "n_boxes": len(coco["annotations"]),
            "ann_file": str(ann_path),
            "img_dir": str(img_dir),
            "images": [Path(p).name for p in files],
        }
        print(
            f"[prepare] {split}: {len(coco['images'])} images, "
            f"{len(coco['annotations'])} boxes -> {ann_path}"
        )
    (work / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[prepare] manifest -> {work / 'manifest.json'}")


def load_manifest(work: Path) -> dict[str, Any]:
    p = work / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"缺少 {p}，请先运行 prepare")
    return json.loads(p.read_text(encoding="utf-8"))


def load_gt(split_info: dict[str, Any]) -> dict[int, np.ndarray]:
    coco = json.loads(Path(split_info["ann_file"]).read_text(encoding="utf-8"))
    boxes_by_img: dict[int, list[list[float]]] = {}
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        boxes_by_img.setdefault(int(ann["image_id"]), []).append(
            [x, y, x + w, y + h]
        )
    return {
        int(img["id"]): np.asarray(boxes_by_img.get(int(img["id"]), []), dtype=np.float32).reshape(-1, 4)
        for img in coco["images"]
    }


def load_gt_by_class(split_info: dict[str, Any],
                     class_specs: list[dict[str, str]]) -> dict[str, dict[int, np.ndarray]]:
    """按类别读取 COCO GT，返回 class_name -> {coco_image_id -> boxes}。"""
    coco = json.loads(Path(split_info["ann_file"]).read_text(encoding="utf-8"))
    prompt_to_class = {str(c["prompt"]).strip().lower(): c["name"] for c in class_specs}
    class_to_cat: dict[str, int] = {}
    for cat in coco.get("categories", []):
        cname = str(cat.get("class_name") or "").strip()
        cid = int(cat["id"])
        matched = None
        for c in class_specs:
            if cname and c["name"] == cname:
                matched = c["name"]
                break
        if matched is None:
            matched = prompt_to_class.get(str(cat.get("name") or "").strip().lower())
        if matched is not None:
            class_to_cat[matched] = cid
    out: dict[str, dict[int, np.ndarray]] = {}
    img_ids = [int(im["id"]) for im in coco.get("images", [])]
    for c in class_specs:
        name = c["name"]
        cat_id = class_to_cat.get(name)
        by_img: dict[int, list[list[float]]] = {iid: [] for iid in img_ids}
        if cat_id is not None:
            for ann in coco.get("annotations", []):
                if int(ann.get("category_id", -1)) != cat_id:
                    continue
                iid = int(ann["image_id"])
                if iid not in by_img:
                    continue
                x, y, w, h = ann["bbox"]
                by_img[iid].append([x, y, x + w, y + h])
        out[name] = {
            iid: np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
            for iid, boxes in by_img.items()
        }
    return out


# --------------------------------------------------------------------------- #
# 训练：冻结 backbone + 缓存特征
# --------------------------------------------------------------------------- #

def make_eval_transform(torch):
    from torchvision.transforms import v2

    return v2.Compose(
        [
            v2.ToDtype(torch.uint8, scale=True),
            v2.Resize((RESOLUTION, RESOLUTION)),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def train_make_transforms():
    torch_modules()
    from sam3.train.transforms.basic_for_api import (
        ComposeAPI,
        NormalizeAPI,
        RandomResizeAPI,
        ToTensorAPI,
    )

    return [
        ComposeAPI(
            [
                RandomResizeAPI(
                    sizes=[RESOLUTION],
                    consistent_transform=False,
                    max_size=None,
                    square=True,
                ),
                ToTensorAPI(),
                NormalizeAPI(
                    mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
                ),
            ]
        )
    ]


def build_loss():
    torch_modules()
    from sam3.train.loss.loss_fns import Boxes, IABCEMdetr
    from sam3.train.loss.sam3_loss import Sam3LossWrapper
    from sam3.train.matcher import (
        BinaryHungarianMatcherV2,
        BinaryOneToManyMatcher,
    )

    matcher = BinaryHungarianMatcherV2(
        focal=True,
        cost_class=2.0,
        cost_bbox=5.0,
        cost_giou=2.0,
        alpha=0.25,
        gamma=2,
        stable=False,
    )
    o2m_matcher = BinaryOneToManyMatcher(alpha=0.3, threshold=0.4, topk=4)
    return Sam3LossWrapper(
        loss_fns_find=[
            Boxes(weight_dict={"loss_bbox": 5.0, "loss_giou": 2.0}),
            IABCEMdetr(
                pos_weight=10.0,
                weight_dict={"loss_ce": 20.0, "presence_loss": 20.0},
                gamma=2,
                weak_loss=False,
                alpha=0.25,
                pad_n_queries=200,
                pad_scale_pos=1.0,
                use_presence=True,
                pos_focal=False,
            ),
        ],
        normalization="local",  # 单卡；与 global 在 world_size=1 等价，避免初始化 dist
        matcher=matcher,
        o2m_matcher=o2m_matcher,
        o2m_weight=2.0,
        use_o2m_matcher_on_o2m_aux=False,
        scale_by_find_batch_size=True,
    )


def manifest_classes(manifest: dict[str, Any]) -> list[dict[str, str]]:
    """读取 manifest 的类别/提示词；旧单类 manifest 回退到全局 PROMPT。"""
    out = []
    for item in manifest.get("classes") or []:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("class_name") or "")
            prompt = str(item.get("prompt") or manifest.get("prompt") or name)
            if name:
                out.append({"name": name, "prompt": prompt})
    if not out:
        pmap = manifest.get("prompt_map") or {}
        for name, prompt in pmap.items():
            out.append({"name": str(name), "prompt": str(prompt)})
    if not out:
        out.append({"name": "default", "prompt": str(manifest.get("prompt") or PROMPT)})
    return out


def _report_progress(args, payload: dict[str, Any]) -> None:
    callback = getattr(args, "progress_callback", None)
    if callback is None:
        return
    try:
        callback(payload)
    except Exception as exc:  # noqa: BLE001
        # 进度回写失败不能中断训练
        print(f"[progress] callback failed: {exc}", flush=True)


def precompute_train_records(
    work: Path, manifest: dict[str, Any], model, device: str,
    limit: int | None = None, progress=None,
):
    torch = torch_modules()
    from sam3.model.geometry_encoders import Prompt  # noqa: F401
    from sam3.model.utils.misc import copy_data_to_device
    from sam3.train.data.collator import collate_fn_api
    from sam3.train.data.sam3_image_dataset import Sam3ImageDataset

    split = manifest["splits"]["train"]
    ds = Sam3ImageDataset(
        img_folder=split["img_dir"],
        ann_file=split["ann_file"],
        transforms=train_make_transforms(),
        max_ann_per_img=500000,
        multiplier=1,
        training=True,
        load_segmentation=False,
        max_train_queries=50000,
        max_val_queries=50000,
        use_caching=False,
        limit_ids=limit,
    )
    model.eval()
    dev = torch.device(device)
    text_cache: dict[tuple[str, ...], dict[str, Any]] = {}

    def encode_texts(texts) -> dict[str, Any]:
        key = tuple(str(t) for t in texts)
        if key not in text_cache:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                text_cache[key] = {
                    k: v.detach()
                    for k, v in model.backbone.forward_text(list(key), device=dev).items()
                    if torch.is_tensor(v)
                }
        return text_cache[key]

    records = []
    t0 = time.time()
    n = len(ds)
    for i in range(n):
        dp = ds[i]
        b = copy_data_to_device(
            collate_fn_api([dp], dict_key="all", with_seg_masks=False)["all"], dev
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bo = model.backbone.forward_image(b.img_batch)
            feat = (
                bo["backbone_fpn"][-1].detach(),
                bo["vision_pos_enc"][-1].detach(),
            )
        find_input = b.find_inputs[0]
        find_target = b.find_targets[0]
        target = model.back_convert(find_target)
        text_out_i = encode_texts(b.find_text_batch)
        records.append((find_input, find_target, target, feat, text_out_i))
        if progress is not None and ((i + 1) % 10 == 0 or i + 1 == n):
            progress({"phase": "precompute", "done": i + 1, "total": n})
        if (i + 1) % 50 == 0 or i + 1 == n:
            print(
                f"[precompute] {i + 1}/{n}  {time.time() - t0:.1f}s",
                flush=True,
            )
    return records, text_cache, time.time() - t0


def make_optimizer(model, lr: float, wd: float):
    torch = torch_modules()
    ln_param_ids = set()
    for m in model.modules():
        if isinstance(m, torch.nn.LayerNorm):
            for p in m.parameters(recurse=False):
                ln_param_ids.add(id(p))
    decay, no_decay = [], []
    names_decay, names_no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or id(p) in ln_param_ids or name.endswith(".bias"):
            no_decay.append(p)
            names_no_decay.append(name)
        else:
            decay.append(p)
            names_decay.append(name)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "lr": lr, "weight_decay": wd},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    return opt, names_decay + names_no_decay, len(decay), len(no_decay)


def _boxes_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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


def _greedy_match(preds: np.ndarray, gts: np.ndarray) -> int:
    if len(preds) == 0 or len(gts) == 0:
        return 0
    ious = _boxes_iou(preds, gts)
    used = np.zeros(len(gts), dtype=bool)
    matched = 0
    for i in range(len(preds)):
        cand = np.where((~used) & (ious[i] >= 0.5))[0]
        if cand.size:
            j = cand[int(np.argmax(ious[i, cand]))]
            used[j] = True
            matched += 1
    return matched


def _ap50_from_records(records: list[tuple[float, int]], n_gt: int) -> float:
    if n_gt <= 0 or not records:
        return 0.0
    records = sorted(records, key=lambda x: x[0], reverse=True)
    tps = np.cumsum([r[1] for r in records])
    fps = np.cumsum([1 - r[1] for r in records])
    rec = tps / n_gt
    prec = tps / np.maximum(tps + fps, 1e-9)
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        p = prec[rec >= r]
        ap += float(p.max()) if p.size else 0.0
    return round(ap / 101.0, 4)


def summarize_predictions(
    preds_by_img: dict[int, list[tuple[np.ndarray, float]]],
    gt_by_img: dict[int, np.ndarray],
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> dict[str, Any]:
    n_images = len(gt_by_img)
    n_gt_total = int(sum(len(v) for v in gt_by_img.values()))
    threshold_metrics: dict[str, Any] = {}
    for thr in thresholds:
        gt_total = pred_total = matched_total = zero_pred = 0
        for img_id, gts in gt_by_img.items():
            allp = sorted(preds_by_img.get(img_id, []), key=lambda x: x[1], reverse=True)
            pboxes = np.asarray(
                [p[0] for p in allp if p[1] >= thr], dtype=np.float32
            ).reshape(-1, 4)
            m = _greedy_match(pboxes, gts)
            gt_total += len(gts)
            pred_total += len(pboxes)
            matched_total += m
            if len(gts) > 0 and len(pboxes) == 0:
                zero_pred += 1
        rec = matched_total / gt_total if gt_total else 0.0
        prec = matched_total / pred_total if pred_total else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        threshold_metrics[f"{thr:.2f}"] = {
            "gt": gt_total,
            "pred": pred_total,
            "matched": matched_total,
            "add": gt_total - matched_total,
            "delete": pred_total - matched_total,
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "zero_rate": round(zero_pred / n_images, 4) if n_images else 0.0,
        }
    records: list[tuple[float, int]] = []
    for img_id, gts in gt_by_img.items():
        preds = sorted(preds_by_img.get(img_id, []), key=lambda x: x[1], reverse=True)
        used = np.zeros(len(gts), dtype=bool)
        for box, score in preds:
            ious = _boxes_iou(box[None, :], gts)[0] if len(gts) else np.zeros(0, np.float32)
            cand = np.where((~used) & (ious >= 0.5))[0]
            if cand.size:
                j = cand[int(np.argmax(ious[cand]))]
                used[j] = True
                records.append((score, 1))
            else:
                records.append((score, 0))
    return {
        "test_images": n_images,
        "gt_total": n_gt_total,
        "ap50": _ap50_from_records(records, n_gt_total),
        "thresholds": threshold_metrics,
    }


def _nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.6,
    containment_threshold: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """与 worker/ops/annotate_batch.py nms 对齐的框级贪心抑制。

    无 mask 时只用框 IoU 和包含度（交集 / 较小框面积）。
    """
    if len(boxes) == 0:
        return boxes, scores
    order = np.argsort(-scores)
    kept: list[int] = []
    for i in order:
        b = boxes[i]
        area_b = max(0.0, (b[2] - b[0])) * max(0.0, (b[3] - b[1]))
        dup = False
        for j in kept:
            k = boxes[j]
            inter = max(0.0, min(b[2], k[2]) - max(b[0], k[0])) * max(
                0.0, min(b[3], k[3]) - max(b[1], k[1])
            )
            if inter <= 0:
                continue
            area_k = max(0.0, (k[2] - k[0])) * max(0.0, (k[3] - k[1]))
            union = area_b + area_k - inter
            iou = inter / union if union > 0 else 0.0
            min_area = min(area_b, area_k)
            contain = inter / min_area if min_area > 0 else 0.0
            if iou > iou_threshold or contain > containment_threshold:
                dup = True
                break
        if not dup:
            kept.append(int(i))
    idx = np.asarray(kept, dtype=np.int64)
    return boxes[idx], scores[idx]


def _extract_boxes_probs(out, torch):
    """从 SAM3 forward_grounding 输出取第 0 张图的 boxes 与 presence 加权分数。"""
    boxes = out["pred_boxes_xyxy"][0].float()
    logits = out["pred_logits"]
    if logits.dim() == 3 and logits.shape[-1] == 1:
        logits = logits.squeeze(-1)
    pres = out["presence_logit_dec"]
    if pres.dim() == 3:
        pres = pres.reshape(pres.shape[0], -1)
    if pres.dim() == 2:
        pres = pres[:, :1]
    else:
        pres = pres.reshape(-1, 1)
    probs = (logits.sigmoid() * pres.sigmoid())[0].float()
    return boxes, probs


def _predict_one(model, transform, text_out, image: Image.Image, device: str, find_stage, torch):
    """对单张 PIL 图做 bbox-only 前向，返回像素框与分数（numpy）。"""
    dev = torch.device(device)
    w, h = image.size
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x = transform(v2_to_image(torch, image)).unsqueeze(0).to(dev)
        bo = model.backbone.forward_image(x)
        backbone_out = dict(bo)
        backbone_out.update(text_out)
        out = model.forward_grounding(
            backbone_out=backbone_out,
            find_input=find_stage,
            geometric_prompt=model._get_dummy_prompt(),
            find_target=None,
        )
        boxes, probs = _extract_boxes_probs(out, torch)
    boxes_np = boxes.detach().cpu().numpy()
    scores_np = probs.detach().cpu().numpy()
    # 归一化 xyxy -> 原图像素，裁剪到图像范围
    boxes_np[:, [0, 2]] *= w
    boxes_np[:, [1, 3]] *= h
    boxes_np[:, [0, 2]] = np.clip(boxes_np[:, [0, 2]], 0, w)
    boxes_np[:, [1, 3]] = np.clip(boxes_np[:, [1, 3]], 0, h)
    keep = scores_np >= CONF_LOW
    boxes_np, scores_np = boxes_np[keep], scores_np[keep]
    return _nms_boxes(boxes_np, scores_np)


def v2_to_image(torch, image: Image.Image):
    from torchvision.transforms import v2

    return v2.functional.to_image(image)


def make_find_stage(device: str, torch):
    from sam3.model.data_misc import FindStage

    dev = torch.device(device)
    return FindStage(
        img_ids=torch.tensor([0], device=dev, dtype=torch.long),
        text_ids=torch.tensor([0], device=dev, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )


def eval_model(
    model,
    split_info: dict[str, Any],
    gt_by_img: dict[int, np.ndarray],
    device: str,
    *,
    text_out=None,
    transform=None,
    limit: int | None = None,
) -> tuple[dict[int, list[tuple[np.ndarray, float]]], float]:
    torch = torch_modules()
    model.eval()
    dev = torch.device(device)
    if transform is None:
        transform = make_eval_transform(torch)
    if text_out is None:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            text_out = {
                k: v.detach()
                for k, v in model.backbone.forward_text([PROMPT], device=dev).items()
                if torch.is_tensor(v)
            }
    find_stage = make_find_stage(device, torch)
    img_dir = Path(split_info["img_dir"])
    names = list(split_info["images"])
    if limit is not None:
        names = names[:limit]
    t0 = time.time()
    preds_by_img: dict[int, list[tuple[np.ndarray, float]]] = {}
    for i, name in enumerate(names):
        img = ImageOps.exif_transpose(Image.open(img_dir / name)).convert("RGB")
        boxes, scores = _predict_one(
            model, transform, text_out, img, device, find_stage, torch
        )
        preds_by_img[i] = [(boxes[j], float(scores[j])) for j in range(len(scores))]
    elapsed = time.time() - t0
    return preds_by_img, elapsed


def save_delta(model, trainable_names: set[str], path: Path, meta: dict[str, Any]) -> int:
    torch = torch_modules()
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if k in trainable_names
    }
    payload = {"model": state, "meta": meta}
    torch.save(payload, path)
    return path.stat().st_size


def load_delta(model, delta_path: Path) -> None:
    torch = torch_modules()
    payload = torch.load(str(delta_path), map_location="cpu", weights_only=False)
    state = payload["model"] if "model" in payload else payload
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"delta 中有未知 key: {unexpected[:5]}")
    # backbone 不在 delta 中，缺失属正常；只要求 Transformer/head 等 key 对齐
    print(
        f"[delta] loaded {delta_path} ({len(state)} tensors, missing={len(missing)})"
    )


def train(args, work: Path) -> None:
    torch = torch_modules()
    from sam3.model.geometry_encoders import Prompt
    from sam3.model.model_misc import SAM3Output
    from sam3.train.optim.schedulers import InverseSquareRootParamScheduler

    manifest = load_manifest(work)
    device = args.device
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[train] device={torch.cuda.get_device_name(torch.device(device))} epochs={args.epochs} lr={args.lr}")
    t_build0 = time.time()
    model = build_model(device=device, eval_mode=False, enable_segmentation=False)
    build_s = time.time() - t_build0

    total_params = sum(p.numel() for p in model.parameters())
    frozen_params = 0
    for name, p in model.named_parameters():
        if name.startswith("backbone."):
            p.requires_grad_(False)
            frozen_params += p.numel()
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[train] total={total_params / 1e6:.1f}M frozen={frozen_params / 1e6:.1f}M "
        f"trainable={trainable_params / 1e6:.1f}M ({trainable_params / total_params * 100:.1f}%)",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    records, text_cache, precompute_s = precompute_train_records(
        work, manifest, model, device, limit=args.limit_train,
        progress=getattr(args, "progress_callback", None),
    )
    peak_precompute_gb = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"[train] precomputed {len(records)} records in {precompute_s:.1f}s, "
        f"peak mem {peak_precompute_gb:.2f}GB",
        flush=True,
    )

    loss_fn = build_loss()
    opt, opt_names, n_decay, n_no_decay = make_optimizer(model, args.lr, args.wd)
    scheduler = InverseSquareRootParamScheduler(
        base_lr=args.lr,
        warmup_steps=args.warmup,
        cooldown_steps=args.cooldown,
        timescale=args.timescale,
    )
    print(
        f"[train] optimizer groups: decay={n_decay} ({len([n for n in opt_names if n in opt_names[:n_decay]])}) "
        f"no_decay={n_no_decay}",
        flush=True,
    )

    # val 数据一次预处理进内存（GPU），每个 epoch 按类别复用来选最优 epoch
    torch.backends.cudnn.benchmark = True
    class_specs = manifest_classes(manifest)
    prompt_map = {c["name"]: c["prompt"] for c in class_specs}
    val_split = manifest["splits"]["val"]
    val_transform = make_eval_transform(torch)
    val_gt_by_class = load_gt_by_class(val_split, class_specs)
    val_names = list(val_split["images"])
    if args.val_limit is not None:
        val_names = val_names[: args.val_limit]
        val_gt_by_class = {
            name: {i: gt.get(i, np.zeros((0, 4), np.float32)) for i in range(len(val_names))}
            for name, gt in val_gt_by_class.items()
        }
    else:
        # 推理输出用 0..len(val_names)-1 的本地下标，这里补齐/对齐
        val_gt_by_class = {
            name: {i: gt.get(i, np.zeros((0, 4), np.float32)) for i in range(len(val_names))}
            for name, gt in val_gt_by_class.items()
        }
    val_img_dir = Path(val_split["img_dir"])
    val_tensors = []
    val_sizes = []
    for name in val_names:
        img = ImageOps.exif_transpose(Image.open(val_img_dir / name)).convert("RGB")
        val_sizes.append(img.size)
        x = val_transform(v2_to_image(torch, img))
        val_tensors.append(x)
    dev = torch.device(device)
    find_stage = make_find_stage(device, torch)

    def encode_text(text: str) -> dict[str, Any]:
        key = (str(text),)
        if key not in text_cache:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                text_cache[key] = {
                    k: v.detach()
                    for k, v in model.backbone.forward_text(list(key), device=dev).items()
                    if torch.is_tensor(v)
                }
        return text_cache[key]

    def val_predictions(text_out_cur: dict[str, Any]):
        model.eval()
        out_preds: dict[int, list[tuple[np.ndarray, float]]] = {}
        with torch.inference_mode():
            for i, x in enumerate(val_tensors):
                x_gpu = x.unsqueeze(0).to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    bo = model.backbone.forward_image(x_gpu)
                    backbone_out = dict(bo)
                    backbone_out.update(text_out_cur)
                    out = model.forward_grounding(
                        backbone_out=backbone_out,
                        find_input=find_stage,
                        geometric_prompt=model._get_dummy_prompt(),
                        find_target=None,
                    )
                    boxes, probs = _extract_boxes_probs(out, torch)
                w, h = val_sizes[i]
                b = boxes.detach().cpu().numpy()
                b[:, [0, 2]] = np.clip(b[:, [0, 2]] * w, 0, w)
                b[:, [1, 3]] = np.clip(b[:, [1, 3]] * h, 0, h)
                s = probs.detach().cpu().numpy()
                keep = s >= CONF_LOW
                b, s = _nms_boxes(b[keep], s[keep])
                out_preds[i] = [(b[j], float(s[j])) for j in range(len(s))]
        return out_preds

    def measure_val():
        t0 = time.time()
        per_class: dict[str, Any] = {}
        thr_values = [f"{thr:.2f}" for thr in THRESHOLDS]
        thr_rows: dict[str, dict[str, float]] = {k: {"recall": 0.0, "precision": 0.0, "f1": 0.0}
                                                for k in thr_values}
        for c in class_specs:
            cname = c["name"]
            text_cur = encode_text(c["prompt"])
            preds = val_predictions(text_cur)
            gt_cur = val_gt_by_class.get(cname, {})
            m = summarize_predictions(preds, gt_cur)
            per_class[cname] = m
            for k in thr_values:
                row = m.get("thresholds", {}).get(k, {})
                thr_rows[k]["recall"] += float(row.get("recall", 0.0))
                thr_rows[k]["precision"] += float(row.get("precision", 0.0))
                thr_rows[k]["f1"] += float(row.get("f1", 0.0))
        nc = max(1, len(class_specs))
        for k in thr_values:
            for f in ("recall", "precision", "f1"):
                thr_rows[k][f] = round(thr_rows[k][f] / nc, 4)
        ap50 = float(np.mean([m["ap50"] for m in per_class.values()])) if per_class else 0.0
        return {
            "ap50": round(ap50, 4),
            "best_f1": round(max((v["f1"] for v in thr_rows.values()), default=0.0), 4),
            "best_threshold": 0.35,
            "default_f1": round(thr_rows.get("0.35", {}).get("f1", 0.0), 4),
            "thresholds": thr_rows,
            "per_class": per_class,
            "macro_ap50": round(ap50, 4),
            "elapsed_s": round(time.time() - t0, 2),
        }

    model.train()
    model.backbone.eval()
    # 记录训练态（不含验证的 backbone 前向）峰值
    torch.cuda.reset_peak_memory_stats()
    t_train0 = time.time()
    best_ap50 = -1.0
    best_epoch = -1
    epoch_stats = []
    ckpt_dir = work / "checkpoints"
    rng = random.Random(SEED)
    global_step = 0
    n = len(records)
    total_steps = max(1, n * args.epochs)
    _report_progress(args, {
        "phase": "training", "step": 0, "total": total_steps,
        "epoch": 0, "epochs": args.epochs,
    })
    for epoch in range(args.epochs):
        epoch_t0 = time.time()
        order = list(range(n))
        rng.shuffle(order)
        loss_sum = 0.0
        loss_count = 0
        step_times = []
        for i, idx in enumerate(order):
            tstep = time.time()
            find_input, find_target, target, feat, text_out_i = records[idx]
            opt.zero_grad(set_to_none=True)
            exact_epoch = epoch + i / n
            where = exact_epoch / args.epochs
            step = epoch * n + i
            lr = scheduler(step=step, where=where)
            for g in opt.param_groups:
                g["lr"] = lr
            model.train()
            model.backbone.eval()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                backbone_out = {
                    "backbone_fpn": [feat[0]],
                    "vision_pos_enc": [feat[1]],
                }
                backbone_out.update(text_out_i)
                gp = Prompt(
                    box_embeddings=find_input.input_boxes,
                    box_mask=find_input.input_boxes_mask,
                    box_labels=find_input.input_boxes_label,
                )
                out = model.forward_grounding(
                    backbone_out=backbone_out,
                    find_input=find_input,
                    find_target=find_target,
                    geometric_prompt=gp.clone(),
                )
                stages = SAM3Output(
                    iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE
                )
                stages.append([out])
                losses = loss_fn(stages, [target])
                loss = losses["core_loss"]
            if not torch.isfinite(loss):
                print(
                    f"[epoch {epoch} {i + 1}/{n}] skip non-finite loss: {loss.item()}",
                    flush=True,
                )
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=0.1,
            )
            if not torch.isfinite(grad_norm):
                print(
                    f"[epoch {epoch} {i + 1}/{n}] skip non-finite grad_norm: "
                    f"{float(grad_norm)}",
                    flush=True,
                )
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            global_step += 1
            loss_sum += float(loss.detach())
            loss_count += 1
            if (i + 1) % 10 == 0 or i + 1 == n:
                _report_progress(args, {
                    "phase": "training", "step": global_step,
                    "total": total_steps, "epoch": epoch, "epochs": args.epochs,
                })
            if i < 5 or (i + 1) % 50 == 0 or i + 1 == n:
                torch.cuda.synchronize()
                step_times.append(time.time() - tstep)
                print(
                    f"[epoch {epoch} {i + 1}/{n}] loss={loss_sum / loss_count:.2f} "
                    f"lr={lr:.2e} step_s={step_times[-1]:.2f}",
                    flush=True,
                )
        torch.cuda.synchronize()
        train_epoch_s = time.time() - epoch_t0
        mean_loss = loss_sum / max(loss_count, 1)
        _report_progress(args, {
            "phase": "validating", "step": global_step,
            "total": total_steps, "epoch": epoch, "epochs": args.epochs,
        })
        val_m = measure_val()
        # 取 val AP50 最高；同时记录 0.35 F1 便于观察
        ap50 = float(val_m["ap50"])
        f1_35 = float(val_m["thresholds"].get("0.35", {}).get("f1", 0.0))
        if ap50 > best_ap50:
            best_ap50 = ap50
            best_epoch = epoch
            meta = {
                "epoch": epoch,
                "val_ap50": ap50,
                "val_f1_035": f1_35,
                "train_loss": mean_loss,
                "trainable_params": trainable_params,
                "frozen_params": frozen_params,
                "prompt": class_specs[0]["prompt"] if len(class_specs) == 1 else "",
                "prompt_map": prompt_map,
                "classes": [c["name"] for c in class_specs],
                "resolution": RESOLUTION,
                "seed": SEED,
            }
            delta_size = save_delta(
                model, trainable_names, ckpt_dir / "best.pt", meta
            )
        else:
            delta_size = (ckpt_dir / "best.pt").stat().st_size
        epoch_stats.append(
            {
                "epoch": epoch,
                "train_loss": round(mean_loss, 4),
                "train_epoch_s": round(train_epoch_s, 2),
                "val_ap50": ap50,
                "val_f1_035": f1_35,
                "val_elapsed_s": val_m["elapsed_s"],
                "val_thresholds": val_m["thresholds"],
            }
        )
        last_size = save_delta(
            model,
            trainable_names,
            ckpt_dir / "last.pt",
            {
                "epoch": epoch,
                "val_ap50": ap50,
                "val_f1_035": f1_35,
                "train_loss": mean_loss,
                "prompt": class_specs[0]["prompt"] if len(class_specs) == 1 else "",
                "prompt_map": prompt_map,
                "classes": [c["name"] for c in class_specs],
                "resolution": RESOLUTION,
                "seed": SEED,
            },
        )
        print(
            f"[epoch {epoch} done] train_s={train_epoch_s:.1f} loss={mean_loss:.2f} "
            f"val_ap50={ap50:.4f} val_f1@.35={f1_35:.4f} best_epoch={best_epoch}",
            flush=True,
        )

    train_wall_s = time.time() - t_train0
    peak_train_gb = torch.cuda.max_memory_allocated() / 1e9
    if not epoch_stats:
        raise RuntimeError("没有任何 epoch 完成，未保存可用权重")
    if not (ckpt_dir / "last.pt").exists():
        last_size = save_delta(
            model,
            trainable_names,
            ckpt_dir / "last.pt",
            {"epoch": epoch_stats[-1]["epoch"], "prompt_map": prompt_map, "resolution": RESOLUTION},
        )
    result = {
        "device": torch.cuda.get_device_name(torch.device(device)),
        "train_config": {
            "epochs": args.epochs,
            "train_n": n,
            "val_n": len(val_names),
            "lr": args.lr,
            "weight_decay": args.wd,
            "warmup_steps": args.warmup,
            "cooldown_steps": args.cooldown,
            "timescale": args.timescale,
            "amp_dtype": "bfloat16",
            "prompt": class_specs[0]["prompt"] if len(class_specs) == 1 else "",
            "prompt_map": prompt_map,
            "classes": [c["name"] for c in class_specs],
            "resolution": RESOLUTION,
            "frozen": "backbone.vision_backbone + backbone.language_backbone",
            "trainable_modules": "transformer encoder/decoder + geometry_encoder + dot_prod_scoring",
        },
        "params": {
            "total": total_params,
            "frozen": frozen_params,
            "trainable": trainable_params,
            "trainable_ratio": round(trainable_params / total_params, 4),
        },
        "timing_s": {
            "model_build": round(build_s, 2),
            "precompute_features": round(precompute_s, 2),
            "training_wall": round(train_wall_s, 2),
            "training_wall_excl_val": round(
                sum(e["train_epoch_s"] for e in epoch_stats), 2
            ),
            "per_step_cached": round(
                sum(e["train_epoch_s"] for e in epoch_stats) / max(len(epoch_stats) * n, 1), 3
            ),
            "epochs_completed": len(epoch_stats),
        },
        "memory_gb": {
            "peak_precompute": round(peak_precompute_gb, 2),
            "peak_train": round(peak_train_gb, 2),
        },
        "checkpoint": {
            "delta_best": str(ckpt_dir / "best.pt"),
            "delta_last": str(ckpt_dir / "last.pt"),
            "delta_size_bytes": delta_size,
            "delta_last_size_bytes": last_size,
            "delta_params": len(trainable_names),
            "full_checkpoint_bytes": SAM3_CKPT.stat().st_size,
            "delta_to_full_ratio": round(
                delta_size / SAM3_CKPT.stat().st_size, 4
            ),
        },
        "best_epoch": best_epoch,
        "best_val_ap50": best_ap50,
        "val_per_class": val_m.get("per_class", {}) if epoch_stats else {},
        "epochs": epoch_stats,
    }
    out = work / "train_result.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[train] result -> {out}", flush=True)


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #

def eval_command(args, work: Path) -> None:
    torch = torch_modules()
    manifest = load_manifest(work)
    split_name = args.split
    split = manifest["splits"][split_name]
    gt = load_gt(split)
    device = args.device
    torch.cuda.set_device(device)
    t0 = time.time()
    model = build_model(
        device=device,
        eval_mode=True,
        enable_segmentation=False,
    )
    build_s = time.time() - t0
    if args.delta:
        load_delta(model, Path(args.delta))
    preds, elapsed = eval_model(
        model, split, gt, device, limit=args.limit
    )
    if args.limit is not None:
        gt = {i: gt[i] for i in range(args.limit)}
    metrics = summarize_predictions(preds, gt)
    result = {
        "tag": args.tag,
        "model": "sam3",
        "checkpoint_base": str(SAM3_CKPT),
        "delta": str(args.delta) if args.delta else None,
        "split": split_name,
        "conf_low": CONF_LOW,
        "prompt": PROMPT,
        "resolution": RESOLUTION,
        "build_s": round(build_s, 2),
        "elapsed_s": round(elapsed, 2),
        "images_per_s": round(metrics["test_images"] / elapsed, 3) if elapsed > 0 else None,
        **metrics,
    }
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{args.tag}.json"
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[eval] {args.tag}: AP50={result['ap50']} elapsed={result['elapsed_s']}s")
    print(json.dumps(result["thresholds"], ensure_ascii=False, indent=2))
    print(f"[eval] -> {out_path}")


# --------------------------------------------------------------------------- #
# 成本 microbenchmark：缓存头微调 vs 全量微调
# --------------------------------------------------------------------------- #

def bench(args, work: Path) -> None:
    """在 1 张图上测：a) 冻结 backbone + 缓存特征单步；b) 全量 838M 单步。"""
    torch = torch_modules()
    from sam3.model.geometry_encoders import Prompt
    from sam3.model.model_misc import SAM3Output
    from sam3.model.utils.misc import copy_data_to_device
    from sam3.train.data.collator import collate_fn_api
    from sam3.train.data.sam3_image_dataset import Sam3ImageDataset

    device = args.device
    manifest = load_manifest(work)
    split = manifest["splits"]["train"]
    model = build_model(device=device, eval_mode=False, enable_segmentation=False)
    loss_fn = build_loss()
    ds = Sam3ImageDataset(
        img_folder=split["img_dir"],
        ann_file=split["ann_file"],
        transforms=train_make_transforms(),
        max_ann_per_img=500000,
        multiplier=1,
        training=True,
        load_segmentation=False,
        max_train_queries=50000,
        max_val_queries=50000,
        use_caching=False,
        limit_ids=1,
    )
    b = copy_data_to_device(
        collate_fn_api([ds[0]], dict_key="all", with_seg_masks=False)["all"],
        torch.device(device),
    )
    model.train()
    model.backbone.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        text_out = {
            k: v.detach()
            for k, v in model.backbone.forward_text([PROMPT], device=torch.device(device)).items()
            if torch.is_tensor(v)
        }
        bo = model.backbone.forward_image(b.img_batch)
        feat = (bo["backbone_fpn"][-1].detach(), bo["vision_pos_enc"][-1].detach())
    fi = b.find_inputs[0]
    ft = b.find_targets[0]
    target = model.back_convert(ft)

    def cached_step(opt):
        opt.zero_grad(set_to_none=True)
        model.train()
        model.backbone.eval()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            backbone_out = {"backbone_fpn": [feat[0]], "vision_pos_enc": [feat[1]]}
            backbone_out.update(text_out)
            gp = Prompt(
                box_embeddings=fi.input_boxes,
                box_mask=fi.input_boxes_mask,
                box_labels=fi.input_boxes_label,
            )
            out = model.forward_grounding(
                backbone_out=backbone_out,
                find_input=fi,
                find_target=ft,
                geometric_prompt=gp.clone(),
            )
            stages = SAM3Output(iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE)
            stages.append([out])
            loss = loss_fn(stages, [target])["core_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 0.1)
        opt.step()
        return float(loss.detach())

    frozen_names = {n for n in dict(model.named_parameters()) if n.startswith("backbone.")}
    orig_req = {n: p.requires_grad for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        if n in frozen_names:
            p.requires_grad_(False)
    opt_cached, _, _, _ = make_optimizer(model, args.lr, 0.1)
    for _ in range(2):
        cached_step(opt_cached)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    cached_times = []
    for _ in range(5):
        t0 = time.time()
        cached_step(opt_cached)
        torch.cuda.synchronize()
        cached_times.append(time.time() - t0)
    cached_s = float(np.median(cached_times))
    cached_mem = torch.cuda.max_memory_allocated() / 1e9
    del opt_cached
    for n, p in model.named_parameters():
        p.requires_grad_(orig_req[n])
    torch.cuda.empty_cache()

    # 全量微调（保留 backbone 训练梯度）
    opt_full = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    model.train()
    def full_step():
        opt_full.zero_grad(set_to_none=True)
        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(b)
            stages = SAM3Output(iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE)
            stages.append([out[0]])
            loss = loss_fn(stages, [model.back_convert(b.find_targets[0])])["core_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        opt_full.step()
        return float(loss.detach())
    full_step()  # 预热并分配 AdamW 状态
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    full_times = []
    loss_val = 0.0
    for _ in range(3):
        t0 = time.time()
        loss_val = full_step()
        torch.cuda.synchronize()
        full_times.append(time.time() - t0)
    full_s = float(np.median(full_times))
    full_mem = torch.cuda.max_memory_allocated() / 1e9
    result = {
        "device": torch.cuda.get_device_name(torch.device(device)),
        "cached_head_step_s": round(cached_s, 3),
        "cached_head_steps_s": [round(x, 3) for x in cached_times],
        "cached_head_peak_gb": round(cached_mem, 2),
        "full_step_s": round(full_s, 3),
        "full_steps_s": [round(x, 3) for x in full_times],
        "full_peak_gb": round(full_mem, 2),
        "full_loss": round(loss_val, 3),
        "note": "cached 为冻结 backbone + 缓存特征、30.4M 可训练参数；full 为 838M 全参数 AdamW，均为中位数",
    }
    out = work / "bench_cost.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[bench] -> {out}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "train", "eval", "bench"])
    parser.add_argument("--work", type=Path, default=WORK_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--wd", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--cooldown", type=int, default=20)
    parser.add_argument("--timescale", type=int, default=20)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--delta", default=None)
    parser.add_argument("--tag", default="before")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        prepare(args.work)
    elif args.command == "train":
        train(args, args.work)
    elif args.command == "eval":
        eval_command(args, args.work)
    elif args.command == "bench":
        bench(args, args.work)


if __name__ == "__main__":
    main()
