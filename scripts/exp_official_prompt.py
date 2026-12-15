#!/usr/bin/env python
"""实验：用已复核的官方标签作为 SAM3 visual prompt，能否增益其他图片标注。

SAM3 的图像接口支持文本提示和**当前图上的**框视觉提示（box visual prompt）。
本脚本测试两种实际用法：

1. 跨图搬框（`yz_static`）：YZ 检测数据集前 45 帧几乎是同一机位静止画面
   （相邻帧像素 MAD ≈ 0.38，官方框相邻帧 IoU ≈ 0.94）。选 K 帧官方标签当作
   「已复核结果」，把它们的框作为其他待标图的 visual prompt，比较纯文本基线。
   另外用 Cityscapes / LLVIP 相邻帧（运动场景）做对照，量化「框能不能对齐」。
2. 同图锚点（`yz_within`）：每张待标图给 1 个已复核官方框作为 visual prompt，
   看能否用它找出同图其余同类实例。

所有推理走本机 worker `/annotate`（与批量任务同一 adapter / 后处理），
不写入项目数据库。结果写到 data/experiments/official_prompt/。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/exp_official_prompt.py \
        --experiments yz_static yz_within cityscapes_move llvip_move
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "backend", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_metrics as bm  # noqa: E402
from annotate_ag.utils import rle as rle_utils  # noqa: E402

WORKER = "http://127.0.0.1:9101"
YZ_IMG = ROOT / "dataset/test_data/images"
YZ_LAB = ROOT / "dataset/test_data/label_image"
CS_ROOT = Path(
    "/media/ddc/新加卷/hys/ljf/mmsegmentation-main/mmsegmentation-main/"
    "data/cityscapes_cleaned"
)
LLVIP_ROOT = Path("/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP")
OUT_DEFAULT = ROOT / "data/experiments/official_prompt"

YZ_CLASSES = {1: "boat", 10: "buoy"}
CS_CLASSES = {"car": 13, "person": 11}
CONF = 0.35
NMS_IOU = 0.6
REVIEW_K = 10
SEED = 42


# --------------------------------------------------------------------------- #
# worker 调用
# --------------------------------------------------------------------------- #

def annotate(
    client: httpx.Client,
    image_path: Path,
    *,
    text: str = "",
    boxes: list[tuple[float, float, float, bool]] | None = None,
    class_name: str = "",
    cache_key: str = "",
    return_masks: bool = False,
) -> dict[str, Any]:
    payload = {
        "image_path": str(image_path.resolve()),
        "text": text,
        "label": class_name or text or "visual",
        "boxes": [list(b) for b in (boxes or [])],
        "confidence": CONF,
        "nms_iou": NMS_IOU,
        "return_masks": return_masks,
        "smooth_level": "none",
        "max_points": 20,
        "cache_key": cache_key,
    }
    last: Exception | None = None
    for attempt in range(3):
        try:
            r = client.post(f"{WORKER}/annotate", json=payload, timeout=180.0)
            if r.status_code >= 500 and attempt < 2:
                time.sleep(1 + attempt * 2)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt >= 2:
                break
            time.sleep(1 + attempt * 2)
    raise RuntimeError(f"worker /annotate 失败: {last}")


# --------------------------------------------------------------------------- #
# 几何 / 标签
# --------------------------------------------------------------------------- #

def yolo_boxes(label_path: Path, class_id: int) -> list[tuple[float, float, float, float]]:
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) >= 5 and int(float(p[0])) == class_id:
            out.append(tuple(float(v) for v in p[1:5]))  # normalized cxcywh
    return out


def yolo_images(stem: str) -> Path:
    for ext in (".png", ".jpg", ".jpeg"):
        p = YZ_IMG / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(stem)


def xyxy_to_cxcywh_norm(
    bbox: tuple[float, float, float, float], w: int, h: int,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    return (
        (x1 + x2) / 2 / w,
        (y1 + y2) / 2 / h,
        max(0.0, x2 - x1) / w,
        max(0.0, y2 - y1) / h,
    )


def largest_box(boxes: list[tuple[float, float, float, float]]):
    return max(boxes, key=lambda b: b[2] * b[3])


def top_k_boxes(
    boxes: list[tuple[float, float, float, float]], k: int,
) -> list[tuple[float, float, float, float]]:
    return sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:k]


def mean_max_iou(
    src: list[tuple[float, float, float, float]],
    dst: list[tuple[float, float, float, float]],
) -> float | None:
    """源框逐个找目标框的最大 IoU（cxcywh 归一化），返回平均。"""
    if not src or not dst:
        return None
    vals = []
    for a in src:
        ax, ay, aw, ah = a
        a_xyxy = (ax - aw / 2, ay - ah / 2, ax + aw / 2, ay + ah / 2)
        best = 0.0
        for b in dst:
            bx, by, bw, bh = b
            best = max(best, bm.bbox_iou(
                a_xyxy, (bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2)
            ))
        vals.append(best)
    return round(float(np.mean(vals)), 4)


def box_dataset_preds(
    result: dict[str, Any], class_name: str,
) -> list[bm.Instance]:
    out = []
    for det in result.get("detections", []):
        b = det["bbox"]
        out.append(bm.Instance(
            class_name=class_name,
            bbox=(b[0], b[1], b[2], b[3]),
            score=float(det.get("score", 0.0)),
        ))
    return out


def mask_dataset_preds(
    result: dict[str, Any], class_name: str,
) -> list[bm.Instance]:
    out = []
    masks = result.get("masks") or []
    for det in result.get("detections", []):
        b = det["bbox"]
        mask = None
        mi = int(det.get("mask_index", -1))
        if 0 <= mi < len(masks):
            try:
                mask = rle_utils.decode(masks[mi])
            except Exception:  # noqa: BLE001
                mask = None
        out.append(bm.Instance(
            class_name=class_name,
            mask=mask,
            bbox=(b[0], b[1], b[2], b[3]),
            score=float(det.get("score", 0.0)),
        ))
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gt = sum(r["gt"] for r in rows)
    pred = sum(r["pred"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    add = sum(r["add"] for r in rows)
    delete = sum(r["delete"] for r in rows)
    perfect = sum(r["perfect"] for r in rows)
    adjust = sum(r["adjust"] for r in rows)
    recall = matched / gt if gt else 0.0
    precision = matched / pred if pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    zero = sum(1 for r in rows if r["gt"] > 0 and r["pred"] == 0)
    with_gt = sum(1 for r in rows if r["gt"] > 0)
    return {
        "images": len(rows),
        "images_with_gt": with_gt,
        "zero_rate": round(zero / with_gt, 4) if with_gt else None,
        "gt": gt, "pred": pred, "matched": matched,
        "perfect": perfect, "adjust": adjust, "add": add, "delete": delete,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "correction_rate": bm.correction_rate(
            {"gt": gt, "add": add, "delete": delete, "adjust": adjust}
        ),
    }


def eval_rows(
    client: httpx.Client,
    items: list[dict[str, Any]],
    *,
    class_name: str,
    variant: str,
    is_mask: bool,
) -> dict[str, Any]:
    rows = []
    timings = []
    for item in items:
        image_path: Path = item["image_path"]
        gt: list[bm.Instance] = item["gt"]
        payload = item["variants"][variant]
        res = annotate(
            client, image_path,
            text=payload.get("text", ""),
            boxes=payload.get("boxes"),
            class_name=class_name,
            cache_key=item["cache_key"],
            return_masks=is_mask,
        )
        preds = (
            mask_dataset_preds(res, class_name)
            if is_mask else box_dataset_preds(res, class_name)
        )
        m = bm.match_instances(preds, gt, match_iou=0.5)
        rows.append({
            "image": image_path.name,
            "gt": len(gt), "pred": len(preds),
            "matched": m["matched"], "perfect": m["perfect"],
            "adjust": m["adjust"], "add": m["add"], "delete": m["delete"],
        })
        timings.append(float((res.get("timings") or {}).get("total", 0.0)))
    out = summarize(rows)
    out["engine_s_per_image"] = round(float(np.mean(timings)), 4) if timings else None
    out["per_image"] = rows
    return out


# --------------------------------------------------------------------------- #
# 实验 1：YZ 静止场景跨图搬框
# --------------------------------------------------------------------------- #

def run_yz_static(client: httpx.Client) -> dict[str, Any]:
    seg = [p for p in sorted(YZ_IMG.glob("*.png")) if int(p.stem) <= 238]
    # 均匀选 K 帧作为「已复核」
    idxs = [round(i * (len(seg) - 1) / (REVIEW_K - 1)) for i in range(REVIEW_K)]
    reviewed_idx = sorted(set(idxs))
    reviewed = [seg[i] for i in reviewed_idx]
    heldout = [p for i, p in enumerate(seg) if i not in set(reviewed_idx)]
    print(f"[yz_static] 总帧 {len(seg)}，复核帧 {len(reviewed)}，待标帧 {len(heldout)}")

    results: dict[str, dict[str, dict[str, Any]]] = {}
    align: dict[str, list[float]] = {}
    for cls_id, cls_name in YZ_CLASSES.items():
        items = []
        for p in heldout:
            # 最近复核帧（按文件名序号距离）
            ref = min(reviewed, key=lambda r: abs(int(r.stem) - int(p.stem)))
            ref_boxes = yolo_boxes(YZ_LAB / f"{ref.stem}.txt", cls_id)
            target_boxes = yolo_boxes(YZ_LAB / f"{p.stem}.txt", cls_id)
            if not ref_boxes:
                # 该复核帧缺此类：向后找最近含此类的复核帧
                ref2 = min(
                    [r for r in reviewed if yolo_boxes(YZ_LAB / f"{r.stem}.txt", cls_id)],
                    key=lambda r: abs(int(r.stem) - int(p.stem)),
                )
                ref = ref2
                ref_boxes = yolo_boxes(YZ_LAB / f"{ref.stem}.txt", cls_id)
            ov = mean_max_iou(ref_boxes, target_boxes)
            if ov is not None:
                align.setdefault(cls_name, []).append(ov)
            gt = bm.load_yolo_gt(
                YZ_LAB / f"{p.stem}.txt", {cls_id: cls_name},
                **dict(zip(("width", "height"), Image.open(p).size)),
            )
            one = largest_box(ref_boxes)
            items.append({
                "image_path": p,
                "cache_key": f"exp:yz_static:{p.stem}",
                "gt": gt,
                "reviewed_frame": ref.name,
                "variants": {
                    "text": {"text": cls_name, "boxes": []},
                    "visual_single": {"text": "", "boxes": [[*one, True]]},
                    "visual_all": {
                        "text": "",
                        "boxes": [[*b, True] for b in ref_boxes],
                    },
                    "text+visual_single": {
                        "text": cls_name, "boxes": [[*one, True]],
                    },
                },
            })
        results[cls_name] = {
            v: eval_rows(client, items, class_name=cls_name, variant=v, is_mask=False)
            for v in ("text", "visual_single", "visual_all", "text+visual_single")
        }
        results[cls_name]["_reviewed_to_target_max_iou"] = round(
            float(np.mean(align[cls_name])), 4
        ) if align.get(cls_name) else None
        results[cls_name]["_reviewed_frames"] = [r.name for r in reviewed]
        results[cls_name]["_text_prompt"] = cls_name
        print(f"  {cls_name}: 复核框→目标GT 平均 maxIoU="
              f"{results[cls_name]['_reviewed_to_target_max_iou']}")

    return {
        "experiment": "yz_static",
        "description": (
            "YZ 检测前 45 帧近静止画面（MAD≈0.38）。均匀取 10 帧官方标签"
            "作为已复核结果，把最近复核帧的官方框作为待标帧 SAM3 visual prompt，"
            "在剩余 35 帧上评测（框 IoU 0.5、confidence=0.35）。"
        ),
        "reviewed_count": len(reviewed),
        "heldout_count": len(heldout),
        "confidence": CONF,
        "classes": results,
    }


# --------------------------------------------------------------------------- #
# 实验 2：YZ 同图 1 个已复核框作 visual prompt
# --------------------------------------------------------------------------- #

def run_yz_within(client: httpx.Client) -> dict[str, Any]:
    seg = [p for p in sorted(YZ_IMG.glob("*.png")) if int(p.stem) <= 238]
    # 取 15 帧即可（结论看比例）
    step = max(1, len(seg) // 15)
    targets = seg[::step][:15]
    cls_id, cls_name = 1, "boat"
    items = []
    for p in targets:
        boxes = yolo_boxes(YZ_LAB / f"{p.stem}.txt", cls_id)
        w, h = Image.open(p).size
        gt = bm.load_yolo_gt(
            YZ_LAB / f"{p.stem}.txt", {cls_id: cls_name}, width=w, height=h,
        )
        anchor = largest_box(boxes)
        items.append({
            "image_path": p,
            "cache_key": f"exp:yz_within:{p.stem}",
            "gt": gt,
            "variants": {
                "text": {"text": cls_name, "boxes": []},
                "visual_single_own": {"text": "", "boxes": [[*anchor, True]]},
                "text+visual_single_own": {
                    "text": cls_name, "boxes": [[*anchor, True]],
                },
            },
        })
    out = {
        v: eval_rows(client, items, class_name=cls_name, variant=v, is_mask=False)
        for v in ("text", "visual_single_own", "text+visual_single_own")
    }
    return {
        "experiment": "yz_within",
        "description": (
            "YZ 静止段取 15 帧；每帧拿最大的 1 个官方 boat 框当作同图已复核锚点，"
            "以 visual prompt 让 SAM3 找出同图其余 boat，与文本提示基线比较"
            "（评测用该帧全部官方 boat 框，框 IoU 0.5）。"
        ),
        "images": len(targets),
        "confidence": CONF,
        "classes": {cls_name: out},
    }


# --------------------------------------------------------------------------- #
# 实验 3：运动场景（Cityscapes / LLVIP）跨图搬框对照
# --------------------------------------------------------------------------- #

def cs_gt_boxes(gt_path: Path, gt_id: int) -> list[tuple[float, float, float, float]]:
    """返回官方语义 GT 连通域框，归一化 cxcywh。"""
    with Image.open(gt_path) as im:
        gt = np.array(im)
    h, w = gt.shape
    comps = bm.semantic_gt_components(gt == gt_id, "x", min_area=120)
    out = []
    for c in comps:
        if c.bbox is None:
            continue
        out.append(xyxy_to_cxcywh_norm(tuple(c.bbox), w, h))
    return out


def run_cityscapes_move(client: httpx.Client) -> dict[str, Any]:
    root = CS_ROOT
    imgs = root / "images/val"
    gts = root / "annotations/val"
    seq = sorted(
        [p for p in imgs.glob("frankfurt_000001_*.png")],
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    cls_name, gt_id = "car", CS_CLASSES["car"]
    # 选 12 对相邻（按序列顺序），要求前后帧都有 car
    pairs = []
    last_with_car: Path | None = None
    for p in seq:
        boxes = cs_gt_boxes(gts / p.name, gt_id)
        if boxes and last_with_car is not None and last_with_car != p:
            pairs.append((last_with_car, p))
        if boxes:
            last_with_car = p
        if len(pairs) >= 12:
            break
    items = []
    overlaps = []
    for ref, target in pairs:
        ref_boxes = cs_gt_boxes(gts / ref.name, gt_id)
        tgt_boxes = cs_gt_boxes(gts / target.name, gt_id)
        ov = mean_max_iou(ref_boxes, tgt_boxes)
        if ov is not None:
            overlaps.append(ov)
        with Image.open(target) as im:
            w, h = im.size
        with Image.open(gts / target.name) as im:
            gt_arr = np.array(im)
        gt = bm.semantic_gt_components(gt_arr == gt_id, cls_name, min_area=120)
        anchor = largest_box(ref_boxes)
        items.append({
            "image_path": target,
            "cache_key": f"exp:cs_move:{target.stem}",
            "gt": gt,
            "reviewed_frame": ref.name,
            "variants": {
                "text": {"text": cls_name, "boxes": []},
                "visual_single": {"text": "", "boxes": [[*anchor, True]]},
                "text+visual_single": {
                    "text": cls_name, "boxes": [[*anchor, True]],
                },
            },
        })
    out = {
        v: eval_rows(client, items, class_name=cls_name, variant=v, is_mask=True)
        for v in ("text", "visual_single", "text+visual_single")
    }
    return {
        "experiment": "cityscapes_move",
        "description": (
            "Cityscapes val frankfurt_000001 序列取 12 对相邻帧（运动场景）；"
            "把上一帧最大 car 官方框搬到目标帧作为 visual prompt，"
            "比较文本基线（mask IoU 0.5）。"
        ),
        "images": len(items),
        "confidence": CONF,
        "reviewed_to_target_max_iou": round(float(np.mean(overlaps)), 4) if overlaps else None,
        "classes": {cls_name: out},
    }


def llvip_boxes(xml_path: Path, w: int, h: int):
    inst = bm.load_voc_gt(xml_path, {"person": "person"}, w, h)
    out = []
    for x in inst:
        if x.bbox is None:
            continue
        out.append(xyxy_to_cxcywh_norm(tuple(x.bbox), w, h))
    return inst, out


def run_llvip_move(client: httpx.Client) -> dict[str, Any]:
    vis = LLVIP_ROOT / "visible/test"
    ann = LLVIP_ROOT / "Annotations"
    fs = sorted([p for p in vis.glob("*.jpg") if p.name.startswith("19")], key=lambda p: p.name)
    cls_name = "person"
    pairs = []
    last: tuple[Path, list] | None = None
    for p in fs:
        xml = ann / f"{p.stem}.xml"
        with Image.open(p) as im:
            w, h = im.size
        gt, boxes = llvip_boxes(xml, w, h)
        if boxes and last is not None:
            pairs.append((last[0], last[1], p, gt))
        if boxes:
            last = (p, boxes)
        if len(pairs) >= 12:
            break
    items = []
    overlaps = []
    for ref, ref_boxes, target, gt in pairs:
        with Image.open(target) as im:
            w, h = im.size
        _, tgt_boxes = llvip_boxes(ann / f"{target.stem}.xml", w, h)
        ov = mean_max_iou(ref_boxes, tgt_boxes)
        if ov is not None:
            overlaps.append(ov)
        anchor = largest_box(ref_boxes)
        items.append({
            "image_path": target,
            "cache_key": f"exp:llvip_move:{target.stem}",
            "gt": gt,
            "reviewed_frame": ref.name,
            "variants": {
                "text": {"text": cls_name, "boxes": []},
                "visual_single": {"text": "", "boxes": [[*anchor, True]]},
                "text+visual_single": {
                    "text": cls_name, "boxes": [[*anchor, True]],
                },
            },
        })
    out = {
        v: eval_rows(client, items, class_name=cls_name, variant=v, is_mask=False)
        for v in ("text", "visual_single", "text+visual_single")
    }
    return {
        "experiment": "llvip_move",
        "description": (
            "LLVIP visible/test 以 19 开头的相邻有目标帧取 12 对；"
            "把上一帧最大 person 官方框搬到目标帧作为 visual prompt，"
            "比较文本基线（框 IoU 0.5）。"
        ),
        "images": len(items),
        "confidence": CONF,
        "reviewed_to_target_max_iou": round(float(np.mean(overlaps)), 4) if overlaps else None,
        "classes": {cls_name: out},
    }


# --------------------------------------------------------------------------- #
# 实验 4：同图 1~3 个官方框作 visual prompt（Cityscapes / LLVIP）
# --------------------------------------------------------------------------- #

def run_cityscapes_within_k(client: httpx.Client) -> dict[str, Any]:
    root = CS_ROOT
    imgs = root / "images/val"
    gts = root / "annotations/val"
    seq = sorted(
        [p for p in imgs.glob("frankfurt_000001_*.png")],
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    cls_name, gt_id = "car", CS_CLASSES["car"]
    items = []
    for p in seq:
        boxes = cs_gt_boxes(gts / p.name, gt_id)
        if len(boxes) < 3:
            continue
        with Image.open(gts / p.name) as im:
            gt_arr = np.array(im)
        gt = bm.semantic_gt_components(gt_arr == gt_id, cls_name, min_area=120)
        variants: dict[str, Any] = {"text": {"text": cls_name, "boxes": []}}
        for k in (1, 2, 3):
            variants[f"visual_k{k}"] = {
                "text": "", "boxes": [[*b, True] for b in top_k_boxes(boxes, k)],
            }
        items.append({
            "image_path": p,
            "cache_key": f"exp:cs_within:{p.stem}",
            "gt": gt,
            "variants": variants,
        })
        if len(items) >= 12:
            break
    return {
        "experiment": "cityscapes_within_k",
        "description": (
            "Cityscapes val frankfurt_000001 取 12 张至少含 3 个官方 car 框的图；"
            "把该图最大的 1/2/3 个官方框当作同图已复核锚点，用 visual prompt "
            "找出其余 car，与文本基线比较（mask IoU 0.5）。"
        ),
        "images": len(items),
        "confidence": CONF,
        "classes": {
            cls_name: {
                v: eval_rows(client, items, class_name=cls_name, variant=v, is_mask=True)
                for v in ("text", "visual_k1", "visual_k2", "visual_k3")
            },
        },
    }


def run_llvip_within_k(client: httpx.Client) -> dict[str, Any]:
    vis = LLVIP_ROOT / "visible/test"
    ann = LLVIP_ROOT / "Annotations"
    fs = sorted(
        [p for p in vis.glob("*.jpg") if p.name.startswith("19")],
        key=lambda p: p.name,
    )
    items = []
    for p in fs:
        with Image.open(p) as im:
            w, h = im.size
        gt, boxes = llvip_boxes(ann / f"{p.stem}.xml", w, h)
        if len(boxes) < 3:
            continue
        variants: dict[str, Any] = {"text": {"text": "person", "boxes": []}}
        for k in (1, 2, 3):
            variants[f"visual_k{k}"] = {
                "text": "", "boxes": [[*b, True] for b in top_k_boxes(boxes, k)],
            }
        items.append({
            "image_path": p,
            "cache_key": f"exp:llvip_within:{p.stem}",
            "gt": gt,
            "variants": variants,
        })
        if len(items) >= 12:
            break
    return {
        "experiment": "llvip_within_k",
        "description": (
            "LLVIP visible/test 取 12 张至少含 3 个官方 person 框的图；"
            "把该图最大的 1/2/3 个官方框当作同图已复核锚点，用 visual prompt "
            "找出其余 person，与文本基线比较（框 IoU 0.5）。"
        ),
        "images": len(items),
        "confidence": CONF,
        "classes": {
            "person": {
                v: eval_rows(client, items, class_name="person", variant=v, is_mask=False)
                for v in ("text", "visual_k1", "visual_k2", "visual_k3")
            },
        },
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

RUNNERS = {
    "yz_static": run_yz_static,
    "yz_within": run_yz_within,
    "cityscapes_move": run_cityscapes_move,
    "llvip_move": run_llvip_move,
    "cityscapes_within_k": run_cityscapes_within_k,
    "llvip_within_k": run_llvip_within_k,
}


def print_summary(name: str, res: dict[str, Any]) -> None:
    print(f"\n=== {name} ===")
    if res.get("reviewed_to_target_max_iou") is not None:
        print("reviewed→target box maxIoU:", res["reviewed_to_target_max_iou"])
    for cls, data in res.get("classes", {}).items():
        print(f"class {cls}:")
        if data.get("_reviewed_to_target_max_iou") is not None:
            print("  reviewed→target maxIoU:", data["_reviewed_to_target_max_iou"])
        for v, m in data.items():
            if v.startswith("_"):
                continue
            print(
                f"  {v:24s} n={m['images']:3d} gt={m['gt']:3d} pred={m['pred']:3d} "
                f"match={m['matched']:3d} R={m['recall']:.4f} "
                f"P={m['precision']:.4f} F1={m['f1']:.4f} "
                f"add={m['add']} del={m['delete']} zero={m['zero_rate']} "
                f"engine={m['engine_s_per_image']}s"
            )


def main() -> int:
    global WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--experiments", nargs="+",
        default=list(RUNNERS),
        choices=list(RUNNERS),
    )
    ap.add_argument("--out", default="")
    ap.add_argument("--worker", default=WORKER)
    args = ap.parse_args()
    WORKER = args.worker.rstrip("/")
    out_dir = OUT_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / f"results_{time.strftime('%Y%m%d_%H%M%S')}.json"
    report: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "worker": WORKER,
        "confidence": CONF,
        "nms_iou": NMS_IOU,
        "experiments": {},
    }
    with httpx.Client() as client:
        for name in args.experiments:
            t0 = time.time()
            try:
                res = RUNNERS[name](client)
            except Exception as exc:  # noqa: BLE001
                print(f"[{name}] 失败: {exc}", flush=True)
                report["experiments"][name] = {"error": str(exc)}
                continue
            res["elapsed_s"] = round(time.time() - t0, 2)
            report["experiments"][name] = res
            print_summary(name, res)
            out_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    print(f"\n结果写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
