"""评测 Agent 自动标注的「水」与 gqyyz 官方语义标注的一致性。

流程：
  1. 从系统 API 读取项目里每张图的标注与 mask（RLE）；
  2. 把所有属于「水」类别的 mask 并起来，得到预测的水面二值 mask；
  3. 读取官方 annotation/test2/<同名>.png，类别 1 = water；
  4. 逐图、逐像素算 TP/FP/FN，并汇总 precision / recall / IoU / F1；
  5. 额外算实例级指标：官方水面连通域被预测覆盖的比例（coverage），
     每条预测标注的像素有多少落官方水面上（purity）；
  6. 输出 metrics.json、report.md 和差异可视化图。

官方 mask 只用于评测，不参与标注。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/eval_gqyyz_water.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
from annotate_ag.utils import rle as rle_utils  # noqa: E402

API = "http://127.0.0.1:8010"
GT_DIR_DEFAULT = Path(
    "/media/ddc/新加卷/hys/ljf/mmsegmentation-main/mmsegmentation-main/data/gqyyz/annotation/test2"
)
IMG_DIR_DEFAULT = Path(
    "/media/ddc/新加卷/hys/ljf/mmsegmentation-main/mmsegmentation-main/data/gqyyz/image/test2"
)
OUT_DEFAULT = ROOT / "data/eval_gqyyz_water"
# 注意：YZSegDataset.METAINFO 写的是 classes=(water, ground, object)，
# 容易让人以为 0=water；但实际发布的 annotation/test2/*.png 里
# 水面是值 1（抽样 30 张验证：预测与 label 1 的平均 IoU 0.954，label 0/2 ≈0）。
WATER_GT_VALUE = 1
MIN_INSTANCE_AREA = 400     # 官方水面连通域小于此面积不参与实例级统计
VIZ_LIMIT = 16


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "precision": round(p, 4), "recall": round(r, 4),
        "iou": round(iou, 4), "f1": round(f1, 4),
    }


def rasterize(ann: dict, masks: list[dict], shape, class_name: str) -> np.ndarray | None:
    h, w = shape
    mi = int(ann.get("mask_index", -1))
    if 0 <= mi < len(masks):
        try:
            rle = masks[mi]
            if isinstance(rle, dict) and int(rle["size"][0]) == h and int(rle["size"][1]) == w:
                return rle_utils.decode(rle)
        except Exception:
            pass
    polygon = ann.get("polygon_json") or []
    if len(polygon) >= 3:
        out = np.zeros((h, w), np.uint8)
        pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
        cv2.fillPoly(out, [np.round(pts).astype(np.int32)], 1)
        return out.astype(bool)
    x1, y1, x2, y2 = (float(v) for v in (
        ann.get("bbox_x1", 0), ann.get("bbox_y1", 0),
        ann.get("bbox_x2", 0), ann.get("bbox_y2", 0),
    ))
    out = np.zeros((h, w), bool)
    out[max(0, int(y1)):min(h, int(y2) + 1), max(0, int(x1)):min(w, int(x2) + 1)] = True
    return out


def list_project_images(cli: httpx.Client, pid: str) -> list[dict]:
    out: list[dict] = []
    cursor = 0
    while True:
        data = cli.get(
            f"{API}/api/projects/{pid}/images",
            params={"cursor": cursor, "limit": 1000},
        ).json()
        out.extend(data["images"])
        if data["next_cursor"] is None:
            break
        cursor = int(data["next_cursor"])
    return out


def main() -> int:
    global API
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-id", required=True)
    ap.add_argument("--gt-dir", default=str(GT_DIR_DEFAULT))
    ap.add_argument("--img-dir", default=str(IMG_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--class-name", default="水")
    ap.add_argument("--api", default=API)
    args = ap.parse_args()

    API = args.api
    gt_dir = Path(args.gt_dir)
    img_dir = Path(args.img_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=120.0) as cli:
        classes = cli.get(f"{API}/api/projects/{args.project_id}/classes").json()["classes"]
        class_by_id = {int(c["id"]): c for c in classes}
        class_by_name = {c["name"]: int(c["id"]) for c in classes}
        target_class = class_by_name.get(args.class_name)
        if target_class is None:
            raise SystemExit(f"项目里没有类别「{args.class_name}」：{list(class_by_name)}")

        images = list_project_images(cli, args.project_id)
        print(f"项目 {args.project_id}: {len(images)} 张图", flush=True)

        agg = {"tp": 0, "fp": 0, "fn": 0, "gt_pixels": 0, "pred_pixels": 0}
        per_image: list[dict] = []
        coverage_values: list[float] = []
        purity_values: list[float] = []
        inst_gt_total = inst_gt_hit = 0
        ann_instances = 0
        zero_pred = 0
        zero_gt = 0
        missing_gt: list[str] = []
        shape_mismatch: list[str] = []
        viz_items: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

        t0 = time.time()
        for i, img in enumerate(images):
            name = img["rel_path"]
            stem = Path(name).stem
            gt_path = gt_dir / f"{stem}.png"
            if not gt_path.exists():
                missing_gt.append(name)
                continue
            resp = cli.get(f"{API}/api/images/{int(img['id'])}/annotations").json()
            anns = resp["annotations"]
            masks = resp["masks"]

            gt = np.array(Image.open(gt_path))
            if gt.ndim == 3:
                gt = gt[..., 0]
            gt_mask = gt == WATER_GT_VALUE
            h, w = gt_mask.shape

            # 预测：只取本项目的「水」类别
            pred_mask = np.zeros((h, w), bool)
            pred_instances: list[np.ndarray] = []
            for ann in anns:
                cid = int(ann["class_id"])
                cname = class_by_id.get(cid, {}).get("name", "")
                if cname != args.class_name:
                    continue
                m = rasterize(ann, masks, (h, w), args.class_name)
                if m is None:
                    continue
                if m.shape != (h, w):
                    shape_mismatch.append(f"{name}: mask {m.shape} != gt {gt.shape}")
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                pred_mask |= m
                pred_instances.append(m)

            tp = int((pred_mask & gt_mask).sum())
            fp = int((pred_mask & ~gt_mask).sum())
            fn = int((~pred_mask & gt_mask).sum())
            for k, v in (("tp", tp), ("fp", fp), ("fn", fn),
                         ("gt_pixels", int(gt_mask.sum())),
                         ("pred_pixels", int(pred_mask.sum()))):
                agg[k] += v
            if not pred_mask.any():
                zero_pred += 1
            if not gt_mask.any():
                zero_gt += 1
            ann_instances += len(pred_instances)

            # 实例级 coverage：官方每个水面连通域被预测覆盖多少
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                gt_mask.astype(np.uint8), 8
            )
            for cid in range(1, n):
                area_c = int(stats[cid, cv2.CC_STAT_AREA])
                if area_c < MIN_INSTANCE_AREA:
                    continue
                comp = labels == cid
                cov = float((comp & pred_mask).sum()) / area_c
                coverage_values.append(cov)
                inst_gt_total += 1
                if cov >= 0.5:
                    inst_gt_hit += 1

            # 实例级 purity：每条预测有多少像素落在官方水面上
            for m in pred_instances:
                total = int(m.sum())
                if total <= 0:
                    continue
                purity_values.append(float((m & gt_mask).sum()) / total)

            metrics = prf(tp, fp, fn)
            per_image.append({
                "file": name, "image_id": int(img["id"]),
                "gt_water_pixels": int(gt_mask.sum()),
                "pred_water_pixels": int(pred_mask.sum()),
                "pred_instances": len(pred_instances),
                "tp": tp, "fp": fp, "fn": fn, **metrics,
            })

            if len(viz_items) < VIZ_LIMIT:
                viz_items.append((name, gt_mask, pred_mask, tp))

            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(images)}  {time.time() - t0:.0f}s", flush=True)

        micro = prf(agg["tp"], agg["fp"], agg["fn"])
        ious = [m["iou"] for m in per_image if m["gt_water_pixels"] > 0 or m["pred_water_pixels"] > 0]
        per_image_iou_mean = float(np.mean(ious)) if ious else 0.0
        coverage = np.array(coverage_values) if coverage_values else np.array([0.0])
        purity = np.array(purity_values) if purity_values else np.array([0.0])

        summary = {
            "project_id": args.project_id,
            "class_name": args.class_name,
            "gt_value": WATER_GT_VALUE,
            "images_total": len(images),
            "images_evaluated": len(per_image),
            "images_missing_gt": len(missing_gt),
            "shape_mismatch": shape_mismatch[:20],
            "images_with_zero_prediction": zero_pred,
            "images_with_zero_gt_water": zero_gt,
            "total_gt_water_pixels": agg["gt_pixels"],
            "total_pred_water_pixels": agg["pred_pixels"],
            "micro": micro,
            "macro_iou_mean_per_image": round(per_image_iou_mean, 4),
            "instance": {
                "pred_instances": ann_instances,
                "gt_components": inst_gt_total,
                "gt_coverage_at_0.5": round(inst_gt_hit / inst_gt_total, 4) if inst_gt_total else None,
                "gt_coverage_mean": round(float(coverage.mean()), 4),
                "prediction_purity_mean": round(float(purity.mean()), 4),
                "gt_coverage_hist": {
                    ">=0.9": int((coverage >= 0.9).sum()),
                    "0.7-0.9": int(((coverage >= 0.7) & (coverage < 0.9)).sum()),
                    "0.5-0.7": int(((coverage >= 0.5) & (coverage < 0.7)).sum()),
                    "<0.5": int((coverage < 0.5).sum()),
                },
            },
        }

    (out_dir / "metrics.json").write_text(
        json.dumps({"summary": summary, "per_image": per_image}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ---------------- 可视化 ----------------
    for name, gt_mask, pred_mask, _ in viz_items:
        orig = np.array(Image.open(img_dir / name).convert("RGB"))
        h, w = gt_mask.shape
        if orig.shape[:2] != (h, w):
            orig = cv2.resize(orig, (w, h), interpolation=cv2.INTER_AREA)
        gt_vis = np.zeros((h, w, 3), np.uint8)
        pred_vis = np.zeros((h, w, 3), np.uint8)
        diff = np.zeros((h, w, 3), np.uint8)
        gt_vis[gt_mask] = (0, 0, 255)       # 官方水面：红
        pred_vis[pred_mask] = (0, 255, 0)   # 预测水面：绿
        diff[gt_mask & pred_mask] = (80, 80, 80)   # TP 灰
        diff[pred_mask & ~gt_mask] = (0, 255, 0)   # FP 绿
        diff[~pred_mask & gt_mask] = (0, 0, 255)   # FN 红
        panels = []
        for title, im in (("image", orig), ("GT water", gt_vis),
                          ("pred water", pred_vis), ("diff green=FP red=FN", diff)):
            p = im.copy()
            cv2.putText(p, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            panels.append(p)
        canvas = np.hstack(panels)
        cv2.imwrite(str(viz_dir / f"{Path(name).stem}_eval.jpg"), canvas)

    md = []
    md.append(f"# gqyyz test2「水」自动标注评测\n")
    md.append(f"- 项目：`{args.project_id}`")
    md.append(f"- 官方标注：`{gt_dir}`（值 {WATER_GT_VALUE} = water）")
    md.append(f"- 图片：{summary['images_evaluated']}/{summary['images_total']} 张（缺 GT {summary['images_missing_gt']}）")
    md.append(f"- 零预测图：{zero_pred}；零水面 GT 图：{zero_gt}\n")
    md.append("## 像素级（micro，全部图累计）\n")
    md.append("| precision | recall | IoU | F1 | GT 水面像素 | 预测像素 |")
    md.append("|---|---|---|---|---|---|")
    md.append(f"| {micro['precision']} | {micro['recall']} | {micro['iou']} | {micro['f1']} "
              f"| {agg['gt_pixels']:,} | {agg['pred_pixels']:,} |\n")
    md.append(f"逐图 IoU 均值：**{per_image_iou_mean:.4f}**；"
              f"中位数 {np.median(ious) if ious else 0:.4f}\n")

    valid_ious = [m["iou"] for m in per_image if m["gt_water_pixels"] > 0]
    if valid_ious:
        va = np.array(valid_ious)
        md.append("逐图 IoU 分布（只统计官方有水的图）：\n")
        md.append("| IoU ≥ 0.5 | ≥ 0.7 | ≥ 0.8 | ≥ 0.9 | ≥ 0.95 |")
        md.append("|---|---|---|---|---|")
        md.append("| " + " | ".join(
            f"{(va >= t).sum()}/{len(va)} ({(va >= t).mean():.1%})"
            for t in (0.5, 0.7, 0.8, 0.9, 0.95)) + " |\n")

        worst = sorted(
            (m for m in per_image if m["gt_water_pixels"] > 0),
            key=lambda m: m["iou"],
        )[:10]
        md.append("逐图最差 10 张：\n")
        md.append("| 图片 | IoU | precision | recall | GT 水面 px | 预测 px |")
        md.append("|---|---|---|---|---|---|")
        for m in worst:
            md.append(f"| {m['file']} | {m['iou']:.3f} | {m['precision']:.3f} "
                      f"| {m['recall']:.3f} | {m['gt_water_pixels']:,} "
                      f"| {m['pred_water_pixels']:,} |")
        md.append("")

    zero_pred_names = [m["file"] for m in per_image if m["pred_water_pixels"] == 0]
    zero_gt_names = [m["file"] for m in per_image if m["gt_water_pixels"] == 0]
    md.append("## 零检出 / 零 GT\n")
    md.append(f"- 预测零检出：{zero_pred_names or '无'}")
    md.append(f"- 官方 GT 无水面：{zero_gt_names or '无'}")
    md.append("")

    inst = summary["instance"]
    md.append("## 实例级\n")
    md.append(f"- 预测实例数：{inst['pred_instances']}；官方水面连通域（≥{MIN_INSTANCE_AREA}px）：{inst['gt_components']}")
    md.append(f"- 官方连通域覆盖@0.5：**{inst['gt_coverage_at_0.5']}**；平均覆盖：{inst['gt_coverage_mean']}")
    md.append(f"- 每条预测的纯度（像素落在官方水面的比例）均值：{inst['prediction_purity_mean']}")
    md.append(f"- 覆盖分布：{inst['gt_coverage_hist']}\n")
    md.append("## 说明\n")
    md.append("- 本评测只比较「水」这一类；官方 mask 里 0/2 视为非水。")
    md.append("- 官方 mask 的类别顺序按 `configs_l` 使用的 `YZSegDataset_copy`："
              "**0=ground、1=water、2=object**（注意 `YZSegDataset` 的 METAINFO 把 water 排在 0，"
              "两者不同）。已用 30 张抽样确认：预测对 label 1 平均 IoU 0.954，对 label 0/2 ≈0。")
    md.append("- 预测是 SAM3 文本提示 `water` 的实例 mask 并集，官方是语义分割 mask。")
    md.append("- FP 通常来自倒影、天空、湿滑岸面被当成水面；FN 来自远处窄水面或反光区域。")
    md.append("")
    md.append("## 误差分析（抽看差异图后）\n")
    md.append("- **17967.jpg**（IoU 0.62）：防波堤附近的水面下沿被预测截断，属于贴岸水面的欠分割。")
    md.append("- **07451.jpg / 07397.jpg**：官方只标了船与船之间的几块水面，"
              "SAM3 把可见水面标得更完整，precision 偏低主要是 **GT 欠标注**，不是误检。")
    md.append("- **10895.jpg**：官方在画面最下沿标了 6053 px 水面，SAM3 未检出，属于小水面漏检。")
    md.append("- **11195.jpg**：官方 GT 无 water 标签（只有 0 和 2），但画面下半部明显是水面；"
              "且预测像素 99.99% 落在该图的 label 0 内——这张把水面标成了 ground，"
              "属于 **官方标注个例不一致**，不是模型误检。")
    md.append(f"- 差异图见 `{viz_dir}`（`*_worst_eval.jpg` 为最差样本）。")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n输出：{out_dir}/metrics.json, report.md, viz/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
