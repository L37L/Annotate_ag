"""评测 Cityscapes val 上的 SAM 辅助人工标注结果。

输入：
  - data/eval_cityscapes/run_log.json（上一步的标注记录）
  - 系统 API 里的标注与 mask
  - Cityscapes 官方 trainId 语义 mask

输出：
  - data/eval_cityscapes/metrics.json
  - data/eval_cityscapes/report.md
  - data/eval_cityscapes/viz/<图片名>_eval.png
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

ROOT = Path("/media/ddc/新加卷/hys/ljf/Annotate_ag")
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
from annotate_ag.utils import rle as rle_utils  # noqa: E402

API = "http://127.0.0.1:8010"
DATA = Path("/media/ddc/新加卷/hys/ljf/mmsegmentation-main/mmsegmentation-main/data/cityscapes_cleaned")
GT_DIR = DATA / "annotations/val"
IMG_DIR = DATA / "images/val"
OUT = ROOT / "data/eval_cityscapes"

THINGS = {
    6: "交通灯", 7: "交通标志", 11: "行人", 12: "骑行者", 13: "汽车",
    14: "卡车", 15: "公交车", 16: "火车", 17: "摩托车", 18: "自行车",
}
GT_BY_NAME = {name: gt for gt, name in THINGS.items()}
MIN_INSTANCE_AREA = 120


def hex_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def rasterize(ann: dict, masks: list[dict], shape) -> np.ndarray | None:
    h, w = shape
    mi = int(ann.get("mask_index", -1))
    if 0 <= mi < len(masks):
        try:
            return rle_utils.decode(masks[mi])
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


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "iou": round(iou, 4),
        "f1": round(f1, 4),
    }


def main() -> int:
    run = json.loads((OUT / "run_log.json").read_text(encoding="utf-8"))
    pid = run["project_id"]
    with httpx.Client(timeout=120.0) as client:
        classes = client.get(f"{API}/api/projects/{pid}/classes").json()["classes"]
        class_by_id = {int(c["id"]): c for c in classes}
        color_by_name = {c["name"]: hex_rgb(c["color"]) for c in classes}

        agg = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt_pixels": 0, "pred_pixels": 0})
        per_image = []
        inst_gt_total = inst_gt_hit = 0
        coverage_values = []
        purity_values = []
        ann_total = 0

        viz_dir = OUT / "viz"
        viz_dir.mkdir(parents=True, exist_ok=True)

        for item in run["images"]:
            name = item["file"]
            image_id = int(item["image_id"])
            resp = client.get(f"{API}/api/images/{image_id}/annotations").json()
            anns = resp["annotations"]
            masks = resp["masks"]
            gt = np.array(Image.open(GT_DIR / name))
            h, w = gt.shape
            valid = gt != 255

            pred_by_name: dict[str, np.ndarray] = {}
            pred_anns_by_name: dict[str, list[np.ndarray]] = defaultdict(list)
            for ann in anns:
                cname = class_by_id[int(ann["class_id"])]["name"]
                m = rasterize(ann, masks, (h, w))
                if m is None:
                    continue
                pred_by_name[cname] = pred_by_name.get(cname, np.zeros((h, w), bool)) | m
                pred_anns_by_name[cname].append(m)

            image_metrics = {"file": name, "image_id": image_id, "classes": {}}
            for cname, gt_id in GT_BY_NAME.items():
                gt_mask = gt == gt_id
                pred_mask = pred_by_name.get(cname)
                if not gt_mask.any() and pred_mask is None:
                    continue
                if pred_mask is None:
                    pred_mask = np.zeros((h, w), bool)
                pred_valid = pred_mask & valid
                tp = int((pred_valid & gt_mask).sum())
                fp = int((pred_valid & ~gt_mask).sum())
                fn = int((~pred_mask & gt_mask & valid).sum())
                a = agg[cname]
                a["tp"] += tp
                a["fp"] += fp
                a["fn"] += fn
                a["gt_pixels"] += int(gt_mask.sum())
                a["pred_pixels"] += int(pred_mask.sum())
                image_metrics["classes"][cname] = {
                    "tp": tp, "fp": fp, "fn": fn,
                    "gt_pixels": int(gt_mask.sum()),
                    "pred_pixels": int(pred_mask.sum()),
                    **prf(tp, fp, fn),
                }

                # 实例级：GT 连通域被预测类别覆盖的比例
                n, labels, stats, _ = cv2.connectedComponentsWithStats(
                    gt_mask.astype(np.uint8), 8
                )
                for cid in range(1, n):
                    area = int(stats[cid, cv2.CC_STAT_AREA])
                    if area < MIN_INSTANCE_AREA:
                        continue
                    comp = labels == cid
                    coverage = float((comp & pred_mask).sum()) / area
                    inst_gt_total += 1
                    if coverage >= 0.5:
                        inst_gt_hit += 1
                    coverage_values.append(coverage)

                # 实例级：每条预测标注的像素有多少落在该类 GT 上
                for m in pred_anns_by_name.get(cname, []):
                    total = int((m & valid).sum())
                    if total <= 0:
                        continue
                    purity = float((m & gt_mask).sum()) / total
                    purity_values.append(purity)
                    ann_total += 1

            per_image.append(image_metrics)

            # ---- 可视化：原图 / GT / 预测 / 差异 ----
            orig = np.array(Image.open(IMG_DIR / name).convert("RGB"))
            gt_vis = np.full((h, w, 3), 24, np.uint8)
            pred_vis = np.full((h, w, 3), 24, np.uint8)
            diff_vis = np.full((h, w, 3), 24, np.uint8)
            any_gt = np.zeros((h, w), bool)
            any_pred = np.zeros((h, w), bool)
            for cname, gt_id in GT_BY_NAME.items():
                gt_mask = gt == gt_id
                pred_mask = pred_by_name.get(cname)
                color = color_by_name.get(cname, (220, 220, 220))
                if gt_mask.any():
                    gt_vis[gt_mask] = color
                    any_gt |= gt_mask
                if pred_mask is not None and pred_mask.any():
                    pred_vis[pred_mask] = color
                    any_pred |= pred_mask
            diff_vis[any_gt & any_pred & valid] = (60, 200, 90)
            diff_vis[~any_gt & any_pred & valid] = (230, 70, 70)
            diff_vis[any_gt & ~any_pred & valid] = (70, 120, 230)

            panels = [orig, gt_vis, pred_vis, diff_vis]
            panels = [cv2.resize(p, (768, 384), interpolation=cv2.INTER_AREA) for p in panels]
            for panel, title in zip(
                panels, ["original", "official GT", "SAM-assisted", "diff: green ok / red FP / blue FN"]
            ):
                cv2.putText(panel, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2, cv2.LINE_AA)
            top = np.hstack([panels[0], panels[1]])
            bottom = np.hstack([panels[2], panels[3]])
            Image.fromarray(np.vstack([top, bottom])).save(
                viz_dir / f"{Path(name).stem}_eval.png"
            )

    class_rows = []
    for cname in THINGS.values():
        a = agg.get(cname)
        if not a:
            continue
        row = {
            "class": cname,
            "gt_pixels": a["gt_pixels"],
            "pred_pixels": a["pred_pixels"],
            "tp": a["tp"], "fp": a["fp"], "fn": a["fn"],
            **prf(a["tp"], a["fp"], a["fn"]),
        }
        class_rows.append(row)

    total_tp = sum(a["tp"] for a in agg.values())
    total_fp = sum(a["fp"] for a in agg.values())
    total_fn = sum(a["fn"] for a in agg.values())
    micro = prf(total_tp, total_fp, total_fn)
    macro_iou = (
        round(sum(r["iou"] for r in class_rows) / len(class_rows), 4)
        if class_rows else 0.0
    )
    summary = {
        "project_id": pid,
        "images": len(per_image),
        "annotations_saved": sum(item["reference_annotations"] for item in run["images"]),
        "prompted_components": sum(len(item["components"]) for item in run["images"]),
        "accepted_components": sum(
            1 for item in run["images"] for c in item["components"] if c["accepted"]
        ),
        "pixel_micro": {
            **micro, "tp": total_tp, "fp": total_fp, "fn": total_fn,
        },
        "pixel_macro_iou": macro_iou,
        "instance_gt": {
            "total": inst_gt_total,
            "covered_at_0.5": inst_gt_hit,
            "recall_at_0.5": round(inst_gt_hit / inst_gt_total, 4) if inst_gt_total else 0.0,
            "mean_coverage": round(float(np.mean(coverage_values)), 4) if coverage_values else 0.0,
        },
        "prediction_purity": {
            "annotations": ann_total,
            "mean": round(float(np.mean(purity_values)), 4) if purity_values else 0.0,
            "median": round(float(np.median(purity_values)), 4) if purity_values else 0.0,
        },
        "classes": class_rows,
        "per_image": per_image,
    }
    (OUT / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Cityscapes val · SAM 辅助人工标注评测",
        "",
        f"- 项目：`{pid}`",
        f"- 图片：{summary['images']} 张（官方语义标注作为参照）",
        f"- 候选实例：{summary['prompted_components']} 个；"
        f"采用 {summary['accepted_components']} 个；保存标注 "
        f"{summary['annotations_saved']} 条",
        f"- 像素级 micro IoU：**{micro['iou']:.4f}**，"
        f"precision {micro['precision']:.4f}，recall {micro['recall']:.4f}",
        f"- 类别 macro IoU：**{macro_iou:.4f}**",
        f"- GT 实例覆盖（≥50%）：{inst_gt_hit}/{inst_gt_total} = "
        f"**{summary['instance_gt']['recall_at_0.5']:.4f}**；"
        f"平均覆盖率 {summary['instance_gt']['mean_coverage']:.4f}",
        f"- 预测标注纯度：平均 {summary['prediction_purity']['mean']:.4f}，"
        f"中位数 {summary['prediction_purity']['median']:.4f}",
        "",
        "## 分类别指标",
        "",
        "| 类别 | GT 像素 | 预测像素 | Precision | Recall | IoU | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in class_rows:
        lines.append(
            f"| {r['class']} | {r['gt_pixels']} | {r['pred_pixels']} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['iou']:.4f} | {r['f1']:.4f} |"
        )
    lines += [
        "",
        "## 说明",
        "",
        "- 官方标注是**语义分割**（每类一整块），不是实例标注；评测按类别像素集合比较，"
        "并额外统计 GT 连通域的覆盖率和每条预测 mask 的纯度。",
        "- 标注过程走与前端相同的 API：点/框提示 `/api/images/{id}/refine`，"
        "保存 `/api/images/{id}/annotations`。官方 mask 只用于选择提示位置和事后评测，"
        "没有作为 mask 输入。",
        "- 大目标用目标内部距离变换最深点做点提示；小/细目标用外扩框做框提示。"
        "提示结果与原连通域框 IoU 低于阈值时，模拟人工换一种提示重试；仍对不上则拒绝。",
        "- 被拒绝的连通域没有人工补画，因此会体现为漏检（更接近“只用 SAM 辅助”的效果）。",
        "",
        f"可视化：`{viz_dir}`（每图 2×2：原图 / 官方 GT / SAM 辅助 / 差异图）",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "micro": summary["pixel_micro"],
        "macro_iou": summary["pixel_macro_iou"],
        "instance": summary["instance_gt"],
        "purity": summary["prediction_purity"],
        "classes": class_rows,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
