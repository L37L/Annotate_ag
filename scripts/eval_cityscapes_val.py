"""用 Cityscapes val 官方语义标注做参照，模拟人工操作员使用标注系统。

流程完全走 API（与前端相同的端点）：
  1. 读取官方 trainId mask，对 thing 类别做连通域；
  2. 对每个连通域模拟人工选择提示方式：
       - 大目标：在目标内部取距离变换最深的一点，发点提示；
       - 小/细目标：按外接框稍微外扩，发框提示；
  3. 调 /api/images/{id}/refine 得到 SAM mask；
  4. 人以「框和选中的目标是否对得上」为判据决定采用或换一种提示重试；
  5. PUT /api/images/{id}/annotations 保存（与前端 Ctrl+S 同一个接口）。

官方 mask 只用于选择提示位置和事后评测，**不把官方 mask 喂给 SAM**。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

API = "http://127.0.0.1:8010"
DATA = Path("/media/ddc/新加卷/hys/ljf/mmsegmentation-main/mmsegmentation-main/data/cityscapes_cleaned")
IMAGES = DATA / "images/val"
GT_DIR = DATA / "annotations/val"
OUT = Path("/media/ddc/新加卷/hys/ljf/Annotate_ag/data/eval_cityscapes")
PROJECT_NAME = "Cityscapes val · SAM 辅助人工评测"

# Cityscapes trainId -> 系统里的类别名
THINGS = {
    6: "交通灯",
    7: "交通标志",
    11: "行人",
    12: "骑行者",
    13: "汽车",
    14: "卡车",
    15: "公交车",
    16: "火车",
    17: "摩托车",
    18: "自行车",
}

SELECTED = [
    "frankfurt_000000_000294.png",
    "frankfurt_000001_000538.png",
    "frankfurt_000001_017459.png",
    "lindau_000000_000019.png",
    "munster_000024_000019.png",
    "munster_000074_000019.png",
]

MIN_COMPONENT_AREA = 120
SMALL_MIN_DIM = 32
SMALL_AREA = 800
CONFIDENCE = 0.3
# 人工判断「框对上了」的宽松阈值；小/细目标允许低一些
ACCEPT_IOU = 0.25
ACCEPT_IOU_SMALL = 0.15


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def pick_point(labels, comp_id, dist):
    comp = labels == comp_id
    scores = np.where(comp, dist, -1.0)
    y, x = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return int(x), int(y)


def ensure_project(client: httpx.Client) -> tuple[str, dict[str, int]]:
    projects = client.get(f"{API}/api/projects").json()["projects"]
    project = next((p for p in projects if p["name"] == PROJECT_NAME), None)
    if project is None:
        print("未找到评测项目，请先创建（见 problem/README 或脚本说明）", flush=True)
        raise SystemExit(1)
    pid = project["id"]
    detail = client.get(f"{API}/api/projects/{pid}").json()["project"]
    class_ids = {c["name"]: int(c["id"]) for c in detail.get("classes", [])}
    missing = [name for name in THINGS.values() if name not in class_ids]
    if missing:
        raise SystemExit(f"项目缺少类别：{missing}")
    return pid, class_ids


def list_images(client: httpx.Client, pid: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    cursor = 0
    while True:
        data = client.get(
            f"{API}/api/projects/{pid}/images",
            params={"cursor": cursor, "limit": 1000},
        ).json()
        for row in data["images"]:
            out[row["rel_path"]] = row
        if data["next_cursor"] is None:
            break
        cursor = int(data["next_cursor"])
    return out


def refine(client: httpx.Client, image_id: int, mode: str, point=None, box=None) -> dict | None:
    payload = {
        "confidence": CONFIDENCE,
        "max_results": 1,
        "return_masks": True,
    }
    if mode == "point":
        payload["points"] = [[point[0], point[1], 1]]
    else:
        payload["boxes"] = [[box[0], box[1], box[2], box[3], True]]
    for attempt in range(3):
        try:
            r = client.post(f"{API}/api/images/{image_id}/refine", json=payload)
            if r.status_code >= 500 and attempt < 2:
                time.sleep(2 + attempt * 2)
                continue
            r.raise_for_status()
            data = r.json()
            return data if data.get("detections") else None
        except Exception as exc:
            if attempt >= 2:
                print(f"  refine 失败：{exc}", flush=True)
                return None
            time.sleep(2 + attempt * 2)
    return None


def annotate_image(client, image_id: int, gt: np.ndarray, class_ids: dict[str, int], log: dict) -> dict:
    h, w = gt.shape
    annotations: list[dict] = []
    per_class: dict[str, int] = {}
    per_component: list[dict] = []

    for gt_id, class_name in THINGS.items():
        mask = (gt == gt_id).astype(np.uint8)
        if not mask.any():
            continue
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        class_id = class_ids[class_name]
        for comp_id in range(1, num):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < MIN_COMPONENT_AREA:
                continue
            x = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(stats[comp_id, cv2.CC_STAT_TOP])
            bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
            comp_bbox = (x, y, x + bw, y + bh)
            px, py = pick_point(labels, comp_id, dist)

            small = min(bw, bh) < SMALL_MIN_DIM or area < SMALL_AREA
            if small:
                pad1 = max(4, int(0.06 * max(bw, bh)))
                pad2 = max(10, int(0.16 * max(bw, bh)))
            else:
                # 大目标框可以画得紧一些；框提示本身不依赖小框外扩
                pad1 = max(2, int(0.03 * max(bw, bh)))
                pad2 = max(6, int(0.10 * max(bw, bh)))
            box1 = (
                max(0, x - pad1), max(0, y - pad1),
                min(w, x + bw + pad1), min(h, y + bh + pad1),
            )
            box2 = (
                max(0, x - pad2), max(0, y - pad2),
                min(w, x + bw + pad2), min(h, y + bh + pad2),
            )
            # 第四轮：同一目标把点提示和框提示都试一下，选和目标准得上的那个。
            #  - 大目标：point + 紧框；不够好再加一个大一点的框
            #  - 小/细目标：紧框 + 更大的框
            if small:
                prompts = [("box", box1), ("box", box2)]
            else:
                prompts = [("point", None), ("box", box1), ("box", box2)]
            accept_iou = ACCEPT_IOU_SMALL if small else ACCEPT_IOU

            attempts = []
            best = None
            for mode, mode_box in prompts:
                mode_point = (px, py) if mode == "point" else None
                data = refine(client, image_id, mode, point=mode_point, box=mode_box)
                if not data:
                    attempts.append({"mode": mode, "ok": False})
                    continue
                det = data["detections"][0]
                iou = bbox_iou(det["bbox"], comp_bbox)
                attempts.append({
                    "mode": mode, "ok": True, "iou": round(iou, 3),
                    "score": round(float(det.get("score", 0)), 3),
                })
                if best is None or iou > best[0]:
                    best = (iou, mode, det)
                # 前两种提示已经对得很准时，没必要再试第三种
                if iou >= 0.7:
                    break

            accepted = best is not None and best[0] >= accept_iou
            if accepted:
                iou, mode, det = best
                annotations.append({
                    "class_id": class_id,
                    "bbox": det["bbox"],
                    "polygon": det.get("polygon") or [],
                    "mask_index": int(det.get("mask_index", -1)),
                    "area": float(det.get("area", 0.0)),
                    "score": float(det.get("score", 0.0)),
                    "source": "manual",
                })
                per_class[class_name] = per_class.get(class_name, 0) + 1
            per_component.append({
                "class": class_name,
                "component_area": area,
                "gt_bbox": [x, y, x + bw, y + bh],
                "prompt_point": [px, py],
                "small": small,
                "attempts": attempts,
                "accepted": accepted,
                "chosen_mode": best[1] if accepted else None,
                "chosen_iou": round(best[0], 3) if accepted else None,
            })

    r = client.put(
        f"{API}/api/images/{image_id}/annotations",
        json={"annotations": annotations},
        timeout=180,
    )
    r.raise_for_status()
    log.update({
        "image_id": image_id,
        "reference_annotations": len(annotations),
        "per_class": per_class,
        "components": per_component,
        "save": r.json(),
    })
    return log


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=600.0) as client:
        pid, class_ids = ensure_project(client)
        images = list_images(client, pid)
        print(f"项目 {pid}，类别 {class_ids}", flush=True)
        run = {"project_id": pid, "images": [], "started_at": time.time()}
        for name in SELECTED:
            row = images.get(name)
            if row is None:
                print(f"缺少图片 {name}", flush=True)
                continue
            image_id = int(row["id"])
            if args.skip_existing:
                existing = client.get(f"{API}/api/images/{image_id}/annotations").json()
                if existing.get("annotations"):
                    print(f"跳过 {name}（已有 {len(existing['annotations'])} 条标注）", flush=True)
                    continue
            gt = np.array(Image.open(GT_DIR / name))
            print(f"\n== {name} (image_id={image_id}) ==", flush=True)
            t0 = time.time()
            log = annotate_image(client, image_id, gt, class_ids, {"file": name})
            log["seconds"] = round(time.time() - t0, 1)
            run["images"].append(log)
            print(
                f"  采用 {log['reference_annotations']} 条，"
                f"类别 {log['per_class']}，耗时 {log['seconds']}s",
                flush=True,
            )
        run["finished_at"] = time.time()
        run["elapsed_seconds"] = round(run["finished_at"] - run["started_at"], 1)
        (OUT / "run_log.json").write_text(
            json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        total = sum(x["reference_annotations"] for x in run["images"])
        comps = [c for x in run["images"] for c in x["components"]]
        accepted = sum(1 for c in comps if c["accepted"])
        print(
            f"\n完成：{len(run['images'])} 张图，提示 {len(comps)} 个连通域，"
            f"采用 {accepted} 个，保存 {total} 条标注，总耗时 {run['elapsed_seconds']}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
