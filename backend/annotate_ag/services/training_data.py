"""阶段 4：把项目里可用的复核/导入标注冻结成单类别训练集。

规则：
- 只用 manual/edited/verified/imported 的 GT；自动标注一律排除；
- 只用 bbox（polygon/mask 不进入训练）；
- 导入自带 image.split 优先：train 训练、val 选 best、test 只做上线 gate；
  无 split 或某边不足时按图片/序列分组补齐，同一组绝不跨 split；
- 空图负样本只取导入/已复核空图，训练集里最多占 20%；
- 输出可与 exp_sam3_llvip_finetune.train() 直接配合的 work 目录 + 冻结 manifest。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from .. import db

ELIGIBLE_SOURCES = ("manual", "edited", "verified", "imported")
SEED = 42
DECISION_VERSION = "train-data-v1"


def group_key(rel_path: str) -> str:
    p = Path(rel_path)
    stem = p.stem
    prefix = stem.rsplit("_", 1)[0] if "_" in stem else stem
    return f"{p.parent.as_posix()}/{prefix}"


def _query_rows(project_id: str, class_name: str) -> tuple[list[dict], dict[int, list[dict]], dict[int, dict]]:
    anns = db.query_all(
        f"""
        SELECT a.id, a.image_id, a.bbox_x1, a.bbox_y1, a.bbox_x2, a.bbox_y2,
               a.source, a.import_id, a.polygon_json
          FROM annotation a
          JOIN class_label c ON c.id = a.class_id
         WHERE c.project_id = ? AND lower(c.name) = lower(?)
           AND a.deleted_at IS NULL
           AND a.source IN ({','.join('?' for _ in ELIGIBLE_SOURCES)})
         ORDER BY a.image_id, a.id
        """,
        (project_id, class_name, *ELIGIBLE_SOURCES),
    )
    images_rows = db.query_all(
        """SELECT id, abs_path, rel_path, width, height, status, split
             FROM image WHERE project_id = ? ORDER BY id""",
        (project_id,),
    )
    images = {int(r["id"]): dict(r) for r in images_rows}
    boxes_by_img: dict[int, list[dict]] = defaultdict(list)
    excluded_auto = 0
    for r in anns:
        x1, y1, x2, y2 = (float(r["bbox_x1"]), float(r["bbox_y1"]),
                          float(r["bbox_x2"]), float(r["bbox_y2"]))
        if not (x2 > x1 and y2 > y1):
            continue
        boxes_by_img[int(r["image_id"])].append({
            "ann_id": int(r["id"]), "bbox": [round(x1, 2), round(y1, 2),
                                           round(x2, 2), round(y2, 2)],
            "source": r["source"], "import_id": r["import_id"],
        })
    excluded_auto = int(db.query_scalar(
        """SELECT COUNT(*) FROM annotation a JOIN class_label c ON c.id=a.class_id
            WHERE c.project_id=? AND lower(c.name)=lower(?)
              AND a.deleted_at IS NULL AND a.source='auto'""",
        (project_id, class_name), 0,
    ) or 0)
    return images_rows, boxes_by_img, {"excluded_auto": excluded_auto}


def select_dataset(project_id: str, class_name: str, *, min_gate: int = 20,
                   min_val: int = 10) -> dict[str, Any]:
    images_rows, boxes_by_img, audit = _query_rows(project_id, class_name)
    images = {int(r["id"]): dict(r) for r in images_rows}
    pos_ids = [iid for iid in images if boxes_by_img.get(iid)]
    pos_set = set(pos_ids)
    # 任何该类标注（包括 auto / 无效框）所在的图都不能当空图负样本
    any_class_imgs = {
        int(r["image_id"]) for r in db.query_all(
            """SELECT DISTINCT a.image_id FROM annotation a
                 JOIN class_label c ON c.id=a.class_id
                WHERE c.project_id=? AND lower(c.name)=lower(?)
                  AND a.deleted_at IS NULL""",
            (project_id, class_name),
        )
    }

    # 以组为单位分配 split：组内出现更严格 split 时整体归到更严格那边
    groups: dict[str, list[int]] = defaultdict(list)
    for iid in pos_ids:
        groups[group_key(images[iid]["rel_path"])].append(iid)
    forced: dict[str, str] = {}
    for g, ids in groups.items():
        splits = {str(images[i]["split"] or "").lower() for i in ids}
        if "test" in splits:
            forced[g] = "gate"
        elif "val" in splits:
            forced[g] = "val"
        elif "train" in splits:
            forced[g] = "train"
    assigned = {s: set() for s in ("train", "val", "gate")}
    free_groups: list[str] = []
    for g, ids in sorted(groups.items()):
        target = forced.get(g)
        if target:
            assigned[target].update(ids)
        else:
            free_groups.append(g)
    rng = random.Random(f"{SEED}:split:{project_id}:{class_name}")
    rng.shuffle(free_groups)

    def _take_from_free(target: str, need: int) -> None:
        while need > 0 and free_groups:
            g = free_groups.pop()
            assigned[target].update(groups[g])
            need -= len(groups[g])

    def _take_from_train(target: str, need: int) -> None:
        train_groups = sorted({group_key(images[i]["rel_path"]) for i in assigned["train"]})
        rng.shuffle(train_groups)
        for g in train_groups:
            if need <= 0:
                break
            if assigned["train"] >= set(groups[g]):
                assigned["train"].difference_update(groups[g])
                assigned[target].update(groups[g])
                need -= len(groups[g])

    if len(assigned["gate"]) < min_gate:
        _take_from_free("gate", min_gate - len(assigned["gate"]))
    if len(assigned["gate"]) < min_gate:
        _take_from_train("gate", min_gate - len(assigned["gate"]))
    if len(assigned["val"]) < min_val:
        _take_from_free("val", min_val - len(assigned["val"]))
    if len(assigned["val"]) < min_val:
        _take_from_train("val", min_val - len(assigned["val"]))
    assigned["train"].update(i for g in free_groups for i in groups[g])

    # 负样本：只取导入/已复核且无该类框的图；训练集负样本最多 20%
    negatives = []
    for r in images_rows:
        iid = int(r["id"])
        if iid in any_class_imgs:
            continue
        if str(r["status"] or "") in ("imported", "verified"):
            negatives.append(iid)
    train_pos = assigned["train"]
    train_neg, val_neg, gate_neg = [], [], []
    for iid in negatives:
        sp = str(images[iid]["split"] or "").lower()
        if sp == "test":
            gate_neg.append(iid)
        elif sp == "val":
            val_neg.append(iid)
        else:
            train_neg.append(iid)
    cap = int(max(0, len(train_pos) * 0.2))
    train_neg = train_neg[:cap]

    all_images = []
    split_map = {}
    for split_name, ids, negs in (
        ("train", sorted(train_pos), train_neg),
        ("val", sorted(assigned["val"]), val_neg),
        ("gate", sorted(assigned["gate"]), gate_neg),
    ):
        for iid in ids:
            split_map[iid] = split_name
            all_images.append({
                "image_id": iid, "rel_path": images[iid]["rel_path"],
                "abs_path": images[iid]["abs_path"], "width": images[iid]["width"],
                "height": images[iid]["height"], "split": split_name,
                "group": group_key(images[iid]["rel_path"]),
                "boxes": boxes_by_img[iid],
                "negative": False,
            })
        for iid in negs:
            split_map[iid] = split_name
            all_images.append({
                "image_id": iid, "rel_path": images[iid]["rel_path"],
                "abs_path": images[iid]["abs_path"], "width": images[iid]["width"],
                "height": images[iid]["height"], "split": split_name,
                "group": group_key(images[iid]["rel_path"]),
                "boxes": [], "negative": True,
            })
    counts = {s: sum(1 for r in all_images if r["split"] == s) for s in ("train", "val", "gate")}
    pos_counts = {s: sum(1 for r in all_images if r["split"] == s and not r["negative"])
                  for s in ("train", "val", "gate")}
    material = {
        "version": DECISION_VERSION, "project_id": project_id,
        "class_name": class_name, "seed": SEED,
        "splits": {
            s: sorted([{"image_id": r["image_id"], "sha": None,
                        "boxes": r["boxes"], "negative": r["negative"]}
                       for r in all_images if r["split"] == s],
                      key=lambda x: x["image_id"])
            for s in ("train", "val", "gate")
        },
    }
    fp = hashlib.sha256(json.dumps(material, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
    return {
        "project_id": project_id, "class_name": class_name, "seed": SEED,
        "images": all_images, "counts": counts, "positive_counts": pos_counts,
        "data_fingerprint": fp, "excluded_auto_annotations": audit["excluded_auto"],
        "negatives_train": len(train_neg),
    }


def _prompt_for_class(project_id: str, class_name: str) -> tuple[str, bool]:
    row = db.query_one(
        "SELECT name_en FROM class_label WHERE project_id=? AND lower(name)=lower(?)",
        (project_id, class_name),
    )
    name_en = str(row["name_en"] or "").strip() if row else ""
    return (name_en or class_name), bool(not name_en)


def _link_or_copy(src: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_dataset(project_id: str, class_name: str, work: Path, *,
                  min_gate: int = 20, min_val: int = 10) -> dict[str, Any]:
    """生成 exp.train 可用的 work 目录（train/val）和 gate 清单。"""
    data = select_dataset(project_id, class_name, min_gate=min_gate, min_val=min_val)
    prompt, used_fallback = _prompt_for_class(project_id, class_name)
    if data["positive_counts"]["train"] == 0 or data["positive_counts"]["val"] == 0:
        raise ValueError("训练/验证集没有该类别正样本，无法训练")
    work.mkdir(parents=True, exist_ok=True)
    coco_by_split: dict[str, dict[str, Any]] = {
        s: {"images": [], "annotations": [],
            "categories": [{"id": 1, "name": prompt}]} for s in ("train", "val")
    }
    gate_rows = []
    val_rows = []
    meta_splits: dict[str, list[str]] = {"train": [], "val": [], "gate": []}
    split_next_id = {"train": 0, "val": 0}
    for r in data["images"]:
        split = r["split"]
        meta_splits[split].append(r["rel_path"])
        if split == "val":
            val_rows.append({
                "image_id": r["image_id"], "rel_path": r["rel_path"],
                "image_path": r["abs_path"], "width": r["width"], "height": r["height"],
                "gt": [b["bbox"] for b in r["boxes"]], "negative": r["negative"],
            })
        if split == "gate":
            gate_rows.append({
                "image_id": r["image_id"], "rel_path": r["rel_path"],
                "image_path": r["abs_path"], "width": r["width"], "height": r["height"],
                "gt": [b["bbox"] for b in r["boxes"]], "negative": r["negative"],
            })
            continue
        coco = coco_by_split[split]
        idx = split_next_id[split]
        split_next_id[split] += 1
        fname = f"{r['image_id']}_{Path(r['rel_path']).name}"
        _link_or_copy(r["abs_path"], work / "images" / split / fname)
        coco["images"].append({"id": idx, "file_name": fname,
                               "width": r["width"], "height": r["height"]})
        for b in r["boxes"]:
            x1, y1, x2, y2 = b["bbox"]
            coco["annotations"].append({
                "id": len(coco["annotations"]), "image_id": idx, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": max(0.0, (x2 - x1) * (y2 - y1)),
                "iscrowd": 0, "segmentation": [],
            })
    ann_dir = work / "data/ann"
    ann_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": SEED, "resolution": 1008, "prompt": prompt,
        "project_id": project_id, "class_name": class_name,
        "data_fingerprint": data["data_fingerprint"], "splits": {},
    }
    for split in ("train", "val"):
        ann_path = ann_dir / f"{split}.json"
        ann_path.write_text(json.dumps(coco_by_split[split], ensure_ascii=False), encoding="utf-8")
        manifest["splits"][split] = {
            "n_images": len(coco_by_split[split]["images"]),
            "n_boxes": len(coco_by_split[split]["annotations"]),
            "ann_file": str(ann_path), "img_dir": str(work / "images" / split),
            "images": [im["file_name"] for im in coco_by_split[split]["images"]],
        }
    (work / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    dataset_manifest = {
        "project_id": project_id, "class_name": class_name, "prompt": prompt,
        "prompt_fallback_used": used_fallback, "data_fingerprint": data["data_fingerprint"],
        "counts": data["counts"], "positive_counts": data["positive_counts"],
        "excluded_auto_annotations": data["excluded_auto_annotations"],
        "negatives_train": data["negatives_train"],
        "splits": meta_splits, "val_eval": val_rows, "gate": gate_rows,
        "eligible_sources": list(ELIGIBLE_SOURCES),
        "annotation_modality": "bbox-only",
    }
    (work / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return dataset_manifest


def labeled_image_counts(project_id: str) -> dict[str, int]:
    """每个类别可用的已标注图数量（用于 100 张触发门槛/前端展示）。"""
    rows = db.query_all(
        f"""
        SELECT c.name, COUNT(DISTINCT a.image_id) AS n
          FROM class_label c
          JOIN annotation a ON a.class_id = c.id
         WHERE c.project_id = ? AND a.deleted_at IS NULL
           AND a.source IN ({','.join('?' for _ in ELIGIBLE_SOURCES)})
           AND a.bbox_x2 > a.bbox_x1 AND a.bbox_y2 > a.bbox_y1
         GROUP BY c.name
        """,
        (project_id, *ELIGIBLE_SOURCES),
    )
    return {str(r["name"]): int(r["n"]) for r in rows}
