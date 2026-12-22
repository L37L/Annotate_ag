"""阶段 4 修正：图片级确认的多类别项目训练集。

口径：
- 图片级确认：有 manual/edited/verified/imported 标注，或 image.status 为
  verified/imported；纯 auto 未确认图排除；已确认图内的全部非删除 bbox 标注
  都入训（包括复核接受的 auto 框）；
- 一次训练一个项目多类模型：覆盖类别 C = 训练集里出现过正样本的类别，
  C 中在某张图缺失的类别作为负样本（配合 COCO loader include_negatives）；
- 只用 bbox，polygon/RLE 不参与；
- split 按图片/序列组划分一次：导入 split 优先，test 永不训练，val/gate 同组不跨集合；
- 输出多类 COCO（train/val）+ 独立 gate 清单，带冻结 manifest 与数据指纹。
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

HUMAN_SOURCES = ("manual", "edited", "verified", "imported")
ELIGIBLE_SOURCES = HUMAN_SOURCES  # 兼容旧引用
SEED = 42
DECISION_VERSION = "train-data-multiclass-v2"


def project_media_type(project_id: str) -> str:
    """项目媒体类型：image（默认）或 video。"""
    row = db.query_one("SELECT media_type FROM project WHERE id=?", (project_id,))
    if row is None:
        return "image"
    return str(row["media_type"] or "image")


def group_key(rel_path: str) -> str:
    p = Path(rel_path)
    stem = p.stem
    prefix = stem.rsplit("_", 1)[0] if "_" in stem else stem
    return f"{p.parent.as_posix()}/{prefix}"


def _project_classes(project_id: str) -> dict[int, dict[str, Any]]:
    rows = db.query_all(
        "SELECT id, name, name_en FROM class_label WHERE project_id=? ORDER BY order_index, id",
        (project_id,),
    )
    return {int(r["id"]): dict(r) for r in rows}


def _confirmed_images(project_id: str) -> tuple[dict[int, dict], dict[int, list[dict]], set[int], dict[str, int]]:
    """返回 (images, boxes_by_img, confirmed_ids, stats)。

    boxes_by_img 包含已确认图上的全部非删除 bbox 标注（所有类别、任意来源）；
    纯 auto 图不会进入。
    """
    images = {
        int(r["id"]): dict(r)
        for r in db.query_all(
            """SELECT id, abs_path, rel_path, width, height, status, split
                 FROM image WHERE project_id=? ORDER BY id""",
            (project_id,),
        )
    }
    ann_rows = db.query_all(
        """SELECT a.id, a.image_id, a.class_id, a.bbox_x1, a.bbox_y1,
                  a.bbox_x2, a.bbox_y2, a.source
             FROM annotation a
             JOIN class_label c ON c.id = a.class_id
            WHERE c.project_id=? AND a.deleted_at IS NULL
            ORDER BY a.image_id, a.id""",
        (project_id,),
    )
    human_count: dict[int, int] = defaultdict(int)
    boxes_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in ann_rows:
        iid = int(r["image_id"])
        if iid not in images:
            continue
        src = str(r["source"] or "")
        if src in HUMAN_SOURCES:
            human_count[iid] += 1
        x1, y1, x2, y2 = (float(r["bbox_x1"]), float(r["bbox_y1"]),
                          float(r["bbox_x2"]), float(r["bbox_y2"]))
        valid = x2 > x1 and y2 > y1
        boxes_by_img[iid].append({
            "ann_id": int(r["id"]), "class_id": int(r["class_id"]),
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "source": src, "valid": valid,
        })
    confirmed_ids = set()
    for iid, im in images.items():
        st = str(im["status"] or "")
        if human_count.get(iid, 0) > 0 or st in ("verified", "imported"):
            confirmed_ids.add(iid)
    stats = {
        "excluded_auto_images": 0,
        "excluded_auto_annotations": 0,
        "accepted_auto_annotations": 0,
    }
    for iid in list(images):
        if iid not in confirmed_ids:
            if boxes_by_img.get(iid):
                stats["excluded_auto_images"] += 1
                stats["excluded_auto_annotations"] += sum(
                    1 for b in boxes_by_img[iid] if b["source"] == "auto")
            boxes_by_img.pop(iid, None)
    for iid in confirmed_ids:
        for b in boxes_by_img.get(iid, []):
            if b["source"] == "auto":
                stats["accepted_auto_annotations"] += 1
            elif b["source"] not in HUMAN_SOURCES:
                b["valid"] = False
    for iid in list(boxes_by_img):
        boxes_by_img[iid] = [b for b in boxes_by_img[iid] if b["valid"]]
    return images, boxes_by_img, confirmed_ids, stats


def select_project_dataset(project_id: str, *, min_gate: int = 20,
                           min_val: int = 10,
                           max_frames: int | None = None,
                           group_frames: int | None = None) -> dict[str, Any]:
    if project_media_type(project_id) == "video":
        from . import video_training_data as vtd

        kwargs: dict[str, Any] = {"min_gate": min_gate, "min_val": min_val}
        if max_frames is not None:
            kwargs["max_frames"] = int(max_frames)
        if group_frames is not None:
            kwargs["group_frames"] = int(group_frames)
        return vtd.select_video_dataset(project_id, **kwargs)
    classes = _project_classes(project_id)
    images, boxes_by_img, confirmed_ids, stats = _confirmed_images(project_id)
    positive_ids = sorted(iid for iid in confirmed_ids if boxes_by_img.get(iid))
    pos_set = set(positive_ids)
    empty_ids = sorted(confirmed_ids - pos_set)

    groups: dict[str, list[int]] = defaultdict(list)
    for iid in positive_ids:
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
    rng = random.Random(f"{SEED}:split:{project_id}")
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

    train_class_ids: set[int] = set()
    for iid in assigned["train"]:
        for b in boxes_by_img.get(iid, []):
            if b["class_id"] in classes:
                train_class_ids.add(b["class_id"])
    covered = [cid for cid in sorted(classes) if cid in train_class_ids]
    covered_set = set(covered)
    if not covered:
        return {
            "project_id": project_id, "media_type": "image",
            "classes": [], "class_order": [],
            "prompts": {}, "images": [],
            "counts": {"train": 0, "val": 0, "gate": 0},
            "positive_counts": {"train": 0, "val": 0, "gate": 0},
            "empty_counts": {"train": 0, "val": 0, "gate": 0},
            "class_counts": {}, "data_fingerprint": "", "warnings": [], **stats,
        }

    prompts: dict[int, str] = {}
    warnings: list[str] = []
    for cid in covered:
        name = str(classes[cid]["name"])
        prompt = str(classes[cid].get("name_en") or "").strip()
        if not prompt:
            prompt = name
            warnings.append(f"类别「{name}」缺少 name_en，回退使用中文名作为 prompt")
        prompts[cid] = prompt
    seen: dict[str, str] = {}
    for cid in covered:
        key = prompts[cid].strip().lower()
        if key in seen:
            raise ValueError(
                f"覆盖类别「{seen[key]}」与「{classes[cid]['name']}」的提示词重复"
                f"（{prompts[cid]!r}），请先修改 name_en 区分后再训练"
            )
        seen[key] = str(classes[cid]["name"])

    train_pos = assigned["train"]
    train_neg, val_neg, gate_neg = [], [], []
    for iid in empty_ids:
        sp = str(images[iid]["split"] or "").lower()
        if sp == "test":
            gate_neg.append(iid)
        elif sp == "val":
            val_neg.append(iid)
        else:
            train_neg.append(iid)
    cap = int(max(0, len(train_pos) * 0.2))
    train_neg = train_neg[:cap]

    records: list[dict[str, Any]] = []

    def _add(iid: int, split_name: str, negative: bool) -> None:
        boxes = []
        present: set[int] = set()
        if not negative:
            for b in boxes_by_img.get(iid, []):
                cid = b["class_id"]
                if cid not in covered_set:
                    continue
                boxes.append({
                    "class_id": cid, "class_name": classes[cid]["name"],
                    "bbox": b["bbox"],
                })
                present.add(cid)
        negative_classes = [
            classes[cid]["name"] for cid in covered if cid not in present
        ]
        records.append({
            "image_id": iid, "rel_path": images[iid]["rel_path"],
            "abs_path": images[iid]["abs_path"], "width": images[iid]["width"],
            "height": images[iid]["height"], "split": split_name,
            "group": group_key(images[iid]["rel_path"]),
            "boxes": boxes, "present_class_ids": sorted(present),
            "negative_classes": negative_classes, "negative": negative,
        })

    for iid in sorted(assigned["train"]):
        _add(iid, "train", False)
    for iid in train_neg:
        _add(iid, "train", True)
    for iid in sorted(assigned["val"]):
        _add(iid, "val", False)
    for iid in val_neg:
        _add(iid, "val", True)
    for iid in sorted(assigned["gate"]):
        _add(iid, "gate", False)
    for iid in gate_neg:
        _add(iid, "gate", True)

    class_names = [classes[cid]["name"] for cid in covered]
    class_counts: dict[str, dict[str, int]] = {
        name: {"train": 0, "val": 0, "gate": 0} for name in class_names
    }
    for r in records:
        if r["negative"]:
            continue
        present = {b["class_name"] for b in r["boxes"]}
        for name in present:
            class_counts[name][r["split"]] += 1
    counts = {s: sum(1 for r in records if r["split"] == s) for s in ("train", "val", "gate")}
    positive_counts = {s: sum(1 for r in records if r["split"] == s and not r["negative"])
                       for s in ("train", "val", "gate")}
    empty_counts = {s: counts[s] - positive_counts[s] for s in counts}

    class_order = [{
        "class_id": cid, "name": classes[cid]["name"],
        "name_en": str(classes[cid].get("name_en") or ""),
        "prompt": prompts[cid],
        "prompt_fallback": not bool(str(classes[cid].get("name_en") or "").strip()),
    } for cid in covered]

    material = {
        "version": DECISION_VERSION, "project_id": project_id, "seed": SEED,
        "classes": class_order,
        "splits": {
            s: [
                {"image_id": r["image_id"], "negative": r["negative"],
                 "boxes": [[b["class_id"], b["bbox"]] for b in r["boxes"]]}
                for r in records if r["split"] == s
            ]
            for s in ("train", "val", "gate")
        },
    }
    fp = hashlib.sha256(json.dumps(material, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
    return {
        "project_id": project_id, "media_type": "image",
        "classes": class_order,
        "class_order": class_order,
        "prompts": {c["name"]: c["prompt"] for c in class_order},
        "images": records, "counts": counts, "positive_counts": positive_counts,
        "empty_counts": empty_counts, "class_counts": class_counts,
        "data_fingerprint": fp, "warnings": warnings, **stats,
    }


def select_dataset(project_id: str, class_name: str | None = None, *,
                   min_gate: int = 20, min_val: int = 10) -> dict[str, Any]:
    """兼容旧入口：忽略 class_name，返回项目级多类数据。"""
    return select_project_dataset(project_id, min_gate=min_gate, min_val=min_val)


def _link_or_copy(src: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_dataset(project_id: str, work: Path, *,
                  min_gate: int = 20, min_val: int = 10,
                  max_frames: int | None = None,
                  group_frames: int | None = None) -> dict[str, Any]:
    """生成多类 COCO 的 exp 训练 work 目录（train/val）和 gate/val 验收集。"""
    if project_media_type(project_id) == "video":
        from . import video_training_data as vtd

        kwargs: dict[str, Any] = {"min_gate": min_gate, "min_val": min_val}
        if max_frames is not None:
            kwargs["max_frames"] = int(max_frames)
        if group_frames is not None:
            kwargs["group_frames"] = int(group_frames)
        return vtd.build_video_dataset(project_id, work, **kwargs)
    data = select_project_dataset(project_id, min_gate=min_gate, min_val=min_val)
    if not data["classes"]:
        raise ValueError("没有可训练的已确认标注（需人工确认/导入的 bbox）")
    if data["positive_counts"]["train"] == 0 or data["positive_counts"]["val"] == 0:
        raise ValueError("训练/验证集没有足够正样本，无法训练")
    work.mkdir(parents=True, exist_ok=True)
    cat_id = {c["class_id"]: i + 1 for i, c in enumerate(data["classes"])}
    coco_by_split: dict[str, dict[str, Any]] = {
        s: {
            "images": [], "annotations": [],
            "categories": [
                {"id": cat_id[c["class_id"]], "name": c["prompt"], "class_name": c["name"]}
                for c in data["classes"]
            ],
        }
        for s in ("train", "val")
    }
    gate_rows, val_rows = [], []
    meta_splits: dict[str, list[str]] = {"train": [], "val": [], "gate": []}
    split_next_id = {"train": 0, "val": 0}
    pure_negatives: dict[str, int] = {"train": 0, "val": 0, "gate": 0}

    def _eval_row(r: dict[str, Any]) -> dict[str, Any]:
        gt_by_class = {c["name"]: [] for c in data["classes"]}
        for b in r["boxes"]:
            gt_by_class[b["class_name"]].append(b["bbox"])
        return {
            "image_id": r["image_id"], "rel_path": r["rel_path"],
            "image_path": r["abs_path"], "width": r["width"], "height": r["height"],
            "gt_by_class": gt_by_class,
            "negative_classes": list(r["negative_classes"]),
            "negative": r["negative"], "group": r["group"],
        }

    for r in data["images"]:
        split = r["split"]
        meta_splits[split].append(r["rel_path"])
        if split == "gate":
            gate_rows.append(_eval_row(r))
            continue
        if split == "val":
            val_rows.append(_eval_row(r))
        coco = coco_by_split[split]
        idx = split_next_id[split]
        split_next_id[split] += 1
        fname = f"{r['image_id']}_{Path(r['rel_path']).name}"
        _link_or_copy(r["abs_path"], work / "images" / split / fname)
        coco["images"].append({"id": idx, "file_name": fname,
                               "width": r["width"], "height": r["height"]})
        if r["negative"]:
            pure_negatives[split] += 1
        for b in r["boxes"]:
            x1, y1, x2, y2 = b["bbox"]
            coco["annotations"].append({
                "id": len(coco["annotations"]), "image_id": idx,
                "category_id": cat_id[b["class_id"]],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": max(0.0, (x2 - x1) * (y2 - y1)),
                "iscrowd": 0, "segmentation": [],
            })
    ann_dir = work / "data/ann"
    ann_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": SEED, "resolution": 1008,
        "classes": [
            {"class_id": c["class_id"], "name": c["name"], "prompt": c["prompt"]}
            for c in data["classes"]
        ],
        "prompt_map": {c["name"]: c["prompt"] for c in data["classes"]},
        "project_id": project_id,
        "data_fingerprint": data["data_fingerprint"], "splits": {},
    }
    for split in ("train", "val"):
        ann_path = ann_dir / f"{split}.json"
        ann_path.write_text(json.dumps(coco_by_split[split], ensure_ascii=False),
                            encoding="utf-8")
        manifest["splits"][split] = {
            "n_images": len(coco_by_split[split]["images"]),
            "n_boxes": len(coco_by_split[split]["annotations"]),
            "ann_file": str(ann_path), "img_dir": str(work / "images" / split),
            "images": [im["file_name"] for im in coco_by_split[split]["images"]],
        }
    (work / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    dataset_manifest = {
        "project_id": project_id,
        "media_type": "image",
        "classes": data["classes"],
        "prompt_map": data["prompts"],
        "prompt_fallback_used": any(c["prompt_fallback"] for c in data["classes"]),
        "warnings": data["warnings"],
        "data_fingerprint": data["data_fingerprint"],
        "counts": data["counts"], "positive_counts": data["positive_counts"],
        "empty_counts": data["empty_counts"], "class_counts": data["class_counts"],
        "excluded_auto_images": data["excluded_auto_images"],
        "excluded_auto_annotations": data["excluded_auto_annotations"],
        "accepted_auto_annotations": data["accepted_auto_annotations"],
        "negatives_train": pure_negatives["train"],
        "splits": meta_splits,
        "val_eval": val_rows, "gate": gate_rows,
        "eligible_sources": list(HUMAN_SOURCES),
        "annotation_modality": "bbox-only",
        "selection_version": DECISION_VERSION,
    }
    (work / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return dataset_manifest


def confirmed_image_counts(project_id: str) -> dict[str, Any]:
    """项目级已确认样本数（图片按图去重；视频项目按确认帧去重）和每类计数。"""
    if project_media_type(project_id) == "video":
        from . import video_training_data as vtd

        return vtd.confirmed_video_counts(project_id)
    _images, boxes_by_img, confirmed_ids, _stats = _confirmed_images(project_id)
    class_names = {
        int(r["id"]): str(r["name"])
        for r in db.query_all("SELECT id, name FROM class_label WHERE project_id=?", (project_id,))
    }
    positive_ids = [iid for iid in confirmed_ids if boxes_by_img.get(iid)]
    per_class: dict[str, int] = defaultdict(int)
    for iid in positive_ids:
        for cid in {b["class_id"] for b in boxes_by_img[iid]}:
            if cid in class_names:
                per_class[class_names[cid]] += 1
    return {
        "media_type": "image",
        "confirmed_images": len(positive_ids),
        "confirmed_frames": len(positive_ids),  # 兼容统一展示字段
        "confirmed_images_with_empty": len(confirmed_ids),
        "confirmed_tracks": 0,
        "per_class": dict(per_class),
    }


def labeled_image_counts(project_id: str) -> dict[str, int]:
    """兼容旧接口：每类已确认正样本图片数。"""
    return dict(confirmed_image_counts(project_id)["per_class"])
