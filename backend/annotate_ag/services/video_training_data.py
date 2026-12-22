"""视频项目的模型微调数据集：已确认轨道逐帧提取为带框图片。

口径：
- 只有人工要求的轨道进入训练：来源为 verified / manual / edited / imported，
  并且未软删除；纯 auto 未确认轨道排除；
- 轨道帧表里的 bbox 是源视频像素坐标，这里换算到规范分析帧坐标；
- 按视频帧去重：同一帧上所有已确认轨道的框都属于这一帧；缺失的覆盖类别
  按负样本处理（与图片项目多类训练一致）；
- 采样上限 ``max_video_frames``，按时间轴均匀抽样；按连续时间段分组划分
  train/val/gate，避免相邻帧泄漏；gate/val 至少达到配置帧数；
- 真实帧图片在 build_video_dataset 时从规范分析帧缓存硬链接/复制到 work 目录。
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .. import db

HUMAN_TRACK_SOURCES = ("verified", "manual", "edited", "imported")
SEED = 42
DECISION_VERSION = "train-data-video-v1"
DEFAULT_MAX_VIDEO_FRAMES = 200
DEFAULT_VIDEO_GROUP_FRAMES = 8
DEFAULT_MIN_GATE = 20
DEFAULT_MIN_VAL = 10


def _project_classes(project_id: str) -> dict[int, dict[str, Any]]:
    rows = db.query_all(
        "SELECT id, name, name_en FROM class_label WHERE project_id=? "
        "ORDER BY order_index, id",
        (project_id,),
    )
    return {int(r["id"]): dict(r) for r in rows}


def _videos(project_id: str) -> dict[int, dict[str, Any]]:
    rows = db.query_all("SELECT * FROM video WHERE project_id=? ORDER BY id", (project_id,))
    return {int(r["id"]): dict(r) for r in rows}


def _confirmed_track_rows(project_id: str) -> list[dict[str, Any]]:
    """已确认轨道的逐帧行（只取本项目的类别/视频，未删除轨道）。"""
    marks = ",".join("?" for _ in HUMAN_TRACK_SOURCES)
    return db.rows_to_dicts(db.query_all(
        f"""
        SELECT t.id AS track_id, t.video_id, t.class_id, t.source,
               f.frame_index, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2
          FROM video_track t
          JOIN video v ON v.id = t.video_id
          JOIN class_label c ON c.id = t.class_id
          JOIN video_track_frame f ON f.track_id = t.id
         WHERE v.project_id = ? AND c.project_id = ?
           AND t.deleted_at IS NULL
           AND t.source IN ({marks})
         ORDER BY t.video_id, f.frame_index, t.id
        """,
        (project_id, project_id, *HUMAN_TRACK_SOURCES),
    ))


def _to_analysis_coords(video: dict[str, Any], row: dict[str, Any]) -> tuple[list[float], int, int] | None:
    """源视频像素 bbox -> 规范分析帧像素 bbox（clamp 到分析帧内）。"""
    aw = int(video.get("analysis_width") or 0)
    ah = int(video.get("analysis_height") or 0)
    sw = int(video.get("width") or 0) or aw
    sh = int(video.get("height") or 0) or ah
    if aw <= 0 or ah <= 0 or sw <= 0 or sh <= 0:
        return None
    sx = aw / float(sw)
    sy = ah / float(sh)
    x1 = max(0.0, min(float(aw), float(row.get("bbox_x1") or 0.0) * sx))
    y1 = max(0.0, min(float(ah), float(row.get("bbox_y1") or 0.0) * sy))
    x2 = max(0.0, min(float(aw), float(row.get("bbox_x2") or 0.0) * sx))
    y2 = max(0.0, min(float(ah), float(row.get("bbox_y2") or 0.0) * sy))
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)], aw, ah


def _collect_frames(project_id: str) -> tuple[
    dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[tuple[int, int], dict[str, Any]],
    set[int], dict[str, int],
]:
    """返回 (classes, videos, confirmed_frames, track_ids, stats)。"""
    classes = _project_classes(project_id)
    videos = _videos(project_id)
    frames: dict[tuple[int, int], dict[str, Any]] = {}
    track_ids: set[int] = set()
    stats = {
        "excluded_auto_images": 0,
        "excluded_auto_annotations": 0,
        "accepted_auto_annotations": 0,
    }
    for row in _confirmed_track_rows(project_id):
        vid = int(row["video_id"])
        video = videos.get(vid)
        if video is None:
            continue
        cid = int(row["class_id"])
        if cid not in classes:
            continue
        fi = int(row["frame_index"])
        n_frames = int(video.get("analysis_frame_count") or 0)
        if fi < 0 or (n_frames > 0 and fi >= n_frames):
            continue
        coords = _to_analysis_coords(video, row)
        if coords is None:
            continue
        bbox, aw, ah = coords
        key = (vid, fi)
        entry = frames.get(key)
        if entry is None:
            entry = {
                "video_id": vid,
                "frame_index": fi,
                "rel_path": str(video.get("rel_path") or f"video_{vid}"),
                "video_sha1": str(video.get("sha1") or ""),
                "width": aw,
                "height": ah,
                "boxes": [],
                "track_ids": set(),
            }
            frames[key] = entry
        entry["boxes"].append({
            "track_id": int(row["track_id"]),
            "class_id": cid,
            "bbox": bbox,
        })
        entry["track_ids"].add(int(row["track_id"]))
        track_ids.add(int(row["track_id"]))
    # 仅用于审计的 auto 轨道帧统计（不参与训练）
    auto_frames = int(db.query_scalar(
        "SELECT COUNT(DISTINCT t.video_id || ':' || f.frame_index) "
        "FROM video_track t JOIN video v ON v.id=t.video_id "
        "JOIN video_track_frame f ON f.track_id=t.id "
        "WHERE v.project_id=? AND t.deleted_at IS NULL AND t.source='auto'",
        (project_id,), default=0,
    ) or 0)
    # 只含 auto 轨道的帧不会被收录进 frames（上面只查人工来源）
    stats["excluded_auto_images"] = 0
    stats["excluded_auto_annotations"] = auto_frames
    return classes, videos, frames, track_ids, stats


def confirmed_video_counts(project_id: str) -> dict[str, Any]:
    """项目级已确认视频帧数（按帧去重）与每类已确认帧数。"""
    classes, _videos_map, frames, track_ids, _stats = _collect_frames(project_id)
    per_class_frames: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for key, entry in frames.items():
        for b in entry["boxes"]:
            if b["class_id"] in classes:
                per_class_frames[int(b["class_id"])].add(key)
    per_class = {
        str(classes[cid]["name"]): len(keys)
        for cid, keys in per_class_frames.items() if keys
    }
    n = len(frames)
    return {
        "media_type": "video",
        "confirmed_images": n,  # 兼容图片侧字段名：视频项目按已确认帧计数
        "confirmed_frames": n,
        "confirmed_images_with_empty": n,
        "confirmed_tracks": len(track_ids),
        "per_class": per_class,
    }


def _evenly_cap(keys: list[tuple[int, int]], max_frames: int) -> list[tuple[int, int]]:
    if max_frames <= 0 or len(keys) <= max_frames:
        return list(keys)
    if max_frames == 1:
        return [keys[0]]
    n = len(keys)
    picked: list[int] = []
    for i in range(max_frames):
        idx = round(i * (n - 1) / (max_frames - 1))
        if not picked or idx != picked[-1]:
            picked.append(idx)
    return [keys[i] for i in picked]


def _assign_groups(group_keys: list[tuple[str, list[tuple[int, int]]]], *,
                   min_gate: int, min_val: int, seed: str) -> dict[str, list[tuple[int, int]]]:
    """把时间段分组划分到 train/val/gate；整组不跨集合，避免相邻帧泄漏。"""
    items = list(group_keys)
    random.Random(seed).shuffle(items)
    assigned: dict[str, list[tuple[int, int]]] = {"train": [], "val": [], "gate": []}
    available = list(items)
    # 至少给 train/val 各留一个组；组不够时宁可验证集为空让上层明确失败
    for target, need, reserve in (("gate", int(min_gate), 2), ("val", int(min_val), 1)):
        while len(assigned[target]) < need and len(available) > reserve:
            _g, keys = available.pop()
            assigned[target].extend(keys)
    for _g, keys in available:
        assigned["train"].extend(keys)
    return assigned


def select_video_dataset(
    project_id: str, *,
    min_gate: int = DEFAULT_MIN_GATE,
    min_val: int = DEFAULT_MIN_VAL,
    max_frames: int = DEFAULT_MAX_VIDEO_FRAMES,
    group_frames: int = DEFAULT_VIDEO_GROUP_FRAMES,
) -> dict[str, Any]:
    """视频项目训练集选择：确认轨道 -> 分析帧 -> 分组划分，返回统一选择结构。"""
    classes, videos, frames, track_ids, stats = _collect_frames(project_id)
    all_keys = sorted(frames, key=lambda k: (k[0], k[1]))
    confirmed_frames = len(all_keys)
    per_class_frames: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for key in all_keys:
        for b in frames[key]["boxes"]:
            per_class_frames[int(b["class_id"])].add(key)
    confirmed_per_class = {
        str(classes[cid]["name"]): len(keys)
        for cid, keys in per_class_frames.items() if keys
    }
    selected_keys = _evenly_cap(all_keys, int(max_frames or 0))
    group_frames = max(1, int(group_frames or 1))

    groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for key in selected_keys:
        vid, fi = key
        video = videos.get(vid) or {}
        vtag = str(video.get("sha1") or f"id{vid}")
        g = f"video:{vtag}:g{fi // group_frames}"
        groups[g].append(key)
    assigned = _assign_groups(
        sorted(groups.items()), min_gate=min_gate, min_val=min_val,
        seed=f"{SEED}:video-split:{project_id}",
    )

    covered_set: set[int] = set()
    for key in assigned["train"]:
        for b in frames[key]["boxes"]:
            if b["class_id"] in classes:
                covered_set.add(int(b["class_id"]))
    covered = [cid for cid in sorted(classes) if cid in covered_set]
    if not covered:
        return {
            "project_id": project_id, "media_type": "video",
            "classes": [], "class_order": [], "prompts": {}, "images": [],
            "counts": {"train": 0, "val": 0, "gate": 0},
            "positive_counts": {"train": 0, "val": 0, "gate": 0},
            "empty_counts": {"train": 0, "val": 0, "gate": 0},
            "class_counts": {}, "data_fingerprint": "", "warnings": [],
            "confirmed_frames": confirmed_frames,
            "confirmed_frames_sampled": 0,
            "confirmed_tracks": len(track_ids),
            "per_class": confirmed_per_class,
            "track_ids": [], "video_ids": sorted(videos),
            "video_sources": [{
                "video_id": vid, "rel_path": v.get("rel_path") or "",
                "sha1": v.get("sha1") or "",
                "analysis_width": int(v.get("analysis_width") or 0),
                "analysis_height": int(v.get("analysis_height") or 0),
                "analysis_frame_count": int(v.get("analysis_frame_count") or 0),
            } for vid, v in sorted(videos.items())],
            "max_frames": int(max_frames or 0),
            "group_frames": group_frames,
            "splits_frames": {"train": [], "val": [], "gate": []},
            **stats,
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

    records: list[dict[str, Any]] = []
    class_names = [classes[cid]["name"] for cid in covered]

    def _split_records(split: str) -> None:
        for key in sorted(assigned[split], key=lambda k: (k[0], k[1])):
            entry = frames[key]
            vid, fi = key
            video = videos.get(vid) or {}
            boxes: list[dict[str, Any]] = []
            present: set[int] = set()
            frame_track_ids: set[int] = set()
            for b in entry["boxes"]:
                cid = int(b["class_id"])
                if cid not in covered_set:
                    continue
                boxes.append({
                    "class_id": cid,
                    "class_name": classes[cid]["name"],
                    "bbox": list(b["bbox"]),
                    "track_id": int(b["track_id"]),
                })
                present.add(cid)
                frame_track_ids.add(int(b["track_id"]))
            if not boxes:
                continue
            negative_classes = [classes[cid]["name"] for cid in covered if cid not in present]
            base_name = str(video.get("rel_path") or f"video_{vid}")
            records.append({
                "image_id": fi,
                "frame_index": fi,
                "video_id": vid,
                "rel_path": f"{base_name}#frame{fi:06d}",
                "abs_path": "",
                "width": int(entry["width"]),
                "height": int(entry["height"]),
                "split": split,
                "group": f"video:{entry['video_sha1'] or f'id{vid}'}:g{fi // group_frames}",
                "boxes": boxes,
                "present_class_ids": sorted(present),
                "negative_classes": negative_classes,
                "negative": False,
                "track_ids": sorted(frame_track_ids),
            })

    for split in ("train", "val", "gate"):
        _split_records(split)

    class_counts: dict[str, dict[str, int]] = {
        name: {"train": 0, "val": 0, "gate": 0} for name in class_names
    }
    for r in records:
        for name in {b["class_name"] for b in r["boxes"]}:
            class_counts[name][r["split"]] += 1
    counts = {s: sum(1 for r in records if r["split"] == s) for s in ("train", "val", "gate")}
    positive_counts = dict(counts)
    empty_counts = {"train": 0, "val": 0, "gate": 0}

    class_order = [{
        "class_id": cid, "name": classes[cid]["name"],
        "name_en": str(classes[cid].get("name_en") or ""),
        "prompt": prompts[cid],
        "prompt_fallback": not bool(str(classes[cid].get("name_en") or "").strip()),
    } for cid in covered]

    material = {
        "version": DECISION_VERSION, "project_id": project_id, "seed": SEED,
        "max_frames": int(max_frames or 0), "group_frames": group_frames,
        "classes": class_order,
        "splits": {
            s: [
                {
                    "video_id": r["video_id"], "frame_index": r["frame_index"],
                    "negative": False, "track_ids": r["track_ids"],
                    "boxes": [[b["class_id"], b["bbox"]] for b in r["boxes"]],
                }
                for r in records if r["split"] == s
            ]
            for s in ("train", "val", "gate")
        },
    }
    fp = hashlib.sha256(
        json.dumps(material, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:24]
    used_track_ids = sorted({int(tid) for r in records for tid in r["track_ids"]})
    return {
        "project_id": project_id, "media_type": "video",
        "classes": class_order, "class_order": class_order,
        "prompts": {c["name"]: c["prompt"] for c in class_order},
        "images": records, "counts": counts, "positive_counts": positive_counts,
        "empty_counts": empty_counts, "class_counts": class_counts,
        "data_fingerprint": fp, "warnings": warnings,
        "confirmed_frames": confirmed_frames,
        "confirmed_frames_sampled": len(selected_keys),
        "confirmed_tracks": len(track_ids),
        "per_class": confirmed_per_class,
        "track_ids": used_track_ids,
        "video_ids": sorted(videos),
        "video_sources": [{
            "video_id": vid, "rel_path": v.get("rel_path") or "",
            "sha1": v.get("sha1") or "",
            "analysis_width": int(v.get("analysis_width") or 0),
            "analysis_height": int(v.get("analysis_height") or 0),
            "analysis_frame_count": int(v.get("analysis_frame_count") or 0),
        } for vid, v in sorted(videos.items())],
        "max_frames": int(max_frames or 0),
        "group_frames": group_frames,
        "splits_frames": {
            s: [
                {"video_id": r["video_id"], "frame_index": r["frame_index"]}
                for r in records if r["split"] == s
            ] for s in ("train", "val", "gate")
        },
        **stats,
    }


def _link_or_copy(src: str | Path, dst: Path) -> None:
    import os
    import shutil

    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(str(src), dst)
    except OSError:
        shutil.copy2(src, dst)


def _frame_cache(project_id: str, video_id: int) -> tuple[dict[int, Path], int, int]:
    """获取规范分析帧缓存，返回 frame_index -> 文件路径 与实际宽高。"""
    from . import video_media, video_store

    video = video_store.get_video(int(video_id))
    if video is None:
        raise ValueError(f"视频不存在: {video_id}")
    cache_dir, manifest = video_media.ensure_analysis_frames(project_id, video)
    files: dict[int, Path] = {}
    items = manifest.get("frames") or []
    for item in items:
        try:
            fi = int(item.get("frame_index"))
            name = str(item.get("file") or "")
        except (TypeError, ValueError):
            continue
        p = cache_dir / name if name else cache_dir / f"frame_{fi:06d}.jpg"
        if p.is_file():
            files[fi] = p
    if not files:
        for p in sorted(cache_dir.glob("frame_*.jpg")):
            try:
                fi = int(p.stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            files[fi] = p
    width = int(manifest.get("analysis_width") or video.get("analysis_width") or 0)
    height = int(manifest.get("analysis_height") or video.get("analysis_height") or 0)
    if (width <= 0 or height <= 0) and files:
        try:
            from PIL import Image

            with Image.open(next(iter(files.values()))) as im:
                width, height = im.size
        except Exception:  # noqa: BLE001
            pass
    return files, width, height


def build_video_dataset(
    project_id: str, work: Path, *,
    min_gate: int = DEFAULT_MIN_GATE,
    min_val: int = DEFAULT_MIN_VAL,
    max_frames: int = DEFAULT_MAX_VIDEO_FRAMES,
    group_frames: int = DEFAULT_VIDEO_GROUP_FRAMES,
) -> dict[str, Any]:
    """生成视频项目多类 COCO 训练 work 目录与 gate/val 验收集。"""
    data = select_video_dataset(
        project_id, min_gate=min_gate, min_val=min_val,
        max_frames=max_frames, group_frames=group_frames,
    )
    if not data["classes"]:
        raise ValueError("没有可训练的已确认轨道（需人工确认/导入的轨道）")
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
    caches: dict[int, tuple[dict[int, Path], int, int]] = {}

    def _eval_row(r: dict[str, Any], image_path: str, width: int, height: int) -> dict[str, Any]:
        gt_by_class = {c["name"]: [] for c in data["classes"]}
        for b in r["boxes"]:
            gt_by_class[b["class_name"]].append(b["bbox"])
        return {
            "image_id": int(r["frame_index"]),
            "video_id": int(r["video_id"]),
            "frame_index": int(r["frame_index"]),
            "rel_path": r["rel_path"], "image_path": image_path,
            "width": int(width), "height": int(height),
            "gt_by_class": gt_by_class,
            "negative_classes": list(r["negative_classes"]),
            "negative": False, "group": r["group"],
        }

    for r in data["images"]:
        split = r["split"]
        vid = int(r["video_id"])
        fi = int(r["frame_index"])
        if vid not in caches:
            caches[vid] = _frame_cache(project_id, vid)
        files, cache_w, cache_h = caches[vid]
        src = files.get(fi)
        if src is None:
            raise ValueError(
                f"分析帧缓存缺少 {r['rel_path']}（frame_index={fi}），无法构建训练集"
            )
        width = cache_w or int(r["width"])
        height = cache_h or int(r["height"])
        # 规范分析帧实际解码尺寸与入库估算可能差 1px，按实际图片尺寸缩放 bbox
        boxes = []
        if width > 0 and height > 0 and (width != r["width"] or height != r["height"]):
            sx = width / float(r["width"]) if r["width"] else 1.0
            sy = height / float(r["height"]) if r["height"] else 1.0
            for b in r["boxes"]:
                x1, y1, x2, y2 = b["bbox"]
                nb = [round(x1 * sx, 2), round(y1 * sy, 2),
                      round(x2 * sx, 2), round(y2 * sy, 2)]
                boxes.append({**b, "bbox": nb})
        else:
            boxes = [dict(b) for b in r["boxes"]]
        fname = f"{vid}_{fi:06d}.jpg"
        dst = work / "images" / split / fname
        _link_or_copy(src, dst)
        meta_splits[split].append(r["rel_path"])
        eval_row = _eval_row({**r, "boxes": boxes}, str(dst), width, height)
        if split == "gate":
            gate_rows.append(eval_row)
            continue
        if split == "val":
            val_rows.append(eval_row)
        coco = coco_by_split[split]
        idx = split_next_id[split]
        split_next_id[split] += 1
        coco["images"].append({
            "id": idx, "file_name": fname, "width": width, "height": height,
        })
        for b in boxes:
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
        "media_type": "video",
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
        "media_type": "video",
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
        "confirmed_frames": data["confirmed_frames"],
        "confirmed_frames_sampled": data["confirmed_frames_sampled"],
        "confirmed_tracks": data["confirmed_tracks"],
        "track_ids": data["track_ids"],
        "video_ids": data["video_ids"],
        "video_sources": data["video_sources"],
        "frame_indices": sorted({
            int(r["frame_index"]) for r in data["images"]
        }),
        "groups": sorted({r["group"] for r in data["images"]}),
        "negatives_train": 0,
        "splits": meta_splits,
        "val_eval": val_rows, "gate": gate_rows,
        "eligible_sources": list(HUMAN_TRACK_SOURCES),
        "annotation_modality": "bbox-only",
        "selection_version": DECISION_VERSION,
    }
    (work / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return dataset_manifest
