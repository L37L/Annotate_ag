"""视频导出：COCO-Video JSON、帧图像数据集（复用图片导出器）、叠加预览 MP4。"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .. import db
from ..video_schemas import VideoExportIn, VideoExportSpec
from . import repository as repo
from . import storage
from . import video_media
from . import video_store
from .exporters import (
    ExportAnnotation,
    ExportImage,
    ExportOptions,
    export_dataset,
)
from .exporters.split import SplitOptions

logger = logging.getLogger(__name__)


class VideoExportError(ValueError):
    """视频导出参数/数据错误。"""


# --------------------------------------------------------------------------- #
# 几何换算
# --------------------------------------------------------------------------- #

def _target_dims(video: dict[str, Any], spec: VideoExportSpec) -> tuple[int, int]:
    sw = int(video.get("width") or 0) or int(video.get("analysis_width") or 0)
    sh = int(video.get("height") or 0) or int(video.get("analysis_height") or 0)
    if spec.frame_size == "analysis":
        aw = int(video.get("analysis_width") or sw)
        ah = int(video.get("analysis_height") or sh)
        return max(1, aw), max(1, ah)
    if spec.frame_size == "max_side" and spec.frame_max_side > 0:
        aw, ah = video_media._scale_dims(sw, sh, int(spec.frame_max_side))
        return max(1, aw or sw), max(1, ah or sh)
    return max(1, sw), max(1, sh)


def _scale_rle_to(rle: dict[str, Any] | None, tw: int, th: int) -> dict[str, Any] | None:
    if not rle:
        return None
    from ..utils import rle as rle_utils

    size = rle.get("size") or [0, 0]
    ah, aw = int(size[0] or 0), int(size[1] or 0)
    if ah == th and aw == tw:
        return rle
    try:
        mask = rle_utils.decode(rle)
        if aw <= 0 or ah <= 0:
            return rle
        try:
            import cv2

            resized = cv2.resize(
                mask.astype(np.uint8) * 255, (tw, th),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        except Exception:
            from PIL import Image

            im = Image.fromarray(mask.astype(np.uint8) * 255)
            resized = np.asarray(im.resize((tw, th), Image.NEAREST)) > 0
        return rle_utils.encode(resized)
    except Exception as exc:  # noqa: BLE001
        logger.debug("缩放 RLE 失败：%s", exc)
        return rle


def _scale_polygon(poly: Sequence[Sequence[float]], sx: float, sy: float) -> list[list[float]]:
    return [[round(float(p[0]) * sx, 2), round(float(p[1]) * sy, 2)] for p in poly]


def _polygon_from_rle(rle: dict[str, Any] | None, tw: int, th: int) -> list[list[float]]:
    if not rle:
        return []
    try:
        from ..utils import rle as rle_utils
        from ..utils.polygons import mask_to_polygon

        mask = rle_utils.decode(rle)
        return mask_to_polygon(mask, level="low")
    except Exception:  # noqa: BLE001
        return []


def _scale_bbox(bbox: Sequence[float], sx: float, sy: float) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return [round(x1 * sx, 2), round(y1 * sy, 2),
            round(x2 * sx, 2), round(y2 * sy, 2)]


def _frame_geometry(video: dict[str, Any], frame: dict[str, Any],
                    tw: int, th: int) -> dict[str, Any]:
    """把一条轨道帧记录映射到导出目标分辨率。"""
    sw = int(video.get("width") or 0) or tw
    sh = int(video.get("height") or 0) or th
    sx, sy = tw / float(sw), th / float(sh)
    bbox_xyxy = _scale_bbox(
        [frame["bbox_x1"], frame["bbox_y1"], frame["bbox_x2"], frame["bbox_y2"]],
        sx, sy,
    )
    x1, y1, x2, y2 = bbox_xyxy
    rle = video_store.decompress_rle(
        frame.get("mask_rle_z") if isinstance(frame.get("mask_rle_z"), (bytes, bytearray))
        else None
    )
    mask_w = int(frame.get("mask_width") or 0)
    mask_h = int(frame.get("mask_height") or 0)
    rle_scaled = None
    if rle:
        if int((rle.get("size") or [0, 0])[0]) == th and int((rle.get("size") or [0, 0])[1]) == tw:
            rle_scaled = rle
        elif (mask_w and mask_h) or rle.get("size"):
            rle_scaled = _scale_rle_to(rle, tw, th)
    poly_raw = frame.get("polygon_json") or []
    poly = _scale_polygon(poly_raw, sx, sy) if poly_raw else []
    if not poly and rle_scaled:
        poly = _polygon_from_rle(rle_scaled, tw, th)
    area = float(frame.get("area") or 0.0) * sx * sy
    return {
        "bbox": [x1, y1, x2 - x1, y2 - y1],
        "bbox_xyxy": bbox_xyxy,
        "area": round(area, 2),
        "rle": rle_scaled,
        "polygon": poly,
        "score": float(frame.get("score") or 0.0),
        "mask_width": tw, "mask_height": th,
    }


# --------------------------------------------------------------------------- #
# 快照与预览
# --------------------------------------------------------------------------- #

def _select_frame_indices(video: dict[str, Any], track_frames: Sequence[dict[str, Any]],
                          spec: VideoExportSpec, kind: str) -> list[int]:
    n = int(video.get("analysis_frame_count") or 0)
    if n <= 0:
        return []
    start = max(0, int(spec.frame_start or 0))
    end = n - 1
    if spec.frame_end is not None:
        end = min(end, int(spec.frame_end))
    if end < start:
        return []
    stride = max(1, int(spec.frame_stride or 1))
    if kind == "overlay-mp4" and float(spec.overlay_fps or 0) > 0:
        afps = float(video.get("analysis_fps") or video.get("fps") or 25.0)
        stride = max(1, int(round(afps / float(spec.overlay_fps))))
    all_indices = list(range(start, end + 1, stride))
    annotated = {int(f["frame_index"]) for f in track_frames}
    only_ann = bool(spec.only_annotated_frames) and kind != "overlay-mp4"
    if only_ann and annotated:
        return [i for i in all_indices if i in annotated]
    return all_indices


def _class_color(name: str) -> tuple[int, int, int]:
    from ..utils.colors import color_for_name

    raw = color_for_name(name).lstrip("#")
    try:
        return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    except Exception:  # noqa: BLE001
        return 34, 211, 238


def build_snapshot(project_id: str, body: VideoExportIn) -> dict[str, Any]:
    """收集唯一视频/轨道/帧（单视频不划分，预览与执行共用）。"""
    project = repo.get_project(project_id)
    if project is None:
        raise VideoExportError("项目不存在")
    if str(project.get("media_type") or "image") != "video":
        raise VideoExportError("项目不是视频项目，不能使用视频导出")
    spec = body.export

    classes = repo.list_classes(project_id)
    if body.class_names:
        classes = [
            {**c, "name": str(body.class_names.get(int(c["id"])) or c["name"])}
            for c in classes
        ]
    class_by_id = {int(c["id"]): c for c in classes}
    videos = video_store.list_videos(
        project_id, ids=body.video_ids, limit=2,
    )
    if not videos:
        raise VideoExportError("项目里还没有视频，请先导入视频")
    if len(videos) > 1:
        raise VideoExportError("视频项目只支持一个视频")

    warnings: list[str] = []
    entries: list[dict[str, Any]] = []
    skipped_unverified = 0
    empty_videos = 0
    for video in videos:
        vid = int(video["id"])
        tracks = video_store.list_tracks(vid)
        if spec.only_verified:
            kept = [t for t in tracks if t.get("source") in (
                "manual", "edited", "verified", "imported"
            )]
            skipped_unverified += len(tracks) - len(kept)
            tracks = kept
        track_records: list[dict[str, Any]] = []
        for tr in tracks:
            frames = video_store.track_frames(int(tr["id"]))
            if not frames:
                continue
            if spec.frame_start or spec.frame_end is not None:
                lo = int(spec.frame_start or 0)
                hi = int(spec.frame_end) if spec.frame_end is not None else 10**12
                frames = [f for f in frames if lo <= int(f["frame_index"]) <= hi]
                if not frames:
                    continue
            track_records.append({**tr, "frames": frames})
        if not track_records:
            empty_videos += 1
            if not spec.include_empty:
                continue
        all_track_frames = [f for tr in track_records for f in tr["frames"]]
        selected = _select_frame_indices(video, all_track_frames, spec, spec.kind)
        if spec.kind == "overlay-mp4" and not selected:
            selected = []
        tw, th = _target_dims(video, spec)
        # 每帧上的轨道观测
        by_frame: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for tr in track_records:
            for f in tr["frames"]:
                by_frame[int(f["frame_index"])].append((tr, f))
        entries.append({
            "video": video,
            "tracks": track_records,
            "frames": selected,
            "by_frame": by_frame,
            "target_width": tw,
            "target_height": th,
        })

    if not entries:
        raise VideoExportError(
            "没有可导出的视频。若开启了「只导出已确认轨道」，请先确认轨道或关闭该选项。"
        )

    for e in entries:
        e["split"] = "all"

    name_by_id = {int(c["id"]): c["name"] for c in classes}
    dist_raw: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    total_annotations = 0
    total_frames = 0
    track_total = 0
    for e in entries:
        split = "all"
        track_total += len(e["tracks"])
        for fi in e["frames"]:
            total_frames += 1
            for tr, fr in e["by_frame"].get(int(fi), []):
                cid = int(tr["class_id"])
                dist_raw[split][cid] += 1
                total_annotations += 1
    class_distribution = {
        sp: {name_by_id.get(cid, f"#{cid}"): n for cid, n in counter.items()}
        for sp, counter in dist_raw.items()
    }
    if skipped_unverified:
        warnings.append(f"只导出已确认轨道：已跳过 {skipped_unverified} 条自动轨道")
    if empty_videos and spec.kind != "overlay-mp4":
        warnings.append(f"{empty_videos} 个视频没有任何可导出的轨道")
    if total_frames > 50000:
        warnings.append(f"本次需要处理 {total_frames} 帧，耗时/磁盘占用可能较大")
    if spec.kind == "coco-video" and not spec.materialize_frames:
        warnings.append("未启用帧图像落盘：COCO-Video JSON 只包含帧元数据，训练时需要自行按 timestamp 抽帧")

    fmt_label = spec.kind if spec.kind != "frame-dataset" else f"frames-{spec.format}"
    out_name, out_dir, exists = resolve_video_target(project, body.output_name, fmt_label)
    if exists:
        warnings.append(f"导出目录 {out_name} 已存在，确认导出会清空并重写该目录")

    return {
        "project": project,
        "classes": classes,
        "class_by_id": class_by_id,
        "entries": entries,
        "warnings": warnings,
        "counts": {
            "videos": len(entries),
            "frames": total_frames,
            "tracks": track_total,
            "annotations": total_annotations,
        },
        "class_distribution": class_distribution,
        "output_name": out_name,
        "out_dir": out_dir,
        "exists": exists,
        "tree": video_preview_tree(spec, entries),
    }


def resolve_video_target(project: dict[str, Any], output_name: str,
                         kind: str) -> tuple[str, Path, bool]:
    base = (output_name or "").strip() or f"{project['name']}_{kind}"
    out_name = storage.safe_export_name(base)
    out_dir = storage.export_path(out_name)
    return out_name, out_dir, out_dir.exists()


def video_preview_tree(spec: VideoExportSpec, entries: list[dict[str, Any]]) -> list[str]:
    if spec.kind == "coco-video":
        lines = ["annotations/", "annotations/instances_all.json"]
        if spec.materialize_frames:
            lines.append("frames/")
        if spec.video_mode != "none":
            lines.append("videos/")
        lines += ["classes.txt", "dataset_stats.json"]
        return lines
    if spec.kind == "frame-dataset":
        if spec.format in ("yolo-detect", "yolo-segment"):
            return ["images/", "labels/", "data.yaml", "classes.txt", "dataset_stats.json"]
        if spec.format == "coco":
            return ["images/", "annotations/instances_all.json", "classes.txt",
                    "dataset_stats.json"]
        if spec.format == "voc":
            return ["Annotations/", "JPEGImages/", "ImageSets/Main/",
                    "classes.txt", "dataset_stats.json"]
        return ["<帧>.json", "classes.txt", "dataset_stats.json"]
    return ["previews/<video>_overlay.mp4", "dataset_stats.json"]


def build_video_export_preview(project_id: str, body: VideoExportIn) -> dict[str, Any]:
    snap = build_snapshot(project_id, body)
    name_by_id = {int(c["id"]): c["name"] for c in snap["classes"]}
    return {
        "media_type": "video",
        "kind": body.export.kind,
        "counts": snap["counts"],
        "class_distribution": snap["class_distribution"],
        "classes": snap["classes"],
        "warnings": snap["warnings"],
        "tree": snap["tree"],
        "options": body.export.model_dump(mode="json"),
        "output_name": snap["output_name"],
        "out_dir": str(snap["out_dir"]),
        "class_names": {str(k): name_by_id[k] for k in name_by_id},
    }


# --------------------------------------------------------------------------- #
# 帧落盘工具
# --------------------------------------------------------------------------- #

def _materialize_frame(video: dict[str, Any], frame_index: int, dst: Path,
                       tw: int, th: int, image_format: str = "jpg") -> bool:
    ts = video_media.frame_timestamp(video, frame_index)
    if image_format == "png":
        tmp_jpg = dst.with_suffix(".tmp.jpg")
        ok = video_media.extract_frame_jpeg(
            video["abs_path"], ts, tmp_jpg, width=tw, height=th,
        )
        if not ok or not tmp_jpg.exists():
            tmp_jpg.unlink(missing_ok=True)
            return False
        try:
            from PIL import Image

            with Image.open(tmp_jpg) as im:
                im.convert("RGB").save(dst, format="PNG")
        finally:
            tmp_jpg.unlink(missing_ok=True)
        return dst.exists()
    return video_media.extract_frame_jpeg(
        video["abs_path"], ts, dst, width=tw, height=th,
    )


def _write_stats(out_dir: Path, payload: dict[str, Any]) -> None:
    storage.write_json_atomic(out_dir / "dataset_stats.json", payload)


# --------------------------------------------------------------------------- #
# COCO-Video 导出
# --------------------------------------------------------------------------- #

def _export_coco_video(snap: dict[str, Any], body: VideoExportIn,
                       out_dir: Path, should_stop: Callable[[], None] | None,
                       exported_at: str) -> dict[str, Any]:
    spec = body.export
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    classes = snap["classes"]
    cat_id = {int(c["id"]): i + 1 for i, c in enumerate(classes)}
    categories = [
        {"id": i + 1, "name": c["name"], "supercategory": ""}
        for i, c in enumerate(classes)
    ]
    name_by_id = {int(c["id"]): c["name"] for c in classes}
    used_stems: set[str] = set()

    videos_json: list[dict[str, Any]] = []
    images_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    anns_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_images: list[dict[str, Any]] = []
    all_anns: list[dict[str, Any]] = []
    video_id_map: dict[int, int] = {}
    track_id_map: dict[int, int] = {}
    next_track = 1
    next_frame = 1
    next_ann = 1
    samples: list[str] = []
    total_frames_written = 0
    total_anns = 0

    for gv_id, entry in enumerate(snap["entries"], start=1):
        if should_stop:
            should_stop()
        video = entry["video"]
        split = entry["split"]
        split_key = split or "all"
        video_id_map[int(video["id"])] = gv_id
        tw, th = entry["target_width"], entry["target_height"]
        stem = Path(video["rel_path"]).stem or f"video_{video['id']}"
        if stem in used_stems:
            stem = f"{stem}_{video['id']}"
        used_stems.add(stem)

        video_file = ""
        if spec.video_mode != "none":
            vdir = out_dir / "videos"
            vdir.mkdir(parents=True, exist_ok=True)
            src_v = Path(video["abs_path"])
            dst_v = vdir / f"{video['id']}_{src_v.name}"
            try:
                if dst_v.exists() or dst_v.is_symlink():
                    dst_v.unlink()
                if spec.video_mode == "copy":
                    shutil.copy2(src_v, dst_v)
                else:
                    dst_v.symlink_to(src_v.resolve())
                video_file = str(dst_v.relative_to(out_dir))
            except OSError as exc:
                logger.warning("放置视频文件失败 %s: %s", src_v, exc)
                video_file = str(src_v)

        videos_json.append({
            "id": gv_id, "name": video["rel_path"], "file_name": video_file or video["rel_path"],
            "width": tw, "height": th,
            "source_width": int(video.get("width") or tw),
            "source_height": int(video.get("height") or th),
            "fps": float(video.get("analysis_fps") or video.get("fps") or 25.0),
            "length": len(entry["frames"]),
            "analysis_frame_count": int(video.get("analysis_frame_count") or 0),
            "split": split or "all",
            "track_count": len(entry["tracks"]),
        })

        if spec.materialize_frames and entry["frames"]:
            (out_dir / "frames" / split_key).mkdir(parents=True, exist_ok=True)

        for fi in entry["frames"]:
            if should_stop:
                should_stop()
            ext = spec.image_format
            fname = f"{stem}_{int(fi):06d}.{ext}"
            rel_file = f"frames/{split_key}/{fname}"
            if spec.materialize_frames:
                dst = out_dir / rel_file
                ok = _materialize_frame(video, int(fi), dst, tw, th, ext)
                if not ok:
                    continue
                total_frames_written += 1
                if len(samples) < 20:
                    samples.append(rel_file)
            img_id = next_frame
            next_frame += 1
            orig_idx = video_media.orig_frame_index(video, int(fi))
            ts = video_media.frame_timestamp(video, int(fi))
            image_obj = {
                "id": img_id, "video_id": gv_id,
                "file_name": rel_file if spec.materialize_frames else "",
                "frame_index": int(fi), "orig_frame_index": orig_idx,
                "timestamp": round(ts, 6), "width": tw, "height": th,
                "split": split or "all",
            }
            images_by_split[split_key].append(image_obj)
            all_images.append(image_obj)
            for tr, fr in entry["by_frame"].get(int(fi), []):
                cid = int(tr["class_id"])
                if cid not in cat_id:
                    continue
                db_track_id = int(tr["id"])
                if db_track_id not in track_id_map:
                    track_id_map[db_track_id] = next_track
                    next_track += 1
                geom = _frame_geometry(video, fr, tw, th)
                if spec.segmentation_format == "polygon" and geom["polygon"]:
                    segm: Any = [[coord for pt in geom["polygon"] for coord in pt]]
                else:
                    segm = geom["rle"] or {
                        "size": [th, tw], "counts": [th * tw],
                    }
                ann = {
                    "id": next_ann,
                    "video_id": gv_id,
                    "image_id": img_id,
                    "category_id": cat_id[cid],
                    "track_id": track_id_map[db_track_id],
                    "frame_index": int(fi),
                    "orig_frame_index": orig_idx,
                    "timestamp": round(ts, 6),
                    "bbox": [round(float(v), 2) for v in geom["bbox"]],
                    "area": float(geom["area"]),
                    "segmentation": segm,
                    "score": round(float(geom["score"]), 6),
                    "iscrowd": 0,
                    "source": tr.get("source") or "auto",
                }
                next_ann += 1
                anns_by_split[split_key].append(ann)
                all_anns.append(ann)
                total_anns += 1


    info = {
        "description": "Annotate_ag video export (YouTube-VIS style)",
        "project_id": snap["project"]["id"],
        "project_name": snap["project"].get("name") or "",
        "output_name": body.output_name or "",
        "exported_at": exported_at,
        "segmentation_format": spec.segmentation_format,
        "materialize_frames": bool(spec.materialize_frames),
    }

    def write_json(path: Path, vids, imgs, anns) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "info": info, "videos": vids, "categories": categories,
            "images": imgs, "annotations": anns,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    split_keys = [e["split"] or "all" for e in snap["entries"]]
    unique_splits: list[str] = []
    for k in split_keys:
        if k not in unique_splits:
            unique_splits.append(k)
    for sp in unique_splits:
        vids = [v for v in videos_json if v["split"] == sp]
        write_json(ann_dir / f"instances_{sp}.json", vids,
                   images_by_split.get(sp, []), anns_by_split.get(sp, []))
    write_json(ann_dir / "instances_all.json", videos_json, all_images, all_anns)
    (out_dir / "classes.txt").write_text(
        "\n".join(c["name"] for c in classes) + ("\n" if classes else ""),
        encoding="utf-8",
    )

    counts = {
        "videos": len(videos_json),
        "frames": len(all_images),
        "frames_written": total_frames_written,
        "tracks": next_track - 1,
        "annotations": total_anns,
    }
    stats_payload = {
        "format": "coco-video",
        "media_type": "video",
        "export_kind": "coco-video",
        "classes": [
            {"index": i, "id": c.get("id"), "name": c.get("name"),
             "name_en": c.get("name_en", "")}
            for i, c in enumerate(classes)
        ],
        "counts": counts,
        "class_distribution": snap["class_distribution"],
        "only_verified": spec.only_verified,
        "include_empty": spec.include_empty,
        "warnings": snap["warnings"],
        "project_id": snap["project"]["id"],
        "project_name": snap["project"].get("name") or "",
        "output_name": body.output_name or snap["output_name"],
        "exported_at": exported_at,
    }
    _write_stats(out_dir, stats_payload)
    return {
        "out_dir": str(out_dir),
        "format": "coco-video",
        "media_type": "video",
        "kind": "coco-video",
        "counts": counts,
        "class_distribution": snap["class_distribution"],
        "warnings": snap["warnings"],
        "stats": stats_payload,
        "sample_files": samples or ["annotations/instances_all.json", "dataset_stats.json"],
        "output_name": snap["output_name"],
        "project_id": snap["project"]["id"],
        "exported_at": exported_at,
    }


# --------------------------------------------------------------------------- #
# 帧图像数据集导出（复用图片 exporter）
# --------------------------------------------------------------------------- #

def _export_frame_dataset(snap: dict[str, Any], body: VideoExportIn,
                          out_dir: Path, should_stop: Callable[[], None] | None,
                          exported_at: str) -> dict[str, Any]:
    spec = body.export
    classes = snap["classes"]
    cache_dir = storage.project_dir(str(snap["project"]["id"])) / "video_export_cache" / (
        f"{Path(snap['out_dir']).name}_{uuid.uuid4().hex[:8]}"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    images: list[ExportImage] = []
    used_names: set[str] = set()
    frame_seq = 0
    warnings = list(snap["warnings"])
    try:
        for entry in snap["entries"]:
            video = entry["video"]
            split = entry["split"]
            tw, th = entry["target_width"], entry["target_height"]
            stem = Path(video["rel_path"]).stem or f"video_{video['id']}"
            if stem in used_names:
                stem = f"{stem}_{video['id']}"
            used_names.add(stem)
            for fi in entry["frames"]:
                if should_stop:
                    should_stop()
                frame_seq += 1
                ext = spec.image_format
                rel_name = f"{stem}_{int(fi):06d}.{ext}"
                frame_path = cache_dir / rel_name
                if spec.video_mode != "none":
                    ok = _materialize_frame(video, int(fi), frame_path, tw, th, ext)
                    if not ok:
                        warnings.append(f"抽帧失败，跳过 {video['rel_path']}#{fi}")
                        continue
                anns: list[ExportAnnotation] = []
                for tr, fr in entry["by_frame"].get(int(fi), []):
                    geom = _frame_geometry(video, fr, tw, th)
                    polygon = geom["polygon"] or None
                    anns.append(ExportAnnotation(
                        class_id=int(tr["class_id"]),
                        bbox=tuple(geom["bbox_xyxy"]),  # type: ignore[arg-type]
                        polygon=polygon,
                        rle=geom["rle"],
                        score=float(geom["score"]),
                        source=str(tr.get("source") or "auto"),
                        area=float(geom["area"]),
                    ))
                images.append(ExportImage(
                    image_id=frame_seq,
                    path=frame_path,
                    rel_path=rel_name,
                    width=tw, height=th,
                    split=split,
                    annotations=anns,
                ))
        if not images:
            raise VideoExportError("没有可导出的帧")
        split_opts = SplitOptions(mode="none")
        options = ExportOptions(
            fmt=spec.format,
            split=split_opts,
            image_mode="copy" if spec.video_mode != "none" else "none",
            only_verified=spec.only_verified,
            include_empty=spec.include_empty,
            clean=True,
            should_stop=should_stop,
            meta={
                "project_id": snap["project"]["id"],
                "project_name": snap["project"].get("name") or "",
                "output_name": snap["output_name"],
                "exported_at": exported_at,
            },
        )
        result = export_dataset(
            out_dir=out_dir, classes=classes, images=images, options=options,
        )
    except Exception:
        raise
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    payload = result.to_dict()
    payload["media_type"] = "video"
    payload["kind"] = "frame-dataset"
    payload["format"] = f"frames-{spec.format}"
    payload["source_format"] = spec.format
    payload["counts"] = {
        **(payload.get("counts") or {}),
        "videos": len({e["video"]["id"] for e in snap["entries"]}),
        "frames": len(images),
    }
    payload["warnings"] = list(dict.fromkeys([
        *(payload.get("warnings") or []), *warnings,
    ]))
    payload["output_name"] = snap["output_name"]
    payload["project_id"] = snap["project"]["id"]
    payload["exported_at"] = exported_at
    # 追加视频元信息到 dataset_stats.json，导出历史/前端可识别
    stats_path = out_dir / "dataset_stats.json"
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    except Exception:  # noqa: BLE001
        stats = {}
    stats.update({
        "media_type": "video",
        "export_kind": "frame-dataset",
        "video_counts": {
            "videos": payload["counts"]["videos"], "frames": len(images),
        },
    })
    _write_stats(out_dir, stats)
    payload["stats"] = stats
    return payload


# --------------------------------------------------------------------------- #
# 叠加预览 MP4
# --------------------------------------------------------------------------- #

def _export_overlay(snap: dict[str, Any], body: VideoExportIn,
                    out_dir: Path, should_stop: Callable[[], None] | None,
                    exported_at: str) -> dict[str, Any]:
    spec = body.export
    out_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    name_by_id = {int(c["id"]): c["name"] for c in snap["classes"]}
    color_by_id = {
        int(c["id"]): _class_color(str(c["name"])) for c in snap["classes"]
    }
    sample_files: list[str] = []
    rendered_videos = 0
    rendered_frames = 0
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise VideoExportError("系统未安装 ffmpeg，无法生成叠加预览视频")

    for entry in snap["entries"]:
        if should_stop:
            should_stop()
        video = entry["video"]
        if not entry["frames"]:
            continue
        frames_dir, _manifest = video_media.ensure_analysis_frames(
            str(snap["project"]["id"]), video,
        )
        tw, th = entry["target_width"], entry["target_height"]
        aw, ah = int(video.get("analysis_width") or tw), int(video.get("analysis_height") or th)
        stem = Path(video["rel_path"]).stem or f"video_{video['id']}"
        dst = previews_dir / f"{stem}_{video['id']}_overlay.mp4"
        tmp = dst.with_name(f"{dst.name}.tmp.mp4")
        fps = float(video.get("analysis_fps") or video.get("fps") or 25.0)
        if spec.frame_stride and len(entry["frames"]) > 1:
            step = int(entry["frames"][1]) - int(entry["frames"][0])
            if step > 0:
                fps = fps / float(step)
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{tw}x{th}", "-r", f"{fps:.6f}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fi in entry["frames"]:
                if should_stop:
                    should_stop()
                frame_path = frames_dir / f"frame_{int(fi):06d}.jpg"
                if frame_path.is_file():
                    import cv2

                    img = cv2.imread(str(frame_path))
                    if img is None:
                        img = np.zeros((ah, aw, 3), dtype=np.uint8)
                    if img.shape[1] != aw or img.shape[0] != ah:
                        img = cv2.resize(img, (aw, ah))
                else:
                    img = np.zeros((ah, aw, 3), dtype=np.uint8)
                if tw != aw or th != ah:
                    import cv2

                    canvas = cv2.resize(img, (tw, th))
                else:
                    canvas = img.copy()
                sx, sy = tw / float(aw), th / float(ah)
                for tr, fr in entry["by_frame"].get(int(fi), []):
                    geom = _frame_geometry(video, fr, tw, th)
                    cid = int(tr["class_id"])
                    color = color_by_id.get(cid, (34, 211, 238))
                    bgr = (color[2], color[1], color[0])
                    rle = geom["rle"]
                    if rle:
                        from ..utils import rle as rle_utils

                        try:
                            mask = rle_utils.decode(rle)
                            if mask.shape != (th, tw):
                                import cv2

                                mask = cv2.resize(
                                    mask.astype(np.uint8) * 255, (tw, th),
                                    interpolation=cv2.INTER_NEAREST,
                                ) > 0
                            overlay = canvas.copy()
                            overlay[mask] = (
                                overlay[mask].astype(np.float32) * 0.55
                                + np.array(bgr, dtype=np.float32) * 0.45
                            ).astype(np.uint8)
                            canvas = overlay
                        except Exception:  # noqa: BLE001
                            pass
                    x, y, w, h = geom["bbox"]
                    import cv2

                    cv2.rectangle(
                        canvas, (int(x), int(y)), (int(x + w), int(y + h)),
                        bgr, 2,
                    )
                    label = f"{name_by_id.get(cid, cid)} #{tr['id']}"
                    if spec.burn_score:
                        label += f" {geom['score']:.2f}"
                    cv2.putText(
                        canvas, label, (int(x), max(12, int(y) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1, cv2.LINE_AA,
                    )
                proc.stdin.write(canvas.tobytes())
                rendered_frames += 1
            proc.stdin.close()
            stderr = proc.stderr.read() if proc.stderr else b""
            rc = proc.wait(timeout=600)
            if rc != 0:
                raise VideoExportError(
                    f"ffmpeg 编码叠加视频失败：{stderr.decode('utf-8', 'ignore')[-500:]}"
                )
        except Exception:
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(dst)
        rendered_videos += 1
        sample_files.append(str(dst.relative_to(out_dir)))

    counts = {
        "videos": rendered_videos,
        "frames": rendered_frames,
        "files": rendered_videos,
    }
    stats_payload = {
        "format": "overlay-mp4",
        "media_type": "video",
        "export_kind": "overlay-mp4",
        "classes": [
            {"index": i, "id": c.get("id"), "name": c.get("name")}
            for i, c in enumerate(snap["classes"])
        ],
        "counts": counts,
        "class_distribution": snap["class_distribution"],
        "warnings": snap["warnings"],
        "only_verified": spec.only_verified,
        "project_id": snap["project"]["id"],
        "project_name": snap["project"].get("name") or "",
        "output_name": snap["output_name"],
        "exported_at": exported_at,
    }
    _write_stats(out_dir, stats_payload)
    return {
        "out_dir": str(out_dir), "format": "overlay-mp4",
        "media_type": "video", "kind": "overlay-mp4",
        "counts": counts, "warnings": snap["warnings"],
        "stats": stats_payload, "sample_files": sample_files,
        "output_name": snap["output_name"],
        "project_id": snap["project"]["id"],
        "exported_at": exported_at,
    }


# --------------------------------------------------------------------------- #
# 执行入口
# --------------------------------------------------------------------------- #

def execute_video_export(project_id: str, body: VideoExportIn,
                         should_stop: Callable[[], None] | None = None) -> dict[str, Any]:
    if body.dry_run:
        return build_video_export_preview(project_id, body)
    snap = build_snapshot(project_id, body)
    spec = body.export
    out_name = snap["output_name"]
    # 使用最终解析后的输出名（默认名由 project + kind 计算）
    body = body.model_copy(update={"output_name": out_name})
    snap["output_name"] = out_name
    out_dir = snap["out_dir"]
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if spec.kind == "coco-video":
        return _export_coco_video(snap, body, out_dir, should_stop, exported_at)
    if spec.kind == "frame-dataset":
        return _export_frame_dataset(snap, body, out_dir, should_stop, exported_at)
    if spec.kind == "overlay-mp4":
        return _export_overlay(snap, body, out_dir, should_stop, exported_at)
    raise VideoExportError(f"不支持的视频导出类型：{spec.kind}")
