"""数据集导出与划分预览。"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from ..schemas import ExportSpec
from ..video_schemas import VideoExportIn
from ..services import idempotency
from ..services import video_export
from ..services import repository as repo
from ..services import storage
from ..services.exporters import (
    ExportAnnotation,
    ExportImage,
    ExportOptions,
    export_dataset,
)
from ..services.exporters.split import assign_splits, class_distribution

logger = logging.getLogger(__name__)
router = APIRouter()


class ExportIn(BaseModel):
    export: ExportSpec = Field(default_factory=ExportSpec)
    output_name: str = ""
    # 可选：只导出这些图片
    image_ids: list[int] | None = None
    # 只预览不落盘
    dry_run: bool = False
    # 导出时的类别名覆盖：class_id -> 输出名；只影响本次导出，不改项目数据。
    class_names: dict[int, str] = Field(default_factory=dict)


def _build_snapshot(project_id: str, image_ids: list[int] | None = None,
                    only_verified: bool = False,
                    include_empty: bool = True,
                    class_names: dict[int, str] | None = None,
                    load_masks: bool = True,
                    ) -> tuple[list[ExportImage], list[dict]]:
    """从数据库构造导出快照（与 DB 解耦，便于测试与复用）。

    **过滤必须在这里做完，不能留给导出器。** 否则划分会按「未过滤的全集」计算，
    出现「报告说 train 有 2424 张、实际只写出 4 张」这种自相矛盾的结果
    （端到端测试实测踩到过）。预览与实际导出也因此能看到同一批图。
    """
    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    classes = repo.list_classes(project_id)
    if class_names:
        # 导出名只作用于本次导出（训练集命名习惯常与项目内显示名不同），
        # 不回写 class_label，也不影响复核/工作台。
        classes = [
            {**c, "name": str(class_names.get(int(c["id"])) or c["name"])}
            for c in classes
        ]
    rows = repo.list_images(project_id, ids=image_ids, limit=200000)
    if not rows:
        raise HTTPException(status_code=400, detail="项目里还没有图片，请先索引目录")

    ids = [r["id"] for r in rows]
    anns_by_image = repo.list_annotations_for_images(ids)

    images: list[ExportImage] = []
    for r in rows:
        anns = anns_by_image.get(r["id"], [])
        if only_verified:
            anns = [a for a in anns if a["source"] in ("manual", "edited", "verified", "imported")]
        # 只导出有标注的图时，无标注的图在这里就排除掉，
        # 使后续的划分统计与实际写出的内容一致
        if not anns and not include_empty:
            continue

        # 只有真正用到 mask 时才去读 mask 文件，避免无谓 IO。
        # 预览只统计数量/划分；yolo-detect/voc/labelme 不使用 RLE，均无需读取 mask。
        needs_masks = load_masks and any(a.get("mask_index", -1) >= 0 for a in anns)
        mask_list = repo.read_masks(project_id, r["id"]) if needs_masks else []

        export_anns = []
        for a in anns:
            mi = int(a.get("mask_index", -1))
            rle = mask_list[mi] if 0 <= mi < len(mask_list) else None
            export_anns.append(ExportAnnotation(
                class_id=int(a["class_id"]),
                bbox=(a["bbox_x1"], a["bbox_y1"], a["bbox_x2"], a["bbox_y2"]),
                polygon=a.get("polygon_json") or None,
                rle=rle,
                score=float(a["score"]),
                source=str(a["source"]),
                area=float(a["area"]),
            ))

        images.append(ExportImage(
            image_id=int(r["id"]), path=Path(r["abs_path"]), rel_path=r["rel_path"],
            width=int(r["width"]), height=int(r["height"]),
            split=r.get("split") or "", annotations=export_anns,
        ))

    return images, classes


def _is_video_project(project_id: str) -> bool:
    project = repo.get_project(project_id)
    return bool(project and str(project.get("media_type") or "image") == "video")


@router.post("/projects/{project_id}/export/preview")
def preview_export(project_id: str, body: dict) -> dict:
    """不落盘的导出预览：图片项目走 `build_export_preview`，视频项目走视频预览。"""
    if _is_video_project(project_id):
        try:
            vb = body if isinstance(body, VideoExportIn) else VideoExportIn.model_validate(body)
            return video_export.build_video_export_preview(project_id, vb)
        except video_export.VideoExportError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(status_code=400, detail=f"视频导出预览失败：{exc}") from exc
    eb = body if isinstance(body, ExportIn) else ExportIn.model_validate(body)
    return build_export_preview(project_id, eb)


def _resolve_target(project: dict, output_name: str, fmt: str) -> tuple[str, Path, bool]:
    base = (output_name or "").strip() or f"{project['name']}_{fmt}"
    out_name = storage.safe_export_name(base)
    out_dir = storage.export_path(out_name)
    return out_name, out_dir, out_dir.exists()


def resolve_export_target(project_id: str, output_name: str,
                          fmt: str) -> tuple[str, Path, bool]:
    """解析输出目录名与路径（只计算路径，不创建目录）。"""
    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    return _resolve_target(project, output_name, fmt)


def build_export_preview(project_id: str, body: ExportIn) -> dict:
    """不落盘的导出预览：算出划分结果、各 split 的类别分布、预计产物结构。

    前端与 Agent 确认卡片共用这一份逻辑：用户在勾选项的同时就能看到
    划分后每个 split 有多少张图、类别分布是否均衡，确认后实际导出也走同一快照。
    """
    # 预览只统计图片/标注数量、划分与类别分布，不需要读取任何 mask 文件。
    images, classes = _build_snapshot(project_id, body.image_ids,
                                      body.export.only_verified,
                                      body.export.include_empty,
                                      body.class_names, load_masks=False)

    items = [(img.image_id, [a.class_id for a in img.annotations]) for img in images]
    result = assign_splits(
        items, body.export.to_split_options(),
        rel_paths={img.image_id: img.rel_path for img in images},
    )
    for img in images:
        img.split = result.assignment.get(img.image_id, "")

    dist = class_distribution(items, result.assignment)
    name_by_id = {int(c["id"]): c["name"] for c in classes}
    out_name, out_dir, exists = resolve_export_target(
        project_id, body.output_name, body.export.format,
    )

    counts = {"images": len(images),
              "annotations": sum(len(i.annotations) for i in images)}
    split_counts: dict[str, int] = {}
    for img in images:
        key = img.split or "all"
        split_counts[key] = split_counts.get(key, 0) + 1

    # 类别分布用名字而不是 id 展示，便于人直接看懂
    dist_named = {
        split: {name_by_id.get(cid, f"#{cid}"): n for cid, n in counter.items()}
        for split, counter in dist.items()
    }

    warnings = []
    for split, counter in dist.items():
        if split == "val" and not counter:
            warnings.append("val 集没有任何标注实例——训练时无法做验证")
    if body.export.split_mode == "none" and body.export.ratios[1] > 0:
        warnings.append("当前是「单文件夹」模式，不会生成 train/val/test 划分")
    if exists:
        warnings.append(f"导出目录 {out_name} 已存在，确认导出会清空并重写该目录")

    return {
        "counts": counts,
        "split_counts": split_counts,
        "class_distribution": dist_named,
        "classes": classes,
        "split_stats": result.stats,
        "warnings": warnings,
        "tree": _preview_tree(body.export, list(split_counts.keys())),
        "options": body.export.model_dump(mode="json"),
        "output_name": out_name,
        "out_dir": str(out_dir),
    }


def _preview_tree(spec: ExportSpec, splits: list[str]) -> list[str]:
    """预计产出的目录结构（纯展示）。"""
    fmt = spec.format
    multi = spec.split_mode != "none" and len(splits) > 1

    if fmt in ("yolo-detect", "yolo-segment"):
        lines = ["images/", "labels/"]
        if multi:
            lines = [f"images/{s}/" for s in ("train", "val", "test")] + \
                    [f"labels/{s}/" for s in ("train", "val", "test")]
        return [*lines, "data.yaml", "classes.txt", "dataset_stats.json"]

    if fmt == "coco":
        return ["images/", "annotations/",
                *[f"annotations/instances_{s}.json" for s in ("train", "val", "test")],
                "annotations/instances_all.json", "classes.txt", "dataset_stats.json"]

    if fmt == "voc":
        return ["Annotations/", "JPEGImages/", "ImageSets/Main/",
                *[f"ImageSets/Main/{s}.txt" for s in ("train", "val", "test")],
                "classes.txt", "dataset_stats.json"]

    if fmt == "labelme":
        return ["<split>/", "<图片>.json", "classes.txt", "dataset_stats.json"]

    return ["classes.txt", "dataset_stats.json"]


@router.post("/projects/{project_id}/export")
def run_export(
    project_id: str,
    body: dict,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    """执行导出。

    导出会清空并重写同名目录，本身不会产生两份数据；但两个并发请求同时
    清理/写入同一个目录会互相踩。带 `Idempotency-Key` 时，完成后重试直接
    返回第一次的结果，执行中重试返回 409。
    """
    is_video = _is_video_project(project_id)
    vb = None
    if is_video:
        try:
            vb = body if isinstance(body, VideoExportIn) else VideoExportIn.model_validate(body)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"视频导出参数无效：{exc}") from exc
    else:
        if not isinstance(body, ExportIn):
            try:
                body = ExportIn.model_validate(body)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=f"导出参数无效：{exc}") from exc
    raw = (idempotency_key or "").strip()
    dry_run = bool(vb.dry_run) if vb is not None else bool(body.dry_run)
    # 预览不落盘，不需要幂等记录；避免同键先预览、后真正导出时拿到预览结果。
    key = f"export:{project_id}:{raw}" if raw and not dry_run else ""
    owned = False
    if key:
        status, stored = idempotency.begin(key, "export")
        if status == "done":
            return stored
        if status == "running":
            raise HTTPException(
                status_code=409, detail="这次导出正在执行，请稍候刷新。",
            )
        owned = True
    try:
        if vb is not None:
            try:
                payload = video_export.execute_video_export(project_id, vb)
            except video_export.VideoExportError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            payload = _run_export(project_id, body)
    except Exception:
        if owned:
            idempotency.abort(key)
        raise
    if owned:
        try:
            idempotency.finish(key, payload)
        except Exception:  # noqa: BLE001 - 记录失败不该让已完成的导出变成 500
            logger.exception("保存导出幂等记录失败 key=%s", key)
    return payload


def _run_export(project_id: str, body: ExportIn) -> dict:
    return execute_export(project_id, body)


def execute_export(project_id: str, body: ExportIn,
                   should_stop=None) -> dict:
    """执行导出（供导出路由与 Agent 确认卡片共用）。"""
    if body.dry_run:
        return build_export_preview(project_id, body)

    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    images, classes = _build_snapshot(project_id, body.image_ids,
                                      body.export.only_verified,
                                      body.export.include_empty,
                                      body.class_names,
                                      load_masks=body.export.format in ("yolo-segment", "coco"))
    if not images:
        raise HTTPException(
            status_code=400,
            detail="没有可导出的图片。若开启了「只导出已确认标注」，"
                   "请先确认一些标注，或关闭该选项。",
        )

    split_opts = body.export.to_split_options()
    items = [(img.image_id, [a.class_id for a in img.annotations]) for img in images]
    split_result = assign_splits(
        items, split_opts,
        rel_paths={img.image_id: img.rel_path for img in images},
    )
    for img in images:
        img.split = split_result.assignment.get(img.image_id, "")

    out_name, out_dir, _exists = _resolve_target(
        project, body.output_name, body.export.format,
    )
    exported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    options = ExportOptions(
        fmt=body.export.format,
        split=split_opts,
        image_mode=body.export.image_mode,
        only_verified=body.export.only_verified,
        include_empty=body.export.include_empty,
        clean=True,
        should_stop=should_stop,
        meta={
            "project_id": project_id,
            "project_name": project.get("name") or "",
            "output_name": out_name,
            "exported_at": exported_at,
        },
    )

    try:
        result = export_dataset(
            out_dir=out_dir, classes=classes, images=images, options=options,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("导出失败")
        raise HTTPException(status_code=500, detail=f"导出失败：{exc}") from exc

    # 把划分结果写回图片表，下次导出/筛选可以复用同一套划分
    for img in images:
        repo.set_image_split(img.image_id, img.split)

    payload = result.to_dict()
    payload["split_stats"] = split_result.stats
    payload["counts_by_split"] = split_result.stats.get("counts", {})
    payload["project_id"] = project_id
    payload["output_name"] = out_name
    payload["exported_at"] = exported_at
    return payload


def _read_export_stats(child: Path) -> dict:
    path = child / "dataset_stats.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.debug("读取导出统计失败：%s", path, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def list_export_records(project_id: str | None = None, limit: int = 50) -> list[dict]:
    """列出导出目录及其元数据；可只返回某个项目的导出（Agent 历史查询用）。"""
    root = storage.exports_root()
    if not root.exists():
        return []
    try:
        limit = max(1, min(int(limit), 200))
    except (TypeError, ValueError):
        limit = 50

    items: list[dict] = []
    for child in sorted(root.iterdir(), key=_mtime, reverse=True):
        if not child.is_dir():
            continue
        stats = _read_export_stats(child)
        pid = str(stats.get("project_id") or "")
        if project_id and pid != project_id:
            continue
        item: dict = {
            "name": child.name,
            "path": str(child),
            "size_bytes": sum(f.stat().st_size for f in child.rglob("*") if f.is_file()),
            "modified": _mtime(child),
        }
        if stats:
            item["format"] = stats.get("format")
            item["media_type"] = stats.get("media_type") or "image"
            item["export_kind"] = stats.get("export_kind") or ""
            item["project_id"] = pid or None
            item["project_name"] = stats.get("project_name") or ""
            item["output_name"] = stats.get("output_name") or child.name
            item["exported_at"] = stats.get("exported_at")
            item["counts"] = stats.get("counts") or {}
            item["warnings"] = stats.get("warnings") or []
            item["class_distribution"] = stats.get("class_distribution") or {}
        items.append(item)
        if len(items) >= limit:
            break
    return items


@router.get("/exports")
def list_exports(project_id: str | None = None, limit: int = 50) -> dict:
    """列出已产出的导出目录（供前端「导出记录」与 Agent 历史查询）。"""
    return {"exports": list_export_records(project_id, limit)}


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0
