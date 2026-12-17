"""统一「导入数据」编排：一次完成新图索引 + 标注导入。

预览不写库：把数据集目录里尚未入库的图片作为虚拟行参与标注匹配，返回
新增/已有图片与类别映射建议；确认时先索引新图（复用项目 root_rel / 外部分别名
规则），再调用 label_import.run_import；没有标注文件时只索引图片。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..config import get_config
from .. import db
from . import label_import
from . import repository as repo
from . import storage


def _dataset_root(path: Path) -> Path:
    if path.is_dir():
        return path
    parent = path.parent
    if parent.name in ("annotations", "labels"):
        return parent.parent
    return parent


def _planned_alias(project: dict[str, Any], path: Path) -> str:
    """与 projects._register_source 相同的稳定别名规则（预览只读）。"""
    resolved = str(path.resolve())
    settings = project.get("settings_json") or {}
    sources = settings.get("sources") if isinstance(settings, dict) else None
    if isinstance(sources, list):
        for item in sources:
            if isinstance(item, dict) and item.get("path") == resolved and item.get("alias"):
                return str(item["alias"])
        used = {str(i.get("alias")) for i in sources if isinstance(i, dict)}
    else:
        used = set()
    base = re.sub(r"[^\w\-.]+", "_", path.name).strip("._") or "source"
    alias, n = base, 2
    while alias in used:
        alias = f"{base}-{n}"
        n += 1
    return alias


def _register_source(project: dict[str, Any], path: Path) -> str:
    settings = dict(project.get("settings_json") or {})
    sources = settings.get("sources")
    if not isinstance(sources, list):
        sources = []
        settings["sources"] = sources
    resolved = str(path.resolve())
    for item in sources:
        if isinstance(item, dict) and item.get("path") == resolved and item.get("alias"):
            return str(item["alias"])
    used = {str(i.get("alias")) for i in sources if isinstance(i, dict)}
    base = re.sub(r"[^\w\-.]+", "_", path.name).strip("._") or "source"
    alias, n = base, 2
    while alias in used:
        alias = f"{base}-{n}"
        n += 1
    sources.append({"path": resolved, "alias": alias})
    repo.update_project(project["id"], settings=settings)
    return alias


def _describe_file(path: Path, rel_path: str) -> storage.ImageRef | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
        st = path.stat()
        return storage.ImageRef(
            abs_path=path.resolve(), rel_path=rel_path, width=int(w), height=int(h),
            size_bytes=int(st.st_size), mtime=float(st.st_mtime),
        )
    except Exception:  # noqa: BLE001
        return None


def _collect_entries(path: Path, cfg) -> tuple[Path, list[storage.ImageRef]]:
    """收集数据集里的图片（尚未套项目 alias 前缀），返回 (dataset_root, refs)。"""
    if path.is_dir():
        refs = storage.index_folder(path, cfg=cfg)
        return path, refs
    # 单个 COCO JSON：按 images[].file_name 在常见位置找图片
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise label_import.ImportDataError(f"读取 COCO JSON 失败：{exc}") from exc
    root = _dataset_root(path)
    refs: list[storage.ImageRef] = []
    seen: set[str] = set()
    for rec in data.get("images", []) or []:
        fname = str(rec.get("file_name") or "")
        if not fname:
            continue
        base = Path(fname).name
        candidates = [
            root / fname, path.parent / fname, path.parent.parent / fname,
            root / "images" / fname, root / "images" / base,
            path.parent / "images" / base, path.parent.parent / "images" / base,
        ]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            continue
        found_res = found.resolve()
        if str(found_res) in seen:
            continue
        seen.add(str(found_res))
        try:
            rel = found_res.relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = found_res.relative_to(path.parent.resolve()).as_posix() \
                if path.parent.resolve() in found_res.parents else base
        ref = _describe_file(found_res, rel)
        if ref is not None:
            refs.append(ref)
    return root, refs


def _plan(project_id: str, path: Path, cfg) -> dict[str, Any]:
    project = repo.get_project(project_id)
    if project is None:
        raise label_import.ImportDataError(f"项目不存在：{project_id}")
    dataset_root, refs = _collect_entries(path, cfg)
    project_root = Path(project["root_dir"]).resolve() if project.get("root_dir") else None
    inside_root = bool(project_root) and (
        dataset_root.resolve() == project_root or project_root in dataset_root.resolve().parents
    )
    if inside_root:
        alias = ""
        prefix = ""
        rel_root = project_root
    else:
        alias = _planned_alias(project, dataset_root)
        prefix = f"{alias}/"
        rel_root = dataset_root.resolve()
    known = repo.image_rel_abs(project_id)
    known_abs = {str(Path(v).resolve()) for v in known.values() if v}
    entries = []
    for r in refs:
        abs_res = r.abs_path.resolve()
        if inside_root:
            try:
                raw_rel = abs_res.relative_to(rel_root).as_posix()
            except ValueError:
                raw_rel = r.rel_path
        else:
            raw_rel = r.rel_path
        final_rel = f"{prefix}{raw_rel}"
        entries.append({
            "abs_path": abs_res, "raw_rel": raw_rel, "final_rel": final_rel,
            "width": r.width, "height": r.height,
            "size_bytes": r.size_bytes, "mtime": r.mtime,
            "is_new": str(abs_res) not in known_abs,
        })
    return {
        "project": project, "dataset_root": dataset_root,
        "inside_root": inside_root, "alias": alias, "prefix": prefix,
        "rel_root": rel_root, "entries": entries,
    }


def _virtual_rows(project_id: str, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    max_id = int(db.query_scalar(
        "SELECT COALESCE(MAX(id), 0) FROM image WHERE project_id=?", (project_id,), 0) or 0)
    out = []
    for i, e in enumerate(entries):
        if not e["is_new"]:
            continue
        out.append({
            "id": max_id + 1 + i, "project_id": project_id,
            "rel_path": e["final_rel"], "abs_path": str(e["abs_path"]),
            "width": e["width"], "height": e["height"],
            "status": "unlabeled", "split": "",
        })
    return out


def preview(project_id: str, path: str | Path, fmt: str = "auto",
            classes_path: str | Path | None = None) -> dict[str, Any]:
    cfg = get_config()
    p = storage.resolve_under_roots(path)
    plan = _plan(project_id, p, cfg)
    entries = plan["entries"]
    new_entries = [e for e in entries if e["is_new"]]
    virtual = _virtual_rows(project_id, entries)
    fmt_error = ""
    import_preview: dict[str, Any] | None = None
    actual_fmt = None
    try:
        actual_fmt = label_import.detect_format(p) if fmt in ("", "auto") else fmt
        if actual_fmt not in ("coco", "yolo", "yolo-detect", "yolo-segment"):
            raise label_import.ImportDataError(f"不支持的导入格式：{fmt}")
    except label_import.ImportDataError as exc:
        fmt_error = str(exc)
        actual_fmt = None
    if actual_fmt is not None:
        base = "coco" if actual_fmt == "coco" else "yolo"
        try:
            import_preview = label_import.preview(
                project_id, p, actual_fmt, classes_path=classes_path,
                extra_rows=virtual,
            )
        except label_import.ImportDataError as exc:
            # 有标注文件但项目/数据集里没有任何图片匹配：若是纯图片目录则按图片处理
            if not entries:
                raise
            fmt_error = str(exc)
            import_preview = None
    if import_preview is not None:
        ann_count = int(import_preview.get("annotations") or 0)
        if ann_count > 0 or not new_entries:
            mode = "images_and_labels" if new_entries else "labels_only"
        else:
            mode = "images_only"
    else:
        if not entries:
            raise label_import.ImportDataError(
                fmt_error or "没有找到可导入的图片或标注文件"
            )
        mode = "images_only"
    out = dict(import_preview or {})
    if import_preview is None:
        out.update({
            "format": None, "path": str(p), "images_matched": len(entries),
            "images_with_annotations": 0, "images_without_annotations": len(entries),
            "annotations": 0, "classes": [], "splits": {},
            "skipped": {}, "warnings": [],
            "classes_file": {"path": "", "mode": "none", "name_count": 0, "note": ""},
            "mapping_suggestions": {"matched": 0, "new": 0, "unresolved": 0},
            "existing_import": None,
        })
    out["mode"] = mode
    out["dataset"] = {
        "path": str(p),
        "root": str(plan["dataset_root"]),
        "inside_project_root": bool(plan["inside_root"]),
        "source_alias": plan["alias"] or None,
        "images_found": len(entries),
        "new_images": len(new_entries),
        "existing_images": len(entries) - len(new_entries),
        "new_image_samples": [e["final_rel"] for e in new_entries[:10]],
        "labels_found": bool(import_preview is not None),
        "note": fmt_error if import_preview is None else "",
    }
    return out


def run(project_id: str, path: str | Path, fmt: str = "auto", *,
        class_map: dict[str, Any] | None = None,
        replace_existing: bool = True, name: str = "",
        classes_path: str | Path | None = None,
        source_names: dict[str, str] | None = None) -> dict[str, Any]:
    cfg = get_config()
    p = storage.resolve_under_roots(path)
    project = repo.get_project(project_id)
    if project is None:
        raise label_import.ImportDataError(f"项目不存在：{project_id}")
    plan = _plan(project_id, p, cfg)
    entries = plan["entries"]
    new_entries = [e for e in entries if e["is_new"]]
    alias = plan["alias"]
    added = 0
    if new_entries:
        if not plan["inside_root"]:
            alias = _register_source(project, plan["dataset_root"])
            prefix = f"{alias}/"
            # 用最终别名重算 raw_rel 对应 final_rel
            for e in new_entries:
                e["final_rel"] = f"{prefix}{e['raw_rel']}"
        refs = [
            storage.ImageRef(
                abs_path=e["abs_path"], rel_path=e["final_rel"],
                width=e["width"], height=e["height"],
                size_bytes=e["size_bytes"], mtime=e["mtime"],
            )
            for e in new_entries
        ]
        before = repo.count_images(project_id)
        repo.upsert_images(project_id, refs)
        added = repo.count_images(project_id) - before
        repo.touch_project(project_id)

    # 是否有标注文件
    actual_fmt = None
    pre: dict[str, Any] | None = None
    try:
        actual_fmt = label_import.detect_format(p) if fmt in ("", "auto") else fmt
        if actual_fmt not in ("coco", "yolo", "yolo-detect", "yolo-segment"):
            actual_fmt = None
    except label_import.ImportDataError:
        actual_fmt = None
    if actual_fmt is not None:
        # 索引后重新用真实图片行预览，确认是否真的有标注
        try:
            pre = label_import.preview(project_id, p, actual_fmt, classes_path=classes_path)
        except label_import.ImportDataError:
            pre = None
    import_result = None
    if actual_fmt is not None and pre is not None and int(pre.get("annotations") or 0) > 0:
        import_result = label_import.run_import(
            project_id, p, fmt=actual_fmt,
            class_map=class_map or {},
            replace_existing=bool(replace_existing),
            name=name, classes_path=classes_path,
            source_names=source_names,
        )
    mode = ("images_and_labels" if added and import_result else
            "labels_only" if import_result else "images_only")
    return {
        "mode": mode,
        "indexed": added,
        "new_images": added,
        "total_images": repo.count_images(project_id),
        "source_alias": alias or None,
        "dataset_images": len(entries),
        "import": import_result,
    }
