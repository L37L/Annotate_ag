"""项目、类别、以及文件夹浏览。"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..config import get_config
from . import activity
from ..services import repository as repo
from ..services import storage

logger = logging.getLogger(__name__)
router = APIRouter()

# 缩略图预热：索引完成后在后台慢慢生成，避免用户第一次滚网格时
# 每张图都同步解码原图（大盘上首屏会明显卡顿）。
_THUMB_WARMING: set[str] = set()
_THUMB_CANCEL: set[str] = set()
_THUMB_LOCK = threading.Lock()

# 前台正在索引时，缩略图预热主动让路。NTFS/FUSE 上缩略图需要完整解码原图，
# 和索引的 readdir/stat/读头抢同一块盘；不暂停的话，几千张图的预热会把
# 目录浏览和重新索引拖慢数倍。
_FOREGROUND_IO = 0
_IO_LOCK = threading.Lock()


def _foreground_enter() -> None:
    global _FOREGROUND_IO
    with _IO_LOCK:
        _FOREGROUND_IO += 1


def _foreground_leave() -> None:
    global _FOREGROUND_IO
    with _IO_LOCK:
        _FOREGROUND_IO = max(0, _FOREGROUND_IO - 1)


def _foreground_busy() -> bool:
    with _IO_LOCK:
        return _FOREGROUND_IO > 0


def _warm_cancelled(project_id: str) -> bool:
    with _THUMB_LOCK:
        return project_id in _THUMB_CANCEL


def _cancel_warmup(project_id: str) -> None:
    with _THUMB_LOCK:
        _THUMB_CANCEL.add(project_id)


def _warm_thumbnails(project_id: str) -> None:
    """后台预生成缩略图（每个项目同一时间只跑一个线程）。"""
    with _THUMB_LOCK:
        if project_id in _THUMB_WARMING:
            return
        _THUMB_WARMING.add(project_id)
        _THUMB_CANCEL.discard(project_id)

    limit = int(get_config().get("storage.thumbnail_warmup_limit", 300))

    def run() -> None:
        made = failed = scanned = 0
        cursor = 0
        pending_updates: list[tuple[int, str]] = []

        def flush() -> None:
            nonlocal pending_updates
            if pending_updates:
                repo.set_image_thumbnails(pending_updates)
                pending_updates = []

        try:
            # 让建项目/首次打开网格的请求先走，避免一上来就抢 I/O
            time.sleep(2.0)
            while scanned < limit and not _warm_cancelled(project_id):
                rows = repo.list_images(
                    project_id, cursor=cursor, limit=min(200, limit - scanned)
                )
                if not rows:
                    break
                cursor = int(rows[-1]["id"])
                for r in rows:
                    if _warm_cancelled(project_id):
                        break
                    # 前台在浏览图库/切图/看标注时让路。普通浏览不触发
                    # _foreground_busy（那只包住索引），所以还要看最近的
                    # HTTP 活动时间戳，否则预热会和用户抢 FUSE 磁盘。
                    while (
                        _foreground_busy() or activity.busy(1.0)
                    ) and not _warm_cancelled(project_id):
                        time.sleep(0.2)
                    scanned += 1
                    thumb = r.get("thumb_path")
                    if thumb and Path(thumb).exists():
                        continue
                    src = Path(r["abs_path"])
                    if not src.exists():
                        failed += 1
                        continue
                    try:
                        p = storage.ensure_thumbnail(r["id"], src)
                        pending_updates.append((int(r["id"]), str(p)))
                        made += 1
                    except Exception as exc:  # noqa: BLE001
                        failed += 1
                        logger.debug("缩略图预热失败 image_id=%s: %s", r["id"], exc)
                    if len(pending_updates) >= 50:
                        flush()
                    # 让出一点 CPU/磁盘，别和前台请求抢
                    if made % 10 == 0:
                        time.sleep(0.02)
            flush()
            logger.info("项目 %s 缩略图预热结束：生成 %d，失败 %d，扫描 %d（取消=%s）",
                        project_id, made, failed, scanned,
                        _warm_cancelled(project_id))
        finally:
            flush()
            with _THUMB_LOCK:
                _THUMB_WARMING.discard(project_id)
                _THUMB_CANCEL.discard(project_id)

    threading.Thread(target=run, name=f"thumb-warm-{project_id}", daemon=True).start()


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #

class ClassIn(BaseModel):
    name: str
    name_en: str = ""
    color: str = ""
    synonyms: list[str] = Field(default_factory=list)


class ProjectIn(BaseModel):
    name: str
    root_dir: str = ""
    description: str = ""
    classes: list[ClassIn] = Field(default_factory=list)


class ProjectPatch(BaseModel):
    name: str | None = None
    root_dir: str | None = None
    description: str | None = None


# --------------------------------------------------------------------------- #
# 文件夹浏览（前端选目录）
# --------------------------------------------------------------------------- #

@router.get("/browse")
def browse(path: str | None = None, include_files: bool = False) -> dict:
    """列出白名单目录下的子目录，供前端选图片文件夹。

    默认从第一个白名单根目录开始。路径会被沙箱校验——即使前端传了越界路径，
    这里也会直接拒绝，不会泄露目录信息。
    """
    from ..config import get_config

    cfg = get_config()
    roots = cfg.allowed_roots

    if path:
        try:
            base = storage.resolve_dir(path, cfg=cfg)
        except storage.PathNotAllowed as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except storage.PathNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    else:
        base = roots[0]
        if not base.exists():
            raise HTTPException(status_code=404, detail=f"根目录不存在：{base}")

    # 只用 scandir + DirEntry.is_dir()：Linux 上直接使用 readdir 的 d_type，
    # 不会对目录里的每张图片额外 stat。此前用 Path.is_dir()/index_folder，
    # 一个 3000 张图的目录点一次要跑上百秒。
    children = []
    files = []
    file_exts = {".json", ".txt", ".yaml", ".yml", ".names"}
    try:
        with os.scandir(base) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                if is_dir:
                    children.append(entry)
                elif include_files and os.path.splitext(entry.name)[1].lower() in file_exts:
                    files.append({"name": entry.name, "path": str(entry.path)})
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"无权限读取：{exc}") from exc

    children.sort(key=lambda e: e.name)
    files.sort(key=lambda f: f["name"])
    dirs = [
        {
            "name": child.name,
            "path": str(child.path),
            "has_subdirs": storage.has_subdirs(child.path),
        }
        for child in children
    ]

    # 顺带给出当前目录下有多少张图片，便于判断选对了没有。
    # 只数目录项，不读文件头；这是浏览流畅与否的关键。
    image_count = storage.count_images_in_dir(base, cfg=cfg)

    return {
        "path": str(base),
        "parent": str(base.parent) if storage.is_under(base.parent, roots) and base != base.parent else None,
        "dirs": dirs,
        "files": files,
        "image_count_here": image_count,
        "roots": [str(r) for r in roots],
    }


# --------------------------------------------------------------------------- #
# 项目
# --------------------------------------------------------------------------- #

@router.get("/projects")
def list_projects() -> dict:
    projects = repo.list_projects()
    for p in projects:
        p["image_counts"] = repo.image_status_counts(p["id"])
        p["coverage"] = repo.image_coverage(p["id"])
        p["classes"] = repo.list_classes(p["id"])
    return {"projects": projects}


@router.post("/projects")
def create_project(body: ProjectIn) -> dict:
    if body.root_dir:
        try:
            storage.resolve_under_roots(body.root_dir)
        except storage.PathNotAllowed as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    project = repo.create_project(
        name=body.name, root_dir=body.root_dir, description=body.description
    )
    for i, c in enumerate(body.classes):
        repo.add_class(
            project["id"], name=c.name, name_en=c.name_en,
            color=c.color or None, synonyms=c.synonyms, order_index=i,
        )
    repo.normalize_class_colors(project["id"])

    # 建项目时若给了目录，顺手索引一次
    indexed: int | None = None
    index_error = ""
    if body.root_dir:
        try:
            indexed = _index_project(project["id"], body.root_dir)
        except storage.IndexLimitError as exc:
            # 误选整个大盘时不要在项目列表里留下一个空项目
            repo.delete_project(project["id"])
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning("建项目后索引失败：%s", exc)
            index_error = str(exc)

    # 返回和 GET /projects/{id} 一致的结构，前端不必再请求一次
    result = repo.get_project(project["id"])
    if result is not None:
        result["classes"] = repo.list_classes(project["id"])
        result["image_counts"] = repo.image_status_counts(project["id"])
        if indexed is not None:
            result["indexed"] = indexed
        if index_error:
            result["index_error"] = index_error
    return {"project": result}


@router.get("/projects/{project_id}")
def get_project(project_id: str) -> dict:
    p = repo.get_project(project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    p["classes"] = repo.list_classes(project_id)
    p["image_counts"] = repo.image_status_counts(project_id)
    p["coverage"] = repo.image_coverage(project_id)
    p["review_counts"] = repo.review_counts(project_id)
    return {"project": p}


@router.patch("/projects/{project_id}")
def patch_project(project_id: str, body: ProjectPatch) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    fields = body.model_dump(exclude_none=True)
    if "root_dir" in fields:
        try:
            storage.resolve_under_roots(fields["root_dir"])
        except storage.PathNotAllowed as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
    repo.update_project(project_id, **fields)
    return {"project": repo.get_project(project_id)}


@router.delete("/projects/{project_id}")
def delete_project(project_id: str) -> dict:
    """删除项目及其关联数据，并清理磁盘上的 mask / 缩略图。

    数据库里的外键会级联删除图片、标注、任务；但 `data/projects/<id>/masks`
    和 `data/thumbs/<image_id>.webp` 不在数据库里，需要显式清理，否则删完项目
    磁盘占用不会下降。
    """
    import shutil

    from .. import db
    from ..config import get_config

    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    # 先停掉该项目的缩略图预热，避免它继续写库/读盘拖慢删除
    _cancel_warmup(project_id)

    rows = db.query_all(
        "SELECT id, thumb_path FROM image WHERE project_id = ?", (project_id,)
    )
    thumb_paths = [
        (r["thumb_path"] or str(storage.thumbnail_path(int(r["id"]))))
        for r in rows
    ]

    if not repo.delete_project(project_id):
        raise HTTPException(status_code=404, detail="项目不存在")

    # mask / 项目附件目录
    project_path = storage.project_dir(project_id)
    projects_root = get_config().subdir("projects").resolve()
    try:
        if project_path.exists() and project_path.resolve().parent == projects_root:
            shutil.rmtree(project_path, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001 - 文件清理失败不该让删除接口失败
        logger.warning("清理项目目录失败 %s: %s", project_path, exc)

    def _unlink(p: str) -> int:
        try:
            Path(p).unlink()
            return 1
        except FileNotFoundError:
            return 0
        except Exception:  # noqa: BLE001
            return 0

    # FUSE 上单次 unlink 约几十毫秒；4500 张串行要两分多钟。
    # 并发删不会改变语义，却能把等待时间压到几秒。
    removed_thumbs = 0
    if thumb_paths:
        with ThreadPoolExecutor(max_workers=16) as pool:
            removed_thumbs = sum(pool.map(_unlink, thumb_paths))

    return {"ok": True, "removed_thumbnails": removed_thumbs}


# --------------------------------------------------------------------------- #
# 类别
# --------------------------------------------------------------------------- #

@router.get("/projects/{project_id}/classes")
def list_classes(project_id: str) -> dict:
    return {"classes": repo.list_classes(project_id)}


@router.post("/projects/{project_id}/classes")
def add_class(project_id: str, body: ClassIn) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    c = repo.find_or_create_class(project_id, name=body.name, name_en=body.name_en)
    if body.color and c.get("color") != body.color:
        from .. import db

        db.update("class_label", {"color": body.color}, "id = ?", (c["id"],))
    repo.normalize_class_colors(project_id)
    c = repo.get_class(c["id"])
    return {"class": c}


class ClassPatch(BaseModel):
    name: str | None = None
    name_en: str | None = None
    color: str | None = None
    synonyms: list[str] | None = None


@router.patch("/projects/{project_id}/classes/{class_id}")
def patch_class(project_id: str, class_id: int, body: ClassPatch) -> dict:
    """改名/改英文名/颜色/同义词；改名会同步未完成任务。"""
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    current = repo.get_class(class_id)
    if current is None or str(current["project_id"]) != project_id:
        raise HTTPException(status_code=404, detail="类别不存在")
    try:
        c = repo.update_class(
            class_id, name=body.name, name_en=body.name_en,
            color=body.color, synonyms=body.synonyms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"class": c}


@router.delete("/classes/{class_id}")
def delete_class(class_id: int) -> dict:
    if not repo.delete_class(class_id):
        raise HTTPException(status_code=404, detail="类别不存在")
    return {"ok": True}


# --------------------------------------------------------------------------- #
# 索引
# --------------------------------------------------------------------------- #

class IndexIn(BaseModel):
    path: str | None = None       # 不传则用项目自身的 root_dir
    recursive: bool = True
    limit: int | None = None


@router.post("/projects/{project_id}/index")
def index_project(project_id: str, body: IndexIn | None = None) -> dict:
    """扫描文件夹并把图片登记进库（幂等，可重复调用以发现新图）。"""
    p = repo.get_project(project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    body = body or IndexIn()
    root = body.path or p["root_dir"]
    if not root:
        raise HTTPException(status_code=400, detail="项目未设置图片目录，请先指定 path")

    try:
        n = _index_project(project_id, root, recursive=body.recursive, limit=body.limit)
    except storage.PathNotAllowed as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except storage.PathNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except storage.IndexLimitError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc

    return {
        "indexed": n,
        "total": repo.count_images(project_id),
        "counts": repo.image_status_counts(project_id),
    }


def _index_project(project_id: str, root: str, *, recursive: bool = True,
                   limit: int | None = None) -> int:
    _foreground_enter()
    try:
        t0 = time.perf_counter()
        max_images = int(get_config().get("indexing.max_images", 200000) or 0) or None
        refs = storage.index_folder(
            root, recursive=recursive, limit=limit, max_images=max_images,
        )
        t1 = time.perf_counter()
        n = repo.upsert_images(project_id, refs)
        repo.touch_project(project_id)
        logger.info(
            "项目 %s 索引 %d 张：扫描 %.2fs，写库 %.2fs（目录 %s）",
            project_id, n, t1 - t0, time.perf_counter() - t1, root,
        )
    finally:
        _foreground_leave()
    if n:
        _warm_thumbnails(project_id)
    return n


@router.get("/projects/{project_id}/folder_stats")
def folder_stats(project_id: str) -> dict:
    """给 Agent 的 folder_stats 工具用：不解码像素，几万张图也能秒回。"""
    p = repo.get_project(project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    if not p["root_dir"]:
        raise HTTPException(status_code=400, detail="项目未设置图片目录")
    return storage.folder_summary(p["root_dir"], sample=10)
