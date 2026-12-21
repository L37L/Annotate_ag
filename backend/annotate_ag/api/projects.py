"""项目、类别、以及文件夹浏览。"""

from __future__ import annotations

import logging
import os
import re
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
from ..services import video_media
from ..services import video_store
from ..video_schemas import VideoImportOptions

logger = logging.getLogger(__name__)
router = APIRouter()

# 缩略图预热：索引完成后在后台慢慢生成，避免用户第一次滚网格时
# 每张图都同步解码原图（大盘上首屏会明显卡顿）。
_THUMB_WARMING: set[str] = set()
_THUMB_CANCEL: set[str] = set()
_THUMB_CURSOR: dict[str, int] = {}
_THUMB_DONE_TOTAL: dict[str, int] = {}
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
        _THUMB_CURSOR.pop(project_id, None)
        _THUMB_DONE_TOTAL.pop(project_id, None)


def _warm_thumbnails(project_id: str) -> None:
    """后台预生成缩略图（每个项目同一时间只跑一个线程）。"""
    total_at_start = repo.count_images(project_id)
    with _THUMB_LOCK:
        if _THUMB_DONE_TOTAL.get(project_id) == total_at_start:
            return
        if project_id in _THUMB_WARMING:
            return
        _THUMB_WARMING.add(project_id)
        _THUMB_CANCEL.discard(project_id)

    limit = int(get_config().get("storage.thumbnail_warmup_limit", 2000))

    def run() -> None:
        made = failed = scanned = 0
        cursor = _THUMB_CURSOR.get(project_id, 0)
        pending_updates: list[tuple[int, str]] = []

        def flush() -> None:
            nonlocal pending_updates
            if pending_updates:
                repo.set_image_thumbnails(pending_updates)
                pending_updates = []

        try:
            # 让建项目/首次打开网格的请求先走，避免一上来就抢 I/O
            time.sleep(2.0)
            exhausted = False
            hit_limit = False
            while (limit <= 0 or made < limit) and not _warm_cancelled(project_id):
                rows = repo.list_images(project_id, cursor=cursor, limit=200)
                if not rows:
                    exhausted = True
                    break
                hit_limit = False
                for r in rows:
                    if _warm_cancelled(project_id):
                        break
                    # 索引/切图/看标注等前台请求时让路；图库滚动只请求
                    # thumbnail/display（不计入 activity），预热可以继续补后面的图。
                    while (
                        _foreground_busy() or activity.busy(1.0)
                    ) and not _warm_cancelled(project_id):
                        time.sleep(0.2)
                    if _warm_cancelled(project_id):
                        break
                    scanned += 1
                    cursor = int(r["id"])
                    with _THUMB_LOCK:
                        _THUMB_CURSOR[project_id] = cursor
                    thumb = r.get("thumb_path")
                    if thumb and Path(thumb).exists():
                        continue
                    # 旧数据可能文件已生成但 DB 里 thumb_path 还是空
                    actual = storage.thumbnail_path(int(r["id"]))
                    if actual.exists():
                        pending_updates.append((int(r["id"]), str(actual)))
                        if len(pending_updates) >= 50:
                            flush()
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
                    if limit > 0 and made >= limit:
                        hit_limit = True
                        break
                if hit_limit:
                    break
                if len(rows) < 200:
                    exhausted = True
                    break
            flush()
            if exhausted and not _warm_cancelled(project_id):
                with _THUMB_LOCK:
                    _THUMB_DONE_TOTAL[project_id] = total_at_start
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
    media_type: str = "image"
    video_options: VideoImportOptions | None = None
    # 建视频项目时只索引指定的视频文件（不传则索引整个 root_dir）
    paths: list[str] | None = None


class ProjectPatch(BaseModel):
    name: str | None = None
    root_dir: str | None = None
    description: str | None = None


# --------------------------------------------------------------------------- #
# 文件夹浏览（前端选目录）
# --------------------------------------------------------------------------- #

@router.get("/browse")
def browse(path: str | None = None, include_files: bool = False,
           media: str = "image") -> dict:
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
    if media == "video":
        file_exts = storage.video_extensions(cfg)
    else:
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
                elif (include_files or media == "video") and os.path.splitext(entry.name)[1].lower() in file_exts:
                    files.append({
                        "name": entry.name, "path": str(entry.path),
                        "size_bytes": int(entry.stat(follow_symlinks=False).st_size)
                        if media == "video" else 0,
                    })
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
    video_count = storage.count_videos_in_dir(base, cfg=cfg)

    return {
        "path": str(base),
        "parent": str(base.parent) if storage.is_under(base.parent, roots) and base != base.parent else None,
        "dirs": dirs,
        "files": files,
        "image_count_here": image_count,
        "video_count_here": video_count,
        "media": media,
        "roots": [str(r) for r in roots],
    }


# --------------------------------------------------------------------------- #
# 项目
# --------------------------------------------------------------------------- #

def _attach_video_summary(p: dict) -> dict:
    """给视频项目补上唯一视频摘要（主页卡片/工作台首屏用）。"""
    if str(p.get("media_type") or "image") != "video":
        return p
    rows = video_store.list_videos(str(p["id"]), limit=1)
    if rows:
        v = rows[0]
        video_media.decorate_playback(v)
        v["track_counts"] = video_store.video_track_counts(int(v["id"]))
        p["video"] = v
    else:
        p["video"] = None
    return p


def _resolve_single_video_input(initial_paths: list[str], root_dir: str,
                                opts: dict) -> Path:
    """解析视频项目唯一的视频文件；明确拒绝多视频。"""
    if len(initial_paths) > 1:
        raise ValueError("视频项目只支持一个视频，请一次选择一个视频文件")
    exts = storage.video_extensions()
    recursive = bool(opts.get("recursive", True))
    if initial_paths:
        resolved = storage.resolve_under_roots(initial_paths[0])
        if not resolved.exists():
            raise storage.PathNotFound(f"路径不存在：{resolved}")
    elif root_dir:
        resolved = storage.resolve_dir(root_dir)
    else:
        raise ValueError("视频项目需要选择一个视频文件")
    if resolved.is_file():
        if resolved.suffix.lower() not in exts:
            raise ValueError(f"不是支持的视频文件：{resolved.name}")
        return resolved
    files, _ = storage.collect_video_paths(
        [resolved], recursive=recursive, limit=2, max_videos=2,
    )
    if not files:
        raise ValueError("所选位置没有可识别的视频文件")
    if len(files) > 1:
        raise ValueError(
            "视频项目只支持一个视频；请进入具体文件夹后选择单个视频文件"
        )
    return files[0]


@router.get("/projects")
def list_projects() -> dict:
    projects = repo.list_projects()
    for p in projects:
        if str(p.get("media_type") or "image") == "video":
            p["image_counts"] = {}
            p["video_counts"] = video_store.video_status_counts(p["id"])
            p["coverage"] = video_store.video_coverage(p["id"])
            _attach_video_summary(p)
        else:
            p["image_counts"] = repo.image_status_counts(p["id"])
            p["coverage"] = repo.image_coverage(p["id"])
        p["classes"] = repo.list_classes(p["id"])
    return {"projects": projects}


@router.post("/projects")
def create_project(body: ProjectIn) -> dict:
    media_type = body.media_type if body.media_type in ("image", "video") else "image"
    video_opts: dict | None = None
    if media_type == "video":
        try:
            video_opts = (body.video_options or VideoImportOptions()).normalize()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"视频参数无效：{exc}") from exc
    project_root = body.root_dir
    if project_root:
        try:
            storage.resolve_under_roots(project_root)
        except storage.PathNotAllowed as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
    initial_paths = [str(p) for p in (body.paths or []) if str(p).strip()] if media_type == "video" else []
    single_video: Path | None = None
    if media_type == "video":
        try:
            single_video = _resolve_single_video_input(
                initial_paths, project_root, video_opts or {},
            )
        except storage.PathNotAllowed as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except storage.PathNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, storage.IndexLimitError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not project_root:
            project_root = str(single_video.parent)
        initial_paths = [str(single_video)]
    elif initial_paths:
        for raw_path in initial_paths:
            try:
                storage.resolve_under_roots(raw_path)
            except storage.PathNotAllowed as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc

    settings = {"video_defaults": video_opts} if video_opts is not None else None
    project = repo.create_project(
        name=body.name, root_dir=project_root, description=body.description,
        settings=settings, media_type=media_type,
    )
    for i, c in enumerate(body.classes):
        repo.add_class(
            project["id"], name=c.name, name_en=c.name_en,
            color=c.color or None, synonyms=c.synonyms, order_index=i,
        )
    repo.normalize_class_colors(project["id"])

    # 模型记忆阶段 1：立即绑定基座（provisional），不阻塞建项目
    try:
        from ..services import model_registry as mr

        mr.ensure_default_binding(project["id"])
    except Exception as exc:  # noqa: BLE001 - 注册表异常不影响建项目
        logger.warning("写入默认基座绑定失败：%s", exc)

    # 建项目时若给了目录，顺手索引一次
    indexed: int | None = None
    index_error = ""
    if media_type == "video":
        try:
            result_idx = _index_project_videos(
                project["id"], initial_paths, video_opts or {},
            )
            indexed = int(result_idx["indexed"])
            if indexed != 1:
                raise ValueError("视频无法读取元数据或未成功导入")
        except Exception as exc:  # noqa: BLE001
            # 视频项目没有成功导入唯一视频时，不在列表留下空项目
            repo.delete_project(project["id"])
            if isinstance(exc, HTTPException):
                raise
            logger.warning("建视频项目后索引失败：%s", exc)
            raise HTTPException(status_code=400, detail=f"视频导入失败：{exc}") from exc
    elif body.root_dir:
        try:
            indexed = _index_project(project["id"], body.root_dir)
        except storage.IndexLimitError as exc:
            # 误选整个大盘时不要在项目列表里留下一个空项目
            repo.delete_project(project["id"])
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning("建项目后索引失败：%s", exc)
            index_error = str(exc)

    # 阶段 2 影子路由：索引完成后异步计算推荐，只记录不改绑定
    try:
        from ..services import model_router

        model_router.enqueue_async(project["id"], trigger="create_project")
    except Exception as exc:  # noqa: BLE001
        logger.warning("投递影子路由失败：%s", exc)

    # 返回和 GET /projects/{id} 一致的结构，前端不必再请求一次
    result = repo.get_project(project["id"])
    if result is not None:
        result["classes"] = repo.list_classes(project["id"])
        if media_type == "video":
            result["image_counts"] = {}
            result["video_counts"] = video_store.video_status_counts(project["id"])
            result["coverage"] = video_store.video_coverage(project["id"])
            _attach_video_summary(result)
        else:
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
    if str(p.get("media_type") or "image") == "video":
        p["image_counts"] = {}
        p["video_counts"] = video_store.video_status_counts(project_id)
        p["coverage"] = video_store.video_coverage(project_id)
        p["review_counts"] = {}
        _attach_video_summary(p)
    else:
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
    video_rows = db.query_all("SELECT id FROM video WHERE project_id = ?", (project_id,))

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
    try:
        videos_root = (Path(get_config().data_root) / "videos").resolve()
        for r in video_rows:
            vdir = storage.video_dir(int(r["id"])).resolve()
            if vdir.exists() and vdir.parent == videos_root:
                shutil.rmtree(vdir, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("清理项目视频目录失败 %s: %s", project_id, exc)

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
    paths: list[str] | None = None
    recursive: bool = True
    limit: int | None = None
    options: VideoImportOptions | None = None


def _register_source(settings: dict, path: Path) -> str:
    """记住「额外图片来源目录」的短别名。

    项目只有一个 ``root_dir``，但用户经常想把另一个目录（例如新一批数据）
    加进已有项目。这里不改 root_dir，而是给外部目录分配一个稳定的别名，
    rel_path 用 ``<别名>/...`` 前缀，重复扫描同一目录不会产生新前缀。
    """
    resolved = str(path.resolve())
    sources = settings.get("sources")
    if not isinstance(sources, list):
        sources = []
        settings["sources"] = sources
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
    return alias


@router.post("/projects/{project_id}/index")
def index_project(project_id: str, body: IndexIn | None = None) -> dict:
    """扫描文件夹并把图片登记进库（幂等，可重复调用以发现新图）。

    ``path`` 可以在项目 root_dir 之内，也可以是白名单里的另一个目录：
    - root 之内的子目录按「相对 root」存 rel_path（重复扫描不会重复入库）；
    - root 之外的新目录作为额外来源，rel_path 加 ``<别名>/`` 前缀。
    """
    p = repo.get_project(project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    body = body or IndexIn()
    if str(p.get("media_type") or "image") == "video":
        if video_store.count_videos(project_id) > 0:
            raise HTTPException(
                status_code=400,
                detail="视频项目只支持一个视频，不能追加或重新扫描；请回到主页新建视频项目",
            )
        raw_opts = body.options.model_dump() if body.options else dict(
            (p.get("settings_json") or {}).get("video_defaults") or {}
        )
        raw_opts["recursive"] = body.recursive if not (body.options and "recursive" in body.options.model_fields_set) else body.options.recursive
        raw_opts.pop("create_proxy", None)
        paths = list(body.paths or [])
        if body.path:
            paths.insert(0, body.path)
        if len(paths) > 1:
            raise HTTPException(
                status_code=400,
                detail="视频项目只支持一个视频，请一次选择一个视频文件",
            )
        if not paths:
            if not p.get("root_dir"):
                raise HTTPException(status_code=400, detail="项目未设置视频目录，请先指定 path")
            paths = [p["root_dir"]]
        try:
            return _index_project_videos(
                project_id, paths, raw_opts, limit=body.limit,
            )
        except storage.PathNotAllowed as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except storage.PathNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except storage.IndexLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except (video_media.VideoMediaError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    root = body.path or p["root_dir"]
    if not root:
        raise HTTPException(status_code=400, detail="项目未设置图片目录，请先指定 path")

    try:
        root_path = storage.resolve_dir(root)
    except storage.PathNotAllowed as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except storage.PathNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    project_root = Path(p["root_dir"]).resolve() if p.get("root_dir") else None
    inside_root = bool(project_root) and (
        root_path == project_root or project_root in root_path.parents
    )
    settings = dict(p.get("settings_json") or {})
    source_alias = ""
    rel_prefix = ""
    if inside_root:
        # 关键：子目录也以项目根为基准，否则之后扫描整个根目录时
        # 同一张图会以另一个 rel_path 再入库一次。
        rel_root = project_root
    else:
        source_alias = _register_source(settings, root_path)
        repo.update_project(project_id, settings=settings)
        rel_root = root_path
        rel_prefix = f"{source_alias}/"

    before = repo.count_images(project_id)
    try:
        n = _index_project(
            project_id, str(root_path),
            recursive=body.recursive, limit=body.limit,
            rel_root=rel_root, rel_prefix=rel_prefix,
        )
    except storage.PathNotAllowed as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except storage.PathNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except storage.IndexLimitError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc

    return {
        "indexed": n,
        "added": repo.count_images(project_id) - before,
        "total": repo.count_images(project_id),
        "counts": repo.image_status_counts(project_id),
        "source_alias": source_alias or None,
    }


def _index_project_videos(project_id: str, paths: list[str],
                          options: dict | None = None, *,
                          limit: int | None = None) -> dict:
    """视频索引入口：一视频一项目，读取元数据、写视频行、后台预热缩略图/代理。"""
    project = repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    opts = video_media.normalize_video_options(options or {})
    settings = dict(project.get("settings_json") or {})
    settings["video_defaults"] = opts
    project_root = Path(project["root_dir"]).resolve() if project.get("root_dir") else None
    before = video_store.count_videos(project_id)
    if before > 0:
        raise video_media.VideoMediaError("视频项目只支持一个视频，不能追加")
    if len(paths) > 1:
        raise video_media.VideoMediaError("视频项目只支持一个视频，请一次选择一个文件")
    if not paths:
        raise video_media.VideoMediaError("请选择要导入的视频文件")
    resolved = storage.resolve_under_roots(paths[0])
    if not resolved.exists():
        raise storage.PathNotFound(f"路径不存在：{resolved}")
    if resolved.is_dir():
        files, _ = storage.collect_video_paths(
            [resolved], recursive=bool(opts.get("recursive", True)),
            limit=2, max_videos=2, cfg=get_config(),
        )
        if len(files) != 1:
            raise video_media.VideoMediaError(
                "视频项目只支持一个视频；请进入具体文件夹后选择单个视频文件"
            )
        resolved = files[0]
    inside = bool(project_root) and (
        resolved == project_root or project_root in resolved.parents
    )
    rel_root = project_root if inside else resolved.parent
    prefix = ""
    if not inside:
        alias = _register_source(settings, resolved.parent)
        prefix = f"{alias}/"
    refs = storage.index_videos(
        [resolved], recursive=False, limit=1, max_videos=1,
        rel_root=rel_root, cfg=get_config(),
    )
    if len(refs) != 1:
        raise video_media.VideoMediaError("无法读取视频元数据，请检查视频文件是否完整")
    if prefix:
        refs[0].rel_path = f"{prefix}{refs[0].rel_path}"
    total_refs = video_store.upsert_videos(project_id, refs, opts)
    repo.update_project(project_id, settings=settings)
    repo.touch_project(project_id)
    _warm_video_media(project_id)
    after = video_store.count_videos(project_id)
    return {
        "indexed": total_refs,
        "added": after - before,
        "total": after,
        "counts": video_store.video_status_counts(project_id),
        "media_type": "video",
        "options": opts,
    }


_VIDEO_WARM_ACTIVE: set[str] = set()
_VIDEO_WARM_LOCK = threading.Lock()


def _warm_video_media(project_id: str) -> None:
    """后台补缩略图；按导入代理策略生成浏览器代理（daemon，不阻塞请求）。"""
    with _VIDEO_WARM_LOCK:
        if project_id in _VIDEO_WARM_ACTIVE:
            return
        _VIDEO_WARM_ACTIVE.add(project_id)

    def run() -> None:
        try:
            project = repo.get_project(project_id)
            if project is None:
                return
            opts = (project.get("settings_json") or {}).get("video_defaults") or {}
            proxy_mode = str(opts.get("proxy_mode") or "auto")
            proxy_max_side = int(opts.get("proxy_max_side") or 1280)
            for v in video_store.list_videos(project_id, limit=2000):
                src = Path(v["abs_path"])
                if not src.exists():
                    continue
                thumb = Path(v.get("thumb_path") or "")
                if not (thumb.is_file() and thumb.stat().st_size > 0):
                    try:
                        p = video_media.ensure_thumbnail(
                            int(v["id"]), src,
                            timestamp=float(v.get("start_sec") or 0) + 0.1,
                        )
                        if p.is_file():
                            video_store.update_video(int(v["id"]), thumb_path=str(p))
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("视频缩略图生成失败 %s: %s", v["id"], exc)
                need_proxy = proxy_mode == "always" or (
                    proxy_mode == "auto" and not video_media.browser_playable(v)
                )
                if need_proxy and v.get("proxy_state") != "ready":
                    video_media.schedule_proxy(
                        project_id, int(v["id"]), src,
                        max_side=proxy_max_side,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("视频预热失败 project=%s: %s", project_id, exc)
        finally:
            with _VIDEO_WARM_LOCK:
                _VIDEO_WARM_ACTIVE.discard(project_id)

    threading.Thread(target=run, name=f"video-warm-{project_id}", daemon=True).start()


def _index_project(project_id: str, root: str, *, recursive: bool = True,
                   limit: int | None = None, rel_root: str | Path | None = None,
                   rel_prefix: str = "") -> int:
    _foreground_enter()
    try:
        t0 = time.perf_counter()
        max_images = int(get_config().get("indexing.max_images", 200000) or 0) or None
        # 图片行索引
        refs = storage.index_folder(
            root, recursive=recursive, limit=limit, max_images=max_images,
            rel_root=rel_root,
        )
        if rel_prefix:
            for ref in refs:
                ref.rel_path = f"{rel_prefix}{ref.rel_path}"
        # 同一个文件可能已经通过 root 入库；按 abs_path 去重，避免重复图片
        # （rel 相同则保留，用于刷新尺寸/修改时间）。
        known = repo.image_rel_abs(project_id)
        known_abs = set(known.values())
        refs = [
            ref for ref in refs
            if str(ref.rel_path) in known or str(ref.abs_path) not in known_abs
        ]
        added = sum(1 for ref in refs if str(ref.rel_path) not in known)
        t1 = time.perf_counter()
        # 图片索引后入库
        n = repo.upsert_images(project_id, refs)
        repo.touch_project(project_id)
        logger.info(
            "项目 %s 索引 %d 张（新增 %d）：扫描 %.2fs，写库 %.2fs（目录 %s）",
            project_id, n, added, t1 - t0, time.perf_counter() - t1, root,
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
