"""项目、类别、以及文件夹浏览。"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..services import repository as repo
from ..services import storage

logger = logging.getLogger(__name__)
router = APIRouter()


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #

class ClassIn(BaseModel):
    name: str
    name_en: str = ""
    color: str = "#22d3ee"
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
def browse(path: str | None = None) -> dict:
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

    dirs = []
    try:
        for child in sorted(base.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            dirs.append({
                "name": child.name,
                "path": str(child),
                "has_subdirs": any(
                    c.is_dir() and not c.name.startswith(".") for c in _safe_iter(child)
                ),
            })
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"无权限读取：{exc}") from exc

    # 顺带给出当前目录下有多少张图片，便于判断选对了没有
    image_count = 0
    try:
        image_count = len(storage.index_folder(base, recursive=False, cfg=cfg))
    except Exception as exc:  # noqa: BLE001
        logger.debug("统计图片数失败 %s: %s", base, exc)

    return {
        "path": str(base),
        "parent": str(base.parent) if storage.is_under(base.parent, roots) and base != base.parent else None,
        "dirs": dirs,
        "image_count_here": image_count,
        "roots": [str(r) for r in roots],
    }


def _safe_iter(path: Path):
    try:
        yield from path.iterdir()
    except (PermissionError, OSError):
        return


# --------------------------------------------------------------------------- #
# 项目
# --------------------------------------------------------------------------- #

@router.get("/projects")
def list_projects() -> dict:
    projects = repo.list_projects()
    for p in projects:
        p["image_counts"] = repo.image_status_counts(p["id"])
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
            color=c.color, synonyms=c.synonyms, order_index=i,
        )

    # 建项目时若给了目录，顺手索引一次
    indexed: int | None = None
    index_error = ""
    if body.root_dir:
        try:
            indexed = _index_project(project["id"], body.root_dir)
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
    if not repo.delete_project(project_id):
        raise HTTPException(status_code=404, detail="项目不存在")
    return {"ok": True}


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
        c = repo.get_class(c["id"])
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

    return {
        "indexed": n,
        "total": repo.count_images(project_id),
        "counts": repo.image_status_counts(project_id),
    }


def _index_project(project_id: str, root: str, *, recursive: bool = True,
                   limit: int | None = None) -> int:
    refs = storage.index_folder(root, recursive=recursive, limit=limit)
    n = repo.upsert_images(project_id, refs)
    repo.touch_project(project_id)
    logger.info("项目 %s 索引 %d 张（目录 %s）", project_id, n, root)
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
