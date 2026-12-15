"""图片列表、原图/缩略图/显示图服务、拼图。"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from ..services import repository as repo
from ..services import storage
from .http import gzip_json_response

logger = logging.getLogger(__name__)
router = APIRouter()

_IMAGE_CACHE_CONTROL = "public, max-age=604800"


class _ByteLRU:
    """按总字节数限制的字节缓存（有序字典，线程安全）。

    缩略图/显示图已经落盘，但盘在 FUSE 上，每次请求仍要读盘并走网络；
    正在浏览的图会反复访问，放进内存可把服务端耗时压到亚毫秒级。
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self._data: OrderedDict[tuple, bytes] = OrderedDict()
        self._size = 0
        self._lock = threading.Lock()

    def get(self, key: tuple) -> bytes | None:
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def put(self, key: tuple, value: bytes) -> None:
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._size -= len(old)
            self._data[key] = value
            self._size += len(value)
            while self._size > self.max_bytes and self._data:
                _, dropped = self._data.popitem(last=False)
                self._size -= len(dropped)


_THUMB_CACHE = _ByteLRU(32 * 1024 * 1024)
_DISPLAY_CACHE = _ByteLRU(64 * 1024 * 1024)


def _served_image(
    request: Request,
    path: Path,
    media_type: str,
    cache: _ByteLRU,
    *,
    label: str,
) -> Response:
    """从内存 LRU/磁盘返回派生图，带 ETag 与一周浏览器缓存。"""
    try:
        st = path.stat()
    except OSError as exc:
        raise HTTPException(status_code=404, detail=f"{label}不存在") from exc
    etag = f'"{path.stem}-{st.st_mtime_ns}-{st.st_size}"'
    headers = {"Cache-Control": _IMAGE_CACHE_CONTROL, "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    key = (str(path), st.st_mtime_ns, st.st_size)
    data = cache.get(key)
    if data is None:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise HTTPException(status_code=404, detail=f"{label}读取失败") from exc
        cache.put(key, data)
    return Response(content=data, media_type=media_type, headers=headers)


@router.get("/projects/{project_id}/images")
def list_images(
    project_id: str,
    request: Request,
    status: str | None = None,
    split: str | None = None,
    search: str | None = None,
    cursor: int = 0,
    limit: int = Query(200, ge=1, le=1000),
    warmup: bool = True,
):
    """游标分页列出图片。

    用 id > cursor 而不是 OFFSET：10 万张图时 OFFSET 会越翻越慢。
    返回 next_cursor，前端虚拟滚动时按需拉下一页。
    """
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")

    rows = repo.list_images(
        project_id, status=status, split=split, search=search,
        cursor=cursor, limit=limit,
    )
    next_cursor = rows[-1]["id"] if len(rows) == limit else None
    status_counts = repo.image_status_counts(project_id)
    total = sum(int(v) for v in status_counts.values())

    # 标注数量：一次批量查，避免每张图一条 SQL
    counts = repo.annotation_counts([r["id"] for r in rows])
    for r in rows:
        r["annotation_count"] = counts.get(r["id"], 0)
        r["has_thumbnail"] = bool(r.get("thumb_path"))

    # 老项目可能在缩略图预热功能上线前就索引好了；第一次打开网格时
    # 顺手在后台补一批，避免逐张同步解码原图造成首屏卡顿。
    # warmup=0 供性能诊断/自动化测试使用：只读列表，不在后台解码原图。
    if cursor == 0 and rows and warmup:
        try:
            from .projects import _warm_thumbnails

            _warm_thumbnails(project_id)
        except Exception as exc:  # noqa: BLE001 - 预热失败不影响列表
            logger.debug("缩略图预热启动失败: %s", exc)

    return gzip_json_response(request, {
        "images": rows,
        "next_cursor": next_cursor,
        "total": total,
        "counts": status_counts,
    })


@router.get("/images/{image_id}")
def get_image(image_id: int) -> dict:
    img = repo.get_image(image_id)
    if img is None:
        raise HTTPException(status_code=404, detail="图片不存在")
    return {"image": img}


@router.get("/images/{image_id}/file")
def image_file(image_id: int):
    """原图（下载/导出等兼容入口）；画布显示请用 ``/display``。"""
    img = repo.get_image(image_id)
    if img is None:
        raise HTTPException(status_code=404, detail="图片不存在")
    path = Path(img["abs_path"])
    if not path.exists():
        raise HTTPException(status_code=410, detail=f"原图已不存在：{path}")
    # 原图是静态文件；缓存一周，配合前端预取让 ←/→ 切图接近零等待
    return FileResponse(path, headers={"Cache-Control": "public, max-age=604800"})


@router.get("/images/{image_id}/display")
def image_display(image_id: int, request: Request, force: bool = False):
    """画布显示用 WebP（约 100KB，首次生成后缓存到 data/display）。

    前端画布/对比页/预取都用它，而不是 2~10MB 的原图；标注坐标仍按数据库
    里保存的原图宽高换算，EXIF 方向与导出保持一致。
    """
    img = repo.get_image(image_id)
    if img is None:
        raise HTTPException(status_code=404, detail="图片不存在")
    src = Path(img["abs_path"])
    if not src.exists():
        raise HTTPException(status_code=410, detail=f"原图已不存在：{src}")
    try:
        display = storage.ensure_display(image_id, src, force=force)
    except Exception as exc:  # noqa: BLE001
        logger.warning("显示图生成失败 image_id=%s: %s", image_id, exc)
        raise HTTPException(status_code=500, detail=f"显示图生成失败: {exc}") from exc
    return _served_image(request, display, "image/webp", _DISPLAY_CACHE,
                         label="显示图")


@router.get("/images/{image_id}/thumbnail")
def image_thumbnail(image_id: int, request: Request, force: bool = False):
    """网格缩略图。首次访问时生成并落盘，后续直接复用。"""
    img = repo.get_image(image_id)
    if img is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    src = Path(img["abs_path"])
    if not src.exists():
        raise HTTPException(status_code=410, detail="原图已不存在")

    try:
        thumb = storage.ensure_thumbnail(image_id, src, force=force)
    except Exception as exc:  # noqa: BLE001
        logger.warning("缩略图生成失败 image_id=%s: %s", image_id, exc)
        raise HTTPException(status_code=500, detail=f"缩略图生成失败: {exc}") from exc

    if not img.get("thumb_path"):
        repo.set_image_thumbnail(image_id, str(thumb))

    return _served_image(request, thumb, "image/webp", _THUMB_CACHE,
                         label="缩略图")


class ThumbnailBatchIn(BaseModel):
    only_missing: bool = True
    limit: int = 500


@router.post("/projects/{project_id}/thumbnails")
def build_thumbnails(project_id: str, body: ThumbnailBatchIn | None = None) -> dict:
    """批量预生成缩略图。

    10 万张图的网格滚动依赖缩略图，首屏按需生成会有明显卡顿，
    所以在任务跑完后批量补一次。
    """
    body = body or ThumbnailBatchIn()
    rows = repo.list_images(project_id, limit=body.limit)
    made = failed = skipped = 0
    for r in rows:
        if body.only_missing and r.get("thumb_path") and Path(r["thumb_path"]).exists():
            skipped += 1
            continue
        src = Path(r["abs_path"])
        if not src.exists():
            failed += 1
            continue
        try:
            p = storage.ensure_thumbnail(r["id"], src)
            repo.set_image_thumbnail(r["id"], str(p))
            made += 1
        except Exception as exc:  # noqa: BLE001
            logger.debug("缩略图失败 image_id=%s: %s", r["id"], exc)
            failed += 1
    return {"made": made, "failed": failed, "skipped": skipped, "scanned": len(rows)}


class SheetIn(BaseModel):
    image_ids: list[int] = []
    tile: int = 320
    cols: int = 4
    title: str = ""


@router.post("/projects/{project_id}/contact_sheet")
def contact_sheet(project_id: str, body: SheetIn) -> dict:
    """生成「原图 + 检测框」拼图。

    这是**给人看的**：DeepSeek 没有视觉能力，判断提示词是否框对了目标这件事
    必须由人扫一眼拼图来完成。所以它出现在计划确认卡片里，是必经的一环。
    """
    from annotate_ag.utils.imageio import make_contact_sheet
    from annotate_ag.services import storage as st

    if not body.image_ids:
        raise HTTPException(status_code=400, detail="需要提供 image_ids")

    rows = repo.list_images(project_id, ids=body.image_ids[:64], limit=64)
    rows_by_id = {r["id"]: r for r in rows}
    anns = repo.list_annotations_for_images(list(rows_by_id.keys()))

    items = []
    for iid in body.image_ids[:64]:
        r = rows_by_id.get(iid)
        if r is None:
            continue
        dets = [
            {"bbox": [a["bbox_x1"], a["bbox_y1"], a["bbox_x2"], a["bbox_y2"]],
             "score": a["score"], "label": "", "mask": None}
            for a in anns.get(iid, [])
        ]
        items.append((r["abs_path"], dets or None))

    if not items:
        raise HTTPException(status_code=404, detail="没有可用的图片")

    name = f"{project_id}_{abs(hash(tuple(body.image_ids[:64])))}.jpg"
    out = st.sheet_path(name)
    make_contact_sheet(items, out, tile=body.tile, cols=body.cols, title=body.title)
    return {"path": str(out), "url": f"/api/sheets/{name}", "count": len(items)}


@router.get("/sheets/{name}")
def get_sheet(name: str):
    """拼图文件。name 由服务端生成，这里仍做一次路径校验防目录穿越。"""
    if "/" in name or ".." in name:
        raise HTTPException(status_code=400, detail="非法的文件名")
    from ..config import get_config

    path = get_config().subdir("sheets") / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="拼图不存在")
    return FileResponse(path, media_type="image/jpeg")
