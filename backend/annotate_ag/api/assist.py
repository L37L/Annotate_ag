"""交互式辅助标注：把画布上的点/框提示转发给 GPU worker 的 /refine。

为什么放在 API 而不是前端直连 worker：
  - 前端只需要知道 image_id，不必接触服务器文件路径；
  - worker 的 mask 需要写入项目目录，索引基准由 API 掌握；
  - API 重启/worker 换卡对前端透明。
"""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..config import get_config
from ..services import repository as repo

logger = logging.getLogger(__name__)
router = APIRouter()

#: 交互式分割通常只需要几条结果；模型偶尔会因为文本提示返回大量实例，
#: 截断可以避免一次点击把整个标注栏塞满。
_MAX_DETECTIONS = 64


class RefineIn(BaseModel):
    """点/框提示。坐标是原图像素（EXIF 转正后）。"""

    #: [x, y, label]，label=1 正样本，0 负样本
    points: list[tuple[float, float, int]] = Field(default_factory=list)
    #: [x1, y1, x2, y2, positive]
    boxes: list[tuple[float, float, float, float, bool]] = Field(default_factory=list)
    text: str = ""
    confidence: float = Field(0.3, ge=0.01, le=1.0)
    label: str = ""
    #: 精确模式会让 worker 用更少的平滑、更多多边形点
    precise: bool = False
    return_masks: bool = True
    #: 交互提示通常只要最可信的一个；点/框提示时透传给 worker
    max_results: int = 1


@router.post("/images/{image_id}/refine")
def refine(image_id: int, body: RefineIn) -> dict:
    """用点/框提示重新分割这张图。

    返回的 `detections[].mask_index` 已经是在该图 mask 文件里的**绝对下标**，
    前端可以把它直接放进 EditAnnotation；`masks` + `mask_index_base` 用于预览。
    """
    img = repo.get_image(image_id)
    if img is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    path = Path(img["abs_path"])
    if not path.exists():
        raise HTTPException(status_code=410, detail=f"原图已不存在：{path}")
    if not body.points and not body.boxes and not body.text.strip():
        raise HTTPException(status_code=400, detail="至少要给出一个提示（点/框/文本）")

    worker_base = str(
        get_config().get("worker.internal_base", "http://127.0.0.1:9101")
    ).rstrip("/")
    payload = {
        "image_path": str(path),
        "points": body.points,
        "boxes": body.boxes,
        "text": body.text,
        "confidence": body.confidence,
        "label": body.label,
        "return_masks": bool(body.return_masks),
        "smooth_level": "low" if body.precise else "medium",
        "max_points": 400 if body.precise else 200,
        "max_results": body.max_results,
    }

    try:
        with httpx.Client(timeout=300.0) as cli:
            resp = cli.post(f"{worker_base}/refine", json=payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"无法连接 GPU worker（{worker_base}）：{exc}",
        ) from exc

    if resp.status_code >= 400:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except Exception:  # noqa: BLE001
            pass
        raise HTTPException(status_code=resp.status_code, detail=str(detail))

    data = resp.json()
    detections = list(data.get("detections") or [])[:_MAX_DETECTIONS]
    masks = list(data.get("masks") or []) if body.return_masks else []

    # mask 落盘：即使这次不采用也没关系，下一次保存整图标注时
    # repo.replace_annotations 会做一次 mask 压缩，把未引用的丢掉。
    base = 0
    if masks:
        # 读-改-写必须原子：同一张图可能同时有人工保存或任务结果回传
        with repo.locked_masks(img["project_id"], image_id):
            existing = repo.read_masks(img["project_id"], image_id)
            base = len(existing)
            repo.write_masks(img["project_id"], image_id, [*existing, *masks])

    for det in detections:
        mi = int(det.get("mask_index", -1))
        det["mask_index"] = (base + mi) if (mi >= 0 and mi < len(masks)) else -1

    return {
        "image_id": image_id,
        "width": data.get("width", img.get("width")),
        "height": data.get("height", img.get("height")),
        "count": len(detections),
        "detections": detections,
        "masks": masks,
        "mask_index_base": base,
    }
