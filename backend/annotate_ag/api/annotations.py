"""标注的读取与保存。"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..services import repository as repo
from .http import gzip_json_response

logger = logging.getLogger(__name__)
router = APIRouter()


class AnnotationIn(BaseModel):
    """单条标注的写入格式。坐标一律是**原图像素**（EXIF 转正后）。"""

    class_id: int
    bbox: list[float]                      # x1, y1, x2, y2
    polygon: list[list[float]] = Field(default_factory=list)
    mask_index: int = -1
    area: float = 0.0
    score: float = 0.0
    clip_score: float = 0.0
    source: str = "manual"
    model: str = ""
    prompt: str = ""
    import_id: str | None = None
    external_id: str | None = None
    external_class: str | None = None


class ReplaceIn(BaseModel):
    """整图替换。

    前端的保存语义是「这张图的标注现在长这样」。整图替换比逐条 diff 简单可靠，
    也天然避开了逐条版本冲突；代价是每次保存会软删除旧标注再插入新的，
    对单张图的标注量（几十条）来说开销可忽略。
    """

    annotations: list[AnnotationIn]
    # 可选：整图内容指纹（打开图片时拿到，保存时带回）。
    # 比 expected_version 可靠——任务写入/人工修改都会改变指纹。
    expected_fingerprint: str | None = None
    expected_version: int | None = None    # 兼容旧客户端
    # 阶段 0：可选人工原因（前端暂不强制/不展示，供未来原因标签和数据分析）
    reason_code: str = ""
    note: str = ""


class PatchIn(BaseModel):
    class_id: int | None = None
    bbox: list[float] | None = None
    polygon: list[list[float]] | None = None
    score: float | None = None
    expected_version: int | None = None
    reason_code: str = ""
    note: str = ""


@router.get("/images/{image_id}/annotations")
def get_annotations(image_id: int, request: Request, masks: bool = True):
    """取一张图的所有标注。

    默认同时把 mask 的 RLE 一并返回（兼容旧客户端）；前端工作台会传
    ``masks=0`` 先拿轻量元数据立即画框/轮廓，再单独请求被引用的 mask。
    未压缩 RLE 解码只要几十行 JS；RLE JSON 体积较大但重复模式多，按
    Accept-Encoding 做 gzip。
    """
    img = repo.get_image(image_id)
    if img is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    anns = repo.list_annotations(image_id)
    mask_list = repo.read_masks(img["project_id"], image_id) if masks else []

    # 附上类别名，前端画布就不必再查一次类别表
    classes = {c["id"]: c for c in repo.list_classes(img["project_id"])}
    for a in anns:
        c = classes.get(a["class_id"])
        a["class_name"] = c["name"] if c else "?"
        a["color"] = c["color"] if c else "#888888"

    return gzip_json_response(request, {
        "image": img,
        "annotations": anns,
        "masks": mask_list,
        "classes": list(classes.values()),
        # 保存时带回，用于检测「打开之后被任务/其他操作改过」
        "fingerprint": repo.annotations_fingerprint(image_id, anns),
    })


@router.get("/images/{image_id}/masks")
def get_masks(image_id: int, request: Request):
    """只返回被当前未删除标注引用的 mask。

    响应里的 key 是 mask 文件中的**绝对下标**（字符串），与 annotation.mask_index
    保持一致，前端转成稀疏数组后直接按原下标查；磁盘 mask 文件不变，保存时仍由
    ``replace_annotations`` 统一压缩/重映射。未被引用的孤儿 mask 不传给前端。
    """
    img = repo.get_image(image_id)
    if img is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    anns = repo.list_annotations(image_id)
    referenced = sorted({
        int(a["mask_index"])
        for a in anns
        if int(a.get("mask_index", -1)) >= 0
    })
    all_masks = repo.read_masks(img["project_id"], image_id) if referenced else []
    masks = {
        str(idx): all_masks[idx]
        for idx in referenced
        if 0 <= idx < len(all_masks)
    }
    return gzip_json_response(request, {
        "masks": masks,
        "fingerprint": repo.annotations_fingerprint(image_id, anns),
    })


@router.put("/images/{image_id}/annotations")
def replace_annotations(image_id: int, body: ReplaceIn) -> dict:
    """整图替换标注。"""
    img = repo.get_image(image_id)
    if img is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    # 与 adopt/worker 回写互斥：否则「指纹检查 → 整图重写」之间插入的
    # 采用标注可能被这次保存顺手软删。
    with repo.locked_image(img["project_id"], image_id):
        # 内容指纹优先；expected_version 保留给旧客户端
        current_fp = repo.annotations_fingerprint(image_id)
        if body.expected_fingerprint is not None and body.expected_fingerprint != current_fp:
            raise HTTPException(
                status_code=409,
                detail="标注已被其他操作修改（任务/Agent/另一个窗口）。"
                       "请重新加载本图后再保存，避免覆盖新结果。",
            )
        if body.expected_version is not None:
            current = repo.list_annotations(image_id)
            current_max = max((a["version"] for a in current), default=0)
            if current_max != body.expected_version:
                raise HTTPException(
                    status_code=409,
                    detail=f"标注已被其他操作修改（期望版本 {body.expected_version}，"
                           f"当前 {current_max}）。请重新加载后再保存。",
                )

        valid_classes = {c["id"] for c in repo.list_classes(img["project_id"])}
        items = []
        for a in body.annotations:
            if a.class_id not in valid_classes:
                raise HTTPException(
                    status_code=400,
                    detail=f"标注引用了不属于本项目的类别 id={a.class_id}",
                )
            if len(a.bbox) < 4:
                raise HTTPException(status_code=400, detail="bbox 需要 4 个数值")
            items.append({
                "class_id": a.class_id, "bbox": a.bbox, "polygon": a.polygon,
                "mask_index": a.mask_index, "area": a.area, "score": a.score,
                "clip_score": a.clip_score, "source": a.source,
                "model": a.model, "prompt": a.prompt,
                "import_id": a.import_id, "external_id": a.external_id,
                "external_class": a.external_class,
            })

        # 内容完全没变：不软删重建、不重写 mask、不清复核队列
        if repo.annotations_equal(image_id, items):
            return {
                "ok": True, "count": len(items), "unchanged": True,
                "fingerprint": current_fp,
            }

        n = repo.replace_annotations(
            image_id, items,
            revision_meta={
                "operation": "manual_save",
                "actor": "api",
                "reason_code": body.reason_code,
                "note": body.note,
            },
        )

        # 只有真的改动了标注，才把这张图的待复核项标为已修正
        repo.resolve_pending_reviews(image_id)
        try:
            from ..services import model_router

            model_router.maybe_enqueue_on_labels(img["project_id"])
        except Exception:  # noqa: BLE001 - 不阻塞标注保存
            pass
        try:
            from ..services import model_training

            model_training.maybe_enqueue_on_labels(img["project_id"])
        except Exception:  # noqa: BLE001
            pass

        return {
            "ok": True, "count": n, "unchanged": False,
            "fingerprint": repo.annotations_fingerprint(image_id),
        }


@router.patch("/annotations/{annotation_id}")
def patch_annotation(annotation_id: int, body: PatchIn) -> dict:
    """单条更新（带乐观锁）。画布上拖动/改类别走这个接口，报文更小。"""
    fields: dict = {}
    if body.class_id is not None:
        fields["class_id"] = body.class_id
    if body.bbox is not None:
        if len(body.bbox) < 4:
            raise HTTPException(status_code=400, detail="bbox 需要 4 个数值")
        x1, y1, x2, y2 = body.bbox[:4]
        fields.update({"bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2})
    if body.polygon is not None:
        fields["polygon"] = body.polygon
    if body.score is not None:
        fields["score"] = body.score
    fields["source"] = "manual"

    ok, reason = repo.update_annotation(
        annotation_id, expected_version=body.expected_version,
        revision_meta={
            "operation": "patch", "actor": "api",
            "reason_code": body.reason_code, "note": body.note,
        },
        **fields,
    )
    if not ok:
        status = 409 if "版本冲突" in reason else 404
        raise HTTPException(status_code=status, detail=reason)
    return {"ok": True}


@router.delete("/annotations/{annotation_id}")
def delete_annotation(annotation_id: int, reason_code: str = "", note: str = "") -> dict:
    """软删除（可撤销）。"""
    if not repo.soft_delete_annotation(
        annotation_id,
        revision_meta={
            "operation": "delete", "actor": "api",
            "reason_code": reason_code, "note": note,
        },
    ):
        raise HTTPException(status_code=404, detail="标注不存在")
    return {"ok": True}


@router.post("/annotations/{annotation_id}/restore")
def restore_annotation(annotation_id: int, reason_code: str = "", note: str = "") -> dict:
    if not repo.restore_annotation(
        annotation_id,
        revision_meta={
            "operation": "restore", "actor": "api",
            "reason_code": reason_code, "note": note,
        },
    ):
        raise HTTPException(status_code=404, detail="标注不存在")
    return {"ok": True}


@router.get("/images/{image_id}/annotations/deleted")
def list_deleted(image_id: int) -> dict:
    """取回软删除的标注——撤销栈用。"""
    return {"annotations": repo.list_annotations(image_id, include_deleted=True)}
