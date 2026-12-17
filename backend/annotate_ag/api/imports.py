"""数据集已有标签导入 API（COCO / YOLO）。"""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..services import dataset_import
from ..services import import_store
from ..services import label_import
from ..services import repository as repo
from ..services.storage import PathNotAllowed, PathNotFound

logger = logging.getLogger(__name__)
router = APIRouter()


class PreviewIn(BaseModel):
    path: str = Field(description="服务器上的 COCO JSON 或数据集目录")
    format: Literal["auto", "coco", "yolo", "yolo-detect", "yolo-segment"] = "auto"
    classes_path: str | None = Field(
        default=None,
        description="可选：YOLO 的类别文件（classes.txt / *.names / data.yaml）",
    )


class ImportIn(PreviewIn):
    class_map: dict[str, Any] = Field(
        default_factory=dict,
        description='外部类别 -> {"class_id":N} | {"new":{...}} | {"skip":true}',
    )
    source_names: dict[str, str] = Field(
        default_factory=dict,
        description="外部类别 key -> 用户确认的源类别名（用于 class.txt 与 ID 对不上时）",
    )
    replace_existing: bool = True
    name: str = ""


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, PathNotAllowed):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, PathNotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, label_import.ImportConflict):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, label_import.ImportLimitError):
        return HTTPException(status_code=413, detail=str(exc))
    if isinstance(exc, label_import.ImportDataError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"导入失败：{exc}")


@router.post("/projects/{project_id}/imports/preview")
def preview_import(project_id: str, body: PreviewIn) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        return label_import.preview(
            project_id, body.path, body.format, classes_path=body.classes_path,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("导入预览失败: %s", exc)
        raise _http_error(exc) from exc


@router.post("/projects/{project_id}/imports")
def run_import(project_id: str, body: ImportIn) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        result = label_import.run_import(
            project_id, body.path, fmt=body.format,
            class_map=body.class_map,
            replace_existing=bool(body.replace_existing),
            name=body.name,
            classes_path=body.classes_path,
            source_names=body.source_names,
        )
        try:
            from ..services import model_router

            model_router.maybe_enqueue_on_labels(project_id)
        except Exception:  # noqa: BLE001
            pass
        try:
            from ..services import model_training

            model_training.maybe_enqueue_on_labels(project_id)
        except Exception:  # noqa: BLE001
            pass
        return result
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("导入失败: %s", exc)
        raise _http_error(exc) from exc


@router.get("/projects/{project_id}/imports")
def list_imports(project_id: str) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    items = import_store.list_imports(project_id)
    for item in items:
        item["annotation_count"] = import_store.count_import_annotations(item["id"])
        item["image_count"] = len(import_store.list_import_image_ids(item["id"]))
    return {"imports": items}


@router.delete("/projects/{project_id}/imports/{import_id}")
def delete_import(project_id: str, import_id: str) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        return label_import.delete_import(project_id, import_id)
    except Exception as exc:  # noqa: BLE001
        raise _http_error(exc) from exc


# --------------------------------------------------------------------------- #
# 统一「导入数据」：新图索引 + 标注导入一次完成
# --------------------------------------------------------------------------- #

@router.post("/projects/{project_id}/dataset-import/preview")
def preview_dataset_import(project_id: str, body: PreviewIn) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        return dataset_import.preview(
            project_id, body.path, body.format, classes_path=body.classes_path,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("统一导入预览失败: %s", exc)
        raise _http_error(exc) from exc


@router.post("/projects/{project_id}/dataset-import/run")
def run_dataset_import(project_id: str, body: ImportIn) -> dict:
    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        result = dataset_import.run(
            project_id, body.path, fmt=body.format,
            class_map=body.class_map,
            replace_existing=bool(body.replace_existing),
            name=body.name,
            classes_path=body.classes_path,
            source_names=body.source_names,
        )
        if result.get("import"):
            try:
                from ..services import model_router

                model_router.maybe_enqueue_on_labels(project_id)
            except Exception:  # noqa: BLE001
                pass
            try:
                from ..services import model_training

                model_training.maybe_enqueue_on_labels(project_id)
            except Exception:  # noqa: BLE001
                pass
        return result
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("统一导入失败: %s", exc)
        raise _http_error(exc) from exc
