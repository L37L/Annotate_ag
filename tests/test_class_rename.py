"""类别改名：项目内同步、在跑任务 spec、旧名兼容、导出名覆盖。"""

from __future__ import annotations

import json

import pytest

from annotate_ag.api import exports as exports_api
from annotate_ag.api import projects as projects_api
from annotate_ag.services import repository as repo
from annotate_ag.services.exporters import ExportOptions, export_dataset
from annotate_ag.services.exporters.split import SplitOptions


def _class_id(project_id: str, name: str) -> int:
    if name not in {c["name"] for c in repo.list_classes(project_id)}:
        repo.find_or_create_class(project_id, name)
    return int(next(c["id"] for c in repo.list_classes(project_id) if c["name"] == name))


def test_update_class_renames_and_keeps_old_name_as_synonym(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    cid = _class_id(project_id, "car")

    row = repo.update_class(cid, name="车辆", name_en="vehicle")

    assert row["name"] == "车辆" and row["name_en"] == "vehicle"
    assert "car" in row["synonyms_json"]
    # worker 若仍用旧名回传，必须映射到同一行，不能新建重复类别
    again = repo.find_or_create_class(project_id, "car")
    assert int(again["id"]) == cid


def test_update_class_rejects_duplicate_name(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    cid = _class_id(project_id, "car")
    _class_id(project_id, "person")
    with pytest.raises(ValueError, match="已经有类别"):
        repo.update_class(cid, name="person")


def test_rename_syncs_open_task_specs(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    cid = _class_id(project_id, "car")
    spec = {
        "intent": "annotate",
        "project_id": project_id,
        "classes": [{"name": "car", "name_en": "car"}],
        "method": {"prompt": "car", "confidence": 0.35},
    }
    task = repo.create_task(project_id, spec, image_ids=[tmp_project_db["image_ids"][0]])

    repo.update_class(cid, name="车辆")

    updated = repo.get_task(task["id"])
    saved = updated["spec_json"]
    if isinstance(saved, str):
        saved = json.loads(saved)
    assert saved["classes"][0]["name"] == "车辆"


def test_patch_class_endpoint_scope_and_success(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    cid = _class_id(project_id, "car")
    other = repo.create_project("另一个项目", str(tmp_project_db["images_dir"]))

    # 跨项目访问必须 404
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        projects_api.patch_class(
            other["id"], cid, projects_api.ClassPatch(name="x"),
        )
    assert exc.value.status_code == 404

    out = projects_api.patch_class(
        project_id, cid, projects_api.ClassPatch(name="车辆", name_en="vehicle"),
    )
    assert out["class"]["name"] == "车辆"


def test_export_class_names_override_preview_and_files(tmp_project_db, tmp_path):
    project_id = tmp_project_db["project"]["id"]
    cid = _class_id(project_id, "car")
    repo.add_annotation(
        image_id=tmp_project_db["image_ids"][0], class_id=cid,
        bbox=[10, 10, 60, 60], score=0.9, source="manual",
    )

    body = exports_api.ExportIn(class_names={cid: "vehicle"})
    preview = exports_api.preview_export(project_id, body)
    names = {n for counter in preview["class_distribution"].values() for n in counter}
    assert "vehicle" in names and "car" not in names

    images, classes = exports_api._build_snapshot(
        project_id, class_names={cid: "vehicle"},
    )
    out_dir = tmp_path / "export"
    export_dataset(
        out_dir=out_dir, classes=classes, images=images,
        options=ExportOptions(
            fmt="yolo-detect", split=SplitOptions(mode="none"), image_mode="none",
        ),
    )
    assert (out_dir / "classes.txt").read_text(encoding="utf-8").splitlines() == ["vehicle"]
