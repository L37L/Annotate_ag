"""模型记忆阶段 1：模型列表、手动绑定与回滚（仅后端接口，无 UI）。"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..db import rows_to_dicts, query_all
from ..services import model_registry as mr
from ..services import model_router as router_mod

router = APIRouter()


class BindIn(BaseModel):
    model_id: str
    class_name: str = "*"
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    reason: str = ""


class RollbackIn(BaseModel):
    class_name: str = "*"
    reason: str = ""


@router.get("/models")
def list_models() -> dict[str, Any]:
    mr.ensure_base()
    return {
        "enabled": mr.model_memory_enabled(),
        "registry_root": str(mr.registry_root_from_config()),
        "base_model_id": mr.BASE_MODEL_ID,
        "models": mr.list_artifacts(),
    }


@router.get("/models/history")
def model_history(project_id: str | None = None, limit: int = 100) -> dict[str, Any]:
    return {"history": mr.history(project_id, limit=limit)}


@router.get("/projects/{project_id}/model-bindings")
def project_bindings(project_id: str) -> dict[str, Any]:
    return {
        "project_id": project_id,
        "base_model_id": mr.BASE_MODEL_ID,
        "bindings": mr.list_bindings(project_id),
    }


@router.post("/projects/{project_id}/model-binding")
def set_binding(project_id: str, body: BindIn) -> dict[str, Any]:
    try:
        binding = mr.bind_model(
            project_id, body.model_id, class_name=body.class_name,
            threshold=body.threshold, source="manual", reason=body.reason,
        )
    except mr.ModelRegistryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"binding": binding}


@router.post("/projects/{project_id}/model-rollback")
def rollback(project_id: str, body: RollbackIn) -> dict[str, Any]:
    try:
        binding = mr.rollback_binding(
            project_id, body.class_name, reason=body.reason,
        )
    except mr.ModelRegistryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"binding": binding}


class RunIn(BaseModel):
    trigger: str = "manual"


@router.post("/projects/{project_id}/routing-runs")
def create_routing_run(project_id: str, body: RunIn | None = None) -> dict[str, Any]:
    try:
        run = router_mod.create_run(project_id, (body.trigger if body else "manual"))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    router_mod._ensure_thread()
    router_mod._WAKE.set()
    return {"run": run}


@router.get("/projects/{project_id}/routing-runs")
def list_routing_runs(project_id: str, limit: int = 20) -> dict[str, Any]:
    return {"runs": router_mod.list_runs(project_id, limit=limit)}


@router.get("/routing-runs/{run_id}")
def get_routing_run(run_id: int) -> dict[str, Any]:
    run = router_mod.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="路由记录不存在")
    return {"run": run}


@router.get("/projects/{project_id}/model-recommendation")
def project_model_recommendation(project_id: str) -> dict[str, Any]:
    run = router_mod.latest_recommendation(project_id)
    if run is None:
        raise HTTPException(status_code=404, detail="还没有完成的路由记录")
    return {
        "shadow": True,
        "binding_changed": False,
        "run_id": run["id"],
        "recommended_model_id": run["result_json"].get("recommended_model_id"),
        "recommended_decision": run["result_json"].get("recommended_decision"),
        "candidates": run["candidates"],
        "result": run["result_json"],
    }


class AutoRouteIn(BaseModel):
    enabled: bool


class ModelAutomationIn(BaseModel):
    enabled: bool


@router.get("/model-memory/auto-route")
def get_global_auto_route() -> dict[str, Any]:
    return {"enabled": router_mod.global_auto_route_enabled()}


@router.put("/model-memory/auto-route")
def set_global_auto_route(body: AutoRouteIn) -> dict[str, Any]:
    router_mod.set_setting("auto_route", bool(body.enabled))
    return {"enabled": bool(body.enabled)}


@router.get("/projects/{project_id}/model-automation")
def get_project_automation(project_id: str) -> dict[str, Any]:
    return {"project_id": project_id,
            "enabled": router_mod.project_auto_route_enabled(project_id),
            "global_enabled": router_mod.global_auto_route_enabled()}


@router.put("/projects/{project_id}/model-automation")
def set_project_automation(project_id: str, body: ModelAutomationIn) -> dict[str, Any]:
    try:
        enabled = router_mod.set_project_auto_route(project_id, bool(body.enabled))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"project_id": project_id, "enabled": enabled}


@router.get("/projects/{project_id}/model-state")
def project_model_state(project_id: str) -> dict[str, Any]:
    from ..services import repository as repo

    bindings = mr.list_bindings(project_id)
    classes = repo.list_classes(project_id)
    primary = classes[0]["name"] if classes else "*"
    current = next((b for b in bindings if b["class_name"] == primary), None)
    if current is None:
        current = next((b for b in bindings if b["class_name"] == "*"), None)
    if current is None and bindings:
        current = bindings[0]
    last = router_mod.latest_recommendation(project_id)
    return {
        "project_id": project_id,
        "current": current,
        "bindings": bindings,
        "auto_route": {
            "global_enabled": router_mod.global_auto_route_enabled(),
            "project_enabled": router_mod.project_auto_route_enabled(project_id),
        },
        "latest_run": last,
    }
