"""模型记忆阶段 1：模型列表、手动绑定与回滚（仅后端接口，无 UI）。"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..db import query_all, query_one, rows_to_dicts
from ..services import model_registry as mr
from ..services import model_router as router_mod
from ..services import model_training as training_mod

router = APIRouter()


SOURCE_LABELS = {
    "provisional": "项目默认（基座）",
    "manual": "手动选择",
    "rollback": "手动回滚",
    "agent": "Agent 选择",
    "agent_rollback": "Agent 回滚",
    "auto": "自动闸门",
    "retract": "共享撤回回退",
}


def _project_media_type(project_id: str) -> str:
    row = query_one("SELECT media_type FROM project WHERE id=?", (project_id,))
    if row is None:
        return "image"
    return str(row["media_type"] or "image")


def _media_unit(media_type: str) -> str:
    return "帧" if str(media_type or "image") == "video" else "张"


def _source_label(source: str) -> str:
    return SOURCE_LABELS.get(str(source or ""), str(source or "未知"))


def _reason_label(binding: dict[str, Any]) -> str:
    source = str(binding.get("source") or "")
    raw = str(binding.get("reason") or "")
    if source == "auto":
        if "auto training gate" in raw:
            return "自动训练闸门通过"
        if "auto probe gate" in raw:
            return "自动路由 probe 闸门通过"
        if "deterministic fallback" in raw:
            return "自动回退基座（模型不可用或明确有害）"
        return "自动闸门通过"
    if source == "provisional":
        return "项目默认（基座）"
    if source == "manual":
        return "手动选择"
    if source == "rollback":
        return "手动回滚"
    if source == "agent":
        return "Agent 选择"
    if source == "agent_rollback":
        return "Agent 回滚"
    if source == "retract":
        return "共享模型撤回，自动回退基座"
    return raw or "—"


def _artifact_label(art: dict[str, Any]) -> str:
    if art.get("model_id") == mr.BASE_MODEL_ID:
        return "SAM3 基座模型"
    src = art.get("source_json") or {}
    classes = art.get("classes_json") or []
    if art.get("scope") == "shared":
        return f"共享模型（{len(classes)} 类）"
    if src.get("data_fingerprint"):
        return f"项目多类模型（{len(classes)} 类）"
    return f"模型 {art.get('model_id')}"


def _artifact_provenance(project_id: str, model_id: str,
                         artifacts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if model_id == mr.BASE_MODEL_ID:
        return {
            "model_id": mr.BASE_MODEL_ID,
            "kind": "base",
            "label": "SAM3 基座模型",
            "description": "SAM3 基座预训练模型，未使用本项目数据微调",
            "classes": [], "scope": "base", "status": "base",
            "media_type": "",
            "prompt_map": {}, "counts": {}, "positive_counts": {},
            "class_counts": {}, "data_fingerprint": "", "created_at": None,
            "gate": {},
        }
    arts = artifacts if artifacts is not None else mr.list_artifacts()
    art = next((a for a in arts if a.get("model_id") == model_id), None)
    if art is None:
        return {
            "model_id": model_id, "kind": "missing", "label": model_id,
            "description": "模型不在注册表中", "classes": [], "scope": "",
            "status": "missing", "media_type": "",
            "prompt_map": {}, "counts": {},
            "positive_counts": {}, "class_counts": {}, "data_fingerprint": "",
            "created_at": None, "gate": {},
        }
    scope = str(art.get("scope") or "project")
    src = art.get("source_json") or {}
    if scope == "shared" and str(src.get("project_id") or "") != project_id:
        kind = "shared"
        src_public = {
            "class_name": src.get("class_name"),
            "data_fingerprint": src.get("data_fingerprint"),
            "prompt": src.get("prompt"),
            "counts": src.get("counts"),
            "media_type": src.get("media_type") or "image",
        }
    else:
        src_public = src
        if src.get("data_fingerprint"):
            kind = "project_train"
        elif scope == "shared":
            kind = "shared"
        else:
            kind = "manual"
    media_type = str(src_public.get("media_type") or "image")
    unit = _media_unit(media_type)
    classes = list(art.get("classes_json") or [])
    metrics = art.get("metrics_json") or {}
    gate = metrics.get("gate") or {}
    gate_view = {
        "passed_classes": gate.get("passed_classes") or [],
        "macro_ap50": gate.get("macro_ap50"),
        "macro_delta_ap50": gate.get("macro_delta_ap50"),
        "classes": {
            k: {
                "decision": v.get("decision"),
                "threshold": v.get("threshold"),
                "delta_ap50": v.get("delta_ap50"),
                "delta_f1": v.get("delta_f1"),
            }
            for k, v in (gate.get("classes") or {}).items()
        },
    }
    counts = src_public.get("counts") or metrics.get("train") or {}
    positive_counts = src_public.get("positive_counts") or {}
    class_counts = src_public.get("class_counts") or metrics.get("class_counts") or {}
    fp = str(src_public.get("data_fingerprint") or "")
    if kind == "project_train":
        desc = (f"本项目{'视频' if media_type == 'video' else ''}训练 · "
                f"覆盖类别 {'、'.join(classes) or '—'} · "
                f"训练/验证/gate {unit} {counts.get('train', 0)}/{counts.get('val', 0)}/"
                f"{counts.get('gate', 0)} · 数据指纹 {fp[:8]}")
    elif kind == "shared":
        desc = (f"共享模型（{'视频' if media_type == 'video' else '图片'}） · "
                f"覆盖类别 {'、'.join(classes) or '—'} · "
                f"数据指纹 {fp[:8] or '—'}")
    else:
        desc = f"手动导入模型 · 覆盖类别 {'、'.join(classes) or '—'}"
    return {
        "model_id": model_id,
        "kind": kind,
        "label": _artifact_label(art),
        "description": desc,
        "classes": classes,
        "scope": scope,
        "status": art.get("status"),
        "media_type": media_type,
        "prompt_map": art.get("prompt_map_json") or {},
        "counts": counts,
        "positive_counts": positive_counts,
        "class_counts": class_counts,
        "data_fingerprint": fp,
        "created_at": art.get("created_at"),
        "metrics": metrics,
        "gate": gate_view,
    }


def _model_options(project_id: str, project_classes: list[str],
                   artifacts: list[dict[str, Any]],
                   media_type: str | None = None) -> list[dict[str, Any]]:
    project_media = str(media_type or _project_media_type(project_id) or "image")
    options: list[dict[str, Any]] = [{
        "model_id": mr.BASE_MODEL_ID,
        "label": "SAM3 基座模型",
        "description": "SAM3 基座预训练模型，未使用本项目数据微调",
        "kind": "base",
        "status": "base",
        "scope": "base",
        "media_type": "",
        "classes": [],
        "bindable_classes": list(project_classes),
        "disabled": False,
        "disabled_reason": "",
        "provenance": _artifact_provenance(project_id, mr.BASE_MODEL_ID, artifacts),
    }]
    lower_project = {c.lower(): c for c in project_classes}
    for art in artifacts:
        mid = art["model_id"]
        if mid == mr.BASE_MODEL_ID or art.get("status") == "retired":
            continue
        src = art.get("source_json") or {}
        art_media = str(src.get("media_type") or "image")
        owner = str(src.get("project_id") or "")
        is_shared_cross = art.get("scope") == "shared" and owner and owner != project_id
        model_classes = {str(c).lower() for c in (art.get("classes_json") or [])}
        overlap = {"overlap": False}
        if is_shared_cross:
            try:
                overlap = mr.shared_overlap(mid, project_id)
            except Exception:  # noqa: BLE001
                overlap = {"overlap": False}
        covered = [orig for low, orig in lower_project.items() if low in model_classes]
        bindable = list(covered)
        disabled_reason = ""
        if art_media != project_media:
            disabled_reason = (
                f"模型训练于{'视频' if art_media == 'video' else '图片'}项目，"
                f"不能用于当前{'视频' if project_media == 'video' else '图片'}项目"
            )
            bindable = []
        elif overlap.get("overlap"):
            disabled_reason = (f"与来源项目数据重叠（sha {overlap.get('sha_overlap', 0)}/"
                               f"group {overlap.get('group_overlap', 0)}），不可使用")
            bindable = []
        elif is_shared_cross:
            passed_rows = query_all(
                "SELECT DISTINCT class_name FROM model_eval_run WHERE model_id=? "
                "AND project_id=? AND passed=1", (mid, project_id))
            passed = {str(r["class_name"]) for r in passed_rows}
            bindable = [c for c in covered if c in passed]
            if not bindable:
                disabled_reason = "共享模型需先在目标项目通过 probe 闸门"
        elif not covered:
            disabled_reason = "模型不覆盖本项目任何类别"
        prov = _artifact_provenance(project_id, mid, artifacts)
        options.append({
            "model_id": mid,
            "label": _artifact_label(art),
            "description": prov["description"],
            "kind": prov["kind"],
            "status": art.get("status"),
            "scope": art.get("scope"),
            "media_type": art_media,
            "classes": list(art.get("classes_json") or []),
            "bindable_classes": bindable,
            "disabled": bool(disabled_reason),
            "disabled_reason": disabled_reason,
            "provenance": prov,
        })
    return options


def _select_model(project_id: str, model_id: str, reason: str = "",
                  source: str = "manual") -> dict[str, Any]:
    """项目级手动选择：基座=所有类别回基座；delta=其覆盖且可用的类别绑定该模型。"""
    from ..services import repository as repo

    classes = [c["name"] for c in repo.list_classes(project_id)]
    artifacts = mr.list_artifacts()
    options = _model_options(project_id, classes, artifacts)
    opt = next((o for o in options if o["model_id"] == model_id), None)
    if opt is None:
        raise mr.ModelRegistryError(f"模型不存在或已退役: {model_id}")
    if opt.get("disabled") and model_id != mr.BASE_MODEL_ID:
        raise mr.ModelRegistryError(opt.get("disabled_reason") or "模型当前不可用")
    if model_id == mr.BASE_MODEL_ID:
        targets = ["*"] + classes
        binding_reason = reason or "手动回退基座"
        out = []
        for cn in targets:
            out.append(mr.bind_model(
                project_id, mr.BASE_MODEL_ID, class_name=cn,
                threshold=mr.DEFAULT_THRESHOLD, source=source,
                reason=binding_reason, fallback_model_id=mr.BASE_MODEL_ID,
            ))
        return {"model_id": mr.BASE_MODEL_ID, "bindings": out,
                "classes": targets, "changed": True}
    targets = list(opt.get("bindable_classes") or [])
    if not targets and not classes:
        targets = ["*"]
    if not targets:
        raise mr.ModelRegistryError("模型不覆盖本项目的可用类别")
    binding_reason = reason or "手动选择模型"
    out = []
    for cn in targets:
        out.append(mr.bind_model(
            project_id, model_id, class_name=cn, threshold=None,
            source=source, reason=binding_reason,
            fallback_model_id=mr.BASE_MODEL_ID,
        ))
    return {"model_id": model_id, "bindings": out,
            "classes": targets, "changed": True}


class SelectModelIn(BaseModel):
    model_id: str
    reason: str = ""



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
        "models": [
            mr.redacted_artifact(a) if a.get("scope") == "shared" else a
            for a in mr.list_artifacts()
        ],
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
        if body.class_name == "*":
            result = _select_model(project_id, mr.BASE_MODEL_ID,
                                   body.reason or "手动回退基座", source="rollback")
            return {"binding": result["bindings"][0], **result}
        binding = mr.rollback_binding(
            project_id, body.class_name, reason=body.reason,
        )
    except mr.ModelRegistryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"binding": binding}


@router.post("/projects/{project_id}/model-select")
def select_model(project_id: str, body: SelectModelIn) -> dict[str, Any]:
    try:
        return _select_model(project_id, body.model_id, body.reason)
    except mr.ModelRegistryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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


def _current_models_view(
    project_id: str,
    project_classes: list[str],
    bindings: list[dict[str, Any]],
    artifacts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """按类别汇总当前实际生效的模型与来源（类别绑定优先，否则项目默认 '*'）。"""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    by_class = {str(b.get("class_name")): b for b in bindings}
    for cls_name in (project_classes or ["*"]):
        b = by_class.get(cls_name) or by_class.get("*")
        if b is None:
            model_id, source = mr.BASE_MODEL_ID, "provisional"
            item: dict[str, Any] = {
                "model_id": model_id, "source": source,
                "reason": "default base on project creation",
                "threshold": mr.DEFAULT_THRESHOLD,
            }
        else:
            model_id = str(b.get("model_id") or mr.BASE_MODEL_ID)
            source = str(b.get("source") or "provisional")
            item = b
        key = (model_id, source)
        g = grouped.get(key)
        if g is None:
            prov = _artifact_provenance(project_id, model_id, artifacts)
            g = {
                "model_id": model_id,
                "label": prov.get("label") or model_id,
                "kind": prov.get("kind"),
                "source": source,
                "source_label": _source_label(source),
                "reason_label": _reason_label(item),
                "classes": [],
                "thresholds": [],
            }
            grouped[key] = g
        g["classes"].append(cls_name)
        g["thresholds"].append(round(float(item.get("threshold") or mr.DEFAULT_THRESHOLD), 2))
    return list(grouped.values())


@router.get("/projects/{project_id}/model-display")
def project_model_display(project_id: str) -> dict[str, Any]:
    """工作台模型栏：只返回当前标注模型与来源，避免每次轮询计算训练状态。"""
    from ..services import repository as repo

    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    classes = repo.list_classes(project_id)
    return {
        "project_id": project_id,
        "models": _current_models_view(
            project_id, [c["name"] for c in classes],
            mr.list_bindings(project_id), mr.list_artifacts(),
        ),
    }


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
    artifacts = mr.list_artifacts()
    project_classes = [c["name"] for c in classes]
    current_view = dict(current) if current else None
    if current_view is not None:
        current_view["source_label"] = _source_label(current_view.get("source"))
        current_view["reason_label"] = _reason_label(current_view)
        current_view["model"] = _artifact_provenance(
            project_id, str(current_view.get("model_id") or ""), artifacts)
    enriched_bindings = []
    for b in bindings:
        item = dict(b)
        item["source_label"] = _source_label(item.get("source"))
        item["reason_label"] = _reason_label(item)
        item["model"] = _artifact_provenance(
            project_id, str(item.get("model_id") or ""), artifacts)
        enriched_bindings.append(item)
    last = router_mod.latest_recommendation(project_id)
    return {
        "project_id": project_id,
        "current": current_view,
        "current_models": _current_models_view(
            project_id, project_classes, bindings, artifacts),
        "bindings": enriched_bindings,
        "model_options": _model_options(project_id, project_classes, artifacts),
        "auto_route": {
            "global_enabled": router_mod.global_auto_route_enabled(),
            "project_enabled": router_mod.project_auto_route_enabled(project_id),
        },
        "training": training_mod.training_state(project_id),
        "latest_run": last,
    }


# --------------------------------------------------------------------------- #
# 阶段 4：共享模型池与训练任务
# --------------------------------------------------------------------------- #

class ShareIn(BaseModel):
    reason: str = ""


class TrainingRunIn(BaseModel):
    class_name: str | None = None
    trigger: str = "manual"
    force: bool = False


class AutoTrainIn(BaseModel):
    enabled: bool


@router.get("/models/shared")
def list_shared_models() -> dict[str, Any]:
    return {"models": mr.shared_models()}


@router.post("/models/{model_id}/share")
def share_model(model_id: str, body: ShareIn | None = None) -> dict[str, Any]:
    try:
        manifest = mr.share_model(model_id, reason=(body.reason if body else ""))
    except mr.ModelRegistryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"model": manifest}


@router.post("/models/{model_id}/retract")
def retract_model(model_id: str, body: ShareIn | None = None) -> dict[str, Any]:
    try:
        result = mr.retract_model(model_id, reason=(body.reason if body else ""))
    except mr.ModelRegistryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result


class GCIn(BaseModel):
    dry_run: bool = True
    retention_days: int | None = None


@router.post("/models/gc")
def gc_models(body: GCIn | None = None) -> dict[str, Any]:
    body = body or GCIn()
    return mr.gc_models(dry_run=body.dry_run, retention_days=body.retention_days)


@router.post("/projects/{project_id}/training-runs")
def create_training_run(project_id: str, body: TrainingRunIn | None = None) -> dict[str, Any]:
    body = body or TrainingRunIn()
    try:
        result = training_mod.request_run(
            project_id, body.class_name, trigger=body.trigger, force=body.force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not result["run"] and not result["created"]:
        raise HTTPException(status_code=409, detail=result["reason"])
    return result


@router.get("/projects/{project_id}/training-runs")
def project_training_runs(project_id: str, limit: int = 20) -> dict[str, Any]:
    return {"runs": training_mod.list_runs(project_id, limit=limit)}


@router.get("/training-runs/{run_id}")
def get_training_run(run_id: int) -> dict[str, Any]:
    run = training_mod.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="训练任务不存在")
    return {"run": run}


@router.get("/projects/{project_id}/training-state")
def project_training_state(project_id: str) -> dict[str, Any]:
    return training_mod.training_state(project_id)


@router.get("/projects/{project_id}/training-hint")
def project_training_hint(project_id: str) -> dict[str, Any]:
    from ..services import repository as repo

    if repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    return training_mod.training_hint(project_id)


@router.get("/model-memory/auto-train")
def get_global_auto_train() -> dict[str, Any]:
    return {"enabled": training_mod.global_auto_train_enabled()}


@router.put("/model-memory/auto-train")
def set_global_auto_train(body: AutoTrainIn) -> dict[str, Any]:
    training_mod.set_global_auto_train(bool(body.enabled))
    if body.enabled:
        try:
            training_mod.scan_for_training()
        except Exception:  # noqa: BLE001
            pass
    return {"enabled": bool(body.enabled)}


@router.get("/projects/{project_id}/training-automation")
def get_project_training_automation(project_id: str) -> dict[str, Any]:
    return {"project_id": project_id,
            "enabled": training_mod.project_auto_train_enabled(project_id),
            "global_enabled": training_mod.global_auto_train_enabled()}


@router.put("/projects/{project_id}/training-automation")
def set_project_training_automation(project_id: str, body: AutoTrainIn) -> dict[str, Any]:
    try:
        enabled = training_mod.set_project_auto_train(project_id, bool(body.enabled))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"project_id": project_id, "enabled": enabled}
