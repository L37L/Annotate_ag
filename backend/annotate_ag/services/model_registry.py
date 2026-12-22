"""模型记忆阶段 1：不可变模型注册表、安全 delta 格式与项目绑定。

文件层（manifest / safetensors / sha256）不依赖数据库，worker 可直接复用；
绑定与审计在 SQLite 的 model_* 表中。worker 只接收 model_id，自己从共享
registry 目录读 manifest 并校验。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

BASE_MODEL_ID = "base-sam3"
DEFAULT_THRESHOLD = 0.35
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA_CACHE: dict[tuple[str, int, int], str] = {}


class ModelRegistryError(RuntimeError):
    """注册表/权重校验失败。"""


# --------------------------------------------------------------------------- #
# 配置与路径
# --------------------------------------------------------------------------- #

def registry_root_from_config(cfg=None) -> Path:
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    root = Path(str(cfg.get("model_memory.registry_root", ""))).expanduser()
    if not root.is_absolute():
        raise ModelRegistryError("model_memory.registry_root 必须是绝对路径")
    root.mkdir(parents=True, exist_ok=True)
    return root


def model_memory_enabled(cfg=None) -> bool:
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    return bool(cfg.get("model_memory.enabled", True))


def validate_model_id(model_id: str) -> str:
    if not isinstance(model_id, str) or not _MODEL_ID_RE.match(model_id):
        raise ModelRegistryError(f"非法 model_id: {model_id!r}")
    return model_id


def sha256_file(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, int(st.st_mtime))
    cached = _SHA_CACHE.get(key)
    if cached:
        return cached
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _SHA_CACHE[key] = digest
    return digest


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _inside(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- #
# 基座与 manifest
# --------------------------------------------------------------------------- #

def base_manifest_path(root: Path) -> Path:
    return root / "base/sam3/manifest.json"


def ensure_base_manifest(root: Path, checkpoint: Path, resolution: int = 1008) -> dict[str, Any]:
    path = base_manifest_path(root)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not (checkpoint.exists() and Path(manifest["checkpoint"]).exists()):
            raise ModelRegistryError("基座权重文件缺失")
        return manifest
    if not checkpoint.exists():
        raise ModelRegistryError(f"SAM3 基座权重不存在: {checkpoint}")
    manifest = {
        "model_id": BASE_MODEL_ID,
        "base_model": "sam3",
        "artifact_type": "base",
        "checkpoint": str(checkpoint),
        "sha256": sha256_file(checkpoint),
        "preprocess": {"resolution": resolution, "nms": "system-v1"},
        "classes": [],
        "prompt_map": {},
        "status": "adopted",
    }
    _atomic_json(path, manifest)
    return manifest


def model_dir(root: Path, model_id: str) -> Path:
    validate_model_id(model_id)
    return root / "models" / model_id


def manifest_path(root: Path, model_id: str) -> Path:
    if model_id == BASE_MODEL_ID:
        return base_manifest_path(root)
    return model_dir(root, model_id) / "manifest.json"


def load_manifest(root: Path, model_id: str) -> dict[str, Any]:
    validate_model_id(model_id)
    path = manifest_path(root, model_id)
    if not path.exists():
        raise ModelRegistryError(f"模型不存在: {model_id}")
    if not _inside(root, path):
        raise ModelRegistryError("manifest 路径越界")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelRegistryError(f"manifest 无法解析: {model_id}: {exc}") from exc


def list_model_ids(root: Path) -> list[str]:
    ids = [BASE_MODEL_ID]
    models = root / "models"
    if models.is_dir():
        for p in sorted(models.iterdir()):
            if p.is_dir() and (p / "manifest.json").exists():
                ids.append(p.name)
    return ids


def expected_base_sha(root: Path) -> str:
    path = base_manifest_path(root)
    if not path.exists():
        raise ModelRegistryError("基座未登记，请先初始化注册表")
    return str(json.loads(path.read_text(encoding="utf-8"))["sha256"])


def validate_artifact_manifest(root: Path, manifest: dict[str, Any]) -> None:
    """文件/兼容性校验；worker 在加载前调用，不执行任何 pickle。"""
    mid = validate_model_id(str(manifest.get("model_id", "")))
    if not _inside(root, manifest_path(root, mid)):
        raise ModelRegistryError("manifest 路径越界")
    if manifest.get("base_model") != "sam3":
        raise ModelRegistryError("base_model 不是 sam3")
    if manifest.get("base_sha256") != expected_base_sha(root):
        raise ModelRegistryError("base_sha256 不匹配当前基座")
    if manifest.get("artifact_type") == "base":
        return
    if manifest.get("artifact_type") != "delta":
        raise ModelRegistryError("artifact_type 不是 delta")
    delta_rel = str(manifest.get("delta_path", ""))
    delta = (root / delta_rel) if not Path(delta_rel).is_absolute() else Path(delta_rel)
    if not _inside(root / "models" / mid, delta):
        raise ModelRegistryError("delta 路径越界")
    if not delta.is_file():
        raise ModelRegistryError(f"delta 文件不存在: {delta}")
    if sha256_file(delta) != manifest.get("delta_sha256"):
        raise ModelRegistryError("delta_sha256 不匹配")
    if int(manifest.get("delta_bytes") or 0) != delta.stat().st_size:
        raise ModelRegistryError("delta_bytes 不匹配")
    if not manifest.get("delta_keys"):
        raise ModelRegistryError("manifest 缺少 delta_keys")
    pre = manifest.get("preprocess") or {}
    if int(pre.get("resolution") or 0) != 1008:
        raise ModelRegistryError("preprocess.resolution 不兼容")


def load_delta_tensors(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """仅在 worker/转换工具中调用：safetensors 白名单加载并核对 key 集合。"""
    validate_artifact_manifest(root, manifest)
    if manifest.get("artifact_type") == "base":
        return {}
    from safetensors.torch import load_file

    mid = str(manifest["model_id"])
    path = root / str(manifest["delta_path"])
    try:
        tensors = load_file(str(path), device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise ModelRegistryError(f"delta 读取失败: {exc}") from exc
    expected = set(manifest.get("delta_keys") or [])
    got = set(tensors)
    if got != expected:
        missing = sorted(expected - got)[:3]
        extra = sorted(got - expected)[:3]
        raise ModelRegistryError(f"delta key 不匹配 missing={missing} extra={extra}")
    for k, v in tensors.items():
        if not hasattr(v, "shape"):
            raise ModelRegistryError(f"delta 含非张量值: {k}")
    return tensors


# --------------------------------------------------------------------------- #
# 导入：把实验脚本产出的 pickle delta 转成 safetensors
# --------------------------------------------------------------------------- #

def import_delta(root: Path, model_id: str, source_path: Path, fields: dict[str, Any]) -> dict[str, Any]:
    """受控转换入口（不在推理路径）：legacy torch.save -> safetensors。

    先写临时目录，校验通过后原子 rename；目标已存在时拒绝（不可变）。
    """
    validate_model_id(model_id)
    if model_id == BASE_MODEL_ID:
        raise ModelRegistryError("不能导入覆盖基座")
    dst_dir = model_dir(root, model_id)
    if dst_dir.exists():
        raise ModelRegistryError(f"模型已存在（不可变）: {model_id}")
    src = Path(source_path)
    if not src.is_file():
        raise ModelRegistryError(f"源 delta 不存在: {src}")
    base = json.loads(base_manifest_path(root).read_text(encoding="utf-8"))
    if not base.get("sha256"):
        raise ModelRegistryError("基座未登记")

    import torch  # 仅转换工具需要
    from safetensors.torch import save_file

    payload = torch.load(str(src), map_location="cpu", weights_only=False)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict) or not state:
        raise ModelRegistryError("源 delta 不含 state dict")
    tensors = {}
    for k, v in state.items():
        if not hasattr(v, "detach") or not hasattr(v, "shape"):
            raise ModelRegistryError(f"delta 含非张量值: {k}")
        tensors[str(k)] = v.detach().cpu().contiguous()
    if not tensors:
        raise ModelRegistryError("delta 为空")

    tmp_dir = root / f".tmp-{model_id}-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    try:
        delta_path = tmp_dir / "delta.safetensors"
        save_file(tensors, str(delta_path))
        delta_sha = sha256_file(delta_path)
        manifest: dict[str, Any] = {
            "model_id": model_id,
            "base_model": "sam3",
            "base_sha256": base["sha256"],
            "artifact_type": "delta",
            "backbone_frozen": bool(fields.get("backbone_frozen", True)),
            "delta_path": f"models/{model_id}/delta.safetensors",
            "delta_sha256": delta_sha,
            "delta_bytes": delta_path.stat().st_size,
            "delta_keys": sorted(tensors),
            "trainable_params": int(sum(v.numel() for v in tensors.values())),
            "classes": list(fields.get("classes") or []),
            "prompt_map": dict(fields.get("prompt_map") or {}),
            "domain_tags": list(fields.get("domain_tags") or []),
            "preprocess": {"resolution": 1008, "nms": "system-v1"},
            "calibrated_thresholds": dict(fields.get("calibrated_thresholds") or {}),
            "metrics": dict(fields.get("metrics") or {}),
            "status": str(fields.get("status", "candidate")),
            "scope": str(fields.get("scope", "project")),
            "source": dict(fields.get("source") or {}),
            "created_at": time.time(),
        }
        _atomic_json(tmp_dir / "manifest.json", manifest)
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_dir, dst_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    validate_artifact_manifest(root, manifest)
    return manifest


# --------------------------------------------------------------------------- #
# 数据库：模型镜像、项目/类别绑定、历史与回滚
# --------------------------------------------------------------------------- #

def _db():
    from .. import db

    return db


def sync_artifact(manifest: dict[str, Any]) -> None:
    db = _db()
    now = db.now()
    db.execute(
        """
        INSERT INTO model_artifact (
            model_id, base_model, base_sha256, artifact_type, delta_path,
            delta_sha256, delta_bytes, trainable_params, classes_json,
            prompt_map_json, domain_tags_json, calibrated_thresholds_json,
            metrics_json, status, scope, source_json, manifest_json,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(model_id) DO UPDATE SET
            status=excluded.status, metrics_json=excluded.metrics_json,
            scope=excluded.scope, source_json=excluded.source_json,
            calibrated_thresholds_json=excluded.calibrated_thresholds_json,
            manifest_json=excluded.manifest_json, updated_at=excluded.updated_at
        """,
        (
            manifest.get("model_id"), manifest.get("base_model", "sam3"),
            manifest.get("base_sha256", manifest.get("sha256", "")),
            manifest.get("artifact_type", "delta"), manifest.get("delta_path", ""),
            manifest.get("delta_sha256", ""), int(manifest.get("delta_bytes") or 0),
            int(manifest.get("trainable_params") or 0),
            json.dumps(manifest.get("classes") or [], ensure_ascii=False),
            json.dumps(manifest.get("prompt_map") or {}, ensure_ascii=False),
            json.dumps(manifest.get("domain_tags") or [], ensure_ascii=False),
            json.dumps(manifest.get("calibrated_thresholds") or {}, ensure_ascii=False),
            json.dumps(manifest.get("metrics") or {}, ensure_ascii=False),
            manifest.get("status", "adopted"), manifest.get("scope", "project"),
            json.dumps(manifest.get("source") or {}, ensure_ascii=False),
            json.dumps(manifest, ensure_ascii=False), now, now,
        ),
    )


def ensure_base(cfg=None) -> dict[str, Any]:
    root = registry_root_from_config(cfg)
    if cfg is None:
        from ..config import get_config

        cfg = get_config()
    ckpt = Path(str(cfg.require("paths.sam3_checkpoint")))
    manifest = ensure_base_manifest(root, ckpt, resolution=1008)
    sync_artifact(manifest)
    return manifest


def list_artifacts() -> list[dict[str, Any]]:
    db = _db()
    rows = db.query_all("SELECT * FROM model_artifact ORDER BY model_id")
    return db.rows_to_dicts(rows, json_fields=[
        "classes_json", "prompt_map_json", "domain_tags_json",
        "calibrated_thresholds_json", "metrics_json", "source_json", "manifest_json",
    ])


def get_binding(project_id: str, class_name: str = "*") -> dict[str, Any] | None:
    db = _db()
    row = db.query_one(
        "SELECT * FROM project_model_binding WHERE project_id=? AND class_name=?",
        (project_id, class_name),
    )
    return db.row_to_dict(row)


def list_bindings(project_id: str | None = None) -> list[dict[str, Any]]:
    db = _db()
    if project_id:
        rows = db.query_all(
            "SELECT * FROM project_model_binding WHERE project_id=? ORDER BY class_name",
            (project_id,),
        )
    else:
        rows = db.query_all("SELECT * FROM project_model_binding ORDER BY project_id, class_name")
    return db.rows_to_dicts(rows)


def _manifest_threshold(root: Path, model_id: str, class_name: str) -> float:
    if model_id == BASE_MODEL_ID:
        return DEFAULT_THRESHOLD
    try:
        manifest = load_manifest(root, model_id)
    except ModelRegistryError:
        return DEFAULT_THRESHOLD
    table = manifest.get("calibrated_thresholds") or {}
    val = table.get(class_name, table.get("*"))
    return float(val) if val is not None else DEFAULT_THRESHOLD


def _check_model_usable(root: Path, model_id: str) -> dict[str, Any]:
    manifest = load_manifest(root, model_id)
    if model_id == BASE_MODEL_ID:
        return manifest
    if manifest.get("status") == "retired":
        raise ModelRegistryError(f"模型已退役: {model_id}")
    validate_artifact_manifest(root, manifest)
    return manifest


def bind_model(
    project_id: str,
    model_id: str,
    *,
    class_name: str = "*",
    threshold: float | None = None,
    source: str = "manual",
    reason: str = "",
    fallback_model_id: str | None = None,
    cfg=None,
) -> dict[str, Any]:
    """项目/类别绑定切换；任何变化都写 model_binding_history。"""
    db = _db()
    root = registry_root_from_config(cfg)
    manifest = _check_model_usable(root, model_id)
    if project_id and db.query_one("SELECT id FROM project WHERE id=?", (project_id,)) is None:
        raise ModelRegistryError(f"项目不存在: {project_id}")
    if model_id != BASE_MODEL_ID:
        owner = (manifest.get("source") or {}).get("project_id")
        if manifest.get("scope") != "shared" and owner and owner != project_id:
            raise ModelRegistryError("项目私有模型不能绑定到其他项目，需先授权共享")
        if manifest.get("scope") == "shared" and owner and owner != project_id:
            # 共享模型必须在目标项目自己的数据上按类别重新过闸门
            if class_name == "*":
                passed = db.query_one(
                    "SELECT id FROM model_eval_run WHERE model_id=? AND project_id=? "
                    "AND passed=1 ORDER BY id DESC LIMIT 1", (model_id, project_id))
            else:
                passed = db.query_one(
                    "SELECT id FROM model_eval_run WHERE model_id=? AND project_id=? "
                    "AND class_name=? AND passed=1 ORDER BY id DESC LIMIT 1",
                    (model_id, project_id, class_name))
            if passed is None:
                raise ModelRegistryError("共享模型需先在目标项目通过 probe 闸门后才能绑定")
            ov = shared_overlap(model_id, project_id, cfg=cfg)
            if ov.get("overlap"):
                raise ModelRegistryError("共享模型与目标项目存在数据重叠，拒绝绑定")
    if threshold is None:
        threshold = _manifest_threshold(root, model_id, class_name)
    prev = get_binding(project_id, class_name)
    now = db.now()
    if (prev and prev["model_id"] == model_id
            and abs(float(prev["threshold"]) - float(threshold)) < 1e-9
            and prev["source"] == source and (prev["reason"] or "") == (reason or "")):
        return prev
    db.execute(
        """
        INSERT INTO project_model_binding
            (project_id, class_name, model_id, threshold, source, reason,
             evaluated_at, fallback_model_id, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(project_id, class_name) DO UPDATE SET
            model_id=excluded.model_id, threshold=excluded.threshold,
            source=excluded.source, reason=excluded.reason,
            evaluated_at=excluded.evaluated_at,
            fallback_model_id=excluded.fallback_model_id,
            updated_at=excluded.updated_at
        """,
        (
            project_id, class_name, model_id, float(threshold), source, reason,
            now, fallback_model_id or (prev["model_id"] if prev else BASE_MODEL_ID), now,
        ),
    )
    db.insert("model_binding_history", {
        "project_id": project_id, "class_name": class_name,
        "from_model_id": prev["model_id"] if prev else None,
        "to_model_id": model_id,
        "from_threshold": prev["threshold"] if prev else None,
        "to_threshold": float(threshold),
        "source": source, "reason": reason, "created_at": now,
    })
    return get_binding(project_id, class_name)  # type: ignore[return-value]


def ensure_default_binding(project_id: str, cfg=None) -> dict[str, Any]:
    """建项目时写基座 provisional 绑定（幂等）。"""
    if not model_memory_enabled(cfg):
        return {}
    root = registry_root_from_config(cfg)
    base = ensure_base(cfg)
    if not base:
        raise ModelRegistryError("基座登记失败")
    existing = get_binding(project_id, "*")
    if existing:
        return existing
    return bind_model(
        project_id, BASE_MODEL_ID, class_name="*",
        threshold=DEFAULT_THRESHOLD, source="provisional",
        reason="default base on project creation", cfg=cfg,
    )


def rollback_binding(project_id: str, class_name: str = "*", *, reason: str = "", cfg=None) -> dict[str, Any]:
    cur = get_binding(project_id, class_name)
    if not cur:
        return bind_model(project_id, BASE_MODEL_ID, class_name=class_name,
                          source="manual", reason=reason or "no binding -> base", cfg=cfg)
    target = cur.get("fallback_model_id") or BASE_MODEL_ID
    try:
        _check_model_usable(registry_root_from_config(cfg), target)
    except ModelRegistryError:
        target = BASE_MODEL_ID
    return bind_model(
        project_id, target, class_name=class_name,
        threshold=_manifest_threshold(registry_root_from_config(cfg), target, class_name),
        source="rollback", reason=reason or f"rollback from {cur['model_id']}",
        fallback_model_id=BASE_MODEL_ID, cfg=cfg,
    )


def bindings_for_task(project_id: str, class_names: list[str]) -> dict[str, str]:
    """类任务级解析：类别特定绑定优先，否则项目默认 '*'；缺省基座。"""
    db = _db()
    rows = {
        r["class_name"]: r["model_id"]
        for r in db.query_all(
            "SELECT class_name, model_id FROM project_model_binding WHERE project_id=?",
            (project_id,),
        )
    }
    out = {}
    for cls in class_names or ["*"]:
        out[cls] = rows.get(cls, rows.get("*", BASE_MODEL_ID))
    return out


def history(project_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    db = _db()
    if project_id:
        rows = db.query_all(
            "SELECT * FROM model_binding_history WHERE project_id=? ORDER BY id DESC LIMIT ?",
            (project_id, limit),
        )
    else:
        rows = db.query_all("SELECT * FROM model_binding_history ORDER BY id DESC LIMIT ?", (limit,))
    return db.rows_to_dicts(rows)


# --------------------------------------------------------------------------- #
# 阶段 4：共享模型池、撤回与 GC
# --------------------------------------------------------------------------- #

_GC_PROTECTED_KEYS = {"delta_path", "delta_sha256", "delta_keys", "model_id",
                      "base_sha256", "artifact_type"}


def update_manifest(root: Path, model_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    """更新可变元数据（status/scope/metrics/阈值等）；权重相关字段不可改。"""
    validate_model_id(model_id)
    if model_id == BASE_MODEL_ID:
        raise ModelRegistryError("基座 manifest 不允许修改")
    if _GC_PROTECTED_KEYS & set(updates):
        raise ModelRegistryError("不允许修改权重相关 manifest 字段")
    manifest = load_manifest(root, model_id)
    manifest.update(updates)
    _atomic_json(manifest_path(root, model_id), manifest)
    return manifest


def _share_event(model_id: str, action: str, reason: str = "") -> None:
    db = _db()
    db.insert("model_share_event", {
        "model_id": model_id, "action": action, "reason": reason, "created_at": db.now(),
    })


def redacted_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    src = dict(artifact.get("source_json") or {})
    safe_src = {
        "class_name": src.get("class_name"),
        "data_fingerprint": src.get("data_fingerprint"),
        "prompt": src.get("prompt"),
        "counts": src.get("counts"),
        "media_type": src.get("media_type") or "image",
    }
    out = dict(artifact)
    out["source_json"] = safe_src
    out.pop("manifest_json", None)
    return out


def share_model(model_id: str, *, reason: str = "", cfg=None) -> dict[str, Any]:
    """显式授权共享：仅已 adopted 的 delta 可共享；写审计事件。"""
    root = registry_root_from_config(cfg)
    manifest = _check_model_usable(root, model_id)
    if model_id == BASE_MODEL_ID:
        raise ModelRegistryError("基座无需共享")
    if manifest.get("status") != "adopted":
        raise ModelRegistryError("只有已通过闸门（adopted）的模型可共享")
    manifest = update_manifest(root, model_id, {
        "scope": "shared",
        "sharing": {**(manifest.get("sharing") or {}), "authorized": True,
                    "reason": reason, "shared_at": time.time()},
    })
    sync_artifact(manifest)
    _share_event(model_id, "share", reason)
    return share_model_manifest_view(manifest)


def share_model_manifest_view(manifest: dict[str, Any]) -> dict[str, Any]:
    out = dict(manifest)
    src = dict(out.get("source") or {})
    out["source"] = {
        "class_name": src.get("class_name"),
        "data_fingerprint": src.get("data_fingerprint"),
        "prompt": src.get("prompt"),
        "counts": src.get("counts"),
        "media_type": src.get("media_type") or "image",
    }
    return out


def retract_model(model_id: str, *, reason: str = "", cfg=None) -> dict[str, Any]:
    """撤回共享：标 retired；所有引用它的绑定回退基座并写历史。"""
    db = _db()
    root = registry_root_from_config(cfg)
    if model_id == BASE_MODEL_ID:
        raise ModelRegistryError("不能撤回基座")
    manifest = load_manifest(root, model_id)
    bindings = db.query_all(
        "SELECT project_id, class_name FROM project_model_binding WHERE model_id=?",
        (model_id,),
    )
    if manifest.get("status") != "retired":
        manifest = update_manifest(root, model_id, {
            "status": "retired",
            "sharing": {**(manifest.get("sharing") or {}), "authorized": False,
                        "retracted_at": time.time(), "retract_reason": reason},
        })
        sync_artifact(manifest)
    reverted = []
    for b in bindings:
        bid = bind_model(
            b["project_id"], BASE_MODEL_ID, class_name=b["class_name"],
            threshold=DEFAULT_THRESHOLD, source="retract",
            reason=reason or f"共享模型 {model_id} 已撤回，回退基座",
            fallback_model_id=BASE_MODEL_ID, cfg=cfg,
        )
        reverted.append({"project_id": b["project_id"],
                         "class_name": b["class_name"], "model_id": bid["model_id"]})
    _share_event(model_id, "retract", reason)
    return {"model_id": model_id, "status": "retired", "reverted_bindings": reverted}


def shared_models(cfg=None) -> list[dict[str, Any]]:
    out = []
    for art in list_artifacts():
        if art["model_id"] == BASE_MODEL_ID:
            continue
        if art.get("scope") != "shared" or art.get("status") == "retired":
            continue
        out.append(redacted_artifact(art))
    return out


def _project_media_keys(project_id: str) -> tuple[set[str], set[str]]:
    db = _db()
    rows = db.query_all("SELECT sha1, rel_path FROM image WHERE project_id=?", (project_id,))
    shas = {str(r["sha1"]) for r in rows if r["sha1"]}
    groups = set()
    for r in rows:
        p = Path(str(r["rel_path"] or ""))
        stem = p.stem
        prefix = stem.rsplit("_", 1)[0] if "_" in stem else stem
        groups.add(f"{p.parent.as_posix()}/{prefix}")
    # 视频项目：同视频源（绝对路径 / rel_path 或已有 sha1）视为数据重叠
    vrows = db.query_all(
        "SELECT sha1, rel_path, abs_path FROM video WHERE project_id=?", (project_id,))
    for r in vrows:
        if r["sha1"]:
            sha = str(r["sha1"])
            shas.add(sha)
            groups.add(f"video:{sha}")
        ident = str(r["abs_path"] or r["rel_path"] or "")
        if ident:
            groups.add(f"video:{ident}")
    return shas, groups


def shared_overlap(model_id: str, target_project_id: str, cfg=None) -> dict[str, Any]:
    """来源训练数据与目标项目媒体（图片/视频）的重叠检测（sha1 + 分组）。"""
    db = _db()
    root = registry_root_from_config(cfg)
    manifest = load_manifest(root, model_id)
    src = manifest.get("source") or {}
    owner = src.get("project_id")
    if owner == target_project_id:
        return {"overlap": False, "same_project": True, "sha_overlap": 0, "group_overlap": 0}
    src_shas = set(src.get("image_shas") or [])
    src_shas.update(src.get("media_shas") or [])
    src_shas.update(src.get("video_shas") or [])
    src_groups = set(src.get("groups") or [])
    if owner and not src_shas and not src_groups:
        rows = db.query_all(
            "SELECT sha1, rel_path FROM image WHERE project_id=?", (owner,))
        for r in rows:
            if r["sha1"]:
                src_shas.add(str(r["sha1"]))
            p = Path(str(r["rel_path"] or ""))
            stem = p.stem
            prefix = stem.rsplit("_", 1)[0] if "_" in stem else stem
            src_groups.add(f"{p.parent.as_posix()}/{prefix}")
        for r in db.query_all(
            "SELECT sha1, rel_path, abs_path FROM video WHERE project_id=?", (owner,),
        ):
            if r["sha1"]:
                src_shas.add(str(r["sha1"]))
            ident = str(r["abs_path"] or r["rel_path"] or "")
            if ident:
                src_groups.add(f"video:{ident}")
    t_shas, t_groups = _project_media_keys(target_project_id)
    sha_hit = len(src_shas & t_shas)
    grp_hit = len(src_groups & t_groups)
    return {"overlap": bool(sha_hit or grp_hit), "same_project": False,
            "sha_overlap": sha_hit, "group_overlap": grp_hit}


def list_share_events(limit: int = 100) -> list[dict[str, Any]]:
    db = _db()
    rows = db.query_all("SELECT * FROM model_share_event ORDER BY id DESC LIMIT ?", (limit,))
    return db.rows_to_dicts(rows)


def gc_models(*, dry_run: bool = False, cfg=None, retention_days: int | None = None) -> dict[str, Any]:
    """GC 无绑定/无任务/无训练引用且超过保留期的非基座 delta（先归档再删）。"""
    db = _db()
    root = registry_root_from_config(cfg)
    days = 30 if retention_days is None else int(retention_days)
    if retention_days is None:
        from ..config import get_config

        c = cfg or get_config()
        days = int(c.get("model_memory.training.retention_days", 30))
    cutoff = time.time() - days * 86400
    removed, skipped = [], []
    for art in list_artifacts():
        mid = art["model_id"]
        if mid == BASE_MODEL_ID:
            continue
        if art.get("status") not in ("retired", "candidate"):
            skipped.append({"model_id": mid, "reason": "status_active"})
            continue
        if float(art.get("updated_at") or art.get("created_at") or 0) > cutoff:
            skipped.append({"model_id": mid, "reason": "retention"})
            continue
        bind = db.query_one(
            "SELECT project_id FROM project_model_binding WHERE model_id=? OR fallback_model_id=? LIMIT 1",
            (mid, mid),
        )
        if bind is not None:
            skipped.append({"model_id": mid, "reason": "binding"})
            continue
        task = db.query_one(
            "SELECT id FROM task WHERE model_id=? AND state IN ('pending','running','paused') LIMIT 1",
            (mid,),
        )
        if task is not None:
            skipped.append({"model_id": mid, "reason": "task"})
            continue
        tr = db.query_one(
            "SELECT id FROM training_run WHERE model_id=? AND state IN ('queued','running') LIMIT 1",
            (mid,),
        )
        if tr is not None:
            skipped.append({"model_id": mid, "reason": "training"})
            continue
        mdir = model_dir(root, mid)
        archive_path = root / "archived" / f"{mid}-{int(time.time())}.json"
        if dry_run:
            removed.append({"model_id": mid, "archive": str(archive_path)})
            continue
        events = db.rows_to_dicts(db.query_all(
            "SELECT * FROM model_share_event WHERE model_id=? ORDER BY id", (mid,)))
        archive = {
            "model_id": mid, "artifact": art,
            "manifest": load_manifest(root, mid) if manifest_path(root, mid).exists() else None,
            "bindings": db.rows_to_dicts(db.query_all(
                "SELECT * FROM project_model_binding WHERE model_id=?", (mid,))),
            "history": db.rows_to_dicts(db.query_all(
                "SELECT * FROM model_binding_history WHERE from_model_id=? OR to_model_id=?",
                (mid, mid))),
            "events": events, "archived_at": time.time(),
        }
        _atomic_json(archive_path, archive)
        if mdir.exists():
            shutil.rmtree(mdir)
        db.execute("DELETE FROM model_artifact WHERE model_id=?", (mid,))
        _share_event(mid, "gc", str(archive_path))
        removed.append({"model_id": mid, "archive": str(archive_path)})
    return {"dry_run": dry_run, "retention_days": days,
            "removed": removed, "skipped": skipped}
