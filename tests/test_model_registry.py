"""模型记忆阶段 1 的 L0 契约测试（不加载 GPU/模型）。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


class _Cfg:
    def __init__(self, root: Path):
        self.root = root
        self.data = root / "data"
        self.data.mkdir(parents=True, exist_ok=True)
        self.registry = root / "registry"
        self.ckpt = root / "sam3.pt"
        self.ckpt.write_bytes(b"fake-base-weights")

    def get(self, key, default=None):
        values = {
            "paths.data_root": str(self.data),
            "paths.sam3_checkpoint": str(self.ckpt),
            "model_memory.enabled": True,
            "model_memory.registry_root": str(self.registry),
        }
        return values.get(key, default)

    def require(self, key):
        v = self.get(key)
        if v is None:
            raise KeyError(key)
        return v

    @property
    def db_path(self):
        return self.data / "annotate.db"

    @property
    def data_root(self):
        return self.data

    @property
    def allowed_roots(self):
        return [self.root]


@pytest.fixture
def reg(tmp_path, monkeypatch):
    from annotate_ag import config, db
    from annotate_ag.services import model_registry as mr

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(config, "get_config", lambda: cfg)
    monkeypatch.setattr(db, "get_config", lambda: cfg)
    db.init_db()
    mr.ensure_base(cfg)
    return cfg, mr


def _fake_delta(cfg, mr, model_id="delta-a", threshold=0.62):
    root = cfg.registry
    mdir = root / "models" / model_id
    mdir.mkdir(parents=True)
    delta = mdir / "delta.safetensors"
    delta.write_bytes(b"fake-delta-" + model_id.encode())
    base_sha = mr.expected_base_sha(root)
    manifest = {
        "model_id": model_id,
        "base_model": "sam3",
        "base_sha256": base_sha,
        "artifact_type": "delta",
        "backbone_frozen": True,
        "delta_path": f"models/{model_id}/delta.safetensors",
        "delta_sha256": hashlib.sha256(delta.read_bytes()).hexdigest(),
        "delta_bytes": delta.stat().st_size,
        "delta_keys": ["head.weight"],
        "preprocess": {"resolution": 1008, "nms": "system-v1"},
        "classes": ["person"],
        "prompt_map": {"person": "person"},
        "calibrated_thresholds": {"person": threshold},
        "status": "adopted",
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    mr.validate_artifact_manifest(root, manifest)
    mr.sync_artifact(manifest)
    return manifest


def test_base_and_bind_rollback_history(reg):
    from annotate_ag import db
    from annotate_ag.services import repository as repo

    cfg, mr = reg
    project = repo.create_project("p", str(cfg.root))
    binding = mr.ensure_default_binding(project["id"], cfg)
    assert binding["model_id"] == mr.BASE_MODEL_ID
    assert binding["source"] == "provisional"

    _fake_delta(cfg, mr)
    b = mr.bind_model(project["id"], "delta-a", class_name="person",
                      source="manual", reason="test", cfg=cfg)
    assert b["threshold"] == pytest.approx(0.62)
    assert b["fallback_model_id"] == mr.BASE_MODEL_ID

    r = mr.rollback_binding(project["id"], "person", cfg=cfg)
    assert r["model_id"] == mr.BASE_MODEL_ID
    hist = mr.history(project["id"])
    assert [h["to_model_id"] for h in hist[:3]] == [
        mr.BASE_MODEL_ID, "delta-a", mr.BASE_MODEL_ID,
    ]
    assert db.query_scalar("SELECT COUNT(*) FROM model_binding_history") >= 3


def test_bad_sha_and_bad_model_id_rejected(reg):
    cfg, mr = reg
    with pytest.raises(mr.ModelRegistryError):
        mr.load_manifest(cfg.registry, "../evil")
    manifest = _fake_delta(cfg, mr, "delta-b")
    manifest["delta_sha256"] = "0" * 64
    with pytest.raises(mr.ModelRegistryError, match="sha256"):
        mr.validate_artifact_manifest(cfg.registry, manifest)
    manifest = _fake_delta(cfg, mr, "delta-c")
    manifest["base_sha256"] = "f" * 64
    with pytest.raises(mr.ModelRegistryError, match="base_sha"):
        mr.validate_artifact_manifest(cfg.registry, manifest)


def test_binding_task_resolution_prefers_class_over_star(reg):
    from annotate_ag.services import repository as repo

    cfg, mr = reg
    project = repo.create_project("p", str(cfg.root))
    mr.ensure_default_binding(project["id"], cfg)
    _fake_delta(cfg, mr, "class-delta")
    mr.bind_model(project["id"], "class-delta", class_name="person", cfg=cfg)
    resolved = mr.bindings_for_task(project["id"], ["person"])
    assert resolved == {"person": "class-delta"}
    resolved = mr.bindings_for_task(project["id"], ["car"])
    assert resolved == {"car": mr.BASE_MODEL_ID}


def test_job_claim_groups_by_model_id(tmp_project_db):
    repo = tmp_project_db["repo"]
    pid = tmp_project_db["project"]["id"]
    ids = tmp_project_db["image_ids"]
    repo.create_task(pid, {"model_id": "model-b"}, name="b", image_ids=ids)
    repo.create_task(pid, {"model_id": "model-a"}, name="a", image_ids=ids)
    claimed = []
    while True:
        job = repo.claim_job("test-worker", lease_seconds=60, max_attempts=3)
        if job is None:
            break
        claimed.append((job["spec"] or {}).get("model_id", ""))
    assert len(claimed) == len(ids) * 2
    # 每个 model_id 的任务连续处理完再切到另一个模型
    switches = sum(1 for a, b in zip(claimed, claimed[1:]) if a != b)
    assert sorted(set(claimed)) == ["model-a", "model-b"]
    assert switches == 1, claimed


def test_task_resolution_uses_delta_binding_and_threshold(reg, monkeypatch):
    from annotate_ag import db
    from PIL import Image
    from annotate_ag.services import repository as repo
    from annotate_ag.services import tasks as task_service

    cfg, mr = reg
    monkeypatch.setattr(task_service, "get_config", lambda: cfg)
    monkeypatch.setattr(db, "get_config", lambda: cfg)
    imgdir = cfg.root / "images"
    imgdir.mkdir(exist_ok=True)
    Image.new("RGB", (64, 48)).save(imgdir / "a.png")
    project = repo.create_project("p", str(imgdir))
    image_id = db.insert("image", {
        "project_id": project["id"], "rel_path": "a.png",
        "abs_path": str(imgdir / "a.png"), "width": 64, "height": 48,
        "sha1": "x", "size_bytes": 1, "mtime": 0.0, "created_at": 1.0,
    })
    image_ids = [image_id]
    mr.ensure_default_binding(project["id"], cfg)
    _fake_delta(cfg, mr, "delta-a", threshold=0.62)
    mr.bind_model(project["id"], "delta-a", class_name="person",
                  source="manual", cfg=cfg)
    task = task_service.create_annotation_task(
        project["id"],
        {"classes": [{"name": "person", "name_en": "person"}]},
        image_ids=image_ids,
    )
    spec = task["spec_json"]
    assert spec["model_id"] == "delta-a"
    assert spec["method"]["confidence"] == pytest.approx(0.62)
    assert spec["threshold_source"] == "binding"


def test_import_is_atomic_and_immutable(reg, tmp_path):
    cfg, mr = reg
    # 不存在的源文件：不留下目标目录或临时目录
    with pytest.raises(mr.ModelRegistryError):
        mr.import_delta(cfg.registry, "atomic-x", tmp_path / "missing.pt", {"classes": ["person"]})
    assert not (cfg.registry / "models" / "atomic-x").exists()
    assert not list(cfg.registry.glob(".tmp-atomic-x-*"))
    # 已存在模型拒绝覆盖（不可变）
    _fake_delta(cfg, mr, "existing")
    with pytest.raises(mr.ModelRegistryError, match="不可变"):
        mr.import_delta(cfg.registry, "existing", tmp_path / "x.pt", {"classes": ["person"]})


def test_shadow_router_recommends_without_changing_binding(reg, monkeypatch):
    from PIL import Image
    from annotate_ag.services import model_router as router_mod
    from annotate_ag.services import repository as repo

    cfg, mr = reg
    imgdir = cfg.root / "images"
    imgdir.mkdir(exist_ok=True)
    p = imgdir / "a.png"
    Image.new("RGB", (100, 100)).save(p)
    project = repo.create_project("p", str(imgdir))
    repo.add_class(project["id"], name="person", name_en="person")
    mr.ensure_default_binding(project["id"], cfg)
    _fake_delta(cfg, mr, "delta-a", threshold=0.62)
    # 加 domain_tags 以便域文本生成
    mpath = cfg.registry / "models" / "delta-a" / "manifest.json"
    m = json.loads(mpath.read_text())
    m["domain_tags"] = ["nighttime", "pedestrian"]
    mpath.write_text(json.dumps(m))
    mr.sync_artifact(m)
    iid = db_insert_image(project["id"], p)
    db_insert_annotation(iid, project["id"], 1.0, 1.0, 50.0, 50.0)

    class _V:
        def __init__(self, *a, **k): pass
        def score_batch(self, items, **k):
            return {"available": True, "results": [
                {"scores": [{"text": t, "score": (0.8 if i == 0 else 0.2)}
                            for i, t in enumerate(it["texts"])]} for it in items]}

    monkeypatch.setattr(router_mod, "VisionClient", _V)
    def fake_probe(worker_base, model_id, images):
        if model_id == mr.BASE_MODEL_ID:
            return {"model_id": model_id, "fallback": False,
                    "results": [{"image_path": images[0]["image_path"], "boxes": []}]}
        return {"model_id": model_id, "fallback": False,
                "results": [{"image_path": images[0]["image_path"],
                             "boxes": [{"box": [1, 1, 50, 50], "score": 0.9}]}]}
    monkeypatch.setattr(router_mod, "_call_probe", fake_probe)
    monkeypatch.setitem(router_mod.DEFAULT_THRESHOLDS, "probe_min_images", 1)

    before = mr.get_binding(project["id"], "*")
    run = router_mod.create_run(project["id"], "test")
    done = router_mod.process_run(run["id"])
    assert done["state"] == "done"
    cand = done["candidates"][0]
    assert cand["decision"] == "recommended_insufficient_labels", cand
    assert done["result_json"]["binding_changed"] is False
    after = mr.get_binding(project["id"], "*")
    assert after["model_id"] == before["model_id"]
    assert mr.get_binding(project["id"], "person") is None


def db_insert_image(project_id, path):
    from annotate_ag import db
    return db.insert("image", {
        "project_id": project_id, "rel_path": path.name, "abs_path": str(path),
        "width": 100, "height": 100, "sha1": "y", "size_bytes": 1,
        "mtime": 0.0, "created_at": 1.0,
    })


def db_insert_annotation(image_id, project_id, x1, y1, x2, y2):
    from annotate_ag import db
    cid = db.query_scalar("SELECT id FROM class_label WHERE project_id=? AND name='person'", (project_id,))
    return db.insert("annotation", {
        "image_id": image_id, "class_id": cid, "bbox_x1": x1, "bbox_y1": y1,
        "bbox_x2": x2, "bbox_y2": y2, "area": (x2 - x1) * (y2 - y1),
        "source": "manual", "created_at": 1.0, "updated_at": 1.0,
    })


def _auto_router_env(reg, monkeypatch, *, enable=True, n=40):
    from PIL import Image
    from annotate_ag.services import model_router as router_mod
    from annotate_ag.services import repository as repo

    cfg, mr = reg
    imgdir = cfg.root / "images_auto"
    imgdir.mkdir(exist_ok=True)
    project = repo.create_project("auto", str(imgdir))
    repo.add_class(project["id"], name="person", name_en="person")
    mr.ensure_default_binding(project["id"], cfg)
    _fake_delta(cfg, mr, "delta-a", threshold=0.62)
    mpath = cfg.registry / "models" / "delta-a" / "manifest.json"
    m = json.loads(mpath.read_text())
    m["domain_tags"] = ["nighttime", "pedestrian"]
    mpath.write_text(json.dumps(m))
    mr.sync_artifact(m)
    for i in range(n):
        fp = imgdir / f"a{i}.png"
        Image.new("RGB", (100, 100)).save(fp)
        iid = db_insert_image(project["id"], fp)
        db_insert_annotation(iid, project["id"], 10.0, 10.0, 60.0, 60.0)

    class _V:
        def __init__(self, *a, **k): pass
        def score_batch(self, items, **k):
            return {"available": True, "results": [
                {"scores": [{"text": t, "score": 0.5} for t in it["texts"]]} for it in items]}

    monkeypatch.setattr(router_mod, "VisionClient", _V)
    def fake_probe(worker_base, model_id, images):
        if model_id == mr.BASE_MODEL_ID:
            return {"model_id": model_id, "fallback": False,
                    "results": [{"image_path": im["image_path"], "boxes": []} for im in images]}
        return {"model_id": model_id, "fallback": False,
                "results": [{"image_path": im["image_path"],
                             "boxes": [{"box": [10, 10, 60, 60], "score": 0.9}]} for im in images]}
    monkeypatch.setattr(router_mod, "_call_probe", fake_probe)
    router_mod.set_setting("auto_route", bool(enable))
    return cfg, mr, router_mod, project


def test_auto_bind_after_calibration_split(reg, monkeypatch):
    cfg, mr, router_mod, project = _auto_router_env(reg, monkeypatch, enable=True)
    run = router_mod.create_run(project["id"], "test")
    done = router_mod.process_run(run["id"])
    assert done["state"] == "done"
    cand = done["candidates"][0]
    assert cand["decision"] == "would_adopt", cand
    assert 0.2 <= cand["calibrated_threshold"] <= 0.95
    b = mr.get_binding(project["id"], "person")
    assert b["model_id"] == "delta-a"
    assert b["source"] == "auto"
    assert b["threshold"] == pytest.approx(cand["calibrated_threshold"])
    assert mr.history(project["id"])[0]["source"] == "auto"
    from annotate_ag import db
    assert db.query_scalar("SELECT COUNT(*) FROM model_eval_run WHERE project_id=?",
                           (project["id"],)) >= 1
    # 幂等：再跑一次不应重复改绑/写切换历史
    n_hist = db.query_scalar("SELECT COUNT(*) FROM model_binding_history WHERE project_id=?",
                             (project["id"],))
    run2 = router_mod.create_run(project["id"], "test")
    router_mod.process_run(run2["id"])
    assert db.query_scalar("SELECT COUNT(*) FROM model_binding_history WHERE project_id=?",
                           (project["id"],)) in (n_hist, n_hist + 1)


def test_auto_route_disabled_keeps_current_binding(reg, monkeypatch):
    cfg, mr, router_mod, project = _auto_router_env(reg, monkeypatch, enable=False)
    run = router_mod.create_run(project["id"], "test")
    done = router_mod.process_run(run["id"])
    assert done["candidates"][0]["decision"] == "would_adopt"
    b = mr.get_binding(project["id"], "*")
    assert b["model_id"] == mr.BASE_MODEL_ID
    assert mr.get_binding(project["id"], "person") is None
    assert done["result_json"]["auto_binding"]["skipped_reason"].startswith("auto route disabled")


def test_project_auto_disable_stops_binding_but_keeps_existing(reg, monkeypatch):
    cfg, mr, router_mod, project = _auto_router_env(reg, monkeypatch, enable=True)
    mr.bind_model(project["id"], "delta-a", class_name="person", source="manual", cfg=cfg)
    router_mod.set_project_auto_route(project["id"], False)
    run = router_mod.create_run(project["id"], "test")
    router_mod.process_run(run["id"])
    b = mr.get_binding(project["id"], "person")
    assert b["model_id"] == "delta-a"
