"""阶段 4 修正：多类项目模型、按类闸门、共享池与统一导入。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


class _Cfg:
    def __init__(self, root: Path, training: dict | None = None):
        self.root = root
        self.data = root / "data"
        self.data.mkdir(parents=True, exist_ok=True)
        self.registry = root / "registry"
        self.ckpt = root / "sam3.pt"
        self.ckpt.write_bytes(b"fake-base-weights")
        self.training = {
            "min_manual_images": 5, "min_val_images": 2, "min_gate_images": 3,
            "min_class_val_boxes": 1, "min_class_gate_boxes": 1,
            "min_images": 100, "gate_gain_min": 0.02, "gate_drop_max": 0.01,
            "epochs": 1, "work_root": str(root / "training_work"),
            "cooldown_seconds": 3600, "max_daily_runs": 10,
            "max_daily_gpu_minutes": 600, "retention_days": 0,
        }
        if training:
            self.training.update(training)

    def get(self, key, default=None):
        values = {
            "paths.data_root": str(self.data),
            "paths.sam3_checkpoint": str(self.ckpt),
            "paths.allowed_roots": [str(self.root)],
            "model_memory.enabled": True,
            "model_memory.registry_root": str(self.registry),
            "model_memory.auto_train": False,
            "model_memory.training.work_root": str(self.root / "training_work"),
            "indexing.image_extensions": [
                ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
            ],
            "indexing.ignore_dirs": [], "indexing.workers": 1,
            "indexing.max_images": 100000,
            "imports.max_annotations": 100000, "imports.max_file_mb": 512,
        }
        if key.startswith("model_memory.training."):
            k = key.rsplit(".", 1)[1]
            if k in self.training:
                return self.training[k]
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
    def allowed_roots(self):
        return [self.root]

    @property
    def data_root(self):
        return self.data

    def subdir(self, *parts):
        p = self.data.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


@pytest.fixture
def env(tmp_path, monkeypatch):
    from annotate_ag import config, db
    from annotate_ag.services import dataset_import as di
    from annotate_ag.services import model_registry as mr
    from annotate_ag.services import model_router as router_mod
    from annotate_ag.services import model_training as mt
    from annotate_ag.services import repository as repo
    from annotate_ag.services import training_data as td

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(config, "get_config", lambda: cfg)
    monkeypatch.setattr(db, "get_config", lambda: cfg)
    from annotate_ag.services import label_import as label_import_mod
    from annotate_ag.services import storage as storage_mod
    monkeypatch.setattr(storage_mod, "get_config", lambda: cfg)
    monkeypatch.setattr(label_import_mod, "get_config", lambda: cfg)
    monkeypatch.setattr(di, "get_config", lambda: cfg)
    db.init_db()
    mr.ensure_base(cfg)
    router_mod.set_setting("auto_route", False)
    router_mod.set_setting("auto_train", False)
    return {"cfg": cfg, "db": db, "mr": mr, "router": router_mod,
            "repo": repo, "mt": mt, "td": td, "di": di}


def _project(env, name="proj", classes=None):
    imgdir = env["cfg"].root / f"imgs_{name}"
    imgdir.mkdir(exist_ok=True)
    p = env["repo"].create_project(name, str(imgdir))
    for cname, name_en in (classes or [("person", "pedestrian")]):
        env["repo"].add_class(p["id"], name=cname, name_en=name_en)
    env["mr"].ensure_default_binding(p["id"], env["cfg"])
    return p, imgdir


def _class_id(env, project_id, name):
    return int(env["db"].query_scalar(
        "SELECT id FROM class_label WHERE project_id=? AND name=?", (project_id, name)))


def _image(env, project_id, imgdir, name, split="", status="verified",
           boxes=None, source="imported", sha1=None, create_file=True):
    from PIL import Image

    path = imgdir / name
    if create_file:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (10, 20, 30)).save(path)
    img_id = env["db"].insert("image", {
        "project_id": project_id, "rel_path": name, "abs_path": str(path),
        "width": 64, "height": 64,
        "sha1": sha1 if sha1 is not None else hashlib.sha1(name.encode()).hexdigest(),
        "size_bytes": 10, "mtime": 0.0, "split": split, "status": status,
        "created_at": 1.0,
    })
    return img_id, path


def _add_box(env, img_id, project_id, class_name, box=(5, 5, 25, 25), source="manual"):
    cid = _class_id(env, project_id, class_name)
    env["db"].insert("annotation", {
        "image_id": img_id, "class_id": cid,
        "bbox_x1": box[0], "bbox_y1": box[1], "bbox_x2": box[2], "bbox_y2": box[3],
        "area": max(1.0, (box[2] - box[0]) * (box[3] - box[1])),
        "polygon_json": "[[5,5],[25,5],[25,25]]",
        "source": source, "created_at": 1.0, "updated_at": 1.0,
    })


def _make_manual_dataset(env, project_id, imgdir, n_train=6, n_val=3, n_test=4,
                         prefix="im", status="verified", source="manual",
                         sha_prefix="s", class_name="person"):
    ids = []
    for split, n, tag in (("train", n_train, "tr"), ("val", n_val, "va"),
                          ("test", n_test, "te")):
        for i in range(n):
            name = f"{prefix}_{tag}_{i}.png"
            iid, _ = _image(env, project_id, imgdir, name, split=split,
                            status=status, source=source,
                            sha1=f"{sha_prefix}{tag}{i}")
            _add_box(env, iid, project_id, class_name, source=source)
            ids.append(iid)
    return ids


def _fake_delta(cfg, mr, model_id="delta-a", threshold=0.62, classes=("person",),
                scope="project", source=None, status="adopted"):
    root = cfg.registry
    mdir = root / "models" / model_id
    if mdir.exists():
        import shutil
        shutil.rmtree(mdir)
    mdir.mkdir(parents=True)
    delta = mdir / "delta.safetensors"
    delta.write_bytes(b"fake-delta-" + model_id.encode())
    manifest = {
        "model_id": model_id, "base_model": "sam3",
        "base_sha256": mr.expected_base_sha(root), "artifact_type": "delta",
        "backbone_frozen": True,
        "delta_path": f"models/{model_id}/delta.safetensors",
        "delta_sha256": hashlib.sha256(delta.read_bytes()).hexdigest(),
        "delta_bytes": delta.stat().st_size, "delta_keys": ["head.weight"],
        "preprocess": {"resolution": 1008, "nms": "system-v1"},
        "classes": list(classes),
        "prompt_map": {c: c for c in classes},
        "calibrated_thresholds": {classes[0]: threshold},
        "status": status, "scope": scope, "source": source or {},
        "metrics": {},
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    mr.validate_artifact_manifest(root, manifest)
    mr.sync_artifact(manifest)
    return manifest


# --------------------------------------------------------------------------- #
# 多类数据筛选 / split / 负样本 / 指纹
# --------------------------------------------------------------------------- #

def test_multiclass_dataset_whole_image_confirmation_and_split(env):
    td = env["td"]
    p, imgdir = _project(env, classes=[("person", "pedestrian"), ("car", "car")])
    iid, _ = _image(env, p["id"], imgdir, "whole_1.png", split="train", status="verified")
    _add_box(env, iid, p["id"], "person", box=(5, 5, 30, 30), source="imported")
    _add_box(env, iid, p["id"], "car", box=(30, 30, 60, 60), source="auto")
    for i in range(5):
        iid, _ = _image(env, p["id"], imgdir, f"tr_{i}.png", split="train")
        _add_box(env, iid, p["id"], "person")
    for i in range(3):
        iid, _ = _image(env, p["id"], imgdir, f"va_{i}.png", split="val")
        _add_box(env, iid, p["id"], "car" if i == 0 else "person")
    for i in range(3):
        iid, _ = _image(env, p["id"], imgdir, f"te_{i}.png", split="test")
        _add_box(env, iid, p["id"], "person")
    for i in range(3):
        iid, _ = _image(env, p["id"], imgdir, f"seq_{i}.png",
                        split="train" if i == 0 else "test")
        _add_box(env, iid, p["id"], "person")
    iid, _ = _image(env, p["id"], imgdir, "auto_1.png", split="train", status="auto")
    _add_box(env, iid, p["id"], "person", source="auto")
    for i in range(4):
        _image(env, p["id"], imgdir, f"neg_{i}.png", split="train",
               status="imported", boxes=[])
    data = td.select_project_dataset(p["id"], min_gate=3, min_val=2)
    assert [c["name"] for c in data["classes"]] == ["person", "car"]
    assert data["excluded_auto_images"] == 1
    assert data["accepted_auto_annotations"] == 1
    rels = {r["rel_path"] for r in data["images"]}
    assert "auto_1.png" not in rels
    for r in data["images"]:
        if r["rel_path"].startswith("seq_"):
            assert r["split"] == "gate", r
    groups = {s: {r["group"] for r in data["images"] if r["split"] == s}
              for s in ("train", "val", "gate")}
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["gate"])
    assert not (groups["val"] & groups["gate"])
    whole = next(r for r in data["images"] if r["rel_path"] == "whole_1.png")
    assert {b["class_name"] for b in whole["boxes"]} == {"person", "car"}
    assert whole["negative_classes"] == []
    person_only = next(r for r in data["images"] if r["rel_path"] == "tr_0.png")
    assert person_only["negative_classes"] == ["car"]
    train_pos = data["positive_counts"]["train"]
    train_neg = [r for r in data["images"] if r["split"] == "train" and r["negative"]]
    assert len(train_neg) <= int(train_pos * 0.2)
    fp1 = data["data_fingerprint"]
    assert td.select_project_dataset(p["id"], min_gate=3, min_val=2)["data_fingerprint"] == fp1
    iid, _ = _image(env, p["id"], imgdir, "new_tr.png", split="train")
    _add_box(env, iid, p["id"], "person")
    assert td.select_project_dataset(p["id"], min_gate=3, min_val=2)["data_fingerprint"] != fp1


def test_duplicate_prompt_rejected_and_build_multiclass_coco(env):
    td = env["td"]
    p, imgdir = _project(env, name="dup", classes=[("a", "same"), ("b", "same")])
    iid, _ = _image(env, p["id"], imgdir, "tr0.png", split="train")
    _add_box(env, iid, p["id"], "a")
    _add_box(env, iid, p["id"], "b", box=(30, 30, 50, 50))
    iid, _ = _image(env, p["id"], imgdir, "va0.png", split="val")
    _add_box(env, iid, p["id"], "a")
    iid, _ = _image(env, p["id"], imgdir, "te0.png", split="test")
    _add_box(env, iid, p["id"], "a")
    with pytest.raises(ValueError, match="提示词重复"):
        td.select_project_dataset(p["id"], min_gate=1, min_val=1)

    p2, imgdir2 = _project(env, name="multi", classes=[("person", "pedestrian"),
                                                       ("car", "car")])
    for split, n, tag in (("train", 6, "tr"), ("val", 3, "va"), ("test", 3, "te")):
        for i in range(n):
            iid, _ = _image(env, p2["id"], imgdir2, f"{tag}_{i}.png", split=split)
            _add_box(env, iid, p2["id"], "person" if i % 2 == 0 else "car")
    work = env["cfg"].root / "work_multi"
    manifest = td.build_dataset(p2["id"], work, min_gate=3, min_val=2)
    assert manifest["prompt_map"] == {"person": "pedestrian", "car": "car"}
    assert manifest["annotation_modality"] == "bbox-only"
    coco = json.loads((work / "data/ann/train.json").read_text())
    assert len(coco["categories"]) == 2
    assert {c["name"] for c in coco["categories"]} == {"pedestrian", "car"}
    assert {c.get("class_name") for c in coco["categories"]} == {"person", "car"}
    assert all(a["segmentation"] == [] for a in coco["annotations"])
    assert [im["id"] for im in coco["images"]] == list(range(len(coco["images"])))
    assert manifest["gate"] and manifest["val_eval"]
    assert "person" in manifest["gate"][0]["gt_by_class"]
    assert "car" in manifest["gate"][0]["gt_by_class"]
    p3, imgdir3 = _project(env, name="fallback", classes=[("boat", "")])
    for split, n in (("train", 4), ("val", 2), ("test", 2)):
        for i in range(n):
            iid, _ = _image(env, p3["id"], imgdir3, f"b_{split}_{i}.png", split=split)
            _add_box(env, iid, p3["id"], "boat")
    m3 = td.build_dataset(p3["id"], env["cfg"].root / "work_fb", min_gate=2, min_val=2)
    assert m3["prompt_map"] == {"boat": "boat"}
    assert m3["prompt_fallback_used"] is True


# --------------------------------------------------------------------------- #
# 队列：项目级 100 张门槛、开关、去重/冷却
# --------------------------------------------------------------------------- #

def test_request_run_project_threshold_auto_switch_cooldown_and_dedup(env):
    mt = env["mt"]
    p, imgdir = _project(env)
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    r_auto = mt.request_run(p["id"], trigger="label_growth")
    assert not r_auto["created"] and "auto_train" in r_auto["reason"]
    state = mt.training_state(p["id"])
    assert state["confirmed_images"] == 13
    assert state["min_images"] == 100
    assert state["status"] == "not_ready"
    assert "已确认 13/100 张" in state["reason"]
    assert state["covered_classes"] == ["person"]
    assert state["classes"][0]["confirmed_images"] == 13
    assert state["can_manual"] is True

    mt.set_global_auto_train(True)
    assert mt.auto_train_allowed(p["id"])
    r_auto = mt.request_run(p["id"], trigger="label_growth")
    assert not r_auto["created"] and "不足" in r_auto["reason"]
    r_manual = mt.request_run(p["id"], trigger="manual")
    assert r_manual["created"] and r_manual["run"]["state"] == "queued"
    assert r_manual["run"]["class_name"] == "*"
    assert r_manual["run"]["classes_json"] == ["person"]
    again = mt.request_run(p["id"], trigger="manual")
    assert not again["created"] and "已有" in again["reason"]
    rid = r_manual["run"]["id"]
    env["db"].execute("UPDATE training_run SET state='done', finished_at=? WHERE id=?",
                      (1.0, rid))
    dup = mt.request_run(p["id"], trigger="manual")
    assert not dup["created"] and "指纹" in dup["reason"]
    iid, _ = _image(env, p["id"], imgdir, "extra_tr.png", split="train")
    _add_box(env, iid, p["id"], "person")
    cool = mt.request_run(p["id"], trigger="label_growth")
    assert not cool["created"] and "冷却" in cool["reason"]
    manual2 = mt.request_run(p["id"], trigger="manual")
    assert manual2["created"]
    mt.set_project_auto_train(p["id"], False)
    assert not mt.auto_train_allowed(p["id"])
    env["db"].execute("UPDATE training_run SET state='done' WHERE id=?",
                      (manual2["run"]["id"],))
    iid, _ = _image(env, p["id"], imgdir, "extra_tr2.png", split="train")
    _add_box(env, iid, p["id"], "person")
    off = mt.request_run(p["id"], trigger="label_growth")
    assert not off["created"] and "auto_train" in off["reason"]


def test_maybe_enqueue_uses_shared_model_before_training(env, monkeypatch):
    mt, router = env["mt"], env["router"]
    p, _ = _project(env, name="reuse")
    _fake_delta(env["cfg"], env["mr"], "shared-1", classes=("person",),
                scope="shared", status="adopted",
                source={"project_id": "other-proj", "data_fingerprint": "fp",
                        "image_shas": ["x1"], "groups": ["g1"]})
    monkeypatch.setattr(env["td"], "confirmed_image_counts", lambda pid: {
        "confirmed_images": 100, "confirmed_images_with_empty": 100,
        "per_class": {"person": 100},
    })
    called = {}
    monkeypatch.setattr(router, "enqueue_async",
                        lambda pid, trigger="manual": called.setdefault("trigger", trigger) and 77)
    mt.set_global_auto_train(True)
    out = mt.maybe_enqueue_on_labels(p["id"], cfg=env["cfg"])
    assert out and out["action"] == "reuse_shared"
    assert called["trigger"] == "shared_reuse"
    assert env["db"].query_scalar("SELECT COUNT(*) FROM training_run") == 0


# --------------------------------------------------------------------------- #
# 执行、多类按类闸门、注册与绑定
# --------------------------------------------------------------------------- #

def _fake_trainer(work: Path, prompt: str, config: dict) -> Path:
    import torch

    ckpt_dir = work / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best = ckpt_dir / "best.pt"
    torch.save({"model": {"head.weight": torch.ones(2, 2)}}, str(best))
    return best


def _gate_result(class_decisions: dict[str, dict], *, macro_delta=0.4):
    classes = {}
    passed_classes = []
    for cname, spec in class_decisions.items():
        decision = spec.get("decision", "adopted")
        passed = decision == "adopted"
        if passed:
            passed_classes.append(cname)
        thr = float(spec.get("threshold", 0.55))
        entry = {
            "class_name": cname, "prompt": cname, "decision": decision,
            "passed": passed, "threshold": thr, "base_threshold": 0.35,
            "delta_ap50": spec.get("delta_ap50", 0.4),
            "delta_f1": spec.get("delta_f1", 0.38),
            "val_boxes": 3, "gate_boxes": 4,
        }
        if decision != "insufficient":
            entry["candidate"] = {"ap50": 0.9, "f1": 0.88, "threshold": thr}
            entry["base"] = {"ap50": 0.5, "f1": 0.5, "threshold": 0.35}
        else:
            entry["reason"] = "验收集样本不足"
        classes[cname] = entry
    return {
        "passed": bool(passed_classes),
        "passed_classes": passed_classes,
        "classes": classes,
        "class_order": list(class_decisions),
        "val_images": 3, "gate_images": 4,
        "macro_ap50": 0.9, "macro_delta_ap50": macro_delta,
        "gain_min": 0.02, "drop_max": 0.01,
        "min_class_val_boxes": 1, "min_class_gate_boxes": 1,
    }


def test_process_run_multiclass_per_class_gate_and_binding(env, monkeypatch):
    mt, mr, router = env["mt"], env["mr"], env["router"]
    p, imgdir = _project(env, classes=[("person", "pedestrian"), ("car", "car")])
    for split, n, tag in (("train", 6, "tr"), ("val", 3, "va"), ("test", 4, "te")):
        for i in range(n):
            iid, _ = _image(env, p["id"], imgdir, f"{tag}_{i}.png", split=split)
            _add_box(env, iid, p["id"], "person" if i % 2 == 0 else "car")
    r = mt.request_run(p["id"], trigger="manual")
    assert r["created"]
    gate = _gate_result({
        "person": {"decision": "adopted", "threshold": 0.55},
        "car": {"decision": "rejected", "threshold": 0.5, "delta_ap50": -0.1, "delta_f1": -0.1},
    })
    monkeypatch.setattr(mt, "evaluate_candidate_gate", lambda *a, **k: gate)
    router.set_setting("auto_route", True)
    done = mt.process_run(r["run"]["id"], cfg=env["cfg"], trainer=_fake_trainer)
    assert done["state"] == "done" and done["gate_passed"] == 1
    assert done["progress"]["phase"] == "done"
    assert done["progress"]["percent"] == 100.0
    assert "通过 1/2 类" in done["progress"]["message"]
    root = env["cfg"].registry
    manifest = mr.load_manifest(root, done["model_id"])
    assert manifest["classes"] == ["person", "car"]
    assert manifest["prompt_map"] == {"person": "pedestrian", "car": "car"}
    assert manifest["status"] == "adopted"
    assert manifest["calibrated_thresholds"] == {"person": 0.55}
    b_person = mr.get_binding(p["id"], "person")
    assert b_person["model_id"] == done["model_id"] and b_person["source"] == "auto"
    assert b_person["threshold"] == pytest.approx(0.55)
    assert mr.get_binding(p["id"], "car") is None
    assert mr.get_binding(p["id"], "*")["model_id"] == mr.BASE_MODEL_ID
    evs = env["db"].query_all("SELECT class_name, passed FROM model_eval_run WHERE model_id=?",
                              (done["model_id"],))
    assert {(r["class_name"], r["passed"]) for r in evs} == {("person", 1), ("car", 0)}
    assert (root / "models" / done["model_id"] / "delta.safetensors").exists()


def test_gate_insufficient_branch_uses_probe(env, monkeypatch):
    mt = env["mt"]
    p, imgdir = _project(env, name="gate")
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    env["cfg"].training["min_class_gate_boxes"] = 99
    work = env["cfg"].root / "work_gate"
    manifest = env["td"].build_dataset(p["id"], work, min_gate=3, min_val=2)
    calls = {}

    def fake_probe(worker, model_id, rows, classes):
        calls[model_id] = calls.get(model_id, 0) + 1
        return {c["name"]: [[] for _ in rows] for c in classes}

    monkeypatch.setattr(mt, "_probe_per_class", fake_probe)
    res = mt.evaluate_candidate_gate(p["id"], manifest, "cand", cfg=env["cfg"])
    assert res["passed"] is False
    assert res["classes"]["person"]["decision"] == "insufficient"
    assert set(calls) == {"base-sam3", "cand"}


def test_process_run_gate_reject_keeps_base_and_trainer_failure(env, monkeypatch):
    mt, mr = env["mt"], env["mr"]
    p, imgdir = _project(env, name="reject")
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    r = mt.request_run(p["id"], trigger="manual")
    monkeypatch.setattr(mt, "evaluate_candidate_gate",
                        lambda *a, **k: _gate_result({"person": {
                            "decision": "rejected", "delta_ap50": -0.2, "delta_f1": -0.2}}))
    done = mt.process_run(r["run"]["id"], cfg=env["cfg"], trainer=_fake_trainer)
    assert done["state"] == "done" and done["gate_passed"] == 0
    art = next(a for a in mr.list_artifacts() if a["model_id"] == done["model_id"])
    assert art["status"] == "candidate"
    assert mr.get_binding(p["id"], "person") is None
    assert mr.get_binding(p["id"], "*")["model_id"] == mr.BASE_MODEL_ID

    p2, imgdir2 = _project(env, name="fail")
    _make_manual_dataset(env, p2["id"], imgdir2, n_train=6, n_val=3, n_test=4)
    r2 = mt.request_run(p2["id"], trigger="manual")

    def broken(work, prompt, config):
        raise RuntimeError("训练崩了")

    failed = mt.process_run(r2["run"]["id"], cfg=env["cfg"], trainer=broken)
    assert failed["state"] == "failed" and "训练崩了" in failed["error"]
    assert failed["progress"]["phase"] == "failed"
    assert "训练崩了" in failed["progress"]["message"]


def test_training_progress_log_fallback_for_old_runner(env):
    """旧 runner 不写 progress_json 时，从 training_runner.log 解析在途进度。"""
    mt = env["mt"]
    log_dir = env["cfg"].data / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "training_runner.log").write_text(
        "开始训练任务 7\n"
        "[precompute] 100/200  30.0s\n"
        "[epoch 2 50/100] loss=1.0 lr=1e-5 step_s=0.5\n",
        encoding="utf-8",
    )
    run = {
        "id": 7,
        "state": "running",
        "config_json": {
            "epochs": 4,
            "selection_counts": {"train": 100, "val": 10, "gate": 20},
        },
    }
    prog = mt._parse_runner_log_progress(run)
    assert prog["phase"] == "training"
    assert prog["step"] == 250 and prog["total_steps"] == 400
    assert prog["epoch"] == 3 and prog["epochs"] == 4
    assert prog["percent"] == 65.0

    (log_dir / "training_runner.log").write_text(
        "开始训练任务 7\n[epoch 0 10/100]\n开始训练任务 8\n[epoch 1 20/100]\n",
        encoding="utf-8",
    )
    assert mt._parse_runner_log_progress(run) == {}
    assert mt._normalize_run({
        "id": 7, "state": "queued", "progress_json": {}, "config_json": {},
    })["progress"] == {}


# --------------------------------------------------------------------------- #
# 共享池 / 撤回 / GC
# --------------------------------------------------------------------------- #

def test_share_bind_gate_overlap_retract_and_gc(env):
    mr, db = env["mr"], env["db"]
    cfg = env["cfg"]
    pa, da = _project(env, name="src")
    _image(env, pa["id"], da, "a_1.png", split="train", sha1="shared-sha")
    _fake_delta(cfg, mr, "src-model", classes=("person", "car"), scope="project",
                source={"project_id": pa["id"], "data_fingerprint": "fp1",
                        "image_shas": ["shared-sha"], "groups": ["a/a"],
                        "project_secret_path": "/secret/raw"})
    pb, dbir = _project(env, name="dst")
    with pytest.raises(mr.ModelRegistryError, match="私有"):
        mr.bind_model(pb["id"], "src-model", class_name="person", cfg=cfg)
    assert mr.shared_models() == []
    mr.share_model("src-model", reason="approved", cfg=cfg)
    shared = mr.shared_models(cfg=cfg)
    assert [s["model_id"] for s in shared] == ["src-model"]
    assert "project_secret_path" not in json.dumps(shared[0])
    assert "image_shas" not in json.dumps(shared[0])
    assert "project_id" not in (shared[0]["source_json"] or {})
    _image(env, pb["id"], dbir, "dup.png", split="val", sha1="shared-sha")
    ov = mr.shared_overlap("src-model", pb["id"], cfg=cfg)
    assert ov["overlap"] and ov["sha_overlap"] == 1
    with pytest.raises(mr.ModelRegistryError, match="闸门"):
        mr.bind_model(pb["id"], "src-model", class_name="person", cfg=cfg)
    now = db.now()
    db.insert("model_eval_run", {
        "model_id": "src-model", "project_id": pb["id"], "class_name": "person",
        "probe_ids_json": "[]", "ap50": 0.8, "f1": 0.8, "threshold": 0.5,
        "passed": 1, "details_json": "{}", "created_at": now,
    })
    with pytest.raises(mr.ModelRegistryError, match="重叠"):
        mr.bind_model(pb["id"], "src-model", class_name="person", cfg=cfg)
    pc, dc = _project(env, name="dst2", classes=[("person", "person"), ("car", "car")])
    _image(env, pc["id"], dc, "c_1.png", split="val", sha1="other-sha")
    assert not mr.shared_overlap("src-model", pc["id"], cfg=cfg)["overlap"]
    db.insert("model_eval_run", {
        "model_id": "src-model", "project_id": pc["id"], "class_name": "person",
        "probe_ids_json": "[]", "ap50": 0.85, "f1": 0.82, "threshold": 0.5,
        "passed": 1, "details_json": "{}", "created_at": now,
    })
    mr.bind_model(pc["id"], "src-model", class_name="person", cfg=cfg)
    assert mr.get_binding(pc["id"], "person")["model_id"] == "src-model"
    with pytest.raises(mr.ModelRegistryError, match="闸门"):
        mr.bind_model(pc["id"], "src-model", class_name="car", cfg=cfg)
    res = mr.retract_model("src-model", reason="revoked", cfg=cfg)
    assert res["status"] == "retired"
    assert any(x["project_id"] == pc["id"] for x in res["reverted_bindings"])
    b = mr.get_binding(pc["id"], "person")
    assert b["model_id"] == mr.BASE_MODEL_ID and b["source"] == "retract"
    assert mr.shared_models(cfg=cfg) == []
    with pytest.raises(mr.ModelRegistryError, match="退役"):
        mr.bind_model(pc["id"], "src-model", class_name="person", cfg=cfg)
    db.execute("UPDATE model_artifact SET updated_at=? WHERE model_id='src-model'", (1.0,))
    dry = mr.gc_models(dry_run=True, cfg=cfg, retention_days=0)
    assert [r["model_id"] for r in dry["removed"]] == ["src-model"]
    done = mr.gc_models(dry_run=False, cfg=cfg, retention_days=0)
    archive = Path(done["removed"][0]["archive"])
    assert archive.exists()
    assert json.loads(archive.read_text())["manifest"]["model_id"] == "src-model"
    assert not (cfg.registry / "models/src-model").exists()
    assert db.query_one("SELECT 1 FROM model_artifact WHERE model_id='src-model'") is None


def test_gc_skips_bound_or_recent_models(env):
    mr, db = env["mr"], env["db"]
    cfg = env["cfg"]
    p, _ = _project(env, name="gc")
    _fake_delta(cfg, mr, "bound-model", classes=("person",), status="candidate")
    mr.bind_model(p["id"], "bound-model", class_name="person", cfg=cfg)
    db.execute("UPDATE model_artifact SET updated_at=? WHERE model_id='bound-model'", (1.0,))
    res = mr.gc_models(dry_run=False, cfg=cfg, retention_days=0)
    assert not any(r["model_id"] == "bound-model" for r in res["removed"])
    assert any(s["model_id"] == "bound-model" and s["reason"] == "binding"
               for s in res["skipped"])


# --------------------------------------------------------------------------- #
# 统一导入 / API / 模型卡片选项
# --------------------------------------------------------------------------- #

def _write_synth_dataset(root: Path, n: int = 3):
    from PIL import Image

    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [],
            "categories": [{"id": 1, "name": "person"}]}
    for i in range(n):
        name = f"d{i}.png"
        Image.new("RGB", (64, 64), (20, 20, 20)).save(img_dir / name)
        coco["images"].append({
            "id": i + 1, "file_name": f"images/{name}", "width": 64, "height": 64,
            "split": "train" if i == 0 else ("val" if i == 1 else "test"),
        })
        coco["annotations"].append({
            "id": i + 1, "image_id": i + 1, "category_id": 1,
            "bbox": [5, 5, 20, 20], "area": 400.0, "iscrowd": 0,
            "segmentation": [[5, 5, 25, 5, 25, 25, 5, 25]],
        })
    ann = root / "annotations"
    ann.mkdir(parents=True, exist_ok=True)
    (ann / "instances_synth.json").write_text(json.dumps(coco), encoding="utf-8")
    return root


def test_unified_dataset_import_new_images_labels_existing_and_images_only(env):
    di, repo, cfg = env["di"], env["repo"], env["cfg"]
    from annotate_ag.services import storage

    p, _ = _project(env, name="imp_new")
    ds = _write_synth_dataset(cfg.root / "dataset_new", n=3)
    cid = _class_id(env, p["id"], "person")
    pre = di.preview(p["id"], ds)
    assert pre["mode"] == "images_and_labels"
    assert pre["dataset"]["new_images"] == 3
    assert pre["annotations"] == 3
    assert pre["dataset"]["source_alias"] == "dataset_new"
    res = di.run(p["id"], ds, class_map={"coco:1": {"class_id": cid}})
    assert res["mode"] == "images_and_labels"
    assert res["new_images"] == 3 and res["import"] is not None
    imgs = repo.list_images(p["id"], limit=100)
    assert len(imgs) == 3
    assert all(im["rel_path"].startswith("dataset_new/") for im in imgs)
    assert all(im["status"] == "imported" for im in imgs)
    anns = env["db"].query_all(
        "SELECT a.source, i.split FROM annotation a JOIN image i ON i.id=a.image_id "
        "WHERE i.project_id=?", (p["id"],))
    assert len(anns) == 3
    assert all(a["source"] == "imported" for a in anns)
    assert {a["split"] for a in anns} == {"train", "val", "test"}

    p2, imgdir2 = _project(env, name="imp_existing")
    from PIL import Image
    for i in range(2):
        Image.new("RGB", (64, 64), (20, 20, 20)).save(imgdir2 / f"e{i}.png")
    refs = [
        storage.ImageRef(abs_path=imgdir2 / f"e{i}.png", rel_path=f"e{i}.png",
                         width=64, height=64, size_bytes=1, mtime=0.0)
        for i in range(2)
    ]
    assert repo.upsert_images(p2["id"], refs) == 2
    coco2 = {"images": [
        {"id": 1, "file_name": "e0.png", "width": 64, "height": 64, "split": "train"},
        {"id": 2, "file_name": "e1.png", "width": 64, "height": 64, "split": "val"},
    ], "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 20, 20],
         "area": 400, "iscrowd": 0},
        {"id": 2, "image_id": 2, "category_id": 1, "bbox": [5, 5, 20, 20],
         "area": 400, "iscrowd": 0},
    ], "categories": [{"id": 1, "name": "person"}]}
    coco_path = cfg.root / "existing_coco.json"
    coco_path.write_text(json.dumps(coco2), encoding="utf-8")
    pre2 = di.preview(p2["id"], coco_path)
    assert pre2["mode"] == "labels_only"
    assert pre2["dataset"]["new_images"] == 0
    assert pre2["annotations"] == 2
    cid2 = _class_id(env, p2["id"], "person")
    res2 = di.run(p2["id"], coco_path, class_map={"coco:1": {"class_id": cid2}})
    assert res2["new_images"] == 0 and res2["import"] is not None
    assert env["db"].query_scalar(
        "SELECT COUNT(*) FROM annotation a JOIN image i ON i.id=a.image_id "
        "WHERE i.project_id=? AND a.source='imported'", (p2["id"],)) == 2

    p3, _ = _project(env, name="imp_images")
    img_only = cfg.root / "images_only"
    img_only.mkdir()
    for i in range(2):
        Image.new("RGB", (64, 64), (30, 30, 30)).save(img_only / f"p{i}.png")
    pre3 = di.preview(p3["id"], img_only)
    assert pre3["mode"] == "images_only"
    assert pre3["dataset"]["new_images"] == 2
    res3 = di.run(p3["id"], img_only)
    assert res3["mode"] == "images_only" and res3["new_images"] == 2
    assert repo.count_images(p3["id"]) == 2


def test_api_training_model_state_and_shared_endpoints(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from annotate_ag.api import models as models_api

    mt, mr, cfg, db = env["mt"], env["mr"], env["cfg"], env["db"]
    p, imgdir = _project(env, name="api")
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    app = FastAPI()
    app.include_router(models_api.router, prefix="/api")
    client = TestClient(app)

    r = client.get("/api/model-memory/auto-train")
    assert r.status_code == 200 and r.json()["enabled"] is False
    r = client.put("/api/model-memory/auto-train", json={"enabled": True})
    assert r.status_code == 200 and r.json()["enabled"] is True
    r = client.put(f"/api/projects/{p['id']}/training-automation", json={"enabled": False})
    assert r.status_code == 200 and r.json()["enabled"] is False

    r = client.get(f"/api/projects/{p['id']}/model-state")
    assert r.status_code == 200
    body = r.json()
    assert body["training"]["confirmed_images"] == 13
    assert body["training"]["auto_train"]["project_enabled"] is False
    assert body["current"]["source_label"] == "项目默认（基座）"
    assert body["current"]["reason_label"] == "项目默认（基座）"
    assert body["current"]["model"]["kind"] == "base"
    assert "未使用本项目数据微调" in body["current"]["model"]["description"]
    base_opt = next(o for o in body["model_options"] if o["model_id"] == "base-sam3")
    assert base_opt["kind"] == "base" and base_opt["bindable_classes"] == ["person"]

    _fake_delta(cfg, mr, "proj-model", classes=("person",), status="adopted",
                source={"project_id": p["id"], "data_fingerprint": "fp-proj",
                        "classes": ["person"],
                        "counts": {"train": 10, "val": 3, "gate": 4}})
    r = client.get(f"/api/projects/{p['id']}/model-state")
    options = r.json()["model_options"]
    opt = next(o for o in options if o["model_id"] == "proj-model")
    assert opt["kind"] == "project_train"
    assert "本项目训练" in opt["description"] and "person" in opt["description"]
    r = client.post(f"/api/projects/{p['id']}/model-select",
                    json={"model_id": "proj-model", "reason": "手动选择"})
    assert r.status_code == 200
    assert r.json()["classes"] == ["person"]
    r = client.get(f"/api/projects/{p['id']}/model-state")
    cur = r.json()["current"]
    assert cur["model_id"] == "proj-model"
    assert cur["source_label"] == "手动选择"
    assert cur["model"]["kind"] == "project_train"
    assert "本项目训练" in cur["model"]["description"]
    r = client.get(f"/api/projects/{p['id']}/model-display")
    assert r.status_code == 200
    assert r.json()["models"][0]["model_id"] == "proj-model"
    assert r.json()["models"][0]["source_label"] == "手动选择"
    r = client.post(f"/api/projects/{p['id']}/model-rollback",
                    json={"class_name": "*", "reason": "手动回退基座"})
    assert r.status_code == 200
    assert mr.get_binding(p["id"], "person")["model_id"] == mr.BASE_MODEL_ID
    r = client.get(f"/api/projects/{p['id']}/model-state")
    assert r.json()["current"]["source_label"] == "手动回滚"
    assert r.json()["current"]["reason_label"] == "手动回滚"

    r = client.post(f"/api/projects/{p['id']}/training-runs", json={"trigger": "manual"})
    assert r.status_code == 200
    data = r.json()
    assert data["created"] is True
    run_id = data["run"]["id"]
    r = client.get(f"/api/projects/{p['id']}/training-runs")
    assert r.status_code == 200 and r.json()["runs"][0]["id"] == run_id
    assert r.json()["runs"][0]["progress"] == {}
    r = client.get(f"/api/training-runs/{run_id}")
    assert r.status_code == 200 and r.json()["run"]["state"] == "queued"
    r = client.post(f"/api/projects/{p['id']}/training-runs", json={"trigger": "manual"})
    assert r.status_code == 200 and r.json()["created"] is False

    _fake_delta(cfg, mr, "api-model", classes=("person",), status="adopted",
                source={"project_id": p["id"], "data_fingerprint": "x"})
    r = client.post("/api/models/api-model/share", json={"reason": "ok"})
    assert r.status_code == 200 and r.json()["model"]["scope"] == "shared"
    r = client.get("/api/models/shared")
    assert r.status_code == 200
    assert [m["model_id"] for m in r.json()["models"]] == ["api-model"]
    r = client.post("/api/models/api-model/retract", json={"reason": "bye"})
    assert r.status_code == 200 and r.json()["status"] == "retired"
    r = client.post("/api/models/gc", json={"dry_run": True, "retention_days": 0})
    assert r.status_code == 200 and r.json()["dry_run"] is True


def test_runner_claim_single_concurrency_and_daily_quota(env):
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "model_training_runner_test", root / "scripts/model_training_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mt, db, cfg = env["mt"], env["db"], env["cfg"]
    p, imgdir = _project(env, name="conc")
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    r1 = mt.request_run(p["id"], trigger="manual")
    p2, imgdir2 = _project(env, name="conc2")
    _make_manual_dataset(env, p2["id"], imgdir2, n_train=6, n_val=3, n_test=4)
    r2 = mt.request_run(p2["id"], trigger="manual")
    assert r1["created"] and r2["created"]
    first = mod.claim_next(cfg)
    assert first == r1["run"]["id"]
    assert mod.claim_next(cfg) is None
    db.execute("UPDATE training_run SET state='done', finished_at=started_at+5 WHERE id=?",
               (first,))
    second = mod.claim_next(cfg)
    assert second == r2["run"]["id"]
    db.execute("UPDATE training_run SET state='done', finished_at=started_at+5 WHERE id=?",
               (second,))
    cfg.training["max_daily_runs"] = 2
    p3, imgdir3 = _project(env, name="conc3")
    _make_manual_dataset(env, p3["id"], imgdir3, n_train=6, n_val=3, n_test=4)
    r3 = mt.request_run(p3["id"], trigger="manual")
    assert r3["created"]
    assert mod.claim_next(cfg) is None


def test_multiclass_model_bindings_resolve_one_model_for_task(env):
    mr, cfg = env["mr"], env["cfg"]
    p, _ = _project(env, name="taskbind",
                    classes=[("person", "person"), ("car", "car"), ("boat", "boat")])
    _fake_delta(cfg, mr, "multi-1", classes=("person", "car"), status="adopted",
                source={"project_id": p["id"], "data_fingerprint": "fp"})
    mr.bind_model(p["id"], "multi-1", class_name="person", cfg=cfg)
    mr.bind_model(p["id"], "multi-1", class_name="car", cfg=cfg)
    assert mr.bindings_for_task(p["id"], ["person", "car"]) == {
        "person": "multi-1", "car": "multi-1"}
    # boat 未绑定回退项目默认基座；混合模型时任务级整体回退基座
    assert mr.bindings_for_task(p["id"], ["person", "boat"]) == {
        "person": "multi-1", "boat": "base-sam3"}


# --------------------------------------------------------------------------- #
# Agent 模型操作工具：状态 / 选择 / 回滚 / 训练 / 自动化（确认后执行）
# --------------------------------------------------------------------------- #

def _agent_registry(env, monkeypatch, project_id):
    from annotate_ag.agent import tools as tools_module
    from annotate_ag.agent.tools import ToolContext, ToolRegistry

    monkeypatch.setattr(tools_module, "get_config", lambda: env["cfg"])
    return ToolRegistry(ToolContext(project_id=project_id))


def _agent_loop(env, project_id):
    from annotate_ag.agent.loop import AgentLoop

    session = env["repo"].create_session(project_id, "模型操作")
    return AgentLoop(session["id"])


def test_agent_model_state_select_and_rollback_confirmation(env, monkeypatch):
    mr, repo = env["mr"], env["repo"]
    p, _ = _project(env, name="agent_model")
    _fake_delta(
        env["cfg"], mr, "agent-model", classes=("person",), status="adopted",
        source={"project_id": p["id"], "data_fingerprint": "fp-agent",
                "classes": ["person"],
                "counts": {"train": 6, "val": 3, "gate": 3}},
    )
    reg = _agent_registry(env, monkeypatch, p["id"])

    state = reg.execute("get_model_state", {})
    assert state["ok"] is True, state
    assert state["current"]["model_id"] == mr.BASE_MODEL_ID
    assert state["current"]["source_label"] == "项目默认（基座）"
    assert state["current_models"][0]["source_label"] == "项目默认（基座）"
    opt = next(o for o in state["model_options"] if o["model_id"] == "agent-model")
    assert "本项目训练" in opt["description"]
    assert opt["bindable_classes"] == ["person"]

    pending = reg.execute("select_model", {
        "model_id": "agent-model", "reason": "评估后选择",
    })
    assert pending["ok"] is True, pending
    assert pending["needs_confirmation"] is True
    assert pending["action"] == "select_model"
    assert pending["model_id"] == "agent-model"
    assert pending["classes"] == ["person"]
    # 仅生成确认卡片，不提前改绑定
    assert mr.get_binding(p["id"], "person") is None

    loop = _agent_loop(env, p["id"])
    result = loop._resolve_select_model(True, pending)
    assert result["ok"] is True, result
    binding = mr.get_binding(p["id"], "person")
    assert binding["model_id"] == "agent-model"
    assert binding["source"] == "agent"
    state2 = reg.execute("get_model_state", {})
    assert state2["current"]["model_id"] == "agent-model"
    assert state2["current"]["source_label"] == "Agent 选择"
    assert any(g["model_id"] == "agent-model"
               and g["source_label"] == "Agent 选择"
               for g in state2["current_models"])

    # 同模型重复选择直接返回未变化，不弹卡片
    same = reg.execute("select_model", {"model_id": "agent-model"})
    assert same["ok"] is True and same["changed"] is False
    assert not same.get("needs_confirmation")

    # 用户取消回滚不改变绑定
    rollback = reg.execute("rollback_model", {"reason": "恢复基座"})
    assert rollback["needs_confirmation"] is True
    assert rollback["action"] == "rollback_model"
    assert rollback["current"]["model_id"] == "agent-model"
    canceled = loop._resolve_rollback_model(False, rollback)
    assert canceled["cancelled"] is True
    assert mr.get_binding(p["id"], "person")["model_id"] == "agent-model"

    done = loop._resolve_rollback_model(True, rollback)
    assert done["ok"] is True, done
    binding = mr.get_binding(p["id"], "person")
    assert binding["model_id"] == mr.BASE_MODEL_ID
    assert binding["source"] == "agent_rollback"
    state3 = reg.execute("get_model_state", {})
    assert state3["current"]["source_label"] == "Agent 回滚"
    assert reg.execute("rollback_model", {})["changed"] is False


def test_agent_start_training_and_status_tools(env, monkeypatch):
    from annotate_ag import db

    mt = env["mt"]
    p, imgdir = _project(env, name="agent_train")
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    reg = _agent_registry(env, monkeypatch, p["id"])

    state = reg.execute("get_model_state", {})
    assert state["ok"] is True, state
    assert state["training"]["can_manual"] is True
    assert state["training"]["covered_classes"] == ["person"]
    assert state["training"]["confirmed_images"] == 13

    pending = reg.execute("start_training", {"reason": "数据已确认"})
    assert pending["ok"] is True, pending
    assert pending["needs_confirmation"] is True
    assert pending["action"] == "start_training"
    assert pending["training"]["confirmed_images"] == 13
    assert pending["training"]["covered_classes"] == ["person"]
    assert pending["training"]["counts"]["train"] == 6
    # 确认前不入队
    assert int(db.query_scalar("SELECT COUNT(*) FROM training_run")) == 0

    loop = _agent_loop(env, p["id"])
    res = loop._resolve_start_training(True, pending)
    assert res["ok"] is True and res["created"] is True, res
    assert res["confirmed"] is True
    assert "不要声称" in res["note"] or "不要再声称" in res["note"]
    assert res["state"] == "queued"

    status = reg.execute("get_training_status", {})
    assert status["ok"] is True, status
    assert status["run"]["id"] == res["run_id"]
    assert status["run"]["state"] == "queued"
    assert status["run"]["classes"] == ["person"]
    detail = reg.execute("get_training_status", {"run_id": res["run_id"]})
    assert detail["run"]["id"] == res["run_id"]

    # 已有活动训练时再次提交应明确失败
    again = reg.execute("start_training", {})
    assert again["ok"] is False
    assert "已有训练任务" in again["error"]
    # 取消确认不会创建训练
    canceled = loop._resolve_start_training(False, pending)
    assert canceled["cancelled"] is True


def test_agent_set_model_automation_confirmation(env, monkeypatch):
    router = env["router"]
    p, _ = _project(env, name="agent_auto")
    reg = _agent_registry(env, monkeypatch, p["id"])

    pending = reg.execute("set_model_automation", {
        "project_auto_route": False,
        "project_auto_train": False,
        "global_auto_route": True,
    })
    assert pending["ok"] is True, pending
    assert pending["needs_confirmation"] is True
    assert pending["action"] == "set_model_automation"
    changes = {(c["scope"], c["key"]) for c in pending["automation"]["changes"]}
    assert changes == {("project", "auto_route"), ("project", "auto_train"),
                       ("global", "auto_route")}
    # 确认前不生效
    assert env["mt"].project_auto_train_enabled(p["id"]) is True
    assert router.global_auto_route_enabled() is False

    loop = _agent_loop(env, p["id"])
    res = loop._resolve_set_model_automation(True, pending)
    assert res["ok"] is True, res
    assert router.project_auto_route_enabled(p["id"]) is False
    assert env["mt"].project_auto_train_enabled(p["id"]) is False
    assert router.global_auto_route_enabled() is True

    same = reg.execute("set_model_automation", {"project_auto_route": False})
    assert same["ok"] is True and same["changed"] is False
    assert reg.execute("set_model_automation", {})["ok"] is False


def test_api_training_hint_threshold_active_and_already_trained(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from annotate_ag.api import models as models_api

    mt, db = env["mt"], env["db"]
    p, imgdir = _project(env, name="hint")
    app = FastAPI()
    app.include_router(models_api.router, prefix="/api")
    client = TestClient(app)

    r = client.get(f"/api/projects/{p['id']}/training-hint")
    assert r.status_code == 200
    hint = r.json()
    assert hint["ready"] is False
    assert hint["confirmed_images"] == 0
    assert hint["message"]

    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    r = client.get(f"/api/projects/{p['id']}/training-hint")
    hint = r.json()
    assert hint["ready"] is True, hint
    assert hint["can_manual"] is True
    assert hint["confirmed_images"] == 13
    assert hint["covered_classes"] == ["person"]
    assert "已确认 13 张" in hint["message"]
    assert "Agent" in hint["message"]
    assert hint["already_trained"] is False

    # 已入队/训练中时不再提示可微调
    r = client.post(f"/api/projects/{p['id']}/training-runs", json={"trigger": "manual"})
    assert r.status_code == 200 and r.json()["created"] is True
    run_id = r.json()["run"]["id"]
    hint = client.get(f"/api/projects/{p['id']}/training-hint").json()
    assert hint["ready"] is False
    assert hint["active_run"]["id"] == run_id
    assert "排队" in hint["message"] or "训练中" in hint["message"]

    # 相同数据指纹完成后不再提示可微调
    env["db"].execute(
        "UPDATE training_run SET state='done', finished_at=? WHERE id=?",
        (db.now(), run_id),
    )
    hint = client.get(f"/api/projects/{p['id']}/training-hint").json()
    assert hint["ready"] is False
    assert hint["already_trained"] is True
    assert "已完成微调" in hint["message"]

    r = client.get("/api/projects/not-exist/training-hint")
    assert r.status_code == 404
