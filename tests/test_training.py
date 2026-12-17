"""模型记忆阶段 4：导入数据训练集、训练队列、闸门、共享池与 GC。"""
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
            "model_memory.enabled": True,
            "model_memory.registry_root": str(self.registry),
            "model_memory.auto_train": False,
            "model_memory.training.work_root": str(self.root / "training_work"),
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


@pytest.fixture
def env(tmp_path, monkeypatch):
    from annotate_ag import config, db
    from annotate_ag.services import model_registry as mr
    from annotate_ag.services import model_router as router_mod
    from annotate_ag.services import repository as repo
    from annotate_ag.services import model_training as mt
    from annotate_ag.services import training_data as td

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(config, "get_config", lambda: cfg)
    monkeypatch.setattr(db, "get_config", lambda: cfg)
    db.init_db()
    mr.ensure_base(cfg)
    router_mod.set_setting("auto_route", False)
    router_mod.set_setting("auto_train", False)
    return {"cfg": cfg, "db": db, "mr": mr, "router": router_mod,
            "repo": repo, "mt": mt, "td": td}


def _project(env, name="proj", class_name="person", name_en="pedestrian"):
    imgdir = env["cfg"].root / f"imgs_{name}"
    imgdir.mkdir(exist_ok=True)
    p = env["repo"].create_project(name, str(imgdir))
    env["repo"].add_class(p["id"], name=class_name, name_en=name_en)
    env["mr"].ensure_default_binding(p["id"], env["cfg"])
    return p, imgdir


def _image(env, project_id, imgdir, name, split="", status="verified",
           sha1=None, boxes=None, source="imported", create_file=True):
    from PIL import Image

    path = imgdir / name
    if create_file:
        Image.new("RGB", (64, 64), (10, 20, 30)).save(path)
    img_id = env["db"].insert("image", {
        "project_id": project_id, "rel_path": name, "abs_path": str(path),
        "width": 64, "height": 64,
        "sha1": sha1 if sha1 is not None else hashlib.sha1(name.encode()).hexdigest(),
        "size_bytes": 10, "mtime": 0.0, "split": split, "status": status,
        "created_at": 1.0,
    })
    cid = env["db"].query_scalar(
        "SELECT id FROM class_label WHERE project_id=? LIMIT 1", (project_id,))
    for b in boxes if boxes is not None else [[5, 5, 25, 25]]:
        env["db"].insert("annotation", {
            "image_id": img_id, "class_id": cid,
            "bbox_x1": b[0], "bbox_y1": b[1], "bbox_x2": b[2], "bbox_y2": b[3],
            "area": max(1.0, (b[2] - b[0]) * (b[3] - b[1])),
            "polygon_json": "[[5,5],[25,5],[25,25]]",
            "source": source, "created_at": 1.0, "updated_at": 1.0,
        })
    return img_id


def _make_manual_dataset(env, project_id, imgdir, n_train=6, n_val=3, n_test=4,
                         prefix="im", status="verified", source="manual", sha_prefix="s"):
    ids = []
    for i in range(n_train):
        ids.append(_image(env, project_id, imgdir, f"{prefix}_tr_{i}.png", split="train",
                          status=status, source=source, sha1=f"{sha_prefix}{i}"))
    for i in range(n_val):
        ids.append(_image(env, project_id, imgdir, f"{prefix}_va_{i}.png", split="val",
                          status=status, source=source, sha1=f"{sha_prefix}v{i}"))
    for i in range(n_test):
        ids.append(_image(env, project_id, imgdir, f"{prefix}_te_{i}.png", split="test",
                          status=status, source=source, sha1=f"{sha_prefix}t{i}"))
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
# 数据筛选 / split / 泄漏 / 负样本 / 指纹
# --------------------------------------------------------------------------- #

def test_training_data_filter_split_leakage_and_negatives(env):
    td = env["td"]
    p, imgdir = _project(env)
    ids = set()
    # 显式 split；同一序列前缀 seq 跨 train/test，必须整体进 gate
    for i in range(6):
        ids.add(_image(env, p["id"], imgdir, f"seq_{i}.png", split="train" if i % 2 == 0 else "test"))
    for i in range(4):
        ids.add(_image(env, p["id"], imgdir, f"va_{i}.png", split="val"))
    # 自动标注排除（即使 split=train）
    _image(env, p["id"], imgdir, "auto_1.png", split="train",
           status="manual", source="auto")
    # 普通未标注空图不能当负样本
    _image(env, p["id"], imgdir, "empty_unlabeled.png", split="train",
           status="unlabeled", boxes=[])
    # 导入空图负样本（train）
    import_neg = []
    for i in range(4):
        import_neg.append(_image(env, p["id"], imgdir, f"neg_{i}.png", split="train",
                                 status="imported", boxes=[]))
    data = td.select_dataset(p["id"], "person", min_gate=3, min_val=2)
    assert data["excluded_auto_annotations"] == 1
    rels = {r["rel_path"] for r in data["images"]}
    assert "auto_1.png" not in rels
    assert "empty_unlabeled.png" not in rels
    by_split = {s: {r["rel_path"] for r in data["images"] if r["split"] == s and not r["negative"]}
                for s in ("train", "val", "gate")}
    # seq 组整体进 gate，不跨集合
    for r in data["images"]:
        if r["rel_path"].startswith("seq_"):
            assert r["split"] == "gate", r
    # 训练/验证/gate 的 group 两两不相交
    groups = {s: {r["group"] for r in data["images"] if r["split"] == s} for s in by_split}
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["gate"])
    assert not (groups["val"] & groups["gate"])
    # val 显式保留
    assert len(by_split["val"]) == 4
    # 负样本只来自导入/复核空图，训练负样本 <= 20% 训练正样本
    train_pos = data["positive_counts"]["train"]
    train_negs = [r for r in data["images"] if r["split"] == "train" and r["negative"]]
    assert len(train_negs) <= int(train_pos * 0.2)
    for r in data["images"]:
        if r["negative"]:
            assert r["rel_path"].startswith("neg_")
            assert r["split"] == "train"
    # 指纹稳定且随标注变化
    data2 = td.select_dataset(p["id"], "person", min_gate=3, min_val=2)
    assert data2["data_fingerprint"] == data["data_fingerprint"]
    _image(env, p["id"], imgdir, "new_tr.png", split="train")
    data3 = td.select_dataset(p["id"], "person", min_gate=3, min_val=2)
    assert data3["data_fingerprint"] != data["data_fingerprint"]


def test_build_dataset_bbox_only_single_class_prompt(env):
    td = env["td"]
    p, imgdir = _project(env, name="build", class_name="car", name_en="sedan")
    _make_manual_dataset(env, p["id"], imgdir, n_train=5, n_val=3, n_test=3)
    work = env["cfg"].root / "work_build"
    manifest = td.build_dataset(p["id"], "car", work, min_gate=3, min_val=2)
    assert manifest["prompt"] == "sedan"
    assert manifest["prompt_fallback_used"] is False
    assert manifest["annotation_modality"] == "bbox-only"
    coco = json.loads((work / "data/ann/train.json").read_text())
    assert len(coco["categories"]) == 1 and coco["categories"][0]["name"] == "sedan"
    assert all(a["segmentation"] == [] for a in coco["annotations"])
    assert len(manifest["gate"]) >= 3
    assert len(manifest["val_eval"]) >= 2
    val_coco = json.loads((work / "data/ann/val.json").read_text())
    assert [im["id"] for im in val_coco["images"]] == list(range(len(val_coco["images"])))
    assert {a["image_id"] for a in val_coco["annotations"]} <= {
        im["id"] for im in val_coco["images"]}
    # 缺失 name_en 时回退 name 并记录
    p2, imgdir2 = _project(env, name="fallback", class_name="boat", name_en="")
    _make_manual_dataset(env, p2["id"], imgdir2, n_train=5, n_val=3, n_test=3)
    work2 = env["cfg"].root / "work_fallback"
    m2 = td.build_dataset(p2["id"], "boat", work2, min_gate=3, min_val=2)
    assert m2["prompt"] == "boat" and m2["prompt_fallback_used"] is True


# --------------------------------------------------------------------------- #
# 队列：100 张门槛、auto_train 开关、去重/冷却、状态
# --------------------------------------------------------------------------- #

def test_request_run_threshold_auto_switch_cooldown_and_dedup(env):
    mt = env["mt"]
    p, imgdir = _project(env)
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    # auto_train 关闭：自动触发不训练；手动可创建
    r_auto = mt.request_run(p["id"], "person", trigger="label_growth")
    assert not r_auto["created"] and "auto_train" in r_auto["reason"]
    state = mt.training_state(p["id"])
    c = state["classes"][0]
    assert c["eligible_images"] == 13
    assert c["min_images"] == 100
    assert c["status"] == "not_ready"
    assert "13/100" in c["reason"]

    mt.set_global_auto_train(True)
    assert mt.auto_train_allowed(p["id"])
    # 自动触发：13 < 100 拒绝
    r_auto = mt.request_run(p["id"], "person", trigger="label_growth")
    assert not r_auto["created"] and "不足" in r_auto["reason"]
    # 手动创建成功
    r_manual = mt.request_run(p["id"], "person", trigger="manual")
    assert r_manual["created"] and r_manual["run"]["state"] == "queued"
    # 已有排队任务时去重
    again = mt.request_run(p["id"], "person", trigger="manual")
    assert not again["created"] and "已有" in again["reason"]
    # 标记完成 -> 同指纹 done 去重；冷却期内自动触发拒绝
    rid = r_manual["run"]["id"]
    env["db"].execute("UPDATE training_run SET state='done', finished_at=? WHERE id=?",
                      (1.0, rid))
    dup = mt.request_run(p["id"], "person", trigger="manual")
    assert not dup["created"] and "指纹" in dup["reason"]
    # 新数据 -> 新指纹；冷却期拒绝自动触发，但允许手动
    _image(env, p["id"], imgdir, "extra_tr.png", split="train")
    cool = mt.request_run(p["id"], "person", trigger="label_growth")
    assert not cool["created"] and "冷却" in cool["reason"]
    manual2 = mt.request_run(p["id"], "person", trigger="manual")
    assert manual2["created"]
    # 项目关闭自动训练
    mt.set_project_auto_train(p["id"], False)
    assert not mt.auto_train_allowed(p["id"])
    env["db"].execute("UPDATE training_run SET state='done' WHERE id=?", (manual2["run"]["id"],))
    _image(env, p["id"], imgdir, "extra_tr2.png", split="train")
    off = mt.request_run(p["id"], "person", trigger="label_growth")
    assert not off["created"] and "auto_train" in off["reason"]


def test_maybe_enqueue_uses_shared_model_before_training(env, monkeypatch):
    mt, router = env["mt"], env["router"]
    p, imgdir = _project(env, name="reuse")
    # 共享模型（来源项目不同且不与本项目重叠）
    _fake_delta(env["cfg"], env["mr"], "shared-1", classes=("person",),
                scope="shared", status="adopted",
                source={"project_id": "other-proj", "data_fingerprint": "fp",
                        "image_shas": ["x1"], "groups": ["g1"]})
    monkeypatch.setattr(env["td"], "labeled_image_counts", lambda pid: {"person": 100})
    called = {}
    monkeypatch.setattr(router, "enqueue_async",
                        lambda pid, trigger="manual": called.setdefault("trigger", trigger) and 77)
    mt.set_global_auto_train(True)
    out = mt.maybe_enqueue_on_labels(p["id"], cfg=env["cfg"])
    assert out and out[0]["action"] == "reuse_shared"
    assert called["trigger"] == "shared_reuse"
    assert env["db"].query_scalar("SELECT COUNT(*) FROM training_run") == 0


# --------------------------------------------------------------------------- #
# 执行、闸门、注册与自动绑定
# --------------------------------------------------------------------------- #

def _fake_trainer(work: Path, prompt: str, config: dict) -> Path:
    import torch

    ckpt_dir = work / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best = ckpt_dir / "best.pt"
    torch.save({"model": {"head.weight": torch.ones(2, 2)}}, str(best))
    return best


def _gate_result(passed: bool, threshold=0.55):
    return {
        "passed": passed, "class_name": "person", "candidate_model_id": "x",
        "threshold": threshold, "base_threshold": 0.35,
        "candidate": {"ap50": 0.9, "f1": 0.88, "threshold": threshold},
        "base": {"ap50": 0.5, "f1": 0.5, "threshold": 0.35},
        "delta_ap50": 0.4, "delta_f1": 0.38, "cand_calib_f1": 0.9,
        "val_images": 3, "gate_images": 4, "gate_boxes": 4,
        "gain_min": 0.02, "drop_max": 0.01,
    }


def test_process_run_gate_pass_registers_and_auto_binds(env, monkeypatch):
    mt, mr, router = env["mt"], env["mr"], env["router"]
    p, imgdir = _project(env)
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    r = mt.request_run(p["id"], "person", trigger="manual")
    assert r["created"]
    monkeypatch.setattr(mt, "evaluate_candidate_gate",
                        lambda *a, **k: _gate_result(True, 0.55))
    router.set_setting("auto_route", True)
    done = mt.process_run(r["run"]["id"], cfg=env["cfg"], trainer=_fake_trainer)
    assert done["state"] == "done" and done["gate_passed"] == 1
    assert done["model_id"].startswith("tr-")
    root = env["cfg"].registry
    manifest = mr.load_manifest(root, done["model_id"])
    assert manifest["status"] == "adopted"
    assert manifest["artifact_type"] == "delta"
    assert manifest["calibrated_thresholds"]["person"] == pytest.approx(0.55)
    assert (root / "models" / done["model_id"] / "delta.safetensors").exists()
    # safetensors 已登记且 source 带数据指纹/来源
    art = next(a for a in mr.list_artifacts() if a["model_id"] == done["model_id"])
    assert art["status"] == "adopted" and art["scope"] == "project"
    assert art["source_json"]["data_fingerprint"] == done["data_fingerprint"]
    assert art["source_json"]["project_id"] == p["id"]
    assert art["source_json"]["image_shas"]
    b = mr.get_binding(p["id"], "person")
    assert b["model_id"] == done["model_id"] and b["source"] == "auto"
    assert b["threshold"] == pytest.approx(0.55)
    ev = env["db"].query_one("SELECT * FROM model_eval_run WHERE model_id=?",
                             (done["model_id"],))
    assert ev is not None and ev["passed"] == 1


def test_process_run_gate_reject_keeps_base(env, monkeypatch):
    mt, mr = env["mt"], env["mr"]
    p, imgdir = _project(env, name="reject")
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    r = mt.request_run(p["id"], "person", trigger="manual")
    monkeypatch.setattr(mt, "evaluate_candidate_gate",
                        lambda *a, **k: _gate_result(False, 0.5))
    done = mt.process_run(r["run"]["id"], cfg=env["cfg"], trainer=_fake_trainer)
    assert done["state"] == "done" and done["gate_passed"] == 0
    art = next(a for a in mr.list_artifacts() if a["model_id"] == done["model_id"])
    assert art["status"] == "candidate"
    assert mr.get_binding(p["id"], "person") is None
    assert mr.get_binding(p["id"], "*")["model_id"] == mr.BASE_MODEL_ID


def test_process_run_trainer_failure_marks_failed(env):
    mt = env["mt"]
    p, imgdir = _project(env, name="fail")
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    r = mt.request_run(p["id"], "person", trigger="manual")

    def broken(work, prompt, config):
        raise RuntimeError("训练崩了")

    done = mt.process_run(r["run"]["id"], cfg=env["cfg"], trainer=broken)
    assert done["state"] == "failed" and "训练崩了" in done["error"]


# --------------------------------------------------------------------------- #
# 共享池：授权、脱敏、重叠、绑定闸门、撤回、GC
# --------------------------------------------------------------------------- #

def test_share_bind_gate_overlap_retract_and_gc(env):
    mr, db = env["mr"], env["db"]
    cfg = env["cfg"]
    pa, da = _project(env, name="src")
    ida = _image(env, pa["id"], da, "a_1.png", split="train", sha1="shared-sha")
    # 来源模型（project scope + adopted + source 元数据）
    with open(da / "a_1.png", "rb") as f:
        pass
    _fake_delta(cfg, mr, "src-model", classes=("person",), scope="project",
                source={"project_id": pa["id"], "class_name": "person",
                        "data_fingerprint": "fp1", "prompt": "person",
                        "image_shas": ["shared-sha"], "groups": ["a/a"],
                        "project_secret_path": "/secret/raw"})
    # 项目私有模型不能绑到其他项目
    pb, dbir = _project(env, name="dst")
    with pytest.raises(mr.ModelRegistryError, match="私有"):
        mr.bind_model(pb["id"], "src-model", class_name="person", cfg=cfg)
    # 未共享不能进共享列表；显式授权后可列出且 source 脱敏
    assert mr.shared_models() == []
    mr.share_model("src-model", reason="approved", cfg=cfg)
    shared = mr.shared_models(cfg=cfg)
    assert [s["model_id"] for s in shared] == ["src-model"]
    assert "project_secret_path" not in json.dumps(shared[0])
    assert "image_shas" not in json.dumps(shared[0])
    assert "project_id" not in (shared[0]["source_json"] or {})
    # 目标项目 B 有重复图：重叠检测命中
    _image(env, pb["id"], dbir, "dup.png", split="val", sha1="shared-sha")
    ov = mr.shared_overlap("src-model", pb["id"], cfg=cfg)
    assert ov["overlap"] and ov["sha_overlap"] == 1
    # 绑定前没有目标项目闸门 -> 拒绝
    with pytest.raises(mr.ModelRegistryError, match="闸门"):
        mr.bind_model(pb["id"], "src-model", class_name="person", cfg=cfg)
    now = db.now()
    db.insert("model_eval_run", {
        "model_id": "src-model", "project_id": pb["id"], "class_name": "person",
        "probe_ids_json": "[]", "ap50": 0.8, "f1": 0.8, "threshold": 0.5,
        "passed": 1, "details_json": "{}", "created_at": now,
    })
    # 即使有闸门，重叠仍拒绝
    with pytest.raises(mr.ModelRegistryError, match="重叠"):
        mr.bind_model(pb["id"], "src-model", class_name="person", cfg=cfg)
    # 目标项目 C 无重叠：有闸门后可绑定
    pc, dc = _project(env, name="dst2")
    _image(env, pc["id"], dc, "c_1.png", split="val", sha1="other-sha")
    assert not mr.shared_overlap("src-model", pc["id"], cfg=cfg)["overlap"]
    db.insert("model_eval_run", {
        "model_id": "src-model", "project_id": pc["id"], "class_name": "person",
        "probe_ids_json": "[]", "ap50": 0.85, "f1": 0.82, "threshold": 0.5,
        "passed": 1, "details_json": "{}", "created_at": now,
    })
    mr.bind_model(pc["id"], "src-model", class_name="person", cfg=cfg)
    assert mr.get_binding(pc["id"], "person")["model_id"] == "src-model"
    # 撤回：标 retired，所有绑定回退基座，写历史
    res = mr.retract_model("src-model", reason="revoked", cfg=cfg)
    assert res["status"] == "retired"
    assert any(x["project_id"] == pc["id"] for x in res["reverted_bindings"])
    b = mr.get_binding(pc["id"], "person")
    assert b["model_id"] == mr.BASE_MODEL_ID and b["source"] == "retract"
    assert mr.shared_models(cfg=cfg) == []
    with pytest.raises(mr.ModelRegistryError, match="退役"):
        mr.bind_model(pc["id"], "src-model", class_name="person", cfg=cfg)
    # GC：保留期内跳过；到期后归档 manifest/审计并删除目录与 DB 行
    db.execute("UPDATE model_artifact SET updated_at=? WHERE model_id='src-model'", (1.0,))
    dry = mr.gc_models(dry_run=True, cfg=cfg, retention_days=0)
    assert [r["model_id"] for r in dry["removed"]] == ["src-model"]
    assert (cfg.registry / "models/src-model").exists()
    done = mr.gc_models(dry_run=False, cfg=cfg, retention_days=0)
    assert [r["model_id"] for r in done["removed"]] == ["src-model"]
    archive = Path(done["removed"][0]["archive"])
    assert archive.exists()
    arch = json.loads(archive.read_text())
    assert arch["manifest"]["model_id"] == "src-model"
    assert arch["events"]
    assert not (cfg.registry / "models/src-model").exists()
    assert db.query_one("SELECT 1 FROM model_artifact WHERE model_id='src-model'") is None
    ev = db.query_one("SELECT * FROM model_share_event WHERE model_id='src-model' "
                      "AND action='gc'")
    assert ev is not None


def test_gc_skips_bound_or_recent_models(env):
    mr, db = env["mr"], env["db"]
    cfg = env["cfg"]
    p, imgdir = _project(env, name="gc")
    _fake_delta(cfg, mr, "bound-model", classes=("person",), status="candidate")
    mr.bind_model(p["id"], "bound-model", class_name="person", cfg=cfg)
    db.execute("UPDATE model_artifact SET updated_at=? WHERE model_id='bound-model'", (1.0,))
    res = mr.gc_models(dry_run=False, cfg=cfg, retention_days=0)
    assert not any(r["model_id"] == "bound-model" for r in res["removed"])
    assert any(s["model_id"] == "bound-model" and s["reason"] == "binding"
               for s in res["skipped"])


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
    r1 = mt.request_run(p["id"], "person", trigger="manual")
    p2, imgdir2 = _project(env, name="conc2")
    _make_manual_dataset(env, p2["id"], imgdir2, n_train=6, n_val=3, n_test=4)
    r2 = mt.request_run(p2["id"], "person", trigger="manual")
    assert r1["created"] and r2["created"]
    first = mod.claim_next(cfg)
    assert first == r1["run"]["id"]
    # running 已存在：全局单并发，第二个任务不能领取
    assert mod.claim_next(cfg) is None
    db.execute("UPDATE training_run SET state='done', finished_at=started_at+5 WHERE id=?", (first,))
    second = mod.claim_next(cfg)
    assert second == r2["run"]["id"]
    db.execute("UPDATE training_run SET state='done', finished_at=started_at+5 WHERE id=?", (second,))
    # 每日次数上限
    cfg.training["max_daily_runs"] = 2
    p3, imgdir3 = _project(env, name="conc3")
    _make_manual_dataset(env, p3["id"], imgdir3, n_train=6, n_val=3, n_test=4)
    r3 = mt.request_run(p3["id"], "person", trigger="manual")
    assert r3["created"]
    assert mod.claim_next(cfg) is None


def test_api_training_and_shared_endpoints(env, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from annotate_ag.api import models as models_api

    mt, mr, cfg, db = env["mt"], env["mr"], env["cfg"], env["db"]
    p, imgdir = _project(env, name="api")
    _make_manual_dataset(env, p["id"], imgdir, n_train=6, n_val=3, n_test=4)
    app = FastAPI()
    app.include_router(models_api.router, prefix="/api")
    client = TestClient(app)

    # 自动训练开关
    r = client.get("/api/model-memory/auto-train")
    assert r.status_code == 200 and r.json()["enabled"] is False
    r = client.put("/api/model-memory/auto-train", json={"enabled": True})
    assert r.status_code == 200 and r.json()["enabled"] is True
    r = client.put(f"/api/projects/{p['id']}/training-automation", json={"enabled": False})
    assert r.status_code == 200 and r.json()["enabled"] is False
    assert mt.global_auto_train_enabled() and not mt.project_auto_train_enabled(p["id"])

    # model-state 带训练状态
    r = client.get(f"/api/projects/{p['id']}/model-state")
    assert r.status_code == 200
    body = r.json()
    assert body["training"]["classes"][0]["eligible_images"] == 13
    assert body["training"]["auto_train"]["project_enabled"] is False

    # 手动触发训练
    r = client.post(f"/api/projects/{p['id']}/training-runs",
                    json={"class_name": "person", "trigger": "manual"})
    assert r.status_code == 200
    data = r.json()
    assert data["created"] is True
    run_id = data["run"]["id"]
    r = client.get(f"/api/projects/{p['id']}/training-runs")
    assert r.status_code == 200 and r.json()["runs"][0]["id"] == run_id
    r = client.get(f"/api/training-runs/{run_id}")
    assert r.status_code == 200 and r.json()["run"]["state"] == "queued"
    # 重复触发幂等返回已有活动任务（不新建）
    r = client.post(f"/api/projects/{p['id']}/training-runs",
                    json={"class_name": "person", "trigger": "manual"})
    assert r.status_code == 200
    assert r.json()["created"] is False and r.json()["run"]["id"] == run_id

    # 共享/撤回/GC 接口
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
