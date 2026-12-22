"""视频项目模型记忆同步：确认轨道帧训练集、训练/闸门/绑定、任务模型解析、适配器 delta 切换。"""
from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest


class _VideoTrainingCfg:
    def __init__(self, root: Path):
        self.root = root
        self.data = root / "data"
        self.data.mkdir(parents=True, exist_ok=True)
        self.registry = root / "registry"
        self.ckpt = root / "sam3.pt"
        self.ckpt.write_bytes(b"fake-base-video-weights")
        self.training = {
            "enabled": True,
            "min_images": 20,
            "min_manual_images": 10,
            "min_val_images": 3,
            "min_gate_images": 5,
            "min_class_val_boxes": 1,
            "min_class_gate_boxes": 1,
            "cooldown_seconds": 0,
            "max_daily_runs": 10,
            "max_daily_gpu_minutes": 600,
            "epochs": 1,
            "lr": 8e-5,
            "wd": 0.1,
            "warmup": 0,
            "cooldown_steps": 0,
            "timescale": 1,
            "device": "cpu",
            "gate_gain_min": 0.02,
            "gate_drop_max": 0.01,
            "retention_days": 0,
            "max_video_frames": 200,
            "video_group_frames": 8,
            "work_root": str(root / "training_work"),
        }
        self.auto_train = False

    def get(self, key, default=None):
        values = {
            "paths.data_root": str(self.data),
            "paths.allowed_roots": [str(self.root)],
            "paths.sam3_checkpoint": str(self.ckpt),
            "model_memory.enabled": True,
            "model_memory.registry_root": str(self.registry),
            "model_memory.auto_train": self.auto_train,
            "model_memory.auto_route": False,
            "model_memory.router.enabled": False,
            "tasks.max_images_per_task": 200000,
            "tasks.max_videos_per_task": 100,
            "tasks.job_lease_seconds": 900,
            "tasks.video_job_lease_seconds": 900,
            "tasks.job_max_attempts": 3,
            "indexing.image_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".webp"],
            "indexing.video_extensions": [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"],
            "indexing.ignore_dirs": [],
            "indexing.workers": 1,
            "indexing.max_images": 200000,
            "indexing.max_videos": 100,
            "storage.thumbnail_size": 256,
            "storage.thumbnail_format": "WEBP",
            "storage.thumbnail_warmup_limit": 0,
            "worker.video.enabled": False,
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
    def db_path(self) -> Path:
        return self.data / "annotate.db"

    @property
    def data_root(self) -> Path:
        return self.data

    @property
    def allowed_roots(self) -> list[Path]:
        return [self.root]

    def subdir(self, *parts):
        p = self.data.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


def _make_video(path: Path, *, fps: float = 8.0, n_frames: int = 48,
                size: tuple[int, int] = (80, 64)) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size,
    )
    assert writer.isOpened()
    w, h = size
    try:
        for i in range(n_frames):
            frame = np.full((h, w, 3), (25, 30, 35), dtype=np.uint8)
            frame[10:30, 10:30] = (230, 230, 230)
            frame[20:50, 40:70] = (180, 180, 180)
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.fixture
def vtenv(tmp_path, monkeypatch):
    from annotate_ag import config, db

    cfg = _VideoTrainingCfg(tmp_path)
    monkeypatch.setattr(config, "get_config", lambda: cfg)
    modules = [
        "annotate_ag.db",
        "annotate_ag.services.storage",
        "annotate_ag.services.tasks",
        "annotate_ag.services.media",
        "annotate_ag.services.video_media",
        "annotate_ag.services.video_store",
        "annotate_ag.services.video_tasks",
        "annotate_ag.services.video_export",
        "annotate_ag.services.model_registry",
        "annotate_ag.services.model_router",
        "annotate_ag.services.model_training",
        "annotate_ag.services.training_data",
        "annotate_ag.services.video_training_data",
        "annotate_ag.api.projects",
        "annotate_ag.api.videos",
        "annotate_ag.api.internal_video",
        "annotate_ag.api.models",
    ]
    for name in modules:
        mod = importlib.import_module(name)
        if hasattr(mod, "get_config"):
            monkeypatch.setattr(mod, "get_config", lambda: cfg)
    import annotate_ag.api.projects as projects_api
    from annotate_ag.services import model_registry as mr
    from annotate_ag.services import model_router as router_mod
    from annotate_ag.services import model_training as mt
    from annotate_ag.services import repository as repo
    from annotate_ag.services import training_data as td
    from annotate_ag.services import video_store, video_tasks
    from annotate_ag.services import video_training_data as vtd

    monkeypatch.setattr(projects_api, "_warm_video_media", lambda _pid: None)
    db.init_db()
    mr.ensure_base(cfg)
    router_mod.set_setting("auto_train", False)
    router_mod.set_setting("auto_route", False)

    video_dir = tmp_path / "videos"
    _make_video(video_dir / "clip.mp4")
    classes = [
        projects_api.ClassIn(name="person", name_en="person", color="#22d3ee"),
        projects_api.ClassIn(name="car", name_en="car", color="#f97316"),
    ]
    created = projects_api.create_project(projects_api.ProjectIn(
        name="视频训练项目",
        root_dir=str(video_dir),
        paths=[str(video_dir / "clip.mp4")],
        media_type="video",
        classes=classes,
        video_options={
            "analysis_fps": 8, "max_side": 0, "proxy_mode": "never",
            "max_frames": 48,
        },
    ))
    project = created["project"]
    pid = project["id"]
    video = video_store.list_videos(pid, limit=2)[0]
    cid_person = int(db.query_scalar(
        "SELECT id FROM class_label WHERE project_id=? AND name='person'", (pid,)))
    cid_car = int(db.query_scalar(
        "SELECT id FROM class_label WHERE project_id=? AND name='car'", (pid,)))
    yield {
        "cfg": cfg, "db": db, "mr": mr, "router": router_mod, "mt": mt,
        "repo": repo, "td": td, "vtd": vtd, "video_store": video_store,
        "video_tasks": video_tasks, "projects_api": projects_api,
        "project": project, "pid": pid, "video": video,
        "video_id": int(video["id"]),
        "cid_person": cid_person, "cid_car": cid_car,
    }
    repo.delete_project(pid)
    shutil.rmtree(tmp_path / "data", ignore_errors=True)


def _frames(start: int, end: int, bbox: list[float]) -> list[dict]:
    return [{
        "frame_index": i, "orig_frame_index": i, "timestamp": i / 8.0,
        "bbox": list(bbox), "area": 400.0, "score": 0.9,
    } for i in range(start, end)]


def _add_confirmed_tracks(env) -> dict:
    """person/car 两条人工轨道（0..39 帧）+ 一条 auto 轨道（40..47 帧）。"""
    vs = env["video_store"]
    vid = env["video_id"]
    pid = env["pid"]
    person_tid = vs.insert_manual_track(
        vid, env["cid_person"], _frames(0, 40, [10, 10, 30, 30]),
        prompt="person", model="base-sam3",
    )
    car_tid = vs.insert_manual_track(
        vid, env["cid_car"], _frames(0, 40, [40, 20, 70, 50]),
        prompt="car", model="base-sam3",
    )
    task_id = "video-auto-task"
    env["db"].insert("task", {
        "id": task_id, "project_id": pid, "name": "auto",
        "spec_json": "{}", "state": "done", "total": 1, "created_at": 1.0,
    })
    auto_ids = vs.replace_auto_tracks(
        vid, env["cid_person"], task_id,
        [{"obj_id": 1, "frames": _frames(40, 48, [12, 12, 28, 28])}],
        prompt="person", model="sam3-video",
    )
    return {
        "person_tid": person_tid, "car_tid": car_tid,
        "auto_tid": auto_ids[0], "task_id": task_id,
    }


def _fake_trainer(work: Path, prompt: str, config: dict) -> Path:
    import torch

    ckpt_dir = work / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best = ckpt_dir / "best.pt"
    torch.save({"model": {"head.weight": torch.ones(2, 2)}}, str(best))
    return best


def _gate_result(class_decisions: dict[str, dict]) -> dict:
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
        "macro_ap50": 0.9, "macro_delta_ap50": 0.4,
        "gain_min": 0.02, "drop_max": 0.01,
        "min_class_val_boxes": 1, "min_class_gate_boxes": 1,
    }


def test_video_training_dataset_tracks_frames_groups_and_build(vtenv):
    from annotate_ag.services import video_store

    env = vtenv
    tracks = _add_confirmed_tracks(env)
    pid = env["pid"]
    tid = env["pid"]

    counts = env["td"].confirmed_image_counts(pid)
    assert counts["media_type"] == "video"
    assert counts["confirmed_frames"] == 40
    assert counts["confirmed_tracks"] == 2
    assert counts["per_class"] == {"person": 40, "car": 40}

    sel = env["td"].select_project_dataset(
        pid, min_gate=5, min_val=3, max_frames=200, group_frames=8,
    )
    assert sel["media_type"] == "video"
    assert [c["name"] for c in sel["classes"]] == ["person", "car"]
    assert sel["counts"]["train"] > 0
    assert sel["counts"]["val"] >= 3
    assert sel["counts"]["gate"] >= 5
    assert sel["confirmed_frames"] == 40
    assert sel["confirmed_tracks"] == 2
    assert sel["track_ids"] == sorted([tracks["person_tid"], tracks["car_tid"]])
    # 连续时间段（每 8 帧）为组，整组不跨 train/val/gate
    groups = {s: {r["group"] for r in sel["images"] if r["split"] == s}
              for s in ("train", "val", "gate")}
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["gate"])
    assert not (groups["val"] & groups["gate"])
    assert all(r["frame_index"] < 40 for r in sel["images"])
    assert all(len(r["boxes"]) == 2 for r in sel["images"])
    # bbox 已换算到分析帧坐标
    first = sel["images"][0]
    assert {tuple(b["bbox"]) for b in first["boxes"]} == {
        (10.0, 10.0, 30.0, 30.0), (40.0, 20.0, 70.0, 50.0),
    }

    # 采样上限：最多取 max_frames 帧
    small = env["td"].select_project_dataset(
        pid, min_gate=3, min_val=2, max_frames=16, group_frames=4,
    )
    assert len(small["images"]) <= 16
    assert small["confirmed_frames"] == 40
    fp = sel["data_fingerprint"]
    assert env["td"].select_project_dataset(
        pid, min_gate=5, min_val=3, max_frames=200, group_frames=8,
    )["data_fingerprint"] == fp

    # 确认 auto 轨道后确认帧数/指纹变化；取消确认后恢复
    video_store.verify_track(tracks["auto_tid"], True)
    counts2 = env["td"].confirmed_image_counts(pid)
    assert counts2["confirmed_frames"] == 48
    assert counts2["confirmed_tracks"] == 3
    assert env["td"].select_project_dataset(
        pid, min_gate=5, min_val=3, max_frames=200, group_frames=8,
    )["data_fingerprint"] != fp
    video_store.verify_track(tracks["auto_tid"], False)

    # 构建真实帧图片与多类 COCO/gate 集
    work = env["cfg"].root / "video_work"
    manifest = env["td"].build_dataset(
        pid, work, min_gate=5, min_val=3, max_frames=200, group_frames=8,
    )
    assert manifest["media_type"] == "video"
    assert manifest["classes"][0]["prompt"] == "person"
    assert manifest["confirmed_frames"] == 40
    assert manifest["video_ids"] == [env["video_id"]]
    assert manifest["track_ids"] == sorted([tracks["person_tid"], tracks["car_tid"]])
    assert manifest["groups"]
    assert all(0 <= i < 40 for i in manifest["frame_indices"])
    # train/val COCO、gate 图片文件真实存在
    for split in ("train", "val"):
        coco = json.loads(
            (work / "data" / "ann" / f"{split}.json").read_text(encoding="utf-8"))
        assert {c["name"] for c in coco["categories"]} == {"person", "car"}
        assert coco["images"], split
        for im in coco["images"]:
            assert (work / "images" / split / im["file_name"]).is_file()
    for row in manifest["gate"]:
        assert Path(row["image_path"]).is_file()
        assert row["gt_by_class"]["person"] and row["gt_by_class"]["car"]
    # 训练 work manifest 与数据集指纹
    trainer_manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    assert trainer_manifest["media_type"] == "video"
    assert trainer_manifest["data_fingerprint"] == manifest["data_fingerprint"]


def test_video_training_state_trigger_process_and_task_binding(vtenv, monkeypatch):
    from annotate_ag.api import models as models_api
    from annotate_ag.api import videos as videos_api
    from annotate_ag.video_schemas import VideoTrackPatch

    env = vtenv
    tracks = _add_confirmed_tracks(env)
    pid = env["pid"]
    mt, mr, cfg = env["mt"], env["mr"], env["cfg"]

    # 训练就绪度按确认帧口径
    state = mt.training_state(pid, cfg)
    assert state["media_type"] == "video"
    assert state["confirmed_unit"] == "帧"
    assert state["confirmed_frames"] == 40
    assert state["confirmed_tracks"] == 2
    assert state["can_manual"] is True
    assert state["covered_classes"] == ["person", "car"]
    hint = mt.training_hint(pid, cfg)
    assert hint["ready"] is True
    assert hint["media_type"] == "video"
    assert "已确认 40 帧" in hint["message"]

    # Agent 模型工具在视频项目按帧口径返回，并生成训练确认卡片（确认前不入队）
    from annotate_ag.agent import tools as tools_module
    from annotate_ag.agent.tools import ToolContext, ToolRegistry

    monkeypatch.setattr(tools_module, "get_config", lambda: cfg)
    reg = ToolRegistry(ToolContext(project_id=pid))
    agent_state = reg.execute("get_model_state", {})
    assert agent_state["ok"] is True, agent_state
    assert agent_state["training"]["media_type"] == "video"
    assert agent_state["training"]["confirmed_frames"] == 40
    assert agent_state["training"]["confirmed_tracks"] == 2
    assert agent_state["training"]["confirmed_unit"] == "帧"
    assert agent_state["training"]["covered_classes"] == ["person", "car"]
    pending = reg.execute("start_training", {"reason": "确认帧已足够"})
    assert pending["ok"] is True and pending["needs_confirmation"] is True
    assert pending["action"] == "start_training"
    assert pending["media_type"] == "video"
    assert pending["training"]["media_type"] == "video"
    assert pending["training"]["confirmed_frames"] == 40
    assert pending["training"]["confirmed_unit"] == "帧"
    assert int(env["db"].query_scalar("SELECT COUNT(*) FROM training_run")) == 0

    # 轨道确认触发自动训练（模拟前端 patch verified）
    cfg.auto_train = True
    env["router"].set_setting("auto_train", True)
    videos_api.patch_track(tracks["auto_tid"], VideoTrackPatch(verified=True))
    run_row = env["db"].query_one(
        "SELECT * FROM training_run WHERE project_id=? ORDER BY id DESC LIMIT 1", (pid,))
    assert run_row is not None
    assert run_row["trigger"] == "label_growth"
    assert json.loads(run_row["config_json"])["media_type"] == "video"
    env["db"].execute(
        "UPDATE training_run SET state='failed', error='test reset', finished_at=? WHERE id=?",
        (env["db"].now(), run_row["id"]),
    )
    cfg.auto_train = False
    env["router"].set_setting("auto_train", False)
    videos_api.patch_track(tracks["auto_tid"], VideoTrackPatch(verified=False))

    # 手动提交训练，跑一个假的 trainer + 闸门：person 通过、car 拒绝
    req = mt.request_run(pid, trigger="manual", cfg=cfg)
    assert req["created"] is True
    run_id = req["run"]["id"]
    assert req["run"]["config_json"]["media_type"] == "video"
    gate = _gate_result({
        "person": {"decision": "adopted", "threshold": 0.55},
        "car": {"decision": "rejected", "delta_ap50": -0.1, "delta_f1": -0.1},
    })
    monkeypatch.setattr(mt, "evaluate_candidate_gate", lambda *a, **k: gate)
    env["router"].set_setting("auto_route", True)
    done = mt.process_run(run_id, cfg=cfg, trainer=_fake_trainer)
    assert done["state"] == "done", done.get("error")
    assert done["gate_passed"] == 1
    model_id = done["model_id"]
    manifest = mr.load_manifest(cfg.registry, model_id)
    assert manifest["source"]["media_type"] == "video"
    assert manifest["source"]["video_ids"] == [env["video_id"]]
    assert manifest["source"]["video_paths"] == [env["video"]["abs_path"]]
    assert f"video:{env['video']['abs_path']}" in manifest["source"]["groups"]
    assert manifest["source"]["track_ids"] == sorted(
        [tracks["person_tid"], tracks["car_tid"]])
    assert manifest["source"]["confirmed_frames"] == 40
    assert manifest["metrics"]["media_type"] == "video"
    assert manifest["classes"] == ["person", "car"]
    b_person = mr.get_binding(pid, "person")
    assert b_person["model_id"] == model_id and b_person["source"] == "auto"
    assert b_person["threshold"] == pytest.approx(0.55)
    assert mr.get_binding(pid, "car") is None

    # 模型状态 / 展示接口按视频口径说明
    ms = models_api.project_model_state(pid)
    assert ms["training"]["media_type"] == "video"
    assert ms["training"]["confirmed_frames"] == 40
    assert ms["current"]["model_id"] == model_id
    assert "本项目视频训练" in ms["current"]["model"]["description"]
    assert "帧 24/" in ms["current"]["model"]["description"] or "训练/验证/gate 帧" in ms["current"]["model"]["description"]
    opt = next(o for o in ms["model_options"] if o["model_id"] == model_id)
    assert opt["media_type"] == "video"
    assert opt["bindable_classes"] == ["person", "car"]
    display = models_api.project_model_display(pid)
    assert display["models"][0]["model_id"] == model_id

    # 视频任务：绑定模型写入 task.model_id/spec，并按绑定阈值填类别置信度
    task = env["video_tasks"].create_video_task(pid, {
        "classes": [{"name": "person", "name_en": "person"}],
        "method": {"confidence": 0.35},
    })
    assert task["model_id"] == model_id
    assert task["spec_json"]["model_id"] == model_id
    assert task["spec_json"]["method"]["model_id"] == model_id
    rc = task["spec_json"]["resolved_classes"][0]
    assert rc["confidence"] == pytest.approx(0.55)
    assert rc["threshold_source"] == "binding"

    # 混合绑定（person 用 delta，car 回退基座）任务整体回退基座，不误用阈值
    mixed = env["video_tasks"].create_video_task(pid, {
        "classes": [
            {"name": "person", "name_en": "person"},
            {"name": "car", "name_en": "car"},
        ],
        "method": {"confidence": 0.4},
    })
    assert mixed["model_id"] == mr.BASE_MODEL_ID
    assert all(c["confidence"] is None for c in mixed["spec_json"]["resolved_classes"])

    # 交互新增轨道也带当前类别绑定模型
    job = env["video_tasks"].create_prompt_operation(
        env["video_id"],
        __import__("annotate_ag.video_schemas", fromlist=["VideoPromptIn"]).VideoPromptIn(
            class_id=env["cid_person"], frame_index=1, mode="box",
            box=[10, 10, 30, 30], confidence=0.35,
        ),
    )
    assert job["spec_json"]["model_id"] == model_id

    # 图片项目不能选视频训练的 delta
    imgdir = cfg.root / "imgs"
    imgdir.mkdir(exist_ok=True)
    img_proj = env["repo"].create_project("图片项目", str(imgdir))
    env["repo"].add_class(img_proj["id"], name="person", name_en="person")
    mr.ensure_default_binding(img_proj["id"], cfg)
    img_opts = models_api._model_options(
        img_proj["id"], ["person"], mr.list_artifacts(),
    )
    video_opt = next(o for o in img_opts if o["model_id"] == model_id)
    assert video_opt["disabled"] is True
    assert "视频项目" in video_opt["disabled_reason"]
    assert video_opt["bindable_classes"] == []


def test_video_adapter_switch_delta_and_worker_fallback(tmp_path):
    import torch

    from annotate_ag.services import model_registry as mr
    from annotate_ag.services import model_training as mt
    from worker.adapters.sam3_video_adapter import Sam3VideoAdapter
    from worker.video_pull import VideoJobRunner

    root = tmp_path / "reg"
    cfg = _VideoTrainingCfg(tmp_path)
    cfg.registry = root
    from annotate_ag import config, db

    old_config = config.get_config
    old_db_config = db.get_config
    old_mt_config = mt.__dict__.get("get_config")
    config.get_config = lambda: cfg
    db.get_config = lambda: cfg
    try:
        db.init_db()
        mr.ensure_base(cfg)
        base_sha = mr.expected_base_sha(root)

        class _Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Linear(2, 2, bias=False)
                self.head = torch.nn.Linear(2, 2, bias=False)

        class _Predictor:
            def __init__(self):
                self.world_size = 1
                self.model = type("M", (), {"detector": _Detector()})()
                self.before = self.model.detector.head.weight.detach().clone()
                self.backbone_before = self.model.detector.backbone.weight.detach().clone()

        det = None
        pred_holder: dict[str, _Predictor] = {}

        def factory(**kwargs):
            p = _Predictor()
            det_local = p.model.detector
            with torch.no_grad():
                det_local.backbone.weight.fill_(5.0)
            p.backbone_before = det_local.backbone.weight.detach().clone()
            pred_holder["p"] = p
            return p

        src = tmp_path / "delta.pt"
        torch.save({"model": {"head.weight": torch.full((2, 2), 3.0)}}, str(src))
        manifest = mr.import_delta(root, "vid-delta", src, {
            "classes": ["person"], "prompt_map": {"person": "person"},
            "source": {"project_id": "p", "media_type": "video"},
        })
        assert manifest["source"]["media_type"] == "video"

        adapter = Sam3VideoAdapter(
            repo_path=tmp_path, checkpoint=cfg.ckpt, device="cpu",
            dtype="float32", predictor_factory=factory, registry_root=root,
        )
        adapter.load()
        p = pred_holder["p"]
        det = p.model.detector
        head_before = p.before
        backbone_before = p.backbone_before
        assert adapter.active_model_id == mr.BASE_MODEL_ID

        actual = adapter.switch_model("vid-delta")
        assert actual == "vid-delta"
        assert torch.allclose(det.head.weight.detach(), torch.full((2, 2), 3.0))
        assert torch.allclose(det.backbone.weight.detach(), backbone_before)

        # 回到基座：head 恢复，backbone 不被 delta 改动
        actual = adapter.switch_model("")
        assert actual == mr.BASE_MODEL_ID
        assert torch.allclose(det.head.weight.detach(), head_before)
        assert torch.allclose(det.backbone.weight.detach(), backbone_before)

        # 形状不匹配的 delta 被拒绝且保持基座
        bad_src = tmp_path / "bad.pt"
        torch.save({"model": {"head.weight": torch.ones(3, 3)}}, str(bad_src))
        mr.import_delta(root, "vid-bad", bad_src, {
            "classes": ["person"], "source": {"project_id": "p", "media_type": "video"},
        })
        with pytest.raises(mr.ModelRegistryError, match="形状不匹配"):
            adapter.switch_model("vid-bad")
        assert adapter.active_model_id == mr.BASE_MODEL_ID
        assert torch.allclose(det.head.weight.detach(), head_before)

        # worker 加载失败回退基座并给出可用于汇报的标记
        class _Adapter:
            base_model_id = "base-sam3"
            active_model_id = "base-sam3"

            def switch_model(self, model_id):
                if model_id:
                    raise RuntimeError("boom")
                return "base-sam3"

        runner = VideoJobRunner.__new__(VideoJobRunner)
        actual, fallback, reason = runner._switch_model(_Adapter(), "vid-delta")
        assert actual == "base-sam3" and fallback is True
        assert "boom" in reason
        actual, fallback, reason = runner._switch_model(_Adapter(), "")
        assert actual == "base-sam3" and fallback is False
    finally:
        config.get_config = old_config
        db.get_config = old_db_config
        if old_mt_config is not None:
            mt.get_config = old_mt_config
