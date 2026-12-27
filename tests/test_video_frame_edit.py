"""视频逐帧/关键帧编辑：帧级覆盖保存、删除/新增、复核队列、微调数据与导出兼容。"""
from __future__ import annotations

import importlib
import shutil
from pathlib import Path

import numpy as np
import pytest

from annotate_ag.utils import rle as rle_utils


class _FrameEditCfg:
    def __init__(self, root: Path):
        self.root = root
        self.data = root / "data"
        self.data.mkdir(parents=True, exist_ok=True)

    def get(self, key: str, default=None):
        values = {
            "paths.data_root": str(self.data),
            "paths.allowed_roots": [str(self.root)],
            "model_memory.enabled": False,
            "model_memory.auto_train": False,
            "model_memory.auto_route": False,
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
        return values.get(key, default)

    @property
    def data_root(self) -> Path:
        return self.data

    @property
    def db_path(self) -> Path:
        return self.data / "annotate.db"

    @property
    def allowed_roots(self) -> list[Path]:
        return [self.root]

    def subdir(self, *parts: str) -> Path:
        p = self.data.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


def _make_video(path: Path, *, fps: float = 8.0, n_frames: int = 16,
                size: tuple[int, int] = (80, 64)) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    w, h = size
    try:
        for i in range(n_frames):
            frame = np.full((h, w, 3), (25, 30, 35), dtype=np.uint8)
            x = 8 + i * 2
            frame[20:44, x:x + 18] = (235, 235, 235)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _mask_rle(shape: tuple[int, int] = (32, 40)) -> dict:
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    mask[4:16, 5:19] = True
    return rle_utils.encode(mask)


def _frames(start: int, end: int, bbox: list[float], *, mask: dict | None = None,
            score: float = 0.9) -> list[dict]:
    out = []
    for i in range(start, end):
        rec = {
            "frame_index": i, "orig_frame_index": i, "timestamp": i / 8.0,
            "bbox": list(bbox), "area": float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
            "score": score,
        }
        if mask is not None:
            rec.update({
                "rle": mask, "mask_width": int(mask["size"][1]),
                "mask_height": int(mask["size"][0]),
            })
        out.append(rec)
    return out


@pytest.fixture
def fenv(tmp_path, monkeypatch):
    from annotate_ag import config, db

    cfg = _FrameEditCfg(tmp_path)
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
    ]
    for name in modules:
        mod = importlib.import_module(name)
        if hasattr(mod, "get_config"):
            monkeypatch.setattr(mod, "get_config", lambda: cfg)
    import annotate_ag.api.projects as projects_api
    from annotate_ag.services import video_store, video_tasks

    monkeypatch.setattr(projects_api, "_warm_video_media", lambda _pid: None)
    db.init_db()
    video_dir = tmp_path / "videos"
    _make_video(video_dir / "clip.mp4")
    classes = [
        projects_api.ClassIn(name="person", name_en="person", color="#22d3ee"),
        projects_api.ClassIn(name="car", name_en="car", color="#f97316"),
    ]
    created = projects_api.create_project(projects_api.ProjectIn(
        name="逐帧编辑项目",
        root_dir=str(video_dir),
        paths=[str(video_dir / "clip.mp4")],
        media_type="video",
        classes=classes,
        video_options={
            "analysis_fps": 8, "max_side": 40, "proxy_mode": "never",
            "max_frames": 16,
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
        "cfg": cfg, "db": db, "projects_api": projects_api,
        "video_store": video_store, "video_tasks": video_tasks,
        "project": project, "pid": pid, "video": video,
        "video_id": int(video["id"]),
        "cid_person": cid_person, "cid_car": cid_car,
    }
    from annotate_ag.services import repository as repo

    repo.delete_project(pid)
    shutil.rmtree(tmp_path / "data", ignore_errors=True)


def test_frame_editor_payload_override_polygon_and_training_link(fenv):
    from annotate_ag.api import videos as videos_api
    from annotate_ag.services import training_data, video_training_data, video_store

    env = fenv
    vid = env["video_id"]
    pid = env["pid"]
    assert int(env["video"]["analysis_width"]) == 40
    assert int(env["video"]["analysis_height"]) == 32
    assert int(env["video"]["width"]) == 80 and int(env["video"]["height"]) == 64
    mask = _mask_rle()
    person_tid = video_store.insert_manual_track(
        vid, env["cid_person"], _frames(0, 6, [10, 10, 30, 30], mask=mask),
        prompt="person", model="base-sam3",
    )
    car_tid = video_store.insert_manual_track(
        vid, env["cid_car"], _frames(0, 6, [40, 20, 70, 50]),
        prompt="car", model="base-sam3",
    )
    task_id = "auto-frame-task"
    env["db"].insert("task", {
        "id": task_id, "project_id": pid, "name": "auto",
        "spec_json": "{}", "state": "done", "total": 1, "created_at": 1.0,
    })
    auto_ids = video_store.replace_auto_tracks(
        vid, env["cid_person"], task_id,
        [{"obj_id": 1, "frames": _frames(6, 10, [12, 12, 28, 28])}],
        prompt="person", model="sam3-video",
    )
    auto_tid = auto_ids[0]

    # GET：分析帧坐标 + mask RLE + 类别
    payload = videos_api.frame_editor(vid, 3)
    assert payload["width"] == 40 and payload["height"] == 32
    assert payload["source_width"] == 80 and payload["source_height"] == 64
    assert payload["image_url"] == f"/api/videos/{vid}/frames/3/image"
    assert [c["name"] for c in payload["classes"]] == ["person", "car"]
    by_tid = {a["track_id"]: a for a in payload["annotations"]}
    assert set(by_tid) == {person_tid, car_tid}
    pa = by_tid[person_tid]
    assert pa["bbox"] == [5.0, 5.0, 15.0, 15.0]
    assert pa["polygon"] == []
    assert pa["mask_index"] >= 0
    assert payload["masks"][str(pa["mask_index"])]["size"] == [32, 40]
    assert by_tid[car_tid]["mask_index"] == -1
    assert by_tid[car_tid]["bbox"] == [20.0, 10.0, 35.0, 25.0]
    fp_before = payload["fingerprint"]

    # 分析帧图片接口复用规范帧缓存
    resp = videos_api.frame_image(vid, 3)
    assert Path(resp.path).is_file() and Path(resp.path).stat().st_size > 0

    # 训练选择（编辑前）
    sel_before = training_data.select_project_dataset(
        pid, min_gate=2, min_val=2, max_frames=200, group_frames=2,
    )
    fp_train_before = sel_before["data_fingerprint"]
    assert sel_before["confirmed_frames"] == 6

    # PUT：只改 person 的当前帧 bbox（car 原样提交），保留其他帧
    car_pa = by_tid[car_tid]
    res = videos_api.save_frame_editor(vid, 3, videos_api.VideoFrameEditIn(
        annotations=[
            {"track_id": person_tid, "class_id": env["cid_person"],
             "bbox": [6, 6, 16, 16], "polygon": [], "score": pa["score"]},
            {"track_id": car_tid, "class_id": env["cid_car"],
             "bbox": car_pa["bbox"], "polygon": car_pa["polygon"], "score": car_pa["score"]},
        ],
        expected_fingerprint=fp_before,
    ))
    assert res["changed"] and res["updated"] == 1 and res["deleted"] == 0
    assert res["fingerprint"] != fp_before
    # DB 中 bbox 仍是源视频像素；mask 因 bbox 改动被清空；其他帧不变
    row3 = video_store.get_track_frame(person_tid, 3)
    assert [row3["bbox_x1"], row3["bbox_y1"], row3["bbox_x2"], row3["bbox_y2"]] == [
        12.0, 12.0, 32.0, 32.0,
    ]
    assert row3["mask_rle_z"] is None
    row2 = video_store.get_track_frame(person_tid, 2)
    assert row2["bbox_x1"] == 10 and row2["mask_rle_z"] is not None
    track = video_store.get_track(person_tid)
    assert track["source"] == "manual"
    assert (track["meta_json"].get("frame_edits") or {}).get("count") >= 1
    # 乐观锁冲突
    with pytest.raises(video_store.FrameEditConflict):
        video_store.replace_frame_annotations(
            vid, 3, [{"track_id": person_tid, "class_id": env["cid_person"],
                      "bbox": [7, 7, 17, 17], "polygon": []}],
            expected_fingerprint=fp_before,
        )

    # 训练数据自动读取帧级修改后的 bbox 并改变指纹
    sel_after = training_data.select_project_dataset(
        pid, min_gate=2, min_val=2, max_frames=200, group_frames=2,
    )
    assert sel_after["data_fingerprint"] != fp_train_before
    frame3 = next(r for r in sel_after["images"] if r["frame_index"] == 3)
    pb = next(b for b in frame3["boxes"] if b["track_id"] == person_tid)
    assert pb["bbox"] == [6.0, 6.0, 16.0, 16.0]

    # 编辑成多边形：生成分析分辨率 RLE，polygon 存回源视频像素
    cur = videos_api.frame_editor(vid, 4)
    cur_by_tid = {a["track_id"]: a for a in cur["annotations"]}
    poly = [[4, 4], [14, 4], [14, 14], [4, 14]]
    videos_api.save_frame_editor(vid, 4, videos_api.VideoFrameEditIn(
        annotations=[
            {"track_id": person_tid, "class_id": env["cid_person"],
             "bbox": [4, 4, 14, 14], "polygon": poly,
             "score": cur_by_tid[person_tid]["score"]},
            {"track_id": car_tid, "class_id": env["cid_car"],
             "bbox": cur_by_tid[car_tid]["bbox"],
             "polygon": cur_by_tid[car_tid]["polygon"],
             "score": cur_by_tid[car_tid]["score"]},
        ],
        expected_fingerprint=cur["fingerprint"],
    ))
    row4 = video_store.get_track_frame(person_tid, 4)
    assert row4["mask_rle_z"] is not None
    assert row4["mask_width"] == 40 and row4["mask_height"] == 32
    assert row4["polygon_json"][0] == [8.0, 8.0]
    assert row4["polygon_json"][2] == [28.0, 28.0]
    geom4 = video_store.get_track_mask(person_tid, 4)
    assert geom4["rle"] and geom4["rle"]["size"] == [32, 40]

    # 自动轨道被帧级修改后变为 edited，并进入训练口径
    auto_payload = videos_api.frame_editor(vid, 7)
    auto_ann = auto_payload["annotations"][0]
    assert auto_ann["source"] == "auto"
    res_auto = videos_api.save_frame_editor(vid, 7, videos_api.VideoFrameEditIn(
        annotations=[{
            "track_id": auto_tid, "class_id": env["cid_person"],
            "bbox": [7, 7, 15, 15], "polygon": [], "score": auto_ann["score"],
        }],
        expected_fingerprint=auto_payload["fingerprint"],
    ))
    assert res_auto["changed"] and res_auto["updated"] == 1
    assert video_store.get_track(auto_tid)["source"] == "edited"
    counts = video_training_data.confirmed_video_counts(pid)
    assert counts["confirmed_tracks"] == 3
    assert counts["confirmed_frames"] == 10

    # 无修改保存：unchanged，不改变指纹
    noop_payload = videos_api.frame_editor(vid, 5)
    res_noop = videos_api.save_frame_editor(vid, 5, videos_api.VideoFrameEditIn(
        annotations=[{
            "track_id": a["track_id"], "class_id": a["class_id"],
            "bbox": a["bbox"], "polygon": a["polygon"], "score": a["score"],
        } for a in noop_payload["annotations"]],
        expected_fingerprint=noop_payload["fingerprint"],
    ))
    assert res_noop["unchanged"] and not res_noop["changed"]
    assert res_noop["fingerprint"] == noop_payload["fingerprint"]


def test_frame_editor_delete_add_conflict_and_export(fenv, monkeypatch):
    from fastapi import HTTPException
    from annotate_ag.api import videos as videos_api
    from annotate_ag.services import video_store, video_tasks

    env = fenv
    vid = env["video_id"]
    pid = env["pid"]
    calls: list[str] = []
    monkeypatch.setattr(
        video_tasks, "notify_track_change", lambda pid_: calls.append(str(pid_)) or {},
    )
    tid = video_store.insert_manual_track(
        vid, env["cid_person"], _frames(0, 4, [10, 10, 30, 30]), prompt="person",
    )
    # 删除单帧：只移除当前帧观测，重算轨道起止/帧数
    payload = videos_api.frame_editor(vid, 1)
    assert len(payload["annotations"]) == 1
    res = videos_api.save_frame_editor(vid, 1, videos_api.VideoFrameEditIn(
        annotations=[], expected_fingerprint=payload["fingerprint"],
    ))
    assert res["deleted"] == 1
    assert video_store.get_track_frame(tid, 1) is None
    tr = video_store.get_track(tid)
    assert tr["start_frame"] == 0 and tr["end_frame"] == 3 and tr["frame_count"] == 3
    assert calls == [pid]
    # 指纹冲突走 HTTP 409；非法轨道走 400
    with pytest.raises(HTTPException) as exc:
        videos_api.save_frame_editor(vid, 2, videos_api.VideoFrameEditIn(
            annotations=[], expected_fingerprint=payload["fingerprint"],
        ))
    assert exc.value.status_code == 409
    with pytest.raises(HTTPException) as exc:
        videos_api.save_frame_editor(vid, 2, videos_api.VideoFrameEditIn(
            annotations=[{"track_id": 99999, "class_id": env["cid_person"],
                          "bbox": [1, 1, 5, 5], "polygon": []}],
        ))
    assert exc.value.status_code == 400
    # 删除剩余帧 -> 轨道软删除
    for fi in (0, 2, 3):
        p = videos_api.frame_editor(vid, fi)
        videos_api.save_frame_editor(vid, fi, videos_api.VideoFrameEditIn(
            annotations=[], expected_fingerprint=p["fingerprint"],
        ))
    assert video_store.get_track(tid)["deleted_at"] is not None
    assert video_store.get_track(tid)["frame_count"] == 0

    # 新增多边形框 -> 单帧 manual 轨道 + 分析 RLE
    p4 = videos_api.frame_editor(vid, 4)
    calls.clear()
    res_add = videos_api.save_frame_editor(vid, 4, videos_api.VideoFrameEditIn(
        annotations=[{
            "track_id": None, "class_id": env["cid_person"],
            "bbox": [4, 4, 12, 12],
            "polygon": [[4, 4], [12, 4], [12, 12], [4, 12]],
            "score": 1.0,
        }],
        expected_fingerprint=p4["fingerprint"],
    ))
    assert res_add["created"] == 1 and calls == [pid]
    new_tid = res_add["created_track_ids"][0]
    new_track = video_store.get_track(new_tid)
    assert new_track["source"] == "manual"
    assert new_track["prompt"] == "manual:frame"
    assert new_track["start_frame"] == 4 and new_track["end_frame"] == 4
    assert new_track["frame_count"] == 1
    new_frame = video_store.get_track_frame(new_tid, 4)
    assert new_frame["mask_rle_z"] is not None
    assert new_frame["polygon_json"][0] == [8.0, 8.0]

    # 新增纯框 -> 无 mask 的单帧 manual 轨道
    p5 = videos_api.frame_editor(vid, 5)
    res_box = videos_api.save_frame_editor(vid, 5, videos_api.VideoFrameEditIn(
        annotations=[{
            "track_id": None, "class_id": env["cid_car"],
            "bbox": [6, 8, 14, 16], "polygon": [], "score": 1.0,
        }],
        expected_fingerprint=p5["fingerprint"],
    ))
    box_tid = res_box["created_track_ids"][0]
    box_frame = video_store.get_track_frame(box_tid, 5)
    assert box_frame["mask_rle_z"] is None and box_frame["polygon_json"] == []
    assert [box_frame["bbox_x1"], box_frame["bbox_y1"], box_frame["bbox_x2"], box_frame["bbox_y2"]] == [
        12.0, 16.0, 28.0, 32.0,
    ]

    # 导出预览能使用无 mask 框与多边形
    from annotate_ag.services import video_export
    from annotate_ag.video_schemas import VideoExportIn, VideoExportSpec

    preview = video_export.build_video_export_preview(pid, VideoExportIn(
        export=VideoExportSpec(
            kind="coco-video", only_verified=True, materialize_frames=False,
            video_mode="none",
        ),
    ))
    assert preview["counts"]["annotations"] == 2
    assert preview["counts"]["tracks"] == 2



def test_video_revision_and_feedback(fenv):
    """阶段 0：视频轨道/帧编辑修订与反馈、复核和删除可追溯。"""
    from annotate_ag.api import videos as videos_api
    from annotate_ag.services import annotation_history as history, video_store

    env = fenv
    vid = env["video_id"]
    pid = env["pid"]
    person = env["cid_person"]
    car = env["cid_car"]

    t_box = video_store.insert_manual_track(
        vid, person, _frames(0, 4, [10, 10, 30, 30]), prompt="person",
    )
    t_class = video_store.insert_manual_track(
        vid, car, _frames(0, 4, [40, 10, 60, 30]), prompt="car",
    )
    video_store.insert_manual_track(
        vid, car, _frames(0, 4, [70, 10, 90, 30]), prompt="car",
    )
    # 自动轨道替换：只记 worker 修订、不产生人工反馈
    env["db"].insert("task", {
        "id": "auto-task", "project_id": pid, "name": "auto",
        "spec_json": "{}", "state": "done", "total": 1, "created_at": 1.0,
    })
    auto_ids = video_store.replace_auto_tracks(
        vid, car, "auto-task",
        [{"obj_id": 1, "frames": _frames(6, 10, [12, 12, 28, 28])}],
        prompt="car", model="sam3-video",
    )
    assert auto_ids
    revs = history.list_revisions(pid, media_type="video", video_id=vid)
    assert any(r["operation"] == "video_auto_replace"
               and r["actor"] == "worker" and r["task_id"] == "auto-task"
               for r in revs)
    assert history.list_feedback(pid, media_type="video", video_id=vid) == []

    payload = videos_api.frame_editor(vid, 1)
    by_tid = {a["track_id"]: a for a in payload["annotations"]}
    submit = []
    for tid in (t_box, t_class):
        a = by_tid[tid]
        bbox = list(a["bbox"])
        class_id = person if tid == t_class else person
        if tid == t_box:
            bbox = [bbox[0] + 1, bbox[1] + 1, bbox[2] + 1, bbox[3] + 1]
        submit.append({
            "track_id": tid, "class_id": class_id, "bbox": bbox,
            "polygon": [], "score": a["score"],
        })
    # 新增一条单帧 manual 轨道；t_remove 不提交 -> 删除该帧观测
    submit.append({
        "track_id": None, "class_id": person,
        "bbox": [20, 20, 30, 30], "polygon": [], "score": 0.9,
    })
    res = videos_api.save_frame_editor(vid, 1, videos_api.VideoFrameEditIn(
        annotations=submit, expected_fingerprint=payload["fingerprint"],
        reason_code="frame_fix", note="修正串类与漏检",
    ))
    assert res["changed"] and res["created"] == 1 and res["deleted"] == 1

    frame_rev = history.list_revisions(
        pid, media_type="video", video_id=vid, target_type="video_frame",
    )[0]
    assert frame_rev["operation"] == "video_frame_save"
    assert frame_rev["actor"] == "api" and frame_rev["frame_index"] == 1
    assert frame_rev["reason_code"] == "frame_fix"
    diff = frame_rev["diff_json"]
    assert diff["added_count"] == 1 and diff["removed_count"] == 1
    assert diff["class_changed_count"] == 1 and diff["box_changed_count"] == 1
    fb = history.list_feedback(pid, media_type="video", video_id=vid)
    kinds = {f["kind"] for f in fb}
    assert {"missed_detection", "false_positive", "class_confusion",
            "box_adjust"} <= kinds
    assert all(f["frame_index"] == 1 for f in fb)

    # 复核轨道 -> confirmed 反馈
    videos_api.patch_track(t_box, videos_api.VideoTrackPatch(
        verified=True, reason_code="ok", note="人工确认",
    ))
    verified_rev = history.list_revisions(
        pid, media_type="video", video_id=vid, operation="video_track_verify",
    )[0]
    assert verified_rev["reason_code"] == "ok"
    confirmed = [
        f for f in history.list_feedback(pid, media_type="video", video_id=vid)
        if f["kind"] == "confirmed"
    ]
    assert len(confirmed) == 1 and confirmed[0]["source"] == "review"

    # 删除/恢复轨道：删除产生误检反馈，恢复默认不再派生反馈
    videos_api.delete_track(t_class, reason_code="duplicate", note="重复轨道")
    del_fb = [
        f for f in history.list_feedback(pid, media_type="video", video_id=vid)
        if f["kind"] == "false_positive" and f["reason_code"] == "duplicate"
    ]
    assert len(del_fb) == 1
    before_restore = len(history.list_feedback(pid, media_type="video", video_id=vid))
    videos_api.restore_track(t_class)
    assert len(history.list_feedback(pid, media_type="video", video_id=vid)) == before_restore
    restore_rev = history.list_revisions(
        pid, media_type="video", video_id=vid, operation="video_track_restore",
    )[0]
    assert restore_rev["diff_json"]["added_count"] == 1

    summary = history.feedback_summary(pid, media_type="video")
    assert summary["revisions_total"] >= 4
    assert summary["feedback_total"] >= 5
    assert summary["feedback_by_media_type"] == {"video": summary["feedback_total"]}

    # 视频策略账本：创建任务后自动同步，样本为视频 id
    task = video_store.create_video_task(
        pid,
        {"classes": [{"name": "person", "name_en": "person"}],
         "method": {"confidence": 0.4, "min_track_frames": 2}},
        [vid], name="视频账本任务",
    )
    trial = history.sync_strategy_trial(task["id"])
    assert trial is not None and trial["media_type"] == "video"
    assert trial["sample_json"]["video_ids"] == [vid]
    assert trial["strategy_json"]["method"]["confidence"] == 0.4
