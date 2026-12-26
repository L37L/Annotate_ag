"""视频后端：导入、分析帧、任务/worker 回传、轨道 API、导出与适配器。"""

from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from annotate_ag.utils import rle as rle_utils


class _VideoConfig:
    def __init__(self, root: Path):
        self.root = root
        self.data = root / "data"
        self.data.mkdir(parents=True, exist_ok=True)

    def get(self, key: str, default=None):
        values = {
            "paths.data_root": str(self.data),
            "paths.allowed_roots": [str(self.root)],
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


def _make_video(path: Path, *, fps: float = 4.0, n_frames: int = 16,
                size: tuple[int, int] = (80, 64)) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size,
    )
    assert writer.isOpened(), "无法创建测试视频（OpenCV VideoWriter 不可用）"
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


@pytest.fixture
def video_env(tmp_path, monkeypatch):
    from annotate_ag import db

    cfg = _VideoConfig(tmp_path)
    modules = [
        "annotate_ag.db",
        "annotate_ag.services.storage",
        "annotate_ag.services.tasks",
        "annotate_ag.services.media",
        "annotate_ag.services.video_media",
        "annotate_ag.services.video_store",
        "annotate_ag.services.video_tasks",
        "annotate_ag.services.video_export",
        "annotate_ag.api.projects",
        "annotate_ag.api.videos",
        "annotate_ag.api.tasks",
        "annotate_ag.api.internal",
        "annotate_ag.api.internal_video",
        "annotate_ag.api.exports",
        "annotate_ag.agent.tools",
        "annotate_ag.agent.loop",
    ]
    for name in modules:
        mod = importlib.import_module(name)
        if hasattr(mod, "get_config"):
            monkeypatch.setattr(mod, "get_config", lambda: cfg)
    import annotate_ag.api.projects as projects_api

    monkeypatch.setattr(projects_api, "_warm_video_media", lambda _pid: None)
    db.init_db()
    video_dir = tmp_path / "videos"
    _make_video(video_dir / "clip_a.mp4")
    _make_video(video_dir / "clip_b.mp4")

    classes = [
        projects_api.ClassIn(name="person", name_en="person", color="#22d3ee"),
    ]
    body = projects_api.ProjectIn(
        name="视频项目",
        root_dir=str(video_dir),
        paths=[str(video_dir / "clip_a.mp4")],
        media_type="video",
        classes=classes,
        video_options={
            "analysis_fps": 4,
            "max_side": 0,
            "proxy_mode": "never",
            "max_frames": 16,
        },
    )
    created = projects_api.create_project(body)
    project = created["project"]
    yield {
        "cfg": cfg, "project": project, "video_dir": video_dir,
        "project_id": project["id"],
    }
    from annotate_ag.services import repository as repo

    repo.delete_project(project["id"])
    shutil.rmtree(tmp_path / "data", ignore_errors=True)


def _video_ids(project_id: str) -> list[int]:
    from annotate_ag.services import video_store

    return [int(v["id"]) for v in video_store.list_videos(project_id, limit=10)]


def _fake_track(class_id: int, track_key: str, frames=(0, 1, 2, 3),
                mask_shape=(20, 24)) -> dict:
    h, w = mask_shape
    mask = np.zeros(mask_shape, dtype=bool)
    mask[4:16, 5:19] = True
    rle = rle_utils.encode(mask)
    out_frames = []
    for i in frames:
        out_frames.append({
            "frame_index": int(i),
            "orig_frame_index": int(i),
            "timestamp": i / 4.0,
            "bbox": [20, 12, 50, 38],
            "area": float(mask.sum()),
            "score": 0.9,
            "rle": rle,
            "mask_width": w,
            "mask_height": h,
        })
    return {
        "track_key": track_key,
        "class_id": class_id,
        "score": 0.9,
        "frames": out_frames,
    }


# --------------------------------------------------------------------------- #
# 导入 / 分析帧
# --------------------------------------------------------------------------- #

def test_video_project_create_and_index(video_env):
    import annotate_ag.api.projects as projects_api
    from annotate_ag.services import video_media, video_store

    pid = video_env["project_id"]
    videos = video_store.list_videos(pid, limit=10)
    assert len(videos) == 1
    assert Path(videos[0]["abs_path"]).name == "clip_a.mp4"
    for v in videos:
        assert v["fps"] == pytest.approx(4.0, abs=0.1)
        assert v["width"] == 80 and v["height"] == 64
        assert v["analysis_fps"] == 4
        assert v["analysis_width"] == 80 and v["analysis_height"] == 64
        assert v["analysis_frame_count"] == 16
    assert video_env["project"]["media_type"] == "video"
    assert video_store.count_videos(pid) == 1
    # 项目详情/列表带唯一视频摘要
    detail = projects_api.get_project(pid)["project"]
    assert detail["video"]["id"] == videos[0]["id"]
    assert detail["video"]["browser_playable"] in (True, False)
    assert detail["video"]["playable_source"] is not None
    assert detail["video"]["stream_version"]
    listed = projects_api.list_projects()["projects"]
    row = next(x for x in listed if x["id"] == pid)
    assert row["video"]["id"] == videos[0]["id"]
    assert row["video"]["stream_version"] == detail["video"]["stream_version"]

    manifest_dir, manifest = video_media.ensure_analysis_frames(pid, videos[0])
    assert manifest["frame_count"] == 16
    assert manifest["analysis_width"] == 80
    frames = sorted(manifest_dir.glob("frame_*.jpg"))
    assert len(frames) == 16
    assert manifest["frames"][0]["frame_index"] == 0
    assert manifest["frames"][3]["timestamp"] == pytest.approx(0.75)

    # 缩略图按需生成
    thumb = video_media.ensure_thumbnail(
        int(videos[0]["id"]), videos[0]["abs_path"],
    )
    assert thumb.is_file() and thumb.stat().st_size > 0


def test_video_project_rejects_multiple_videos(video_env):
    from fastapi import HTTPException
    import annotate_ag.api.projects as projects_api

    video_dir = video_env["video_dir"]
    classes = [projects_api.ClassIn(name="person", name_en="person")]
    opts = {"analysis_fps": 4, "max_side": 0, "proxy_mode": "never", "max_frames": 16}
    # 目录中有 2 个视频：不能隐式整体导入
    with pytest.raises(HTTPException) as exc:
        projects_api.create_project(projects_api.ProjectIn(
            name="多视频", root_dir=str(video_dir), media_type="video",
            classes=classes, video_options=opts,
        ))
    assert exc.value.status_code == 400
    assert "只支持一个视频" in str(exc.value.detail)
    # 显式传多条路径也拒绝
    with pytest.raises(HTTPException) as exc:
        projects_api.create_project(projects_api.ProjectIn(
            name="多视频2", root_dir=str(video_dir),
            paths=[str(video_dir / "clip_a.mp4"), str(video_dir / "clip_b.mp4")],
            media_type="video", classes=classes, video_options=opts,
        ))
    assert exc.value.status_code == 400
    # 已有视频的索引接口不能追加/重扫
    pid = video_env["project_id"]
    with pytest.raises(HTTPException) as exc:
        projects_api.index_project(pid, projects_api.IndexIn(
            path=str(video_dir / "clip_b.mp4"),
        ))
    assert exc.value.status_code == 400
    assert "不能追加" in str(exc.value.detail)


def test_video_browse_lists_files_and_explicit_choice_creates_project(video_env, monkeypatch):
    """文件夹有多个视频时，browse 返回全部文件且显式选择 clip_b 能正常建项目。"""
    import annotate_ag.config as config_mod
    import annotate_ag.api.projects as projects_api
    from annotate_ag.services import video_store

    monkeypatch.setattr(config_mod, "get_config", lambda: video_env["cfg"])
    video_dir = video_env["video_dir"]
    listed = projects_api.browse(
        path=str(video_dir), include_files=True, media="video",
    )
    names = {f["name"] for f in listed["files"]}
    assert {"clip_a.mp4", "clip_b.mp4"} <= names
    assert listed["video_count_here"] >= 2
    assert all(f["path"] and f["size_bytes"] > 0 for f in listed["files"])

    classes = [projects_api.ClassIn(name="person", name_en="person")]
    opts = {"analysis_fps": 4, "max_side": 0, "proxy_mode": "never", "max_frames": 16}
    created = projects_api.create_project(projects_api.ProjectIn(
        name="显式选择第二个视频", root_dir=str(video_dir),
        paths=[str(video_dir / "clip_b.mp4")],
        media_type="video", classes=classes, video_options=opts,
    ))
    project = created["project"]
    rows = video_store.list_videos(project["id"], limit=10)
    assert len(rows) == 1
    assert Path(rows[0]["abs_path"]).name == "clip_b.mp4"


def test_video_index_parameters_validation(video_env):
    from annotate_ag.services import video_media

    with pytest.raises(video_media.VideoMediaError):
        video_media.normalize_video_options({"analysis_fps": -1})
    with pytest.raises(video_media.VideoMediaError):
        video_media.normalize_video_options({"start_sec": 3, "end_sec": 2})
    opts = video_media.normalize_video_options({
        "analysis_fps": "source", "max_side": 640, "start_sec": 0,
        "end_sec": None, "max_frames": 100, "create_proxy": False,
    })
    assert opts["analysis_fps"] == "source"
    assert opts["proxy_mode"] == "never"


# --------------------------------------------------------------------------- #
# 任务 / worker 内部接口 / 轨道 API
# --------------------------------------------------------------------------- #

def _run_auto_task(project_id: str) -> tuple[str, int]:
    from annotate_ag.api import internal_video, tasks as tasks_api, videos as videos_api

    body = tasks_api.TaskCreateIn(spec={
        "classes": [{"name": "person", "name_en": "person"}],
        "method": {
            "prompt_frame": 0, "confidence": 0.35, "min_track_frames": 2,
            "propagation_direction": "auto", "replace_auto": True,
        },
    }, name="自动视频任务")
    created = tasks_api.create_task(project_id, body, None)
    task = created["task"]
    assert task["media_type"] == "video"
    assert task["total"] == 1
    assert task["progress"]["total"] == 1
    task_id = task["id"]

    jobs_seen = []
    for _ in range(1):
        claim = internal_video.video_claim(internal_video.VideoClaimIn(worker_id="w1"))
        job = claim["job"]
        assert job is not None
        assert job["kind"] == "annotate"
        assert job["task_spec"]["resolved_classes"][0]["class_id"] > 0
        jobs_seen.append(job)
        class_id = int(job["task_spec"]["resolved_classes"][0]["class_id"])
        tracks = [_fake_track(class_id, f"auto:{task_id}:{class_id}:1")]
        partial = internal_video.video_partial_result(
            internal_video.VideoPartialResultIn(
                worker_id="w1", job_id=int(job["id"]),
                video_id=int(job["video_id"]), class_id=class_id,
                tracks=tracks, prompt="person", model="sam3-video",
                prompt_frame=0, replace_previous=True,
            )
        )
        assert partial["ok"] is True
        done = internal_video.video_result(internal_video.VideoResultIn(
            worker_id="w1", job_id=int(job["id"]),
            video_id=int(job["video_id"]),
            result={"tracks": len(tracks), "frames": 4 if tracks else 0},
        ))
        assert done["ok"] is True
    task_now = tasks_api.get_task(task_id)["task"]
    assert task_now["state"] == "done"
    assert task_now["progress"]["done"] == 1
    assert task_now["progress"]["failed"] == 0
    # 统一任务摘要形状（与图片 TaskResultCard 共用）
    from annotate_ag.services import media
    summary = media.summarize_task(task_id)
    assert summary["task_kind"] == "video"
    assert summary["media_type"] == "video"
    res = summary["results"]
    assert res["task_kind"] == "video" and res["videos"] == 1
    assert res["tracks"] == 1 and res["frames"] == 4
    assert res["sample"][0]["track_id"] > 0

    # 幂等回传：已完成的 job 不重复处理
    again = internal_video.video_result(internal_video.VideoResultIn(
        worker_id="w1", job_id=int(jobs_seen[0]["id"]),
        video_id=int(jobs_seen[0]["video_id"]), result={"tracks": 0},
    ))
    assert again.get("already") is True

    first_video = min(_video_ids(project_id))
    tracks_resp = videos_api.list_tracks(first_video)
    assert tracks_resp["counts"]["total"] == 1
    track = tracks_resp["tracks"][0]
    tid = int(track["id"])
    anns = videos_api.frame_annotations(first_video, 0)["annotations"]
    assert len(anns) == 1
    assert anns[0]["track_id"] == tid
    assert anns[0]["has_mask"] is True
    mask = videos_api.track_mask(tid, 0)
    assert mask["rle"]["size"] == [20, 24]
    assert mask["width"] == 24 and mask["height"] == 20
    # 批量播放叠层：带框 + RLE mask，缺失帧不返回
    overlay = videos_api.video_overlay(first_video, 0, 3)
    assert overlay["frames"]["0"][0]["track_id"] == tid
    assert overlay["frames"]["0"][0]["has_mask"] is True
    assert overlay["frames"]["0"][0]["rle"]["size"] == [20, 24]
    assert overlay["frames"]["0"][0]["bbox"] == [20, 12, 50, 38]
    # 可选服务端降采样：长边 10，step=3 -> (7, 8)
    down = videos_api.video_overlay(first_video, 0, 3, mask_max_side=10)
    assert down["mask_max_side"] == 10
    assert down["frames"]["0"][0]["rle"]["size"] == [7, 8]
    assert down["frames"]["0"][0]["mask_width"] == 24
    assert down["frames"]["0"][0]["mask_height"] == 20
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc:
        videos_api.video_overlay(first_video, 0, 3, mask_max_side=-1)
    assert exc.value.status_code == 400
    no_masks = videos_api.video_overlay(first_video, 0, 3, include_masks=False)
    assert "rle" not in no_masks["frames"]["0"][0]
    assert no_masks["frames"]["0"][0]["has_mask"] is True
    return task_id, tid


def test_video_task_worker_and_track_api(video_env):
    from annotate_ag.api import videos as videos_api
    from annotate_ag.video_schemas import VideoTrackPatch
    from annotate_ag.services import video_store

    pid = video_env["project_id"]
    class_id = int(video_env["project"]["classes"][0]["id"])
    task_id, tid = _run_auto_task(pid)
    first_video = min(_video_ids(pid))

    # 改类别（用同一类也行，验证 verified / 删除恢复）
    patched = videos_api.patch_track(tid, VideoTrackPatch(verified=True))
    assert patched["track"]["source"] == "verified"
    patched = videos_api.patch_track(tid, VideoTrackPatch(verified=False))
    assert patched["track"]["source"] == "auto"

    assert videos_api.delete_track(tid)["ok"] is True
    assert videos_api.list_tracks(first_video)["tracks"] == []
    assert videos_api.restore_track(tid)["ok"] is True
    assert len(videos_api.list_tracks(first_video)["tracks"]) == 1

    # 视频列表 / 详情（一视频一项目）
    listed = videos_api.list_videos(pid)
    assert listed["total"] == 1
    assert listed["videos"][0]["track_counts"]["total"] >= 0
    assert listed["videos"][0]["stream_version"]
    detail = videos_api.get_video(first_video)["video"]
    assert detail["track_counts"]["total"] == 1
    assert detail["playable_source"] in ("source", "proxy", "")

    # 交互新增轨道（add_track job）
    from annotate_ag.api import internal_video
    from annotate_ag.services import video_tasks
    from annotate_ag.video_schemas import VideoPromptIn

    job = video_tasks.create_prompt_operation(
        first_video, VideoPromptIn(
            class_id=class_id, frame_index=1, mode="box",
            box=[20, 10, 55, 40], confidence=0.35,
        ),
    )
    claim = internal_video.video_claim(internal_video.VideoClaimIn(worker_id="w2"))
    j = claim["job"]
    assert j["kind"] == "add_track"
    assert int(j["spec"]["class_id"]) == class_id
    manual = _fake_track(class_id, "manual:test", frames=(1, 2))
    manual.pop("track_key", None)
    res = internal_video.video_result(internal_video.VideoResultIn(
        worker_id="w2", job_id=int(j["id"]), video_id=first_video,
        result={"track": {
            "class_id": class_id, "frames": manual["frames"],
            "prompt": "manual", "model": "sam3-video",
            "prompt_frame": 1, "meta": {"mode": "box"},
        }},
    ))
    assert res["ok"] is True and int(res["track_id"]) > 0
    op = video_tasks.get_operation(int(job["id"]))
    assert op["state"] == "done"
    manual_tracks = video_store.list_tracks(first_video, source="manual")
    assert len(manual_tracks) == 1


def test_video_task_cancel_and_retry(video_env):
    from annotate_ag.api import tasks as tasks_api
    from annotate_ag.services import video_store

    pid = video_env["project_id"]
    body = tasks_api.TaskCreateIn(spec={
        "classes": [{"name": "person", "name_en": "person"}],
    })
    task = tasks_api.create_task(pid, body, None)["task"]
    tid = task["id"]
    cancelled = tasks_api.cancel_task(tid)
    assert cancelled["ok"] is True
    assert video_store.get_task(tid)["state"] == "cancelled"
    retried = tasks_api.retry_task(tid)
    assert retried["ok"] is True
    assert video_store.get_task(tid)["state"] == "running"
    jobs = video_store.list_video_jobs(task_id=tid)
    assert all(j["state"] == "queued" for j in jobs)


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #

def test_video_exports_coco_frames_overlay(video_env, tmp_path):
    from annotate_ag.api import exports as exports_api
    from annotate_ag.video_schemas import VideoExportIn, VideoExportSpec

    pid = video_env["project_id"]
    task_id, tid = _run_auto_task(pid)
    first_video = min(_video_ids(pid))

    # 预览
    body = VideoExportIn(
        export=VideoExportSpec(
            kind="coco-video", materialize_frames=False, include_empty=False,
            frame_size="analysis", segmentation_format="rle",
        ),
        output_name="vid_coco_1",
    )
    prev = exports_api.preview_export(pid, body)
    assert prev["media_type"] == "video"
    assert prev["counts"]["videos"] == 1
    assert prev["counts"]["frames"] == 4
    assert prev["counts"]["annotations"] == 4
    assert "annotations/instances_all.json" in prev["tree"]

    # 直接调用视频导出（绕过 FastAPI JSON 校验）
    from annotate_ag.services import video_export

    with pytest.raises(video_export.VideoExportError):
        video_export.build_snapshot(pid, VideoExportIn(
            export=VideoExportSpec(kind="coco-video"),
            video_ids=[999999],
        ))

    res = video_export.execute_video_export(pid, body)
    out_dir = Path(res["out_dir"])
    assert out_dir.is_dir()
    data = json.loads((out_dir / "annotations" / "instances_all.json").read_text())
    assert len(data["videos"]) == 1
    assert data["videos"][0]["split"] == "all"
    assert len(data["categories"]) == 1
    assert data["categories"][0]["name"] == "person"
    assert len(data["images"]) == 4
    assert len(data["annotations"]) == 4
    ann = data["annotations"][0]
    assert ann["track_id"] == 1
    assert ann["video_id"] == data["videos"][0]["id"]
    assert ann["category_id"] == 1
    assert ann["bbox"] == [20.0, 12.0, 30.0, 26.0]
    assert ann["segmentation"]["size"] == [64, 80]
    assert (out_dir / "classes.txt").read_text().strip() == "person"
    stats = json.loads((out_dir / "dataset_stats.json").read_text())
    assert stats["media_type"] == "video"
    assert stats["export_kind"] == "coco-video"
    assert stats["counts"]["frames"] == 4

    # 带帧落盘 + 视频划分（按视频 split；当前只有 1 个视频有效，ratios 不应把同一视频拆开）
    body2 = VideoExportIn(
        export=VideoExportSpec(
            kind="coco-video", materialize_frames=True, include_empty=True,
            frame_size="analysis", frame_stride=2, only_annotated_frames=False,
            image_format="jpg",
        ),
        output_name="vid_coco_frames",
    )
    res2 = video_export.execute_video_export(pid, body2)
    out2 = Path(res2["out_dir"])
    assert list((out2 / "frames").rglob("*.jpg"))
    stats2 = json.loads((out2 / "dataset_stats.json").read_text())
    assert stats2["counts"]["frames_written"] >= 4

    # 帧图像数据集：复用 yolo-detect
    body3 = VideoExportIn(
        export=VideoExportSpec(
            kind="frame-dataset", format="yolo-detect", include_empty=False,
            frame_size="analysis", video_mode="copy", frame_stride=1,
            only_annotated_frames=True, materialize_frames=True,
        ),
        output_name="vid_frames_yolo",
    )
    res3 = video_export.execute_video_export(pid, body3)
    out3 = Path(res3["out_dir"])
    assert res3["kind"] == "frame-dataset"
    assert (out3 / "data.yaml").is_file()
    imgs = list((out3 / "images").rglob("*.jpg")) + list((out3 / "images").rglob("*.png"))
    lbls = list((out3 / "labels").rglob("*.txt"))
    assert len(imgs) == 4 and len(lbls) == 4
    assert any(p.read_text().strip() for p in lbls)
    stats3 = json.loads((out3 / "dataset_stats.json").read_text())
    assert stats3["media_type"] == "video"
    assert stats3["export_kind"] == "frame-dataset"

    # 叠加预览 MP4
    body4 = VideoExportIn(
        export=VideoExportSpec(
            kind="overlay-mp4", include_empty=False, only_verified=False,
            burn_score=True, frame_stride=2,
        ),
        output_name="vid_overlay",
    )
    res4 = video_export.execute_video_export(pid, body4)
    mp4 = Path(res4["out_dir"]) / "previews" / f"clip_a_{first_video}_overlay.mp4"
    assert mp4.is_file() and mp4.stat().st_size > 0
    probe = __import__("annotate_ag.services.video_media", fromlist=["probe_video"]).probe_video(mp4)
    assert probe and probe["width"] == 80 and probe["height"] == 64

    # 导出历史带 media_type / export_kind
    records = exports_api.list_export_records(pid, limit=20)
    assert any(r.get("media_type") == "video" for r in records)


def test_video_export_rejects_multiple_videos_and_has_no_split(video_env):
    from annotate_ag.services import video_export
    from annotate_ag.video_schemas import VideoExportIn, VideoExportSpec

    pid = video_env["project_id"]
    vid = _video_ids(pid)[0]
    _run_auto_task(pid)
    # 单视频导出不允许再按 split 配置，且 schema 已移除划分字段
    spec = VideoExportSpec(
        kind="coco-video", materialize_frames=False, include_empty=False,
        frame_size="analysis",
    )
    assert not hasattr(spec, "split_mode")
    assert not hasattr(spec, "ratios")
    # 请求里混入旧 split 字段会被忽略（默认 extra=ignore），不会产生划分
    snap = video_export.build_snapshot(pid, VideoExportIn(
        export=spec, output_name="no_split_test",
    ))
    assert len(snap["entries"]) == 1
    assert snap["entries"][0]["split"] == "all"
    # 多视频 id 校验：schema 直接拒绝；不存在的单 id 由 snapshot 拒绝
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        VideoExportIn(export=spec, video_ids=[vid, vid + 100])
    with pytest.raises(video_export.VideoExportError):
        video_export.build_snapshot(pid, VideoExportIn(
            export=spec, video_ids=[999999],
        ))


def test_video_playback_stream_state_and_proxy(video_env, monkeypatch):
    """不可播源在代理未就绪时不返回坏字节；代理就绪后按版本返回并支持 Range/HEAD。"""
    import time
    from starlette.requests import Request
    from annotate_ag.api import videos as videos_api
    from annotate_ag.services import video_media, video_store

    pid = video_env["project_id"]
    v = video_store.list_videos(pid, limit=10)[0]
    vid = int(v["id"])

    # 模拟浏览器不可解码（HEVC 源）且没有代理
    monkeypatch.setattr(video_media, "browser_playable", lambda row: False)
    video_store.update_video(vid, proxy_state="pending", proxy_path="", proxy_error="")
    req = Request({"type": "http", "method": "GET", "headers": []})
    resp = videos_api.video_stream(vid, req)
    assert resp.status_code == 409
    assert resp.headers.get("cache-control") == "no-store"
    assert resp.headers.get("retry-after") == "1"
    assert "代理仍在生成中" in resp.body.decode("utf-8")
    # 代理失败：返回失败信息，不返回源字节
    video_store.update_video(vid, proxy_state="failed", proxy_error="ffmpeg failed")
    resp_failed = videos_api.video_stream(vid, req)
    assert resp_failed.status_code == 409
    assert "ffmpeg failed" in resp_failed.body.decode("utf-8")
    # 可播源在代理未就绪时回退源文件（Range/HEAD 正常）
    monkeypatch.setattr(video_media, "browser_playable", lambda row: True)
    req_head = Request({"type": "http", "method": "HEAD", "headers": []})
    head = videos_api.video_stream(vid, req_head)
    assert head.status_code == 200
    assert head.headers.get("x-video-source") == "original"
    assert int(head.headers.get("content-length", "0")) > 0
    req_range = Request({
        "type": "http", "method": "GET", "headers": [(b"range", b"bytes=0-9")],
    })
    ranged = videos_api.video_stream(vid, req_range)
    assert ranged.status_code == 206
    assert ranged.headers.get("content-range", "").startswith("bytes 0-9/")
    req_bad = Request({
        "type": "http", "method": "GET", "headers": [(b"range", b"bytes=999999-")],
    })
    bad = videos_api.video_stream(vid, req_bad)
    assert bad.status_code == 416
    # 不可播且代理未就绪时没有可用时序
    from fastapi import HTTPException
    monkeypatch.setattr(video_media, "browser_playable", lambda row: False)
    with pytest.raises(HTTPException) as excinfo:
        videos_api.get_video_timing(vid)
    assert excinfo.value.status_code == 409

    # 生成代理（H.264 faststart）并验证 ready 后优先返回代理
    monkeypatch.setattr(video_media, "browser_playable", lambda row: False)
    assert video_media.schedule_proxy(pid, vid, v["abs_path"], max_side=64) is True
    assert video_media.schedule_proxy(pid, vid, v["abs_path"], max_side=64) is False
    deadline = time.time() + 30
    row = v
    while time.time() < deadline:
        row = video_store.get_video(vid)
        if row and row.get("proxy_state") in ("ready", "failed"):
            break
        time.sleep(0.2)
    assert row["proxy_state"] == "ready", row.get("proxy_error")
    req2 = Request({"type": "http", "method": "GET", "headers": []})
    proxy_resp = videos_api.video_stream(vid, req2)
    assert proxy_resp.status_code == 200
    assert proxy_resp.headers.get("x-video-source") == "proxy"
    assert proxy_resp.headers.get("cache-control") == "private, max-age=3600"
    detail = videos_api.get_video(vid)["video"]
    assert detail["playable_source"] == "proxy"
    assert detail["stream_version"].startswith("proxy-ready-")
    # 播放时序映射：分析帧 i -> 代理播放帧的中心时间，按实际播放 fps 对齐
    timing = videos_api.get_video_timing(vid)
    n = int(row["analysis_frame_count"])
    assert timing["source"] == "proxy"
    assert timing["analysis_frame_count"] == n
    assert len(timing["start_times"]) == n
    assert len(timing["seek_times"]) == n
    assert timing["start_times"][0] == pytest.approx(0.0, abs=1e-4)
    assert timing["seek_times"][0] > timing["start_times"][0]
    for i in range(1, n):
        assert timing["start_times"][i] > timing["start_times"][i - 1]
        # seek 时间落在对应播放帧区间内（下一帧起始之前）
        if i < n - 1:
            assert timing["start_times"][i] <= timing["seek_times"][i] < timing["start_times"][i + 1]
    assert timing["fps"] == pytest.approx(4.0, abs=0.05)
    # 视频元素会同时发 Range + If-None-Match：不能回无 body 的 304，必须继续 206
    etag = proxy_resp.headers.get("etag")
    req_range = Request({
        "type": "http", "method": "GET",
        "headers": [
            (b"range", b"bytes=0-9"),
            (b"if-none-match", str(etag).encode()),
        ],
    })
    range_resp = videos_api.video_stream(vid, req_range)
    assert range_resp.status_code == 206
    assert range_resp.headers.get("content-range", "").startswith("bytes 0-9/")
    req_cond = Request({
        "type": "http", "method": "GET",
        "headers": [(b"if-none-match", str(etag).encode())],
    })
    assert videos_api.video_stream(vid, req_cond).status_code == 304


# --------------------------------------------------------------------------- #
# 适配器（fake predictor，不加载 GPU 模型）
# --------------------------------------------------------------------------- #

class _FakePredictor:
    def __init__(self):
        self.requests = []
        self.stream_requests = []
        self.prompts: list[str] = []
        self.current_text = ""
        self.sessions = 0

    def handle_request(self, req):
        self.requests.append(dict(req))
        t = req.get("type")
        if t == "start_session":
            self.sessions += 1
            return {"session_id": f"s{self.sessions}"}
        if t == "reset_session":
            self.current_text = ""
            return {"is_success": True}
        if t == "add_prompt":
            self.current_text = str(req.get("text") or "visual")
            self.prompts.append(self.current_text)
            return {"frame_index": req.get("frame_index", 0), "outputs": {}}
        if t == "close_session":
            return {"is_success": True}
        if t == "cancel_propagation":
            return {"is_success": True}
        return {}

    def handle_stream_request(self, req):
        self.stream_requests.append(dict(req))
        frames = list(range(0, req.get("start_frame_index", 0) + 1))
        for fi in frames:
            if self.current_text == "empty":
                yield {"frame_index": fi, "outputs": {
                    "out_obj_ids": np.array([], dtype=np.int64),
                    "out_binary_masks": np.zeros((0, 8, 10), dtype=bool),
                    "out_boxes_xywh": np.zeros((0, 4), dtype=np.float32),
                    "out_probs": np.array([], dtype=np.float32),
                }}
                continue
            mask = np.zeros((8, 10), dtype=bool)
            mask[2:6, 2:7] = True
            yield {"frame_index": fi, "outputs": {
                "out_obj_ids": np.array([7], dtype=np.int64),
                "out_binary_masks": np.stack([mask]),
                "out_boxes_xywh": np.array([[0.2, 0.25, 0.5, 0.5]], dtype=np.float32),
                "out_probs": np.array([0.86], dtype=np.float32),
            }}


def test_sam3_video_adapter_annotate_and_add_track(tmp_path):
    from worker.adapters.sam3_video_adapter import Sam3VideoAdapter

    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"fake")
    fake = _FakePredictor()
    factory_kwargs: dict = {}

    def factory(**kwargs):
        factory_kwargs.update(kwargs)
        return fake

    adapter = Sam3VideoAdapter(
        repo_path=tmp_path, checkpoint=ckpt, device="cpu", dtype="float32",
        predictor_factory=factory,
    )
    video = {
        "analysis_width": 10, "analysis_height": 8, "analysis_frame_count": 4,
        "width": 20, "height": 16, "fps": 4.0, "analysis_fps": 4.0,
        "start_sec": 0.0,
    }
    seen_classes = []
    result = adapter.annotate_video(
        tmp_path, [
            {"class_id": 3, "prompt": "person", "confidence": 0.3},
            {"class_id": 4, "prompt": "empty", "confidence": 0.3},
        ],
        video=video, prompt_frame=2, confidence=0.3, min_track_frames=2,
        on_class_done=lambda p: seen_classes.append(p),
    )
    # 每类都 reset -> add_prompt，且提示帧为 2、方向 both（中间帧）
    assert factory_kwargs.get("async_loading_frames") is True
    start_req = next(r for r in fake.requests if r.get("type") == "start_session")
    assert start_req.get("offload_video_to_cpu") is True
    assert start_req.get("offload_state_to_cpu") is True
    prompt_reqs = [r for r in fake.requests if r.get("type") == "add_prompt"]
    assert [r["text"] for r in prompt_reqs] == ["person", "empty"]
    assert all(r["frame_index"] == 2 for r in prompt_reqs)
    assert sum(1 for r in fake.requests if r.get("type") == "reset_session") >= 2
    assert result["prompt_frame"] == 2
    assert result["direction"] == "both"
    assert result["tracks"] == 1
    assert len(seen_classes) == 2
    assert seen_classes[0]["class_id"] == 3
    track = result["classes"][0]["tracks"][0]
    assert track["obj_id"] == 7
    # 坐标从分析尺寸 10x8 放大到原图 20x16
    f0 = track["frames"][0]
    assert f0["bbox"] == [4.0, 4.0, 14.0, 12.0]
    assert f0["rle"]["size"] == [8, 10]
    assert f0["timestamp"] == pytest.approx(0.0)

    # 交互新增（box）：SAM3 视频实例接口只接受点提示，框中心转成分析帧归一化正点
    track2 = adapter.add_track(
        tmp_path, video=video, class_id=5, frame_index=1, mode="box",
        box=[10, 8, 20, 16], confidence=0.3,
    )
    req = [r for r in fake.requests if r.get("type") == "add_prompt"][-1]
    assert req["points"] == [[0.75, 0.75]]
    assert req["point_labels"] == [1]
    assert req["obj_id"] == 1
    assert req["rel_coordinates"] is True
    assert track2["class_id"] == 5 and track2["frames"]
    # 交互新增（points）：负点 -1 归一化为 tracker 的 0
    adapter.add_track(
        tmp_path, video=video, class_id=5, frame_index=1, mode="points",
        points=[{"x": 10, "y": 8, "label": 1}, {"x": 0, "y": 0, "label": -1}],
        confidence=0.3,
    )
    req2 = [r for r in fake.requests if r.get("type") == "add_prompt"][-1]
    assert req2["points"] == [[0.5, 0.5], [0.0, 0.0]]
    assert req2["point_labels"] == [1, 0]
    assert req2["obj_id"] == 1


def test_video_proxy_schedule_updates_state(video_env):
    """后台代理生成必须把 state/path 写回 video 表（曾误用 repo.update_video）。"""
    import time

    from annotate_ag.services import video_media, video_store

    pid = video_env["project_id"]
    v = video_store.list_videos(pid, limit=10)[0]
    video_media.schedule_proxy(pid, int(v["id"]), v["abs_path"], max_side=64)
    deadline = time.time() + 20
    row = v
    while time.time() < deadline:
        row = video_store.get_video(int(v["id"]))
        if row and row.get("proxy_state") in ("ready", "failed"):
            break
        time.sleep(0.2)
    assert row["proxy_state"] == "ready", row.get("proxy_error")
    assert Path(row["proxy_path"]).is_file()


# --------------------------------------------------------------------------- #
# Agent：视频工具 / 计划卡确认 / 轨道复核 / 导出
# --------------------------------------------------------------------------- #

class _WorkerResp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _WorkerClient:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None):
        assert url.endswith("/annotate")
        return _WorkerResp(self.payload)


class _NoVision:
    def available(self):
        return False


def test_video_agent_flow_probe_plan_tracks_export(video_env, monkeypatch):
    import annotate_ag.agent.tools as tools_module
    from annotate_ag.agent.loop import AgentLoop
    from annotate_ag.agent.tools import ToolContext, ToolRegistry
    from annotate_ag.services import repository as repo
    from annotate_ag.services import video_store

    pid = video_env["project_id"]
    vid = _video_ids(pid)[0]
    task_id, tid = _run_auto_task(pid)

    ctx = ToolContext(project_id=pid)
    reg = ToolRegistry(ctx)
    assert reg.is_video is True
    assert reg.media_type == "video"
    # 图片专属工具在视频项目被拒绝并给出提示
    denied = reg.execute("list_annotations", {})
    assert denied["ok"] is False and "不支持" in denied["error"]

    stats = reg.execute("folder_stats", {})
    assert stats["ok"] is True and stats["media_type"] == "video"
    assert stats["video_id"] == vid
    assert stats["analysis_frame_count"] == 16
    assert stats["track_counts"]["total"] == 1
    sample = reg.execute("list_images_sample", {"n": 4})
    assert sample["ok"] is True and sample["media_type"] == "video"
    assert sample["count"] == 16
    assert 1 <= len(sample["sample"]) <= 8

    # 抽样分析帧探测复用图片探测内核（fake worker，不依赖 GPU）
    payload = {
        "presence": 0.9,
        "detections": [
            {"bbox": [10, 10, 30, 30], "score": 0.8, "mask_index": -1},
        ],
        "masks": [],
    }
    monkeypatch.setattr(tools_module.httpx, "Client", lambda *a, **kw: _WorkerClient(payload))
    monkeypatch.setattr(tools_module, "get_vision_client", lambda: _NoVision())
    from annotate_ag.utils import imageio
    monkeypatch.setattr(imageio, "make_contact_sheet", lambda *a, **kw: None)

    tiled = reg.execute("probe_prompt", {"prompt": "person", "tiling": True})
    assert tiled["ok"] is False and "不支持分块" in tiled["error"]
    probe = reg.execute("probe_prompt", {"prompt": "person", "n": 4})
    assert probe["ok"] is True, probe
    assert probe["media_type"] == "video"
    assert probe["probe_mode"] == "sampled_analysis_frames"
    assert 1 <= probe["sampled"] <= 8
    assert len(probe["sampled_frames"]) == probe["sampled"]
    assert probe["mean_per_frame"] == probe["mean_per_image"]
    assert probe["contact_sheet_url"].startswith("/api/sheets/")
    assert ("person", False) in ctx.probe_cache
    assert ctx.probe_cache[("person", False)]["media_type"] == "video"

    # 没有先 probe 的 prompt 不能建任务
    no_probe = reg.execute("create_task", {"prompt": "car", "class_name": "car"})
    assert no_probe["ok"] is False and "probe_prompt" in no_probe["error"]

    plan = reg.execute("create_task", {
        "prompt": "person", "class_name": "person",
        "prompt_frame": 2, "min_track_frames": 2,
        "propagation_direction": "both", "replace_auto": True,
    })
    assert plan["ok"] is True, plan
    assert plan["needs_confirmation"] is True
    assert plan["action"] == "create_task"
    assert plan["media_type"] == "video"
    spec = plan["spec"]
    assert spec["video_ids"] == [vid]
    assert spec["classes"][0]["name"] == "person"
    assert spec["method"]["prompt_frame"] == 2
    assert spec["method"]["min_track_frames"] == 2
    assert spec["method"]["propagation_direction"] == "both"
    assert "images" not in spec and "tiling" not in spec["method"]
    assert plan["preview"]["video_id"] == vid
    assert plan["preview"]["analysis_frame_count"] == 16
    assert plan["probes"]["person"]["media_type"] == "video"
    assert plan["probe_sheets"]["person"].startswith("/api/sheets/")

    # 确认计划卡：真正创建视频任务
    session = repo.create_session(pid, "视频 Agent 会话")
    loop = AgentLoop(session["id"])
    confirmed = loop._resolve_create_task(
        True, plan["spec"], {"action": "create_task", **plan},
    )
    assert confirmed["ok"] is True, confirmed
    assert confirmed["media_type"] == "video"
    new_task_id = confirmed["task_id"]
    raw_task = video_store.get_task(new_task_id)
    assert raw_task is not None and raw_task["state"] in ("pending", "running")
    # 视频任务初始状态含 1 个 job
    assert len(video_store.list_video_jobs(task_id=new_task_id)) == 1

    # 轨道工具：查询 / 确认 / 改类 / 删除确认卡与恢复
    listed = reg.execute("list_tracks", {"status": "unverified", "limit": 10})
    assert listed["ok"] is True and listed["total"] == 1
    assert listed["tracks"][0]["track_id"] == tid
    verified_out = reg.execute("verify_tracks", {"track_ids": [tid], "verified": True})
    assert verified_out["ok"] is True and verified_out["updated"] == 1
    assert video_store.get_track(tid)["source"] == "verified"
    car = repo.add_class(pid, "car", "car")
    changed = reg.execute("change_track_class", {
        "track_ids": [tid], "class_name": "car",
    })
    assert changed["ok"] is True, changed
    assert int(video_store.get_track(tid)["class_id"]) == int(car["id"])
    bad_track = reg.execute("verify_tracks", {"track_ids": [999999]})
    assert bad_track["ok"] is False

    delete_card = reg.execute("delete_tracks", {"track_ids": [tid], "reason": "test"})
    assert delete_card["ok"] is True
    assert delete_card["needs_confirmation"] is True
    assert delete_card["action"] == "delete_tracks"
    assert delete_card["media_type"] == "video"
    assert delete_card["count"] == 1
    assert delete_card["tracks"][0]["track_id"] == tid
    # 确认前不能真删
    assert video_store.get_track(tid)["deleted_at"] in (None, "")
    deleted_out = loop._resolve_delete_tracks(
        True, {"track_ids": delete_card["track_ids"]},
    )
    assert deleted_out["ok"] is True and deleted_out["deleted"] == 1
    assert video_store.get_track(tid)["deleted_at"]
    assert reg.execute("list_tracks", {})["total"] == 0
    assert reg.execute("list_tracks", {"include_deleted": True})["total"] == 1
    restored = reg.execute("restore_tracks", {"track_ids": [tid]})
    assert restored["ok"] is True and restored["restored"] == 1
    assert not video_store.get_track(tid)["deleted_at"]
    assert reg.execute("list_tracks", {})["total"] == 1

    # 导出工具：旧 split 参数被拒绝；生成确认卡后确认执行
    rejected = reg.execute("export_dataset", {"split_mode": "ratios"})
    assert rejected["ok"] is False and "不支持划分" in rejected["error"]
    exp_card = reg.execute("export_dataset", {
        "kind": "coco-video",
        "output_name": "agent_video",
        "materialize_frames": False,
        "include_empty": False,
        "frame_size": "analysis",
    })
    assert exp_card["ok"] is True, exp_card
    assert exp_card["needs_confirmation"] is True
    assert exp_card["action"] == "export_dataset"
    assert exp_card["media_type"] == "video"
    assert exp_card["export_kind"] == "coco-video"
    assert "split_mode" not in exp_card["spec"]["export"]
    assert "ratios" not in exp_card["spec"]["export"]
    assert exp_card["spec"]["video_ids"] == [vid]
    assert exp_card["export_preview"]["media_type"] == "video"
    assert exp_card["export_preview"]["counts"]["videos"] == 1
    assert exp_card["export_preview"]["counts"]["frames"] == 4
    out_dir = Path(exp_card["output_dir"])
    assert not out_dir.exists()

    exported = loop._resolve_export_dataset(
        True, exp_card["spec"], {"action": "export_dataset", **exp_card},
    )
    assert exported["ok"] is True, exported
    assert exported["exported"] is True
    assert exported["media_type"] == "video"
    assert exported["export_kind"] == "coco-video"
    out_dir = Path(exported["out_dir"])
    data = json.loads((out_dir / "annotations" / "instances_all.json").read_text())
    assert len(data["videos"]) == 1
    assert data["videos"][0]["split"] == "all"
    cat_names = {int(c["id"]): c["name"] for c in data["categories"]}
    assert "car" in cat_names.values()
    assert cat_names[int(data["annotations"][0]["category_id"])] == "car"

    history = reg.execute("list_exports", {"limit": 5})
    assert history["ok"] is True
    rows = history["exports"]
    assert any(r.get("media_type") == "video" and r.get("export_kind") == "coco-video" for r in rows)

    # 系统提示词与上下文按媒体类型切换
    prompt_text = loop._system_with_context()
    assert "视频项目" in prompt_text
    assert "唯一视频" in prompt_text
    assert "probe_prompt" in prompt_text
    assert "不支持分块" in prompt_text or "不要设置 `tiling=true`" in prompt_text


def test_video_failed_task_summary_and_auto_notification_guide_diagnosis(video_env):
    """视频任务全部失败时摘要要带原因，自动续跑通知要求分析失败而不是导出。"""
    from annotate_ag.api import internal_video, tasks as tasks_api
    from annotate_ag.services import agent_auto, media

    pid = video_env["project_id"]
    body = tasks_api.TaskCreateIn(spec={
        "classes": [{"name": "person", "name_en": "person"}],
    }, name="失败视频任务")
    task = tasks_api.create_task(pid, body, None)["task"]
    task_id = task["id"]
    job = internal_video.video_claim(
        internal_video.VideoClaimIn(worker_id="w-fail"),
    )["job"]
    assert job is not None
    boom = "CUDA out of memory: Tried to allocate 20.44 GiB"
    res = internal_video.video_result(internal_video.VideoResultIn(
        worker_id="w-fail", job_id=int(job["id"]),
        video_id=int(job["video_id"]), result={}, error=boom,
    ))
    assert res["ok"] is False

    task_now = tasks_api.get_task(task_id)["task"]
    assert task_now["state"] == "partial"
    assert task_now["progress"]["done"] == 0
    assert task_now["progress"]["failed"] == 1
    assert boom in task_now["error"]

    summary = media.summarize_task(task_id)
    assert summary["all_failed"] is True
    assert boom in summary["error"]
    assert any(boom in reason for reason in summary["failure_reasons"])
    assert summary["job_errors"] and boom in summary["job_errors"][0]["error"]

    note = agent_auto._task_notification(task_id)
    assert "失败" in note
    assert "不要调用 export_dataset" in note
    assert boom in note
    assert "随后调用 export_dataset 生成导出确认卡片" not in note


def test_video_auto_mode_resumes_waiting_task_to_export_card(video_env, monkeypatch):
    """视频任务完成后的自动续跑：系统通知写回会话并生成视频导出确认卡片。"""
    from annotate_ag.agent import loop as loop_mod
    from annotate_ag.agent.llm import LLMResponse, ToolCall
    from annotate_ag.services import agent_auto
    from annotate_ag.services import repository as repo

    pid = video_env["project_id"]
    task_id, _tid = _run_auto_task(pid)
    sid = repo.create_session(pid, "视频自动", mode="auto")["id"]
    repo.update_session(
        sid, state="waiting_task", task_id=task_id,
        auto_wait={"kind": "task", "id": task_id, "task_id": task_id,
                   "action": "create_task"},
    )

    class _Provider:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return LLMResponse(
                content="任务完成，准备导出。",
                tool_calls=[ToolCall(
                    "c1", "export_dataset",
                    {"kind": "coco-video", "materialize_frames": False},
                )],
            )

    provider = _Provider()
    monkeypatch.setattr(loop_mod, "get_provider", lambda: provider)
    monkeypatch.setattr(loop_mod, "get_memory_if_ready", lambda: None)
    monkeypatch.setattr(loop_mod.session_summary, "maybe_schedule", lambda *a, **k: None)

    assert agent_auto.step() == 1
    assert provider.calls == 1
    cur = repo.get_session(sid)
    assert cur["state"] == "awaiting_confirm"
    pending = cur["pending_json"]
    assert pending["action"] == "export_dataset"
    assert pending["media_type"] == "video"
    assert "视频" in pending["note"] or pending["export_kind"] == "coco-video"
    messages = repo.list_messages(sid, limit=200)
    assert any(m["role"] == "system" and "后台任务已结束" in m["content"] for m in messages)
    assert not Path(pending["export_preview"].get("out_dir") or pending["output_dir"]).exists()


# --------------------------------------------------------------------------- #
# 长视频稳定性：分析网格范围、代理推荐、帧数保护、SAM3 惰性帧加载
# --------------------------------------------------------------------------- #

def test_video_analysis_plan_grid_range_and_fps_adjust():
    from annotate_ag.services.video_media import compute_analysis_plan

    video = {
        "duration": 1000.0, "fps": 30.0, "frame_count": 30000,
        "width": 1280, "height": 1024, "size_bytes": 1024,
    }
    # 显式 fps + max_frames：保持帧率，end_sec 收缩到实际覆盖范围
    p = compute_analysis_plan(video, {
        "analysis_fps": 2, "max_frames": 100, "max_side": 0,
    })
    assert p["analysis_frame_count"] == 100
    assert p["analysis_fps"] == pytest.approx(2.0)
    assert p["end_sec"] == pytest.approx(50.0)
    assert p["coverage_sec"] == pytest.approx(50.0)
    assert p["truncated"] is True and p["fps_adjusted"] is False
    assert p["requested_end_sec"] is None

    # 原始帧率 + max_frames：自动降低分析帧率以覆盖完整时间段
    p2 = compute_analysis_plan(video, {
        "analysis_fps": "source", "max_frames": 1000, "max_side": 0,
    })
    assert p2["analysis_frame_count"] == 1000
    assert p2["fps_adjusted"] is True and p2["truncated"] is False
    assert p2["analysis_fps"] == pytest.approx(1.0, rel=1e-5)
    assert p2["end_sec"] == pytest.approx(1000.0)
    assert p2["coverage_sec"] == pytest.approx(1000.0, abs=0.05)
    assert p2["requested_analysis_fps"] == pytest.approx(30.0)
    assert p2["requested_frame_count"] == 30000

    # 不触发上限：保持请求帧率与完整范围
    p3 = compute_analysis_plan(video, {
        "analysis_fps": 2, "max_frames": 0, "max_side": 0,
    })
    assert p3["analysis_frame_count"] == 2000
    assert p3["end_sec"] == pytest.approx(1000.0)
    assert p3["truncated"] is False and p3["fps_adjusted"] is False


def test_video_proxy_recommendation_and_backfill(video_env, monkeypatch):
    from annotate_ag import db
    from annotate_ag.services import repository as repo
    from annotate_ag.services import video_media, video_store

    base = {"codec": "h264", "container": "mp4", "duration": 10.0,
            "size_bytes": 1024}
    assert video_media.proxy_recommended(base) is False
    assert video_media.proxy_recommended({**base, "duration": 300.0}) is True
    assert video_media.proxy_recommended({
        **base, "size_bytes": 256 * 1024 * 1024,
    }) is True
    assert video_media.proxy_recommended({**base, "codec": "hevc"}) is True
    row = video_media.decorate_playback({**base, "duration": 600.0})
    assert row["proxy_recommended"] is True
    assert "时长" in row["proxy_recommend_reason"]
    normal = video_media.decorate_playback(dict(base))
    assert normal["proxy_recommended"] is False
    assert normal["proxy_recommend_reason"] == ""

    pid = video_env["project_id"]
    v = video_store.list_videos(pid, limit=10)[0]
    vid = int(v["id"])
    db.execute(
        "UPDATE video SET duration=?, size_bytes=? WHERE id=?",
        (600.0, 300 * 1024 * 1024, vid),
    )
    repo.update_project(pid, settings={
        "video_defaults": {"proxy_mode": "auto", "proxy_max_side": 960},
    })
    calls: list[tuple] = []

    def fake_schedule(project_id, video_id, abs_path, *, max_side=1280, cfg=None):
        calls.append((project_id, int(video_id), str(abs_path), max_side))
        video_store.update_video(int(video_id), proxy_state="pending")
        return True

    monkeypatch.setattr(video_media, "schedule_proxy", fake_schedule)
    assert video_media.backfill_recommended_proxies(pid) == 1
    assert calls and calls[0][:2] == (pid, vid) and calls[0][3] == 960
    # 已标记 pending：不重复排队
    assert video_media.backfill_recommended_proxies(pid) == 0
    # never 策略不自动补代理
    db.execute("UPDATE video SET proxy_state='' WHERE id=?", (vid,))
    repo.update_project(pid, settings={
        "video_defaults": {"proxy_mode": "never"},
    })
    assert video_media.backfill_recommended_proxies(pid) == 0


def test_video_plan_preview_and_worker_frame_guard(video_env, monkeypatch):
    from fastapi import HTTPException
    from annotate_ag.api import videos as videos_api
    from annotate_ag.services import video_media, video_store
    from annotate_ag.video_schemas import VideoImportOptions, VideoPlanPreviewIn
    from worker.video_pull import VideoJobRunner

    pid = video_env["project_id"]
    row = video_store.list_videos(pid, limit=10)[0]
    body = VideoPlanPreviewIn(
        path=row["abs_path"],
        options=VideoImportOptions(
            analysis_fps=4, max_side=0, max_frames=8, proxy_mode="auto",
        ),
    )
    prev = videos_api.video_plan_preview(body)
    plan = prev["plan"]
    assert plan["analysis_frame_count"] == 8
    assert plan["truncated"] is True
    assert plan["end_sec"] == pytest.approx(
        plan["start_sec"] + 8 / plan["analysis_fps"],
    )
    assert prev["estimated_disk_bytes"] > 0
    assert prev["max_analysis_frames"] == 6000
    assert prev["exceeds_limit"] is False
    assert any("max_frames" in w for w in prev["warnings"])
    assert prev["proxy_recommended"] is True  # mp4v 源不可被浏览器直接解码
    assert prev["proxy_recommend_reason"]

    # 超过 worker 帧数上限：预览给出明确提示
    monkeypatch.setattr(video_media, "max_analysis_frames", lambda cfg=None: 4)
    prev2 = videos_api.video_plan_preview(VideoPlanPreviewIn(
        path=row["abs_path"],
        options=VideoImportOptions(
            analysis_fps=4, max_side=0, max_frames=8, proxy_mode="never",
        ),
    ))
    assert prev2["exceeds_limit"] is True
    assert prev2["max_analysis_frames"] == 4
    assert any("安全上限" in w for w in prev2["warnings"])

    # worker 在解码/启动 SAM3 会话前拦截超限视频
    runner = VideoJobRunner.__new__(VideoJobRunner)
    with pytest.raises(RuntimeError, match="安全上限"):
        runner._prepare({"video": {**row, "analysis_frame_count": 8}})

    with pytest.raises(HTTPException) as exc:
        videos_api.video_plan_preview(VideoPlanPreviewIn(
            path="/tmp/annotate-ag-not-exist.mp4",
            options=VideoImportOptions(),
        ))
    assert exc.value.status_code in (403, 404)


def test_sam3_lazy_frame_loader_lru(tmp_path, monkeypatch):
    """SAM3 帧加载器必须按需解码 + LRU，不能预加载整段视频。"""
    root = Path(__file__).resolve().parent.parent
    candidates = [root.parent / "sam3-main", Path("/media/ddc/新加卷/hys/ljf/sam3-main")]
    sam3_root = next(
        (p for p in candidates if (p / "sam3" / "model" / "io_utils.py").is_file()),
        None,
    )
    if sam3_root is None:
        pytest.skip("sam3-main 仓库不在本地，跳过惰性帧加载测试")
    try:
        import torch
        from PIL import Image
    except Exception:  # noqa: BLE001
        pytest.skip("缺少 torch/Pillow，跳过惰性帧加载测试")

    monkeypatch.syspath_prepend(str(sam3_root))
    monkeypatch.setenv("SAM3_IMAGE_FRAME_CACHE_SIZE", "2")
    import importlib

    io_utils = importlib.import_module("sam3.model.io_utils")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    # 乱序创建 frame_000000..frame_000004（亮度递增），验证按数字前缀排序
    for i in [3, 0, 4, 1, 2]:
        Image.new("RGB", (32, 24), (i * 20, 40, 80)).save(
            frames_dir / f"frame_{i:06d}.jpg",
        )
    loader, height, width = io_utils.load_video_frames_from_image_folder(
        str(frames_dir), 64, True, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), True,
    )
    assert len(loader) == 5
    assert (height, width) == (24, 32)
    # 构造时只读首帧尺寸，不预解码任何帧
    assert len(loader._cache) == 0
    first = loader[0]
    assert first.shape == (3, 64, 64) and first.dtype == torch.float16
    assert len(loader._cache) == 1
    last = loader[4]
    assert float(first.float().mean()) < float(last.float().mean())
    for i in (1, 2, 3):
        _ = loader[i]
    assert len(loader._cache) == 2
    assert list(loader._cache.keys())[-1] == 3
    # 惰性对象不能被 copy_data_to_device 当成张量整体搬到 GPU
    from sam3.model.utils.misc import copy_data_to_device

    assert copy_data_to_device(loader, torch.device("cpu")) is loader


def test_manual_video_task_spec_creates_task_without_probe_or_agent(video_env):
    """人工交互面板直接提交的 VideoTaskSpec：不需要 probe，也不创建 Agent 会话。"""
    from annotate_ag.api import tasks as tasks_api
    from annotate_ag.services import repository as repo, video_store

    pid = video_env["project_id"]
    video = video_store.list_videos(pid, limit=1)[0]
    spec = {
        "intent": "annotate",
        "project_id": pid,
        "video_ids": [int(video["id"])],
        "classes": [
            {
                "name": "person",
                "name_en": "person",
                "synonyms_en": ["pedestrian"],
                "negative_en": ["car"],
                "confidence": 0.45,
            },
        ],
        "method": {
            "prompt": "person",
            "prompt_frame": 2,
            "confidence": 0.4,
            "min_track_frames": 2,
            "propagation_direction": "both",
            "replace_auto": False,
        },
    }
    body = tasks_api.TaskCreateIn(spec=spec, name="人工视频标注")
    created = tasks_api.create_task(pid, body, None)
    task = created["task"]

    assert task["media_type"] == "video"
    assert task["total"] == 1
    assert task["state"] == "pending"
    stored = task["spec_json"]
    assert stored["video_ids"] == [int(video["id"])]
    assert stored["method"]["prompt_frame"] == 2
    assert stored["method"]["propagation_direction"] == "both"
    assert stored["method"]["replace_auto"] is False
    resolved = stored["resolved_classes"]
    assert resolved[0]["name"] == "person"
    assert resolved[0]["prompt"] == "person"
    assert resolved[0]["confidence"] == pytest.approx(0.45)

    jobs = video_store.list_video_jobs(task_id=task["id"])
    assert len(jobs) == 1
    assert jobs[0]["kind"] == "annotate"
    assert jobs[0]["state"] == "queued"
    assert repo.list_sessions(pid) == []
