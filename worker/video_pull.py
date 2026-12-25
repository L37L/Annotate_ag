"""视频作业拉取线程：从 API 认领视频标注/交互新增作业并执行。"""

from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class VideoJobRunner(threading.Thread):
    def __init__(
        self,
        runtime,
        *,
        api_base: str,
        worker_id: str,
        idle_poll_interval: float = 5.0,
        lease_seconds: int = 3600,
        adapter_name: str = "sam3_video",
        http_timeout: float = 180.0,
    ):
        super().__init__(name="video-job-runner", daemon=True)
        self.runtime = runtime
        self.api_base = api_base.rstrip("/")
        self.worker_id = worker_id
        self.idle_poll_interval = max(0.2, float(idle_poll_interval))
        self.lease_seconds = max(30, int(lease_seconds))
        self.adapter_name = adapter_name
        self._client = httpx.Client(timeout=float(http_timeout))
        self._stop_event = threading.Event()
        self.last_error = ""
        self.processed = 0
        self.failed = 0

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._claim()
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"认领失败: {exc}"
                logger.debug("视频作业认领失败（重试）：%s", exc)
                self._stop_event.wait(self.idle_poll_interval)
                continue
            if job is None:
                self._stop_event.wait(self.idle_poll_interval)
                continue
            try:
                self._execute(job)
                self.processed += 1
            except Exception as exc:  # noqa: BLE001
                self.failed += 1
                msg = f"{type(exc).__name__}: {exc}"
                self.last_error = msg
                logger.exception("视频作业 #%s 执行失败", job.get("id"))
                try:
                    self._post("/internal/video/result", {
                        "worker_id": self.worker_id,
                        "job_id": int(job["id"]),
                        "video_id": int(job["video_id"]),
                        "result": {},
                        "error": msg[:2000],
                    })
                except Exception:  # noqa: BLE001
                    pass
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ #
    # HTTP
    # ------------------------------------------------------------------ #

    def _post(self, path: str, payload: dict[str, Any],
              timeout: float | None = None) -> dict[str, Any]:
        resp = self._client.post(
            f"{self.api_base}{path}", json=payload,
            timeout=timeout or 180.0,
        )
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def _claim(self) -> dict[str, Any] | None:
        data = self._post("/internal/video/claim", {
            "worker_id": self.worker_id, "capabilities": ["sam3-video"],
        }, timeout=30.0)
        return data.get("job")

    def _start_heartbeat(self, job_id: int) -> tuple[threading.Event, threading.Event]:
        stop = threading.Event()
        cancel = threading.Event()
        interval = max(5.0, self.lease_seconds / 3.0)

        def loop() -> None:
            while not stop.wait(interval):
                try:
                    data = self._post("/internal/video/heartbeat", {
                        "worker_id": self.worker_id, "job_id": int(job_id),
                    }, timeout=15.0)
                    if data.get("cancel"):
                        cancel.set()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("视频作业 #%s 心跳失败：%s", job_id, exc)

        threading.Thread(target=loop, name=f"video-heartbeat-{job_id}", daemon=True).start()
        return stop, cancel

    def _progress(self, job_id: int, stage: str, progress: float,
                  extra: dict[str, Any] | None = None) -> None:
        try:
            self._post("/internal/video/progress", {
                "worker_id": self.worker_id, "job_id": int(job_id),
                "stage": stage, "progress": round(max(0.0, min(1.0, progress)), 4),
                "progress_json": extra or {},
            }, timeout=15.0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("视频作业 #%s 进度上报失败：%s", job_id, exc)

    # ------------------------------------------------------------------ #
    # 执行
    # ------------------------------------------------------------------ #

    def _get_adapter(self):
        """视频模型与图片 SAM3 不同时驻留在同一 worker，避免显存互挤。"""
        with self.runtime._lock:  # noqa: SLF001 - worker 内部运行时协作
            if self.runtime.get_if_loaded(self.adapter_name) is None:
                if self.runtime.get_if_loaded("sam3") is not None:
                    self.runtime.unload("sam3")
        return self.runtime.get(self.adapter_name)

    @staticmethod
    def _switch_model(adapter: Any, requested: str) -> tuple[str, bool, str]:
        """按任务解析的 model_id 切换视频检测器；失败回退基座并返回实际模型。"""
        default = str(getattr(adapter, "base_model_id", "base-sam3") or "base-sam3")
        target = (requested or "").strip()
        actual = str(getattr(adapter, "active_model_id", default) or default)
        switch = getattr(adapter, "switch_model", None)
        if not callable(switch):
            return actual, False, ""
        try:
            return str(switch(target) or default), False, ""
        except Exception as exc:  # noqa: BLE001 - delta 加载失败不中断任务
            logger.warning("视频模型 %s 加载失败，回退基座: %s", target or default, exc)
            try:
                actual = str(switch("") or default)
            except Exception:  # noqa: BLE001
                actual = str(getattr(adapter, "active_model_id", default) or default)
            return actual, bool(target and target != default), str(exc)[:300]

    def _prepare(self, job: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        from annotate_ag.services import video_media

        video = dict(job.get("video") or {})
        project_id = str(video.get("project_id") or "")
        limit = int(video_media.max_analysis_frames() or 0)
        planned = int(video.get("analysis_frame_count") or 0)
        if limit > 0 and planned > limit:
            raise RuntimeError(
                f"视频分析帧数 {planned} 超过单任务安全上限 {limit}"
                "（worker.video.max_analysis_frames）。请降低分析帧率（analysis_fps）、"
                "调小 max_frames 或截取较短时间段后重新导入项目。"
            )
        frames_dir, manifest = video_media.ensure_analysis_frames(project_id, video)
        actual = int(manifest.get("frame_count") or video.get("analysis_frame_count") or 0)
        if limit > 0 and actual > limit:
            raise RuntimeError(
                f"视频实际解码帧数 {actual} 超过单任务安全上限 {limit}"
                "（worker.video.max_analysis_frames）。请降低分析帧率或缩短分析时间段。"
            )
        # 以实际解码结果为准（ffmpeg 缩放取整可能与预估差 1px）
        video["analysis_width"] = int(manifest.get("analysis_width") or video.get("analysis_width") or 0)
        video["analysis_height"] = int(manifest.get("analysis_height") or video.get("analysis_height") or 0)
        video["analysis_frame_count"] = actual
        return frames_dir, video

    def _execute(self, job: dict[str, Any]) -> None:
        job_id = int(job["id"])
        video_id = int(job["video_id"])
        kind = str(job.get("kind") or "annotate")
        stop_hb, cancel = self._start_heartbeat(job_id)
        try:
            self._progress(job_id, "prepare", 0.0, {"video_id": video_id})
            frames_dir, video = self._prepare(job)
            if cancel.is_set():
                raise RuntimeError("任务已取消")
            if kind == "add_track":
                self._execute_add_track(job, frames_dir, video, cancel)
            else:
                self._execute_annotate(job, frames_dir, video, cancel)
        finally:
            stop_hb.set()

    def _execute_annotate(self, job: dict[str, Any],
                          frames_dir: Path, video: dict[str, Any],
                          cancel: threading.Event) -> None:
        job_id = int(job["id"])
        video_id = int(job["video_id"])
        task_id = str(job.get("task_id") or "")
        spec = job.get("task_spec") or {}
        if not spec and isinstance(job.get("task"), dict):
            spec = job["task"].get("spec_json") or {}
        method = spec.get("method") or {}
        classes = spec.get("resolved_classes") or []
        if not classes:
            # 兼容手写 spec：按名字在任务 spec 内找
            classes = [
                {
                    "class_id": int(c.get("class_id") or 0),
                    "name": c.get("name"),
                    "prompt": c.get("name_en") or c.get("name"),
                }
                for c in (spec.get("classes") or [])
            ]
        prompts = []
        for c in classes:
            cid = int(c.get("class_id") or 0)
            if cid <= 0:
                continue
            conf = c.get("confidence")
            if conf is None:
                conf = method.get("confidence", 0.35)
            prompts.append({
                "class_id": cid,
                "prompt": str(c.get("prompt") or c.get("name_en") or c.get("name") or ""),
                "confidence": float(conf),
            })
        if not prompts:
            raise RuntimeError("视频任务缺少可用的类别提示")

        prompt_frame = int(method.get("prompt_frame") or 0)
        confidence = float(method.get("confidence") or 0.35)
        min_track_frames = int(method.get("min_track_frames") or 3)
        direction = str(method.get("propagation_direction") or "auto")
        replace_auto = bool(method.get("replace_auto", True))
        cancelled_local = {"value": False}

        def cancel_cb() -> bool:
            if cancel.is_set():
                cancelled_local["value"] = True
                return True
            return False

        def progress_cb(info: dict[str, Any]) -> None:
            total = max(1, len(prompts))
            ci = int(info.get("class_index") or 0)
            frac = 0.0
            if info.get("frames_total"):
                frac = min(1.0, float(info.get("frames_done") or 0) / float(info["frames_total"]))
            base = ci / total
            progress = base + frac / total
            self._progress(job_id, str(info.get("stage") or "track"), progress, {
                "class_id": info.get("class_id"), "class_index": ci,
                "class_total": total, "frames_done": info.get("frames_done"),
                "frames_total": info.get("frames_total"),
            })

        to_persist = {"value": None}
        requested_model = str(
            spec.get("model_id") or method.get("model_id") or ""
        ).strip()
        model_state = {"id": str(getattr(self, "_last_video_model", "") or "")}

        def on_class_done(payload: dict[str, Any]) -> None:
            tracks = list(payload.get("tracks") or [])
            for tr in tracks:
                obj_id = tr.get("obj_id", 0)
                tr["track_key"] = f"auto:{task_id}:{payload['class_id']}:{obj_id}"
            to_persist["value"] = payload
            self._post("/internal/video/partial_result", {
                "worker_id": self.worker_id,
                "job_id": job_id,
                "video_id": video_id,
                "class_id": int(payload["class_id"]),
                "tracks": tracks,
                "prompt": str(payload.get("prompt") or ""),
                "model": model_state["id"] or "sam3-video",
                "prompt_frame": int(payload.get("prompt_frame") or prompt_frame),
                "replace_previous": replace_auto,
                "meta": {"task_id": task_id},
            }, timeout=300.0)
            to_persist["value"] = None

        with self.runtime.inference(), self.runtime.oom_guard():
            adapter = self._get_adapter()
            actual_model, fallback, fallback_reason = self._switch_model(
                adapter, requested_model,
            )
            model_state["id"] = actual_model
            self._last_video_model = actual_model
            result = adapter.annotate_video(
                frames_dir, prompts, video=video,
                prompt_frame=prompt_frame, confidence=confidence,
                min_track_frames=min_track_frames,
                propagation_direction=direction,
                cancel_cb=cancel_cb, progress_cb=progress_cb,
                on_class_done=on_class_done,
            )
        if result.get("cancelled") or cancelled_local["value"]:
            raise RuntimeError("任务已取消")

        summary = {
            "tracks": int(result.get("tracks") or 0),
            "frames": int(result.get("frames") or 0),
            "classes": [
                {
                    "class_id": c.get("class_id"), "tracks": c.get("track_count", 0),
                    "frames": c.get("frame_count", 0),
                }
                for c in result.get("classes") or []
            ],
            "prompt_frame": result.get("prompt_frame"),
            "direction": result.get("direction"),
            "seconds": result.get("seconds"),
            "model": actual_model,
            "model_id": actual_model,
            "model_requested": requested_model or str(
                getattr(adapter, "base_model_id", actual_model) or actual_model
            ),
            "model_fallback": bool(fallback),
            "model_fallback_reason": fallback_reason,
        }
        self._post("/internal/video/result", {
            "worker_id": self.worker_id,
            "job_id": job_id,
            "video_id": video_id,
            "result": summary,
            "error": "",
        }, timeout=120.0)

    def _execute_add_track(self, job: dict[str, Any],
                           frames_dir: Path, video: dict[str, Any],
                           cancel: threading.Event) -> None:
        job_id = int(job["id"])
        video_id = int(job["video_id"])
        spec = job.get("spec") or {}
        frame_index = int(spec.get("frame_index") or 0)
        class_id = int(spec.get("class_id") or 0)
        mode = str(spec.get("mode") or "box")
        confidence = float(spec.get("confidence") or 0.35)

        def progress_cb(info: dict[str, Any]) -> None:
            total = max(1, int(info.get("frames_total") or 0))
            done = int(info.get("frames_done") or 0)
            self._progress(job_id, str(info.get("stage") or "track"),
                           0.05 + 0.9 * min(1.0, done / total), info)

        requested_model = str(spec.get("model_id") or "").strip()
        actual_model = "sam3-video"
        fallback = False
        fallback_reason = ""
        with self.runtime.inference(), self.runtime.oom_guard():
            adapter = self._get_adapter()
            actual_model, fallback, fallback_reason = self._switch_model(
                adapter, requested_model,
            )
            self._last_video_model = actual_model
            track = adapter.add_track(
                frames_dir, video=video, class_id=class_id,
                frame_index=frame_index, mode=mode,
                box=spec.get("box"), points=spec.get("points"),
                confidence=confidence,
                cancel_cb=cancel.is_set, progress_cb=progress_cb,
            )
        if cancel.is_set():
            raise RuntimeError("任务已取消")
        track["track_key"] = f"manual:{uuid.uuid4().hex[:12]}"
        track["class_id"] = class_id
        track["prompt"] = "manual"
        track["model"] = actual_model
        track["prompt_frame"] = frame_index
        if fallback:
            meta = dict(track.get("meta") or {})
            meta["model_fallback"] = True
            meta["model_fallback_reason"] = fallback_reason
            track["meta"] = meta
        self._post("/internal/video/result", {
            "worker_id": self.worker_id,
            "job_id": job_id,
            "video_id": video_id,
            "result": {"track": track},
            "error": "",
        }, timeout=300.0)
