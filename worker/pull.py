"""Worker 主动拉取任务的循环。

为什么是「拉」而不是「推」：
  - worker 无状态，可以随时启停、增删；
  - API 重启不影响正在跑的标注任务；
  - 天然支持把 worker 部署到另一台机器；
  - 不存在「API 以为派出去了、worker 其实没收到」的不一致。

协作方式：
    worker ──POST /internal/claim────→ API     （认领一个 job）
    worker ──POST /internal/result───→ API     （回传该图的标注结果）
    worker ──POST /internal/heartbeat→ API     （长任务续租，避免被判定掉线后重派）
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class JobPuller(threading.Thread):
    """后台线程：不断从 API 拉取待处理作业并执行。"""

    def __init__(
        self,
        runtime,
        *,
        api_base: str = "http://127.0.0.1:8010",
        worker_id: str = "worker",
        poll_interval: float = 2.0,
        idle_poll_interval: float = 5.0,
        lease_seconds: int = 900,
        max_retries: int = 2,
    ):
        super().__init__(name="job-puller", daemon=True)
        self.runtime = runtime
        self.api_base = api_base.rstrip("/")
        self.worker_id = worker_id
        self.poll_interval = poll_interval
        self.idle_poll_interval = idle_poll_interval
        self.lease_seconds = lease_seconds
        self.max_retries = max_retries

        # ⚠️ 不要把它命名为 `_stop`：threading.Thread 内部有一个 `_stop()` 方法，
        # 线程结束后 `is_alive()` 会调用它。同名实例属性会把方法覆盖成 Event，
        # 导致 /health 里一调 `is_alive()` 就抛
        # `TypeError: 'Event' object is not callable`。
        self._stop_event = threading.Event()
        self._client = httpx.Client(timeout=60.0)
        self.processed = 0
        self.failed = 0
        self.last_error = ""

    # ------------------------------------------------------------------ #

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        logger.info("任务拉取线程启动，API=%s worker_id=%s", self.api_base, self.worker_id)

        # API 可能比 worker 晚启动（README 里就是先起 worker 再起 API），
        # 所以这里一直等到 API 就绪，而不是等 60 秒就放弃。
        if not self._wait_for_api():
            logger.info("收到停止信号，任务拉取线程退出（处理 %d，失败 %d）",
                        self.processed, self.failed)
            return

        while not self._stop_event.is_set():
            try:
                job = self._claim()
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("认领任务失败：%s", exc)
                self._stop_event.wait(self.idle_poll_interval)
                continue

            if job is None:
                self._stop_event.wait(self.idle_poll_interval)
                continue

            self._execute(job)
            self._stop_event.wait(self.poll_interval)

        logger.info("任务拉取线程已停止（处理 %d，失败 %d）", self.processed, self.failed)

    # ------------------------------------------------------------------ #

    def _wait_for_api(self, delay: float = 5.0) -> bool:
        """等 API 就绪；只有收到停止信号才返回 False。

        早先只重试 12 次（60 秒）就退出。按 README 的顺序先起 worker 再起 API，
        API 启动（drop 环境回退时约 20~30 秒）虽然能赶上，但一旦慢一点，
        拉取线程就会永久退出——之后 API 起来了也不会再认领任务，
        表现为「任务一直排队，/health 里 pull.alive=false」。
        worker 进程本来就要长期驻留，等 API 是正常状态，不该当成失败。
        """
        announced = False
        while not self._stop_event.is_set():
            try:
                r = self._client.get(f"{self.api_base}/health", timeout=5.0)
                if r.status_code == 200:
                    logger.info("API 已就绪：%s，开始拉取任务", self.api_base)
                    return True
            except Exception:  # noqa: BLE001
                pass
            if not announced:
                logger.info("等待 API 就绪：%s（API 启动后会自动连接）", self.api_base)
                announced = True
            self._stop_event.wait(delay)
        return False

    def _claim(self) -> dict[str, Any] | None:
        r = self._client.post(
            f"{self.api_base}/internal/claim",
            json={"worker_id": self.worker_id, "capabilities": ["sam3"]},
            timeout=30.0,
        )
        r.raise_for_status()
        return r.json().get("job")

    def _heartbeat(self, job_id: int) -> None:
        try:
            self._client.post(
                f"{self.api_base}/internal/heartbeat",
                json={"worker_id": self.worker_id, "job_id": job_id},
                timeout=10.0,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("心跳失败（忽略）: %s", exc)

    # ------------------------------------------------------------------ #

    def _execute(self, job: dict[str, Any]) -> None:
        job_id = int(job["id"])
        image_id = int(job["image_id"])
        image_info = job.get("image") or {}
        image_path = image_info.get("abs_path", "")
        spec = job.get("spec") or {}

        logger.info("认领作业 #%s（image_id=%s, %s）", job_id, image_id, image_path)
        self._heartbeat(job_id)

        payload: dict[str, Any] = {
            "worker_id": self.worker_id,
            "job_id": job_id,
            "image_id": image_id,
            "detections": [],
            "masks": [],
        }

        for attempt in range(1, self.max_retries + 2):
            try:
                result = self._run_job(image_path, spec)
                payload.update(result)
                payload["error"] = ""
                break
            except Exception as exc:  # noqa: BLE001
                msg = f"{type(exc).__name__}: {exc}"
                logger.warning("作业 #%s 第 %d 次执行失败：%s", job_id, attempt, msg)
                self._heartbeat(job_id)
                if attempt > self.max_retries:
                    payload["error"] = msg
                    self.failed += 1
                else:
                    time.sleep(min(5 * attempt, 20))

        try:
            r = self._client.post(
                f"{self.api_base}/internal/result", json=payload, timeout=120.0
            )
            r.raise_for_status()
            if not payload.get("error"):
                self.processed += 1
                logger.info(
                    "作业 #%s 完成：%d 条标注（%.2fs）",
                    job_id, len(payload.get("detections", [])),
                    (payload.get("timings") or {}).get("total", 0),
                )
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"回传失败: {exc}"
            logger.error("作业 #%s 结果回传失败：%s", job_id, exc)

    def _run_job(self, image_path: str, spec: dict[str, Any]) -> dict[str, Any]:
        """执行单张图的标注。"""
        from annotate_ag.schemas import TaskSpec
        from annotate_ag.utils.imageio import load_image_rgb

        from .ops.annotate_batch import annotate_image, serialize_detections

        task_spec = TaskSpec.model_validate(spec)
        method = task_spec.method
        if not task_spec.classes:
            raise ValueError("TaskSpec 没有类别")

        t_decode = time.perf_counter()
        image = load_image_rgb(image_path)
        decode_s = round(time.perf_counter() - t_decode, 4)
        width, height = image.size

        adapter = self.runtime.get("sam3")
        precision = getattr(method, "precision", "standard")
        refine_crops = 12 if precision == "precise" else 0
        smooth_level = method.smooth_level
        max_points = method.max_polygon_points
        if precision == "precise":
            # 精确模式优先保留边缘：默认的 medium 平滑会把锯齿磨圆
            if smooth_level == "medium":
                smooth_level = "low"
            max_points = max(max_points, 400)

        # 单类别保持原有语义（method.prompt 可覆盖类别的提示词）；
        # 多类别则每个类别用自己的 name_en/synonyms 各跑一次，结果带上类别名。
        if len(task_spec.classes) == 1:
            cls = task_spec.classes[0]
            plans = [(cls, task_spec.resolved_prompt(), task_spec.prompt_variants())]
        else:
            plans = []
            for cls in task_spec.classes:
                terms = cls.prompt_terms()
                plans.append((cls, terms[0] if terms else cls.name, terms))

        # 多类别时复用 backbone 编码：每个类别都要跑 decoder，但没有必要
        # 重复跑几百毫秒的 image encoder。单类别仍不占缓存，避免挤掉交互式缓存。
        job_cache_key = f"{image_path}#job" if len(plans) > 1 else None

        all_records: list[dict[str, Any]] = []
        all_rles: list[dict] = []
        presence: float | None = None
        times: dict[str, Any] = {"classes": {}, "class_params": {}}
        class_presence: dict[str, float] = {}
        t0 = time.time()

        with self.runtime.inference(), self.runtime.oom_guard():
            for cls, prompt, variants in plans:
                if not prompt:
                    raise ValueError(f"类别 {cls.name!r} 没有可用的提示词")
                params = task_spec.resolved_class_params(cls)
                tried_prompts: list[str] = [prompt]
                dets: list = []
                class_times: dict[str, Any] = {}
                dets, class_times = annotate_image(
                    adapter,
                    image,
                    text=prompt,
                    confidence=params["confidence"],
                    label=prompt,
                    cache_key=job_cache_key,
                    tiling=method.tiling.model_dump(),
                    nms_iou=params["nms_iou"],
                    nms_containment=params["nms_containment"],
                    nms_seam_containment=params["nms_seam_containment"],
                    precision=precision,
                    refine_crop_count=refine_crops,
                )
                # 零检出时用同义词兜底：只在这一张图上多跑，成本可控。
                if not dets and len(variants) > 1:
                    for alt in variants[1:]:
                        tried_prompts.append(alt)
                        dets, alt_times = annotate_image(
                            adapter,
                            image,
                            text=alt,
                            confidence=params["confidence"],
                            label=alt,
                            cache_key=job_cache_key,
                            tiling=method.tiling.model_dump(),
                            nms_iou=params["nms_iou"],
                            nms_containment=params["nms_containment"],
                            nms_seam_containment=params["nms_seam_containment"],
                            precision=precision,
                            refine_crop_count=refine_crops,
                        )
                        class_times = {**alt_times, "fallback_of": prompt}
                        if dets:
                            prompt = alt
                            break

                t_serialize = time.perf_counter()
                records, rles = serialize_detections(
                    dets, width=width, height=height,
                    smooth_level=smooth_level,
                    max_points=max_points,
                )
                class_times["serialize_s"] = round(
                    time.perf_counter() - t_serialize, 4,
                )
                base = len(all_rles)
                for rec in records:
                    rec["class_name"] = cls.name
                    mi = int(rec.get("mask_index", -1))
                    if mi >= 0:
                        rec["mask_index"] = base + mi
                all_records.extend(records)
                all_rles.extend(rles)
                if presence is None:
                    presence = next(
                        (d.presence for d in dets if d.presence is not None), None
                    )

                p = next((d.presence for d in dets if d.presence is not None), None)
                if p is not None:
                    class_presence[cls.name] = float(p)

                class_times["prompt_variants_tried"] = tried_prompts
                class_times["precision"] = precision
                class_times["detections"] = len(records)
                class_times["params"] = params
                times["classes"][cls.name] = class_times
                times["class_params"][cls.name] = params

        times["total"] = round(time.time() - t0, 3)
        times["precision"] = precision
        times["decode_s"] = decode_s
        times["serialize_s"] = round(
            sum(float(t.get("serialize_s", 0.0)) for t in times["classes"].values()),
            4,
        )
        times["job_wall_s"] = round(decode_s + float(times["total"]), 4)
        # 任务级聚合用：把各类别的阶段耗时求和到 job 顶层，避免 API 端重复遍历。
        stage_keys = (
            "load_s", "encode_s", "text_s", "grounding_s",
            "postprocess_s", "nms_s", "preprocess_s",
        )
        times["stages"] = {
            key: round(sum(
                float((t or {}).get(key, 0.0)) for t in times["classes"].values()
            ), 4)
            for key in stage_keys
        }
        times["encode_calls"] = sum(
            int((t or {}).get("encode_calls", 0)) for t in times["classes"].values()
        )
        times["encode_hits"] = sum(
            int((t or {}).get("encode_hits", 0)) for t in times["classes"].values()
        )
        times["grounding_calls"] = sum(
            int((t or {}).get("grounding_calls", 0)) for t in times["classes"].values()
        )

        return {
            "detections": all_records,
            "masks": all_rles,
            "presence": presence,
            "class_presence": class_presence,
            "timings": times,
        }
