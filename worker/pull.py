"""Worker 主动拉取任务的循环。

为什么是「拉」而不是「推」：
  - worker 无状态，可以随时启停、增删；
  - API 重启不影响正在跑的任务；
  - 天然支持把 worker 部署到另一台机器；
  - 不存在「API 以为派出去了、worker 其实没收到」的不一致。

协作方式：
    worker ──POST /internal/claim────→ API     （认领一个 job）
    worker ──POST /internal/result───→ API     （异步回传该图的标注结果）
    worker ──POST /internal/heartbeat→ API     （续租，含预认领/上传中的 job）
    worker ──POST /internal/release──→ API     （停止时退回预认领的 job）

单图墙钟优化（流水线）：
  1. 结果上传放进有界队列，由独立上报线程发送；主线程继续处理下一张图。
  2. 允许提前预认领 1 个 job（claim-ahead），在当前图推理时后台预解码它的图。
  3. 轮廓提取/RLE 序列化放到后台线程，与下一张图的解码/推理重叠；
     序列化不持有 GPU 推理锁。
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class _PermanentUploadError(RuntimeError):
    """API 明确拒绝（4xx），重试无意义。"""


class _TransientUploadError(RuntimeError):
    """网络/5xx 错误，可退避重试。"""


class _ResultReporter(threading.Thread):
    """独立线程：按 FIFO 发送结果，失败退避重试，停止时先排空队列。"""

    def __init__(
        self,
        results_q: queue.Queue,
        *,
        send,
        heartbeat,
        stop_event: threading.Event,
        halt_event: threading.Event,
        max_retries: int = 2,
        backoff: float = 1.0,
        on_success=None,
        on_permanent=None,
        on_failure=None,
    ):
        super().__init__(name="result-reporter", daemon=True)
        self._queue = results_q
        self._send = send
        self._heartbeat = heartbeat
        self._stop_event = stop_event
        self._halt_event = halt_event
        self._max_retries = max(0, int(max_retries))
        self._backoff = max(0.0, float(backoff))
        self._on_success = on_success
        self._on_permanent = on_permanent
        self._on_failure = on_failure
        self.current_job_id: int | None = None

    def run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    return
                continue
            self.current_job_id = int(item.get("job_id") or 0)
            try:
                self._handle(item)
            except Exception:  # noqa: BLE001 - 上报线程不能因回调异常退出
                logger.exception("结果上报线程异常")
            finally:
                self.current_job_id = None
                self._queue.task_done()

    def _handle(self, item: dict[str, Any]) -> None:
        job_id = int(item["job_id"])
        payload = item["payload"]
        attempt = 0
        while True:
            try:
                self._heartbeat(job_id)
                self._send(payload)
            except _PermanentUploadError as exc:
                if self._on_permanent is not None:
                    self._on_permanent(item, str(exc))
                return
            except Exception as exc:  # noqa: BLE001 - 网络/5xx/未知错误都按临时失败
                err = str(exc)
                if attempt >= self._max_retries or self._halt_event.is_set():
                    if self._on_failure is not None:
                        self._on_failure(item, err)
                    return
                attempt += 1
                delay = self._backoff * (2 ** (attempt - 1))
                if delay > 0 and self._halt_event.wait(delay):
                    if self._on_failure is not None:
                        self._on_failure(item, err)
                    return
                continue
            if self._on_success is not None:
                self._on_success(item)
            return


@dataclass
class _PendingJob:
    """推理已完成、后台序列化/等待上传中的 job。"""

    job: dict[str, Any]
    job_id: int
    image_id: int
    image_path: str
    spec: dict[str, Any]
    raw: dict[str, Any]
    future: Future
    submitted_at: float


class JobPuller(threading.Thread):
    """后台线程：不断从 API 拉取待处理作业并执行。"""

    def __init__(
        self,
        runtime,
        *,
        api_base: str = "http://127.0.0.1:8010",
        worker_id: str = "worker",
        idle_poll_interval: float = 5.0,
        lease_seconds: int = 900,
        max_retries: int = 2,
        result_queue_size: int = 4,
        result_retry_attempts: int = 2,
        result_retry_backoff: float = 1.0,
        shutdown_drain_timeout: float = 30.0,
        claim_ahead: bool = True,
        decode_prefetch: bool = True,
        decode_cache_size: int = 2,
        heartbeat_interval: float = 0.0,
    ):
        super().__init__(name="job-puller", daemon=True)
        self.runtime = runtime
        self.api_base = api_base.rstrip("/")
        self.worker_id = worker_id
        self.idle_poll_interval = idle_poll_interval
        self.lease_seconds = lease_seconds
        self.max_retries = max_retries
        self.result_queue_size = max(1, int(result_queue_size))
        self.result_retry_attempts = max(0, int(result_retry_attempts))
        self.result_retry_backoff = max(0.0, float(result_retry_backoff))
        self.shutdown_drain_timeout = max(0.0, float(shutdown_drain_timeout))
        self.claim_ahead = bool(claim_ahead)
        self.decode_prefetch = bool(decode_prefetch)
        self.decode_cache_size = max(0, int(decode_cache_size))
        self.heartbeat_interval = float(heartbeat_interval or 0.0)

        # 同图多任务：job 连续到来时复用解码结果和 backbone 编码。
        # 换图才淘汰；小 LRU 同时保留预解码的下一张图。
        self._job_image_path = ""
        self._decoded_key: tuple[str, int, int] | None = None
        self._decoded_image = None
        self._decode_lock = threading.RLock()
        self._decode_cache: OrderedDict[tuple[str, int, int], Any] = OrderedDict()
        self._decode_futures: dict[str, tuple[tuple[str, int, int], Future]] = {}
        self._decode_pool: ThreadPoolExecutor | None = None
        self._serialize_pool: ThreadPoolExecutor | None = None

        # ⚠️ 不要把它命名为 `_stop`：threading.Thread 内部有一个 `_stop()` 方法，
        # 线程结束后 `is_alive()` 会调用它。同名实例属性会把方法覆盖成 Event，
        # 导致 /health 里一调 `is_alive()` 就抛
        # `TypeError: 'Event' object is not callable`。
        self._stop_event = threading.Event()
        self._reporter_halt = threading.Event()
        self._heartbeat_stop = threading.Event()
        self._heartbeat_lock = threading.Lock()
        self._heartbeat_jobs: set[int] = set()
        self._heartbeat_thread: threading.Thread | None = None
        self._result_queue: queue.Queue = queue.Queue(maxsize=self.result_queue_size)
        self._reporter: _ResultReporter | None = None
        self._client = httpx.Client(timeout=60.0)
        self.processed = 0
        self.failed = 0
        self.upload_failed = 0
        self.last_error = ""
        self._state_ready = True

    # ------------------------------------------------------------------ #
    # 兼容测试/直接调用：允许通过 __new__ 构造后按需补齐运行状态。
    # ------------------------------------------------------------------ #

    def _ensure_state(self) -> None:
        if getattr(self, "_state_ready", False):
            return
        lock = getattr(self, "_state_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._state_lock = lock
        with lock:
            if getattr(self, "_state_ready", False):
                return
            defaults: dict[str, Any] = {
                "api_base": "http://127.0.0.1:8010",
                "worker_id": "worker",
                "idle_poll_interval": 5.0,
                "lease_seconds": 900,
                "max_retries": 2,
                "result_queue_size": 4,
                "result_retry_attempts": 2,
                "result_retry_backoff": 1.0,
                "shutdown_drain_timeout": 30.0,
                "claim_ahead": True,
                "decode_prefetch": True,
                "decode_cache_size": 2,
                "heartbeat_interval": 0.0,
                "_job_image_path": "",
                "_decoded_key": None,
                "_decoded_image": None,
                "processed": 0,
                "failed": 0,
                "upload_failed": 0,
                "last_error": "",
                "_decode_pool": None,
                "_serialize_pool": None,
                "_heartbeat_thread": None,
                "_reporter": None,
            }
            for key, value in defaults.items():
                if not hasattr(self, key):
                    setattr(self, key, value)
            if not hasattr(self, "_decode_lock"):
                self._decode_lock = threading.RLock()
            if not hasattr(self, "_decode_cache"):
                self._decode_cache = OrderedDict()
            if not hasattr(self, "_decode_futures"):
                self._decode_futures = {}
            if not hasattr(self, "_heartbeat_lock"):
                self._heartbeat_lock = threading.Lock()
            if not hasattr(self, "_heartbeat_jobs"):
                self._heartbeat_jobs = set()
            if not hasattr(self, "_stop_event"):
                self._stop_event = threading.Event()
            if not hasattr(self, "_reporter_halt"):
                self._reporter_halt = threading.Event()
            if not hasattr(self, "_heartbeat_stop"):
                self._heartbeat_stop = threading.Event()
            if not hasattr(self, "_result_queue"):
                self._result_queue = queue.Queue(
                    maxsize=max(1, int(getattr(self, "result_queue_size", 4)))
                )
            if not hasattr(self, "_client"):
                self._client = httpx.Client(timeout=60.0)
            self._state_ready = True

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #

    def stop(self) -> None:
        self._stop_event.set()

    def result_queue_depth(self) -> int:
        q = getattr(self, "_result_queue", None)
        return q.qsize() if q is not None else 0

    @property
    def uploading_job_id(self) -> int | None:
        reporter = getattr(self, "_reporter", None)
        return reporter.current_job_id if reporter is not None else None

    def run(self) -> None:
        self._ensure_state()
        logger.info("任务拉取线程启动，API=%s worker_id=%s", self.api_base, self.worker_id)

        # API 可能比 worker 晚启动（README 里就是先起 worker 再起 API），
        # 所以这里一直等到 API 就绪，而不是等 60 秒就放弃。
        if not self._wait_for_api():
            logger.info("收到停止信号，任务拉取线程退出（处理 %d，失败 %d）",
                        self.processed, self.failed)
            return

        self._start_runtime_threads()
        pending: _PendingJob | None = None
        lookahead: dict[str, Any] | None = None
        try:
            while not self._stop_event.is_set():
                job = lookahead
                lookahead = None
                if job is None:
                    try:
                        job = self._claim()
                    except Exception as exc:  # noqa: BLE001
                        self.last_error = f"{type(exc).__name__}: {exc}"
                        logger.warning("认领任务失败：%s", exc)
                        pending = self._collect_pending(pending)
                        self._stop_event.wait(self.idle_poll_interval)
                        continue

                if job is None:
                    # 空队列时先把上一张图的结果收尾再进入空闲等待。
                    pending = self._collect_pending(pending)
                    self._stop_event.wait(self.idle_poll_interval)
                    continue

                job_id = int(job["id"])
                self._heartbeat_add(job_id)
                if self.claim_ahead and not self._stop_event.is_set():
                    try:
                        lookahead = self._claim()
                    except Exception as exc:  # noqa: BLE001
                        self.last_error = f"{type(exc).__name__}: {exc}"
                        logger.warning("预认领下一作业失败：%s", exc)
                        lookahead = None
                    if lookahead is not None:
                        self._heartbeat_add(int(lookahead["id"]))

                pending = self._process_job(job, lookahead, pending)
        finally:
            # 异常退出时也要让上报线程在排空队列后退出。
            self._stop_event.set()
            try:
                pending = self._collect_pending(pending)
            except Exception:  # noqa: BLE001
                logger.exception("停止时收尾结果失败")
            if lookahead is not None:
                self._release_job(lookahead)
            self._drain_results()
            self._stop_runtime_threads()
            logger.info(
                "任务拉取线程已停止（处理 %d，失败 %d，上传失败 %d）",
                self.processed, self.failed, self.upload_failed,
            )

    def _start_runtime_threads(self) -> None:
        interval = self.heartbeat_interval
        if interval <= 0:
            interval = min(max(float(self.lease_seconds) / 3.0, 1.0), 30.0)
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, args=(interval,),
            name="job-heartbeat", daemon=True,
        )
        self._heartbeat_thread.start()
        self._reporter_halt = threading.Event()
        self._reporter = _ResultReporter(
            self._result_queue,
            send=self._post_result,
            heartbeat=self._heartbeat,
            stop_event=self._stop_event,
            halt_event=self._reporter_halt,
            max_retries=self.result_retry_attempts,
            backoff=self.result_retry_backoff,
            on_success=self._on_upload_success,
            on_permanent=self._on_upload_permanent,
            on_failure=self._on_upload_failure,
        )
        self._reporter.start()

    def _stop_runtime_threads(self) -> None:
        self._heartbeat_stop.set()
        thread = self._heartbeat_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._close_executors()

    def _close_executors(self) -> None:
        for name in ("_decode_pool", "_serialize_pool"):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
                setattr(self, name, None)

    # ------------------------------------------------------------------ #
    # HTTP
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

    def _release_job(self, job: dict[str, Any]) -> None:
        job_id = int(job["id"])
        try:
            r = self._client.post(
                f"{self.api_base}/internal/release",
                json={"worker_id": self.worker_id, "job_id": job_id},
                timeout=10.0,
            )
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            logger.warning("退回预认领作业 #%s 失败（将由租约回收）：%s", job_id, exc)
        finally:
            self._heartbeat_remove(job_id)

    def _heartbeat(self, job_id: int) -> None:
        try:
            self._client.post(
                f"{self.api_base}/internal/heartbeat",
                json={"worker_id": self.worker_id, "job_id": job_id},
                timeout=10.0,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("心跳失败（忽略）: %s", exc)

    def _heartbeat_add(self, job_id: int) -> None:
        with self._heartbeat_lock:
            self._heartbeat_jobs.add(int(job_id))

    def _heartbeat_remove(self, job_id: int) -> None:
        with self._heartbeat_lock:
            self._heartbeat_jobs.discard(int(job_id))

    def _heartbeat_loop(self, interval: float) -> None:
        while not self._heartbeat_stop.wait(interval):
            with self._heartbeat_lock:
                ids = list(self._heartbeat_jobs)
            for job_id in ids:
                self._heartbeat(job_id)

    def _post_result(self, payload: dict[str, Any]) -> None:
        """发送结果；把 HTTP 状态区分为可重试/不可重试异常。"""
        try:
            r = self._client.post(
                f"{self.api_base}/internal/result", json=payload, timeout=120.0,
            )
            r.raise_for_status()
        except httpx.HTTPStatusError as exc:
            code = int(exc.response.status_code) if exc.response is not None else 0
            if 400 <= code < 500:
                raise _PermanentUploadError(f"HTTP {code}: {exc}") from exc
            raise _TransientUploadError(f"HTTP {code}: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise _TransientUploadError(f"{type(exc).__name__}: {exc}") from exc

    def _on_upload_success(self, item: dict[str, Any]) -> None:
        job_id = int(item["job_id"])
        payload = item["payload"]
        self._heartbeat_remove(job_id)
        elapsed = time.time() - float(item.get("enqueued_at") or time.time())
        if not payload.get("error"):
            self.processed += 1
            logger.info(
                "作业 #%s 完成：%d 条标注（%.2fs，结果队列/落库 %.2fs）",
                job_id, len(payload.get("detections", [])),
                (payload.get("timings") or {}).get("total", 0), elapsed,
            )
        else:
            logger.info("作业 #%s 失败结果已上报：%s", job_id, payload.get("error"))

    def _on_upload_permanent(self, item: dict[str, Any], error: str) -> None:
        job_id = int(item["job_id"])
        self.upload_failed += 1
        self.last_error = f"结果被 API 拒绝: {error}"
        self._heartbeat_remove(job_id)
        logger.warning("作业 #%s 结果被拒绝（不重试）：%s", job_id, error)

    def _on_upload_failure(self, item: dict[str, Any], error: str) -> None:
        job_id = int(item["job_id"])
        self.upload_failed += 1
        self.last_error = f"回传失败: {error}"
        self._heartbeat_remove(job_id)
        logger.error("作业 #%s 结果回传失败：%s", job_id, error)

    # ------------------------------------------------------------------ #
    # 执行流水线
    # ------------------------------------------------------------------ #

    def _base_payload(self, job: dict[str, Any]) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "job_id": int(job["id"]),
            "image_id": int(job["image_id"]),
            "detections": [],
            "masks": [],
        }

    def _process_job(
        self,
        job: dict[str, Any],
        lookahead: dict[str, Any] | None,
        pending: _PendingJob | None,
    ) -> _PendingJob | None:
        """执行当前 job 的推理并提交后台序列化；同时收尾上一 job 的上传。"""
        job_id = int(job["id"])
        image_id = int(job["image_id"])
        image_info = job.get("image") or {}
        image_path = image_info.get("abs_path", "")
        spec = job.get("spec") or {}

        logger.info("认领作业 #%s（image_id=%s, %s）", job_id, image_id, image_path)
        self._heartbeat(job_id)
        lookahead_path = ((lookahead or {}).get("image") or {}).get("abs_path", "")

        for attempt in range(1, self.max_retries + 2):
            try:
                image, decode_s, decode_cached, decode_prefetched, decode_wait_s = (
                    self._load_image_info(image_path)
                )
                # 当前图已就绪，立刻后台预解码下一 job 的图片。
                if lookahead_path:
                    self._prefetch_decode(lookahead_path)
                decode_info = {
                    "decode_s": decode_s,
                    "decode_cached": decode_cached,
                    "decode_prefetched": decode_prefetched,
                    "decode_wait_s": decode_wait_s,
                }
                raw = self._infer_raw(image_path, spec, image, decode_info)
            except Exception as exc:  # noqa: BLE001
                msg = f"{type(exc).__name__}: {exc}"
                logger.warning("作业 #%s 第 %d 次执行失败：%s", job_id, attempt, msg)
                self._heartbeat(job_id)
                pending = self._collect_pending(pending)
                if attempt > self.max_retries:
                    self.failed += 1
                    payload = self._base_payload(job)
                    payload["error"] = msg
                    self._enqueue_result(payload, job_id=job_id, image_id=image_id)
                    return pending
                time.sleep(min(5 * attempt, 20))
                continue

            # 当前图推理完成：先收尾上一张图的序列化/上传，再把当前图交给
            # 后台序列化线程；下一轮处理 lookahead 时它就在后台跑。
            pending = self._collect_pending(pending)
            try:
                pending = self._submit_serialization(
                    job, image_path, spec, raw,
                )
            except Exception as exc:  # noqa: BLE001
                msg = f"{type(exc).__name__}: {exc}"
                logger.warning("作业 #%s 第 %d 次序列化提交失败：%s", job_id, attempt, msg)
                self._heartbeat(job_id)
                if attempt > self.max_retries:
                    self.failed += 1
                    payload = self._base_payload(job)
                    payload["error"] = msg
                    self._enqueue_result(payload, job_id=job_id, image_id=image_id)
                    return pending
                time.sleep(min(5 * attempt, 20))
                continue
            return pending
        return pending

    def _execute(self, job: dict[str, Any]) -> None:
        """同步执行单个 job 并回传（兼容直接调用；主循环走流水线）。"""
        job_id = int(job["id"])
        image_info = job.get("image") or {}
        image_path = image_info.get("abs_path", "")
        spec = job.get("spec") or {}
        payload = self._base_payload(job)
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
            self._post_result(payload)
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

    def _submit_serialization(
        self,
        job: dict[str, Any],
        image_path: str,
        spec: dict[str, Any],
        raw: dict[str, Any],
    ) -> _PendingJob:
        pool = self._ensure_serialize_pool()
        future = pool.submit(self._serialize_raw, raw)
        return _PendingJob(
            job=job,
            job_id=int(job["id"]),
            image_id=int(job["image_id"]),
            image_path=image_path,
            spec=spec,
            raw=raw,
            future=future,
            submitted_at=time.perf_counter(),
        )

    def _collect_pending(
        self, pending: _PendingJob | None,
    ) -> _PendingJob | None:
        """等待上一 job 的序列化结果并入上传队列（通常早已完成）。"""
        if pending is None:
            return None
        result: dict[str, Any] | None = None
        wait_s = 0.0
        first_exc: Exception | None = None
        fut = pending.future
        if fut.done():
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001
                first_exc = exc
        else:
            t_wait = time.perf_counter()
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001
                first_exc = exc
            wait_s = time.perf_counter() - t_wait

        if result is None:
            last_exc: Exception = first_exc or RuntimeError("序列化结果为空")
            for attempt in range(1, self.max_retries + 1):
                logger.warning(
                    "作业 #%s 序列化失败，第 %d 次重试：%s",
                    pending.job_id, attempt, last_exc,
                )
                time.sleep(min(5 * attempt, 20))
                try:
                    result = self._serialize_raw(pending.raw)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
            if result is None:
                self.failed += 1
                payload = self._base_payload(pending.job)
                payload["error"] = f"{type(last_exc).__name__}: {last_exc}"
                self._enqueue_result(
                    payload, job_id=pending.job_id, image_id=pending.image_id,
                )
                return None

        assert result is not None
        timings = result.setdefault("timings", {})
        timings["serialize_wait_s"] = round(float(wait_s), 4)
        elapsed = time.perf_counter() - pending.submitted_at
        serialize_s = float(timings.get("serialize_s", 0.0) or 0.0)
        timings["pipeline_overlap_s"] = round(
            max(0.0, min(serialize_s, elapsed)), 4,
        )
        payload = self._base_payload(pending.job)
        payload.update(result)
        payload["error"] = ""
        self._enqueue_result(
            payload, job_id=pending.job_id, image_id=pending.image_id,
        )
        return None

    def _enqueue_result(
        self, payload: dict[str, Any], *, job_id: int, image_id: int,
    ) -> None:
        self._ensure_state()
        item = {
            "job_id": int(job_id),
            "image_id": int(image_id),
            "payload": payload,
            "enqueued_at": time.time(),
        }
        q = self._result_queue
        while True:
            try:
                q.put(item, timeout=0.2)
                return
            except queue.Full:
                if self._stop_event.is_set():
                    self.upload_failed += 1
                    self.last_error = f"停止时结果队列已满，丢弃作业 #{job_id}"
                    self._heartbeat_remove(job_id)
                    logger.warning("停止时结果队列已满，丢弃作业 #%s", job_id)
                    return

    def _drain_results(self) -> None:
        reporter = getattr(self, "_reporter", None)
        q = getattr(self, "_result_queue", None)
        if reporter is None or q is None:
            return
        deadline = time.time() + float(self.shutdown_drain_timeout)
        while time.time() < deadline:
            # unfinished_tasks 在 task_done 后归零；同时确保当前项已发完。
            if q.unfinished_tasks == 0 and reporter.current_job_id is None:
                break
            time.sleep(0.05)
        else:
            self._reporter_halt.set()
        reporter.join(timeout=2.0)
        if reporter.is_alive():
            self._reporter_halt.set()
            reporter.join(timeout=1.0)

    # ------------------------------------------------------------------ #
    # 解码：同步/后台预取 + 小 LRU
    # ------------------------------------------------------------------ #

    @staticmethod
    def _stat_key(image_path: str) -> tuple[str, int, int]:
        try:
            st = os.stat(image_path)
            return (image_path, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            # 文件暂时不可读时不要拿旧缓存冒充；让 load_image_rgb 抛原始错误
            return (image_path, 0, 0)

    def _cache_put_locked(self, key: tuple[str, int, int], image: Any) -> None:
        size = int(getattr(self, "decode_cache_size", 2))
        if size <= 0:
            self._decoded_key = key
            self._decoded_image = image
            return
        # 同一路径文件变更后旧条目没有再留着的意义。
        for old_key in [k for k in self._decode_cache if k[0] == key[0] and k != key]:
            self._decode_cache.pop(old_key, None)
        self._decode_cache[key] = image
        self._decode_cache.move_to_end(key)
        while len(self._decode_cache) > size:
            self._decode_cache.popitem(last=False)
        self._decoded_key = key
        self._decoded_image = image

    def _ensure_decode_pool(self) -> ThreadPoolExecutor:
        with self._decode_lock:
            pool = getattr(self, "_decode_pool", None)
            if pool is None:
                pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="job-decode",
                )
                self._decode_pool = pool
            return pool

    def _ensure_serialize_pool(self) -> ThreadPoolExecutor:
        with self._decode_lock:
            pool = getattr(self, "_serialize_pool", None)
            if pool is None:
                pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="job-serialize",
                )
                self._serialize_pool = pool
            return pool

    def _decode_for_prefetch(
        self, image_path: str, key: tuple[str, int, int],
    ) -> tuple[Any, float, tuple[str, int, int]]:
        from annotate_ag.utils.imageio import load_image_rgb

        t_decode = time.perf_counter()
        image = load_image_rgb(image_path)
        decode_s = round(time.perf_counter() - t_decode, 4)
        with self._decode_lock:
            self._cache_put_locked(key, image)
        return image, decode_s, key

    def _prefetch_decode(self, image_path: str) -> None:
        self._ensure_state()
        if not getattr(self, "decode_prefetch", True):
            return
        if int(getattr(self, "decode_cache_size", 2)) <= 0:
            return
        key = self._stat_key(image_path)
        with self._decode_lock:
            if key in self._decode_cache:
                return
            if image_path in self._decode_futures:
                return
            try:
                pool = self._ensure_decode_pool()
                future = pool.submit(self._decode_for_prefetch, image_path, key)
            except RuntimeError:
                return
            self._decode_futures[image_path] = (key, future)

    def _load_image_info(
        self, image_path: str,
    ) -> tuple[Any, float, bool, bool, float]:
        """返回 (image, decode_s, decode_cached, decode_prefetched, decode_wait_s)。

        - 同图再次使用：decode_cached=True、decode_s=0。
        - 预解码在等待前已完成：decode_prefetched=True（decode_s 为实际解码耗时）。
        - 预解码仍在进行：主线程等待时间记在 decode_wait_s。
        """
        self._ensure_state()
        from annotate_ag.utils.imageio import load_image_rgb

        key = self._stat_key(image_path)
        entry = None
        with self._decode_lock:
            # 从预编码中获取图片信息，如果预编码中信息和所要的图片头信息一致则直接拿
            maybe = self._decode_futures.get(image_path)
            if maybe is not None and maybe[0] == key:
                entry = self._decode_futures.pop(image_path)
                maybe = None
            cached = self._decode_cache.get(key)
            # 更新LRU缓存和单图缓存
            if entry is None and cached is not None:
                self._decode_cache.move_to_end(key)
                self._decoded_key = key
                self._decoded_image = cached
                return cached, 0.0, True, False, 0.0

        if entry is not None:
            future = entry[1]
            already_done = future.done()
            wait_s = 0.0
            if already_done:
                image, decode_s, result_key = future.result()
            else:
                t_wait = time.perf_counter()
                image, decode_s, result_key = future.result()
                wait_s = round(time.perf_counter() - t_wait, 4)
            with self._decode_lock:
                self._cache_put_locked(result_key, image)
            return image, float(decode_s), False, bool(already_done), wait_s

        if (key == getattr(self, "_decoded_key", None)
                and getattr(self, "_decoded_image", None) is not None):
            return self._decoded_image, 0.0, True, False, 0.0

        t_decode = time.perf_counter()
        image = load_image_rgb(image_path)
        decode_s = round(time.perf_counter() - t_decode, 4)
        with self._decode_lock:
            self._cache_put_locked(key, image)
        return image, decode_s, False, False, 0.0

    def _load_image(self, image_path: str):
        """兼容旧接口：只返回 (image, decode_s, decode_cached)。"""
        image, decode_s, cached, _prefetched, _wait = self._load_image_info(image_path)
        return image, decode_s, cached

    # ------------------------------------------------------------------ #
    # 推理 + 序列化（可拆分到后台线程）
    # ------------------------------------------------------------------ #

    def _infer_raw(
        self,
        image_path: str,
        spec: dict[str, Any],
        image: Any,
        decode_info: dict[str, Any],
    ) -> dict[str, Any]:
        """执行 GPU 推理，返回尚未序列化的原始检测结果。"""
        from annotate_ag.schemas import TaskSpec

        from .ops.annotate_batch import annotate_image

        task_spec = TaskSpec.model_validate(spec)
        method = task_spec.method
        if not task_spec.classes:
            raise ValueError("TaskSpec 没有类别")
        width, height = image.size

        adapter = self.runtime.get("sam3")
        # 换图时丢掉上一张图的 tile 特征；同图的后续任务继续命中。
        if image_path != getattr(self, "_job_image_path", ""):
            clear_job_cache = getattr(adapter, "clear_job_cache", None)
            if callable(clear_job_cache):
                clear_job_cache()
            self._job_image_path = image_path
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

        # 所有 job 都走独立的 job 特征池：多类别、跨任务都复用 backbone 编码。
        # 与交互式精修/probe 的缓存分开，批量任务不会挤掉画布上的重算缓存。
        job_cache_key = f"{image_path}#job"
        entries: list[dict[str, Any]] = []
        presence: float | None = None
        class_presence: dict[str, float] = {}
        times_classes: dict[str, dict[str, Any]] = {}
        class_params: dict[str, dict[str, float]] = {}
        t0 = time.time()

        requested_model = (task_spec.model_id or getattr(method, "model_id", "") or "").strip()
        actual_model = getattr(adapter, "active_model_id", "sam3")
        with self.runtime.inference(), self.runtime.oom_guard():
            switch = getattr(adapter, "switch_model", None)
            if callable(switch):
                try:
                    actual_model = switch(requested_model)
                except Exception as exc:  # noqa: BLE001 - 加载失败回退基座，不中断任务
                    logger.warning("模型 %s 加载失败，回退基座: %s", requested_model or "base", exc)
                    try:
                        actual_model = switch("")
                    except Exception:  # noqa: BLE001
                        actual_model = getattr(adapter, "active_model_id", "sam3")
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
                    cache_pool="job",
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
                            cache_pool="job",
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

                p = next(
                    (d.presence for d in dets if d.presence is not None), None
                )
                if p is not None:
                    class_presence[cls.name] = float(p)
                if presence is None:
                    presence = p

                entries.append({
                    "cls": cls,
                    "prompt": prompt,
                    "tried_prompts": tried_prompts,
                    "params": params,
                    "dets": dets,
                    "class_times": class_times,
                })
                times_classes[cls.name] = class_times
                class_params[cls.name] = params

        infer_s = time.time() - t0
        return {
            "width": width,
            "height": height,
            "precision": precision,
            "smooth_level": smooth_level,
            "max_points": max_points,
            "entries": entries,
            "presence": presence,
            "class_presence": class_presence,
            "times_classes": times_classes,
            "class_params": class_params,
            "infer_s": infer_s,
            "decode_s": float(decode_info.get("decode_s", 0.0)),
            "decode_cached": bool(decode_info.get("decode_cached", False)),
            "decode_prefetched": bool(decode_info.get("decode_prefetched", False)),
            "decode_wait_s": float(decode_info.get("decode_wait_s", 0.0)),
            "model_id": actual_model,
        }

    def _serialize_raw(self, raw: dict[str, Any]) -> dict[str, Any]:
        """纯 CPU 序列化（轮廓/RLE），不触碰 adapter / GPU 锁。"""
        from .ops.annotate_batch import serialize_detections

        width = int(raw["width"])
        height = int(raw["height"])
        precision = raw["precision"]
        smooth_level = raw["smooth_level"]
        max_points = int(raw["max_points"])
        all_records: list[dict[str, Any]] = []
        all_rles: list[dict] = []
        times: dict[str, Any] = {
            "classes": {},
            "class_params": dict(raw["class_params"]),
        }
        for entry in raw["entries"]:
            cls = entry["cls"]
            dets = entry["dets"]
            t_serialize = time.perf_counter()
            records, rles = serialize_detections(
                dets, width=width, height=height,
                smooth_level=smooth_level,
                max_points=max_points,
            )
            serialize_s = round(time.perf_counter() - t_serialize, 4)
            class_times = dict(entry["class_times"])
            class_times["serialize_s"] = serialize_s
            base = len(all_rles)
            for rec in records:
                rec["class_name"] = cls.name
                mi = int(rec.get("mask_index", -1))
                if mi >= 0:
                    rec["mask_index"] = base + mi
            all_records.extend(records)
            all_rles.extend(rles)
            class_times["prompt_variants_tried"] = entry["tried_prompts"]
            class_times["precision"] = precision
            class_times["detections"] = len(records)
            class_times["params"] = entry["params"]
            times["classes"][cls.name] = class_times

        decode_s = float(raw.get("decode_s", 0.0))
        decode_wait_s = float(raw.get("decode_wait_s", 0.0))
        times["precision"] = precision
        times["decode_s"] = decode_s
        times["serialize_s"] = round(
            sum(float(t.get("serialize_s", 0.0)) for t in times["classes"].values()),
            4,
        )
        times["serialize_wait_s"] = 0.0
        times["pipeline_overlap_s"] = 0.0
        times["total"] = round(float(raw["infer_s"]) + float(times["serialize_s"]), 3)
        times["job_wall_s"] = round(decode_s + float(times["total"]), 4)
        times["decode_cached"] = bool(raw.get("decode_cached", False))
        times["decode_prefetched"] = bool(raw.get("decode_prefetched", False))
        times["decode_wait_s"] = round(decode_wait_s, 4)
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
        for key in ("encode_calls", "encode_hits", "text_calls", "text_hits",
                    "grounding_calls"):
            times[key] = sum(
                int((t or {}).get(key, 0)) for t in times["classes"].values()
            )
        return {
            "detections": all_records,
            "masks": all_rles,
            "presence": raw.get("presence"),
            "class_presence": raw.get("class_presence") or {},
            "model_id": raw.get("model_id", ""),
            "timings": times,
        }

    def _run_job(self, image_path: str, spec: dict[str, Any]) -> dict[str, Any]:
        """同步执行单张图的标注（推理 + 序列化；流水线按阶段拆开调用）。"""
        image, decode_s, decode_cached, decode_prefetched, decode_wait_s = (
            self._load_image_info(image_path)
        )
        decode_info = {
            "decode_s": decode_s,
            "decode_cached": decode_cached,
            "decode_prefetched": decode_prefetched,
            "decode_wait_s": decode_wait_s,
        }
        raw = self._infer_raw(image_path, spec, image, decode_info)
        return self._serialize_raw(raw)
