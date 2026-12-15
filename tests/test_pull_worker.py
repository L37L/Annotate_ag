"""批量 job 执行：单类 job 也启用 job 池、同图复用解码、换图清编码缓存。"""

from __future__ import annotations

import contextlib

from PIL import Image

from worker.pull import JobPuller


class _Adapter:
    def __init__(self):
        self.calls: list[dict] = []
        self.clear_calls = 0

    def annotate(self, image, *, text="", confidence=0.5, label="",
                 cache_key=None, cache_pool="interactive", reset=True,
                 timings=None):
        self.calls.append({
            "cache_key": cache_key,
            "cache_pool": cache_pool,
            "text": text,
        })
        if timings is not None:
            timings.update({
                "load_s": 0.0, "encode_s": 0.01, "text_s": 0.01,
                "grounding_s": 0.01, "postprocess_s": 0.0,
                "encode_calls": 1, "encode_hits": 0,
                "text_calls": 1, "text_hits": 0,
                "grounding_calls": 1, "total_s": 0.05,
            })
        return []

    def clear_job_cache(self):
        self.clear_calls += 1


class _Runtime:
    def __init__(self, adapter):
        self.adapter = adapter

    def get(self, name):
        return self.adapter

    @contextlib.contextmanager
    def inference(self):
        yield

    @contextlib.contextmanager
    def oom_guard(self):
        yield


_SPEC = {
    "intent": "annotate",
    "project_id": "p",
    "classes": [{"name": "car", "name_en": "car"}],
    "method": {"type": "text_prompt", "prompt": "car"},
    "granularity": "mask+polygon",
    "verification": {"enabled": True, "level": "basic"},
}


def test_single_class_job_uses_job_pool_and_reuses_decode(tmp_path, monkeypatch):
    from annotate_ag.utils import imageio

    path_a = tmp_path / "a.png"
    path_b = tmp_path / "b.png"
    Image.new("RGB", (20, 10), (1, 2, 3)).save(path_a)
    Image.new("RGB", (20, 10), (4, 5, 6)).save(path_b)

    loads: list[str] = []

    def fake_load(path):
        loads.append(str(path))
        return Image.new("RGB", (20, 10), (0, 0, 0))

    monkeypatch.setattr(imageio, "load_image_rgb", fake_load)

    adapter = _Adapter()
    puller = JobPuller(_Runtime(adapter))
    path_a_str = str(path_a)
    path_b_str = str(path_b)

    first = puller._run_job(path_a_str, _SPEC)
    assert adapter.calls[-1]["cache_key"] == f"{path_a_str}#job"
    assert adapter.calls[-1]["cache_pool"] == "job"
    assert first["timings"]["decode_cached"] is False
    assert first["timings"]["decode_s"] >= 0.0
    assert first["timings"]["text_calls"] == 1
    assert loads == [path_a_str]
    assert adapter.clear_calls == 1  # 首次进入新图

    # 同图第二个任务：复用解码结果，不重新清 job 池
    second = puller._run_job(path_a_str, _SPEC)
    assert second["timings"]["decode_cached"] is True
    assert second["timings"]["decode_s"] == 0.0
    assert loads == [path_a_str]
    assert adapter.clear_calls == 1
    assert adapter.calls[-1]["cache_key"] == f"{path_a_str}#job"

    # 换图：清 job 池并重新解码
    third = puller._run_job(path_b_str, _SPEC)
    assert third["timings"]["decode_cached"] is False
    assert loads == [path_a_str, path_b_str]
    assert adapter.clear_calls == 2
    assert adapter.calls[-1]["cache_key"] == f"{path_b_str}#job"


# --------------------------------------------------------------------------- #
# 异步上传 / 预认领 / 预解码 / 后台序列化
# --------------------------------------------------------------------------- #

import queue  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402

from worker.pull import (  # noqa: E402
    _PendingJob,
    _PermanentUploadError,
    _ResultReporter,
    _TransientUploadError,
)


def _wait_until(pred, timeout: float = 3.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("条件未在超时内满足")


def test_reporter_retries_transient_then_succeeds():
    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    halt = threading.Event()
    sends: list[int] = []
    heartbeats: list[int] = []
    succeeded: list[dict] = []
    failed: list[str] = []

    def send(payload):
        sends.append(payload["job_id"])
        if len(sends) == 1:
            raise _TransientUploadError("boom")

    rep = _ResultReporter(
        q, send=send, heartbeat=heartbeats.append,
        stop_event=stop, halt_event=halt,
        max_retries=2, backoff=0.0,
        on_success=succeeded.append,
        on_failure=lambda item, err: failed.append(err),
    )
    item = {"job_id": 7, "payload": {"job_id": 7, "error": ""},
            "enqueued_at": time.time()}
    q.put(item)
    rep.start()
    _wait_until(lambda: len(succeeded) == 1)
    stop.set()
    rep.join(timeout=2)
    assert not rep.is_alive()
    assert sends == [7, 7]
    assert heartbeats == [7, 7]
    assert failed == []
    assert q.unfinished_tasks == 0


def test_reporter_does_not_retry_permanent_4xx():
    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    halt = threading.Event()
    sends: list[int] = []
    permanent: list[str] = []

    def send(payload):
        sends.append(payload["job_id"])
        raise _PermanentUploadError("HTTP 409")

    rep = _ResultReporter(
        q, send=send, heartbeat=lambda job_id: None,
        stop_event=stop, halt_event=halt,
        max_retries=3, backoff=0.0,
        on_permanent=lambda item, err: permanent.append(err),
    )
    q.put({"job_id": 9, "payload": {"job_id": 9}, "enqueued_at": time.time()})
    rep.start()
    _wait_until(lambda: len(permanent) == 1)
    stop.set()
    rep.join(timeout=2)
    assert sends == [9]
    assert "409" in permanent[0]


def test_reporter_exhausts_transient_retries():
    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    halt = threading.Event()
    sends: list[int] = []
    failed: list[str] = []

    def send(payload):
        sends.append(payload["job_id"])
        raise _TransientUploadError("down")

    rep = _ResultReporter(
        q, send=send, heartbeat=lambda job_id: None,
        stop_event=stop, halt_event=halt,
        max_retries=1, backoff=0.0,
        on_failure=lambda item, err: failed.append(err),
    )
    q.put({"job_id": 3, "payload": {"job_id": 3}, "enqueued_at": time.time()})
    rep.start()
    _wait_until(lambda: len(failed) == 1)
    stop.set()
    rep.join(timeout=2)
    assert sends == [3, 3]
    assert failed == ["down"]


def test_reporter_drains_queue_on_stop():
    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    halt = threading.Event()
    sends: list[int] = []
    rep = _ResultReporter(
        q, send=lambda payload: sends.append(payload["job_id"]),
        heartbeat=lambda job_id: None,
        stop_event=stop, halt_event=halt,
    )
    for jid in (1, 2, 3):
        q.put({"job_id": jid, "payload": {"job_id": jid},
               "enqueued_at": time.time()})
    stop.set()
    rep.start()
    rep.join(timeout=2)
    assert not rep.is_alive()
    assert sends == [1, 2, 3]
    assert q.unfinished_tasks == 0


def test_enqueue_result_applies_backpressure_and_stop_drop():
    puller = JobPuller(_Runtime(_Adapter()), result_queue_size=1)
    puller._enqueue_result({"job_id": 1}, job_id=1, image_id=1)
    assert puller.result_queue_depth() == 1

    def second():
        puller._enqueue_result({"job_id": 2}, job_id=2, image_id=2)

    thread = threading.Thread(target=second)
    thread.start()
    time.sleep(0.15)
    assert thread.is_alive()  # 队列满会阻塞主循环形成背压
    first = puller._result_queue.get_nowait()
    puller._result_queue.task_done()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert first["job_id"] == 1
    assert puller._result_queue.get_nowait()["job_id"] == 2

    # 队列满且已收到停止信号：丢弃并计数，不能卡住退出
    puller._enqueue_result({"job_id": 3}, job_id=3, image_id=3)
    puller._stop_event.set()
    puller._enqueue_result({"job_id": 4}, job_id=4, image_id=4)
    assert puller.upload_failed == 1
    assert "队列已满" in puller.last_error


def test_decode_prefetch_hits_and_same_image_cache(tmp_path, monkeypatch):
    from annotate_ag.utils import imageio

    path_a = tmp_path / "a.png"
    path_b = tmp_path / "b.png"
    Image.new("RGB", (20, 10), (1, 2, 3)).save(path_a)
    Image.new("RGB", (20, 10), (4, 5, 6)).save(path_b)
    loads: list[str] = []

    def fake_load(path):
        loads.append(str(path))
        return Image.new("RGB", (20, 10), (0, 0, 0))

    monkeypatch.setattr(imageio, "load_image_rgb", fake_load)
    puller = JobPuller(_Runtime(_Adapter()), decode_prefetch=True,
                       decode_cache_size=2)
    try:
        _img, ds, cached, prefetched, wait = puller._load_image_info(str(path_a))
        assert cached is False and prefetched is False
        assert ds >= 0.0 and wait == 0.0
        assert loads == [str(path_a)]

        puller._prefetch_decode(str(path_b))
        future = puller._decode_futures[str(path_b)][1]
        future.result(timeout=2)

        _img, ds2, cached2, prefetched2, wait2 = puller._load_image_info(
            str(path_b))
        assert cached2 is False
        assert prefetched2 is True
        assert ds2 >= 0.0
        assert wait2 == 0.0
        assert loads == [str(path_a), str(path_b)]

        # 同图第二个 job：命中解码缓存，不再解码
        _img, ds3, cached3, prefetched3, wait3 = puller._load_image_info(
            str(path_b))
        assert cached3 is True and prefetched3 is False
        assert ds3 == 0.0 and wait3 == 0.0
        assert loads == [str(path_a), str(path_b)]
    finally:
        puller._close_executors()


def test_decode_prefetch_waits_when_not_finished_and_reports_wait(
    tmp_path, monkeypatch,
):
    from annotate_ag.utils import imageio

    path_a = tmp_path / "a.png"
    path_b = tmp_path / "b.png"
    Image.new("RGB", (20, 10), (1, 2, 3)).save(path_a)
    Image.new("RGB", (20, 10), (4, 5, 6)).save(path_b)
    started = threading.Event()
    release = threading.Event()

    def slow_load(path):
        if str(path) == str(path_b):
            started.set()
            release.wait(2.0)
        return Image.new("RGB", (20, 10), (0, 0, 0))

    monkeypatch.setattr(imageio, "load_image_rgb", slow_load)
    puller = JobPuller(_Runtime(_Adapter()), decode_prefetch=True,
                       decode_cache_size=2)
    try:
        puller._prefetch_decode(str(path_b))
        assert started.wait(2.0)
        info: dict = {}
        waiter = threading.Thread(
            target=lambda: info.setdefault(
                "value", puller._load_image_info(str(path_b))
            )
        )
        waiter.start()
        time.sleep(0.15)
        release.set()
        waiter.join(timeout=2.0)
        _img, ds, cached, prefetched, wait = info["value"]
        assert cached is False
        assert prefetched is False  # 等待时还没完成
        assert wait > 0.0
        assert ds >= 0.0
    finally:
        puller._close_executors()


def test_decode_cache_lru_and_prefetch_error(tmp_path, monkeypatch):
    from annotate_ag.utils import imageio

    paths = []
    for name in ("a", "b", "c", "bad"):
        p = tmp_path / f"{name}.png"
        Image.new("RGB", (10, 10)).save(p)
        paths.append(str(p))
    loads: list[str] = []

    def fake_load(path):
        loads.append(str(path))
        if str(path) == paths[3]:
            raise ValueError("坏图")
        return Image.new("RGB", (10, 10))

    monkeypatch.setattr(imageio, "load_image_rgb", fake_load)
    puller = JobPuller(_Runtime(_Adapter()), decode_prefetch=True,
                       decode_cache_size=2)
    try:
        for p in paths[:3]:
            puller._load_image_info(p)
        assert loads == paths[:3]
        # a 已被 LRU 淘汰，需要重新解码；c 最近使用过仍在缓存
        puller._load_image_info(paths[0])
        assert loads == [*paths[:3], paths[0]]
        _img, ds, cached, _pref, _wait = puller._load_image_info(paths[2])
        assert cached is True and ds == 0.0

        puller._prefetch_decode(paths[3])
        with pytest.raises(ValueError, match="坏图"):
            puller._load_image_info(paths[3])
    finally:
        puller._close_executors()


def _job(job_id: int, image_id: int, path: str) -> dict:
    return {
        "id": job_id,
        "image_id": image_id,
        "image": {"abs_path": path},
        "spec": _SPEC,
    }


def test_pipeline_overlaps_serialization_with_next_inference(monkeypatch):
    puller = JobPuller(_Runtime(_Adapter()))
    puller._heartbeat = lambda job_id: None
    puller._load_image_info = lambda path: (
        Image.new("RGB", (20, 10)), 0.0, False, True, 0.0,
    )
    puller._prefetch_decode = lambda path: None
    events: list[tuple[str, str]] = []
    allow_serialize = threading.Event()

    def fake_infer(path, spec, image, decode_info):
        events.append(("infer", path))
        if path == "b":
            allow_serialize.set()
        return {"path": path}

    def fake_serialize(raw):
        path = raw["path"]
        if path == "a":
            # 等 B 的推理真正开始后才允许 A 序列化结束，验证重叠
            allow_serialize.wait(2.0)
        events.append(("serialize", path))
        return {
            "detections": [{"path": path}],
            "masks": [],
            "presence": None,
            "class_presence": {},
            "timings": {
                "total": 0.1, "serialize_s": 0.05,
                "decode_prefetched": True,
            },
        }

    monkeypatch.setattr(puller, "_infer_raw", fake_infer)
    monkeypatch.setattr(puller, "_serialize_raw", fake_serialize)
    try:
        job_a = _job(1, 1, "a")
        job_b = _job(2, 2, "b")
        pending = puller._process_job(job_a, lookahead=job_b, pending=None)
        assert isinstance(pending, _PendingJob)
        assert pending.job_id == 1
        assert events == [("infer", "a")]
        assert puller._result_queue.empty()

        pending2 = puller._process_job(job_b, lookahead=None, pending=pending)
        assert isinstance(pending2, _PendingJob)
        assert pending2.job_id == 2
        assert events.index(("infer", "a")) < events.index(("infer", "b"))
        assert events.index(("infer", "b")) < events.index(("serialize", "a"))
        assert puller._collect_pending(pending2) is None

        item_a = puller._result_queue.get_nowait()
        item_b = puller._result_queue.get_nowait()
        assert [item_a["job_id"], item_b["job_id"]] == [1, 2]
        assert item_a["payload"]["detections"] == [{"path": "a"}]
        timings_a = item_a["payload"]["timings"]
        assert "serialize_wait_s" in timings_a
        assert "pipeline_overlap_s" in timings_a
        assert timings_a["decode_prefetched"] is True
    finally:
        puller._close_executors()


def test_serialization_failure_retries_and_reports_error(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    puller = JobPuller(_Runtime(_Adapter()))
    calls = {"n": 0}

    def flaky(raw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("轮廓失败")
        return {
            "detections": [{"ok": 1}], "masks": [], "presence": None,
            "class_presence": {}, "timings": {"total": 0.1, "serialize_s": 0.02},
        }

    monkeypatch.setattr(puller, "_serialize_raw", flaky)
    try:
        pending = puller._submit_serialization(
            _job(1, 1, "a"), "a", _SPEC, {"raw": 1},
        )
        puller._collect_pending(pending)
        item = puller._result_queue.get_nowait()
        assert calls["n"] == 2
        assert item["payload"]["error"] == ""
        assert item["payload"]["detections"] == [{"ok": 1}]
    finally:
        puller._close_executors()

    puller2 = JobPuller(_Runtime(_Adapter()))
    puller2._heartbeat = lambda job_id: None

    def always_fail(raw):
        raise RuntimeError("总是失败")

    monkeypatch.setattr(puller2, "_serialize_raw", always_fail)
    try:
        pending = puller2._submit_serialization(
            _job(2, 2, "a"), "a", _SPEC, {"raw": 1},
        )
        puller2._collect_pending(pending)
        item = puller2._result_queue.get_nowait()
        assert "总是失败" in item["payload"]["error"]
        assert puller2.failed == 1
    finally:
        puller2._close_executors()


class _Resp:
    def __init__(self, data=None, status_code: int = 200):
        self._data = data or {}
        self.status_code = status_code

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeClient:
    def __init__(self, jobs: list[dict]):
        self.jobs = list(jobs)
        self.lock = threading.Lock()
        self.results: list[dict] = []
        self.heartbeats: list[dict] = []
        self.releases: list[dict] = []

    def get(self, url, timeout=None):
        return _Resp({})

    def post(self, url, json=None, timeout=None):
        if url.endswith("/internal/claim"):
            with self.lock:
                job = self.jobs.pop(0) if self.jobs else None
            return _Resp({"job": job})
        if url.endswith("/internal/heartbeat"):
            with self.lock:
                self.heartbeats.append(json or {})
            return _Resp({"ok": True})
        if url.endswith("/internal/release"):
            with self.lock:
                self.releases.append(json or {})
            return _Resp({"ok": True, "released": True})
        if url.endswith("/internal/result"):
            with self.lock:
                self.results.append(json or {})
            return _Resp({"ok": True})
        return _Resp({})


def _stub_pipeline(puller: JobPuller, *, block_infer=None, release_event=None):
    puller._load_image_info = lambda path: (
        Image.new("RGB", (20, 10)), 0.0, False, False, 0.0,
    )
    puller._prefetch_decode = lambda path: None

    def fake_infer(path, spec, image, decode_info):
        if block_infer is not None:
            block_infer.set()
            if release_event is not None:
                release_event.wait(2.0)
        return {"path": path}

    def fake_serialize(raw):
        return {
            "detections": [{"path": raw["path"]}], "masks": [],
            "presence": None, "class_presence": {},
            "timings": {
                "total": 0.01, "serialize_s": 0.0,
                "decode_s": 0.0, "decode_cached": False,
                "decode_prefetched": False, "decode_wait_s": 0.0,
                "serialize_wait_s": 0.0, "pipeline_overlap_s": 0.0,
                "stages": {}, "encode_calls": 0, "encode_hits": 0,
                "text_calls": 0, "text_hits": 0, "grounding_calls": 0,
            },
        }

    puller._infer_raw = fake_infer
    puller._serialize_raw = fake_serialize


def test_run_pipeline_posts_all_results_in_order():
    puller = JobPuller(
        _Runtime(_Adapter()), worker_id="w1", idle_poll_interval=0.02,
        claim_ahead=True, decode_prefetch=False, heartbeat_interval=5.0,
    )
    client = _FakeClient([_job(1, 1, "a"), _job(2, 2, "b")])
    puller._client = client
    _stub_pipeline(puller)
    puller.start()
    try:
        _wait_until(lambda: len(client.results) == 2)
    finally:
        puller.stop()
        puller.join(timeout=3.0)
    assert not puller.is_alive()
    assert [r["job_id"] for r in client.results] == [1, 2]
    assert client.releases == []
    assert puller.processed == 2
    assert puller.upload_failed == 0


def test_run_pipeline_releases_lookahead_on_stop():
    puller = JobPuller(
        _Runtime(_Adapter()), worker_id="w1", idle_poll_interval=0.02,
        claim_ahead=True, decode_prefetch=False, heartbeat_interval=0.02,
    )
    client = _FakeClient([_job(1, 1, "a"), _job(2, 2, "b")])
    puller._client = client
    infer_started = threading.Event()
    release_event = threading.Event()
    _stub_pipeline(
        puller, block_infer=infer_started, release_event=release_event,
    )
    puller.start()
    try:
        assert infer_started.wait(2.0)
        # 当前 job 和预认领的下一 job 都在心跳集合里
        _wait_until(lambda: puller._heartbeat_jobs == {1, 2})
        puller.stop()
        release_event.set()
        puller.join(timeout=4.0)
    finally:
        if puller.is_alive():
            release_event.set()
            puller.stop()
            puller.join(timeout=2.0)
    assert not puller.is_alive()
    assert [r["job_id"] for r in client.results] == [1]
    assert [r["job_id"] for r in client.releases] == [2]
    assert puller.processed == 1
    # 停止后心跳集合清理
    assert puller._heartbeat_jobs == set()
