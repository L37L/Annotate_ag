"""Worker 运行时：模型常驻、显存预算、空闲卸载。

设计要点：
  - **模型常驻**：SAM3 加载一次要几十秒，必须复用。批量任务期间不重复加载。
  - **显存预检**：加载前先查空闲显存，不足就明确报错而不是 OOM 崩掉——
    这是共享机器，OOM 会连带影响同机其他人的任务。
  - **空闲卸载**：默认 10 分钟无活动就释放显存（可配置），做「好邻居」。
  - **单推理锁**：一个进程内串行执行 GPU 推理，避免多线程争抢 CUDA 上下文；
    吞吐靠批大小和多个 worker 进程（多卡）来提升，不是靠同卡多线程。
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from . import device as device_utils
from .adapters.base import Adapter

logger = logging.getLogger(__name__)


class OutOfVram(RuntimeError):
    """显存不足，且已尝试过回收。"""


class Runtime:
    """管理本进程内所有模型的生命周期。"""

    def __init__(
        self,
        *,
        device_selector: str | int | None = None,
        idle_unload_seconds: int = 600,
        memory_fraction: float | None = None,
        worker_id: str = "worker",
        dtype: str = "auto",
        allow_device_failover: bool = True,
    ):
        self.worker_id = worker_id
        self.device_selector = device_selector
        self.idle_unload_seconds = int(idle_unload_seconds)
        self.memory_fraction = memory_fraction
        # 配置里写的精度偏好（"auto" 表示按当前显卡算力决定）
        self.dtype_pref = dtype
        self.allow_device_failover = bool(allow_device_failover)

        self.gpu = device_utils.resolve_device(device_selector)
        self.device = device_utils.device_string(self.gpu)
        self.dtype = self._resolve_dtype(self.gpu)

        self._adapters: dict[str, Adapter] = {}
        self._factories: dict[str, Any] = {}
        self._pinned: set[str] = set()
        self._lock = threading.RLock()
        self._infer_lock = threading.RLock()
        self._last_activity = time.time()
        self._loading: set[str] = set()

        self._apply_memory_fraction()
        self._start_idle_watchdog()

        logger.info("Runtime 就绪：%s", self.gpu.describe())

    # ------------------------------------------------------------------ #
    # 初始化辅助
    # ------------------------------------------------------------------ #

    def _resolve_dtype(self, gpu: device_utils.GpuInfo) -> str:
        """按当前显卡决定精度。

        Turing (sm_75, 如 2080 Ti) 没有原生 bf16，只能用 fp16；
        Ampere 及以上 (sm_80+) 用 bf16。切卡后必须重新算一遍——
        fp16 的模型拿到 Ampere 上跑是浪费，bf16 拿到 Turing 上跑是错的。
        """
        if self.dtype_pref and self.dtype_pref != "auto":
            return self.dtype_pref
        return gpu.preferred_dtype

    def _switch_device(self, gpu: device_utils.GpuInfo) -> None:
        """在加载前切换到另一张卡（只在原卡空间不足时发生）。"""
        if gpu.index == self.gpu.index:
            return
        self.gpu = gpu
        self.device = device_utils.device_string(gpu)
        self.dtype = self._resolve_dtype(gpu)
        # 显存上限是**按设备**设置的，换卡后要在新卡上重设一遍
        self._apply_memory_fraction()
        # 换了卡，之前缓存的显存相关设置与特征缓存都失效
        self._featureless_reset_for_device_change()

    def _featureless_reset_for_device_change(self) -> None:
        """换卡后清掉已有的适配器与缓存（张量还在旧卡上）。"""
        with self._lock:
            for name, adapter in list(self._adapters.items()):
                try:
                    adapter.unload()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("换卡时卸载 %s 失败: %s", name, exc)
            self._adapters.clear()
        self._empty_cache()

    def _apply_memory_fraction(self) -> None:
        """限制本进程的显存上限，避免把同机其他用户的任务挤爆。"""
        if self.memory_fraction is None:
            return
        try:
            import torch

            torch.cuda.set_per_process_memory_fraction(
                float(self.memory_fraction), self.gpu.index
            )
            logger.info("已限制本进程显存占用为 %.0f%%", self.memory_fraction * 100)
        except Exception as exc:  # noqa: BLE001
            logger.warning("设置显存上限失败（忽略）: %s", exc)

    def _start_idle_watchdog(self) -> None:
        if self.idle_unload_seconds <= 0:
            return

        def loop() -> None:
            while True:
                time.sleep(min(60, max(5, self.idle_unload_seconds // 4)))
                idle = time.time() - self._last_activity
                if idle < self.idle_unload_seconds:
                    continue
                with self._lock:
                    targets = [n for n in self._adapters
                               if n not in self._pinned and self._adapters[n].is_loaded()]
                if targets:
                    logger.info("空闲 %.0fs，自动卸载：%s", idle, ", ".join(targets))
                    for name in targets:
                        self.unload(name)

        threading.Thread(target=loop, name="idle-watchdog", daemon=True).start()

    # ------------------------------------------------------------------ #
    # 适配器注册与获取
    # ------------------------------------------------------------------ #

    def register(self, name: str, factory, *, pinned: bool = False) -> None:
        """注册一个延迟加载的适配器工厂。

        Args:
            factory: 无参可调用对象，返回 Adapter
            pinned: True 表示不参与空闲卸载（例如任务执行期间）
        """
        self._factories[name] = factory
        if pinned:
            self._pinned.add(name)

    def get(self, name: str) -> Adapter:
        """获取适配器（必要时加载）。"""
        self.touch()
        with self._lock:
            adapter = self._adapters.get(name)
            if adapter is not None and adapter.is_loaded():
                return adapter

            if name not in self._factories:
                raise KeyError(f"未注册的适配器 {name!r}，已注册：{sorted(self._factories)}")

            if name in self._loading:
                raise RuntimeError(f"适配器 {name} 正在加载中")

            self._loading.add(name)
            try:
                # 先构造一次只为拿显存需求。构造只是存几个路径/设备字符串，
                # 不碰 GPU，所以即使下面换了卡要重建也不心疼。
                adapter = self._factories[name]()
                need = adapter.vram_estimate_gb()

                # 挑一张装得下的卡：首选卡被别人占满时会自动切到有空闲的卡。
                # 共享机器上这是刚需——实测遇到过绑定的 2080 Ti 只剩 3.8GB，
                # 而两块 A6000 各有 10GB 空闲。
                chosen = device_utils.pick_device_for_load(
                    self.gpu, need, allow_failover=self.allow_device_failover
                )
                if chosen.index != self.gpu.index:
                    self._switch_device(chosen)
                    # 换了卡就用新设备重建（工厂读取的是 self.device / self.dtype）
                    adapter = self._factories[name]()

                logger.info("加载适配器 %s（预计 %.1fGB，设备 %s，精度 %s）",
                            name, need, self.device, self.dtype)
                adapter.load()
                self._adapters[name] = adapter
                return adapter
            finally:
                self._loading.discard(name)

    def get_if_loaded(self, name: str) -> Adapter | None:
        with self._lock:
            a = self._adapters.get(name)
            return a if (a is not None and a.is_loaded()) else None

    def unload(self, name: str | None = None) -> None:
        """卸载一个或全部适配器。"""
        with self._lock:
            targets = [name] if name else list(self._adapters)
            for n in targets:
                a = self._adapters.pop(n, None)
                if a is not None:
                    try:
                        a.unload()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("卸载 %s 失败: %s", n, exc)
        self._empty_cache()

    @staticmethod
    def _empty_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:  # noqa: BLE001
            pass

    def touch(self) -> None:
        self._last_activity = time.time()

    def idle_seconds(self) -> float:
        return time.time() - self._last_activity

    # ------------------------------------------------------------------ #
    # 推理
    # ------------------------------------------------------------------ #

    @contextmanager
    def inference(self) -> Iterator[None]:
        """串行化 GPU 推理并刷新活动时间。"""
        self.touch()
        with self._infer_lock:
            yield

    @contextmanager
    def oom_guard(self, on_retry=None) -> Iterator[None]:
        """显存不足时回收缓存并允许上层重试。

        用法：
            with runtime.oom_guard():
                ...
        捕获 torch.cuda.OutOfMemoryError，清缓存后抛出 OutOfVram，
        由调用方（如批处理）决定是否减半批大小重试。
        """
        try:
            yield
        except Exception as exc:  # noqa: BLE001
            name = type(exc).__name__
            if "OutOfMemory" not in name:
                raise
            logger.warning("显存不足：%s，回收缓存后抛出 OutOfVram", exc)
            self._empty_cache()
            if on_retry is not None:
                on_retry()
            raise OutOfVram(str(exc)) from exc

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #

    def health(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "device": self.device,
            "gpu": self.gpu.name,
            "gpu_uuid": self.gpu.uuid,
            "dtype": self.dtype,
            "adapters": {n: a.health() for n, a in self._adapters.items()},
            "registered": sorted(self._factories),
            "loading": sorted(self._loading),
            "idle_seconds": round(self.idle_seconds(), 1),
            "idle_unload_seconds": self.idle_unload_seconds,
        }

    def info(self) -> dict[str, Any]:
        """较重的信息（会查一次显存），供 /info 用。"""
        data = self.health()
        try:
            fresh = device_utils.list_gpus()
            cur = next((g for g in fresh if g.index == self.gpu.index), None)
            if cur:
                data["free_gb"] = round(cur.free_gb, 2)
                data["total_gb"] = round(cur.total_gb, 2)
        except Exception as exc:  # noqa: BLE001
            data["vram_error"] = str(exc)
        try:
            import torch

            data["torch"] = torch.__version__
            data["torch_allocated_gb"] = round(
                torch.cuda.memory_allocated(self.gpu.index) / 1e9, 2
            ) if torch.cuda.is_available() else 0.0
            data["torch_reserved_gb"] = round(
                torch.cuda.memory_reserved(self.gpu.index) / 1e9, 2
            ) if torch.cuda.is_available() else 0.0
        except Exception:  # noqa: BLE001
            pass
        return data

    def shutdown(self) -> None:
        logger.info("Runtime 关闭，卸载全部模型")
        self.unload()
