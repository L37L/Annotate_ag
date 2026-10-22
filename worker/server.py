"""GPU Worker 的内部 HTTP 服务（仅监听 127.0.0.1）。

架构上 worker 与 API 是分离的两个进程：
  - worker 常驻模型、独占一张 GPU；
  - API 通过本服务下发「标注这张图 / 重新分割这个框」这类 GPU 请求；
  - 批量任务的 job 由 worker 主动去 API 拉取（见 pull.py），API 重启不影响在跑任务。

启动：
    /home/ddc/miniconda3/envs/drop/bin/python -m worker.server --device 2080 --port 9101
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# 让 worker 与 annotate_ag 两个包都可导入
_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "backend"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from annotate_ag.config import Config, apply_runtime_env, get_config  # noqa: E402

apply_runtime_env()  # 必须在 import torch 之前

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from worker import device as device_utils  # noqa: E402
from worker.adapters.base import PromptSpec  # noqa: E402
from worker.ops.annotate_batch import annotate_image, serialize_detections  # noqa: E402
from worker.runtime import OutOfVram, Runtime  # noqa: E402

logger = logging.getLogger("worker.server")

runtime: Runtime | None = None
_cfg: Config | None = None
_puller: Any = None            # JobPuller，见 _startup()
_started_at = time.time()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """启动/关闭钩子。

    用 lifespan 而不是已弃用的 `@app.on_event`（FastAPI 0.110+ 会报
    DeprecationWarning，未来版本会移除）。
    """
    _startup()
    try:
        yield
    finally:
        _shutdown()


app = FastAPI(title="Annotate_ag GPU Worker", version="0.1.0", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# 请求模型
# --------------------------------------------------------------------------- #

class TilingSpec(BaseModel):
    enabled: bool = False
    grid: tuple[int, int] = (2, 2)
    overlap: float = 0.2


class AnnotateRequest(BaseModel):
    image_path: str
    text: str = ""
    confidence: float = 0.35
    label: str = ""
    boxes: list[tuple[float, float, float, float, bool]] = Field(default_factory=list)
    tiling: TilingSpec | None = None
    nms_iou: float = 0.6
    smooth_level: str = "medium"
    max_points: int = 200
    cache_key: str | None = None
    # 是否回传 mask 的 RLE（批量任务需要；纯预览可关掉以减小报文）
    return_masks: bool = True


class RefineRequest(BaseModel):
    """交互式精修：用户在画布上点选/拖框后重新分割。"""

    image_path: str
    points: list[tuple[float, float, int]] = Field(default_factory=list)
    boxes: list[tuple[float, float, float, float, bool]] = Field(default_factory=list)
    text: str = ""
    confidence: float = 0.3
    label: str = ""
    return_masks: bool = True


class LoadRequest(BaseModel):
    name: str = "sam3"


class UnloadRequest(BaseModel):
    name: str | None = None


# --------------------------------------------------------------------------- #
# 生命周期
# --------------------------------------------------------------------------- #

def _startup() -> None:
    global runtime, _cfg, _puller
    _cfg = get_config()
    cfg_dev = _cfg.get("worker.devices", ["2080"])
    selector = cfg_dev[0] if isinstance(cfg_dev, list) and cfg_dev else cfg_dev
    if isinstance(selector, list):
        selector = selector[0]

    runtime = Runtime(
        device_selector=selector,
        idle_unload_seconds=int(_cfg.get("worker.idle_unload_seconds", 600)),
        memory_fraction=_cfg.get("worker.memory_fraction"),
        worker_id=f"worker-{selector}",
        dtype=str(_cfg.get("worker.dtype", "auto")),
        allow_device_failover=bool(_cfg.get("worker.allow_device_failover", True)),
    )
    _register_adapters(runtime, _cfg)

    # 启动任务拉取线程：从 API 认领作业并执行（见 worker/pull.py）
    if bool(_cfg.get("worker.pull_enabled", True)):
        from worker.pull import JobPuller

        _puller = JobPuller(
            runtime,
            api_base=str(_cfg.get("worker.api_base", "http://127.0.0.1:8010")),
            worker_id=runtime.worker_id,
            poll_interval=float(_cfg.get("worker.pull_poll_interval", 2.0)),
            idle_poll_interval=float(_cfg.get("worker.pull_idle_interval", 5.0)),
            lease_seconds=int(_cfg.get("tasks.job_lease_seconds", 900)),
        )
        _puller.start()
        logger.info("任务拉取线程已启动，API=%s", _cfg.get("worker.api_base"))
    else:
        logger.info("任务拉取已禁用（worker.pull_enabled=false），仅提供直连接口")

    logger.info("Worker 启动完成，设备 %s", runtime.device)


def _register_adapters(rt: Runtime, cfg: Config) -> None:
    """注册可加载的模型。真正加载发生在第一次用到时（显存预检也在那时做）。"""
    from worker.adapters.sam3_adapter import Sam3Adapter

    def make_sam3() -> Sam3Adapter:
        return Sam3Adapter(
            repo_path=cfg.path("paths.sam3_repo"),
            checkpoint=cfg.path("paths.sam3_checkpoint"),
            bpe_path=cfg.get("paths.sam3_bpe"),
            device=rt.device,
            dtype=rt.dtype,
            resolution=1008,
            feature_cache_size=int(cfg.get("worker.feature_cache_size", 6)),
        )

    rt.register("sam3", make_sam3)


def _shutdown() -> None:
    if _puller is not None:
        _puller.stop()
    if runtime is not None:
        runtime.shutdown()


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #

def _rt() -> Runtime:
    if runtime is None:
        raise HTTPException(status_code=503, detail="worker 尚未初始化完成")
    return runtime


def _load_rgb(path: str):
    from annotate_ag.utils.imageio import load_image_rgb

    p = Path(path)
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"图片不存在: {path}")
    try:
        return load_image_rgb(p)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"图片读取失败: {exc}") from exc


# --------------------------------------------------------------------------- #
# 健康 / 管理
# --------------------------------------------------------------------------- #

@app.get("/health")
def health() -> dict[str, Any]:
    rt = _rt()
    data = rt.health()
    data["uptime_seconds"] = round(time.time() - _started_at, 1)
    if _puller is not None:
        data["pull"] = {
            "alive": _puller.is_alive(),
            "processed": _puller.processed,
            "failed": _puller.failed,
            "last_error": _puller.last_error,
            "api_base": _puller.api_base,
        }
    else:
        data["pull"] = {"alive": False, "note": "pull_enabled=false"}
    data["status"] = "ok"
    return data


@app.get("/info")
def info() -> dict[str, Any]:
    return _rt().info()


@app.post("/load")
def load(req: LoadRequest) -> dict[str, Any]:
    rt = _rt()
    t0 = time.time()
    try:
        adapter = rt.get(req.name)
    except device_utils.DeviceError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"加载失败: {exc}") from exc
    return {"ok": True, "name": req.name, "seconds": round(time.time() - t0, 2),
            "health": adapter.health()}


@app.post("/unload")
def unload(req: UnloadRequest) -> dict[str, Any]:
    _rt().unload(req.name)
    return {"ok": True, "unloaded": req.name or "all"}


@app.post("/shutdown")
def shutdown() -> dict[str, Any]:
    _rt().shutdown()
    return {"ok": True, "message": "模型已卸载。进程仍在运行；如要退出请发送 SIGTERM。"}


@app.get("/gpus")
def gpus() -> dict[str, Any]:
    """列出所有 GPU 与其空闲显存——用于人工确认绑卡是否正确。"""
    return {"gpus": [g.__dict__ | {"compute_capability": list(g.compute_capability),
                                   "supports_bf16": g.supports_bf16,
                                   "preferred_dtype": g.preferred_dtype,
                                   "describe": g.describe()}
                     for g in device_utils.list_gpus()]}


# --------------------------------------------------------------------------- #
# 推理
# --------------------------------------------------------------------------- #

@app.post("/annotate")
def annotate(req: AnnotateRequest) -> dict[str, Any]:
    """文本提示标注（可选分块放大）。"""
    rt = _rt()
    image = _load_rgb(req.image_path)
    width, height = image.size

    tiling = req.tiling.model_dump() if req.tiling else None
    try:
        adapter = rt.get("sam3")
        with rt.inference(), rt.oom_guard():
            dets, times = annotate_image(
                adapter, image,
                text=req.text,
                box_prompts=req.boxes or None,
                confidence=req.confidence,
                label=req.label or req.text,
                cache_key=req.cache_key,
                tiling=tiling,
                nms_iou=req.nms_iou,
            )
    except OutOfVram as exc:
        raise HTTPException(status_code=507, detail=f"显存不足: {exc}") from exc
    except device_utils.DeviceError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc

    records, rles = serialize_detections(
        dets, width=width, height=height,
        smooth_level=req.smooth_level, max_points=req.max_points,
    )
    if not req.return_masks:
        rles = []
        for r in records:
            r["mask_index"] = -1

    return {
        "image_path": req.image_path,
        "width": width, "height": height,
        "count": len(records),
        "presence": next((d.presence for d in dets if d.presence is not None), None),
        "detections": records,
        "masks": rles,
        "timings": times,
    }


@app.post("/refine")
def refine(req: RefineRequest) -> dict[str, Any]:
    """交互式精修：点选/拖框后重新分割（走特征缓存，几十毫秒级）。"""
    rt = _rt()
    image = _load_rgb(req.image_path)
    width, height = image.size

    if not req.points and not req.boxes and not req.text:
        raise HTTPException(status_code=400, detail="至少要给出一个提示（点/框/文本）")

    try:
        adapter = rt.get("sam3")
        with rt.inference(), rt.oom_guard():
            dets = adapter.refine(
                image, points=req.points, boxes=req.boxes, text=req.text,
                confidence=req.confidence, label=req.label or req.text,
                cache_key=req.image_path,
            )
    except OutOfVram as exc:
        raise HTTPException(status_code=507, detail=f"显存不足: {exc}") from exc

    records, rles = serialize_detections(
        dets, width=width, height=height, smooth_level="medium", max_points=200,
    )
    if not req.return_masks:
        rles = []
        for r in records:
            r["mask_index"] = -1

    return {
        "image_path": req.image_path,
        "width": width, "height": height,
        "count": len(records),
        "detections": records,
        "masks": rles,
    }


@app.post("/encode")
def encode(req: AnnotateRequest) -> dict[str, Any]:
    """预热特征缓存：打开一张图时先调它，后续换提示词就只跑 decoder。

    这是编辑器交互流畅度的关键——backbone 前向几百毫秒，decoder 只要几十毫秒。
    """
    rt = _rt()
    image = _load_rgb(req.image_path)
    adapter = rt.get("sam3")
    t0 = time.time()
    with rt.inference(), rt.oom_guard():
        adapter.encode(image, cache_key=req.image_path)
    return {"ok": True, "seconds": round(time.time() - t0, 3),
            "cache_size": len(getattr(adapter, "_feature_cache", {}))}


@app.post("/release_cache")
def release_cache() -> dict[str, Any]:
    """清空特征缓存（换项目或显存紧张时用）。"""
    adapter = _rt().get_if_loaded("sam3")
    if adapter is not None:
        adapter.release_cache()
    return {"ok": True}


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="Annotate_ag GPU Worker")
    parser.add_argument("--device", default=None,
                        help="设备选择器：名称子串(2080/A6000) | UUID | 索引")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    cfg = get_config()
    if args.device is not None:
        cfg.as_dict()["worker"]["devices"] = [args.device]
    port = args.port or int(cfg.get("worker.base_port", 9101))

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )
    logger.info("worker 启动于 %s:%d（设备选择器=%s）",
                args.host, port, cfg.get("worker.devices"))

    uvicorn.run(app, host=args.host, port=port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
