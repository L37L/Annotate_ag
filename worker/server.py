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
from worker.ops.annotate_batch import (  # noqa: E402
    annotate_image,
    nms,
    serialize_detections,
)
from worker.runtime import OutOfVram, Runtime  # noqa: E402

logger = logging.getLogger("worker.server")

runtime: Runtime | None = None
_cfg: Config | None = None
_puller: Any = None            # JobPuller，见 _startup()
_video_runner: Any = None      # VideoJobRunner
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
    """交互式精修：用户在画布上点选/拖框后重新分割。

    坐标约定（与画布一致，避免前端做归一化）：
      - points: 像素 xy + label（1 正样本 / 0 负样本）
      - boxes:  像素 xyxy + label（True 正样本）
    适配器内部需要归一化 cxcywh，由本服务转换。
    """

    image_path: str
    points: list[tuple[float, float, int]] = Field(default_factory=list)
    boxes: list[tuple[float, float, float, float, bool]] = Field(default_factory=list)
    text: str = ""
    confidence: float = 0.3
    label: str = ""
    return_masks: bool = True
    smooth_level: str = "medium"
    max_points: int = 200
    nms_iou: float = 0.6
    nms_containment: float = 0.85
    #: 点/框交互通常只想要一个目标；模型会返回多条候选 mask，保留分数最高的前 N 条
    max_results: int = 1


class LoadRequest(BaseModel):
    name: str = "sam3"


class UnloadRequest(BaseModel):
    name: str | None = None


# --------------------------------------------------------------------------- #
# 生命周期
# --------------------------------------------------------------------------- #

def _startup() -> None:
    global runtime, _cfg, _puller
    # pull 线程每 5 秒请求一次 /internal/claim；httpx 默认按 INFO 记录，
    # 一天会刷出上万行，真正有用的日志会被淹掉。只保留 WARNING 以上。
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    _cfg = get_config()
    cfg_dev = _cfg.get("worker.devices", ["2080"])
    selector = cfg_dev[0] if isinstance(cfg_dev, list) and cfg_dev else cfg_dev
    if isinstance(selector, list):
        selector = selector[0]

    runtime = Runtime(
        device_selector=selector,
        idle_unload_seconds=int(_cfg.get("worker.idle_unload_seconds", 600)),
        memory_fraction=_cfg.get("worker.memory_fraction"),
        worker_id="worker",
        dtype=str(_cfg.get("worker.dtype", "auto")),
        allow_device_failover=bool(_cfg.get("worker.allow_device_failover", True)),
    )
    # auto 时用解析后的卡标识，避免同机多个 auto worker 重名
    _slug = "".join(
        c if c.isalnum() else "-" for c in runtime.gpu.name
    ).strip("-")[:24] or "gpu"
    runtime.worker_id = (
        f"worker-{_slug}-{runtime.gpu.uuid[:8]}"
        if runtime.gpu.uuid else f"worker-{_slug}"
    )
    _register_adapters(runtime, _cfg)

    # 启动任务拉取线程：从 API 认领作业并执行（见 worker/pull.py）
    if bool(_cfg.get("worker.pull_enabled", True)):
        from worker.pull import JobPuller

        _puller = JobPuller(
            runtime,
            api_base=str(_cfg.get("worker.api_base", "http://127.0.0.1:8010")),
            worker_id=runtime.worker_id,
            idle_poll_interval=float(_cfg.get("worker.pull_idle_interval", 5.0)),
            lease_seconds=int(_cfg.get("tasks.job_lease_seconds", 900)),
            result_queue_size=int(_cfg.get("worker.result_queue_size", 4)),
            result_retry_attempts=int(_cfg.get("worker.result_retry_attempts", 2)),
            result_retry_backoff=float(
                _cfg.get("worker.result_retry_backoff", 1.0)
            ),
            shutdown_drain_timeout=float(
                _cfg.get("worker.shutdown_drain_timeout", 30.0)
            ),
            claim_ahead=bool(_cfg.get("worker.claim_ahead", True)),
            decode_prefetch=bool(_cfg.get("worker.decode_prefetch", True)),
            decode_cache_size=int(_cfg.get("worker.decode_cache_size", 2)),
            heartbeat_interval=float(_cfg.get("worker.heartbeat_interval", 0.0)),
        )
        _puller.start()
        logger.info("任务拉取线程已启动，API=%s", _cfg.get("worker.api_base"))
        if bool(_cfg.get("worker.video.enabled", True)):
            global _video_runner
            from worker.video_pull import VideoJobRunner

            _video_runner = VideoJobRunner(
                runtime,
                api_base=str(_cfg.get("worker.api_base", "http://127.0.0.1:8010")),
                worker_id=runtime.worker_id,
                idle_poll_interval=float(_cfg.get("worker.video.idle_poll_interval", 5.0)),
                lease_seconds=int(_cfg.get("worker.video.job_lease_seconds")
                                  or _cfg.get("tasks.job_lease_seconds", 900)),
            )
            _video_runner.start()
            logger.info("视频作业拉取线程已启动")
    else:
        logger.info("任务拉取已禁用（worker.pull_enabled=false），仅提供直连接口")

    logger.info("Worker 启动完成，设备 %s", runtime.device)


def _register_adapters(rt: Runtime, cfg: Config) -> None:
    """注册可加载的模型。真正加载发生在第一次用到时（显存预检也在那时做）。"""
    from worker.adapters.sam3_adapter import Sam3Adapter

    registry_root = None
    if bool(cfg.get("model_memory.enabled", True)):
        registry_root = cfg.path("model_memory.registry_root")

    def make_sam3() -> Sam3Adapter:
        return Sam3Adapter(
            repo_path=cfg.path("paths.sam3_repo"),
            checkpoint=cfg.path("paths.sam3_checkpoint"),
            bpe_path=cfg.get("paths.sam3_bpe"),
            device=rt.device,
            dtype=rt.dtype,
            resolution=1008,
            feature_cache_size=int(cfg.get("worker.feature_cache_size", 6)),
            job_feature_cache_size=int(
                cfg.get("worker.job_feature_cache_size", 12)
            ),
            text_cache_size=int(cfg.get("worker.text_cache_size", 32)),
            registry_root=registry_root,
        )

    rt.register("sam3", make_sam3)

    if bool(cfg.get("worker.video.enabled", True)):
        from worker.adapters.sam3_video_adapter import Sam3VideoAdapter

        def make_sam3_video() -> Sam3VideoAdapter:
            return Sam3VideoAdapter(
                repo_path=cfg.path("paths.sam3_repo"),
                checkpoint=cfg.path("paths.sam3_checkpoint"),
                bpe_path=cfg.get("paths.sam3_bpe"),
                device=rt.device,
                dtype=rt.dtype,
                gpus_to_use=[int(rt.gpu.index)],
                vram_gb=float(cfg.get("worker.video.vram_estimate_gb", 12.0)),
                registry_root=registry_root,
                async_loading_frames=bool(cfg.get("worker.video.async_loading_frames", True)),
                offload_video_to_cpu=bool(cfg.get("worker.video.offload_video_to_cpu", True)),
                offload_state_to_cpu=bool(cfg.get("worker.video.offload_state_to_cpu", True)),
                frame_cache_size=int(cfg.get("worker.video.frame_cache_size", 8)),
            )

        rt.register("sam3_video", make_sam3_video)


def _base_adapter(rt: Runtime):
    """交互式请求固定走基座，避免上一个任务留下的激活 delta 串到 /annotate 等接口。"""
    adapter = rt.get("sam3")
    switch = getattr(adapter, "switch_model", None)
    if callable(switch):
        try:
            switch("")
        except Exception as exc:  # noqa: BLE001
            logger.warning("切回基座失败: %s", exc)
    return adapter


def _shutdown() -> None:
    if _video_runner is not None:
        try:
            _video_runner.stop()
            _video_runner.join(timeout=5.0)
        except Exception:  # noqa: BLE001
            logger.exception("停止视频作业拉取线程失败")
    if _puller is not None:
        _puller.stop()
        # 给拉取线程时间收尾当前结果并排空上报队列（避免 daemon 线程被直接杀）
        join_timeout = (
            float(_cfg.get("worker.shutdown_drain_timeout", 30.0)) + 5.0
            if _cfg is not None else 35.0
        )
        try:
            _puller.join(timeout=join_timeout)
        except Exception:  # noqa: BLE001
            logger.exception("等待任务拉取线程退出失败")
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


def _bbox_intersects(a, b) -> bool:
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def _bbox_scale_ok(det_bbox, prompt_box) -> bool:
    """检测框与提示框的面积比要在合理范围。

    没有这个检查时，SAM 可能返回一个覆盖提示框的巨大区域；裁剪回提示框后
    看起来正好填满，实际是「框形状的假阳性」。面积比能挡掉这类结果。
    """
    da = max(0.0, det_bbox[2] - det_bbox[0]) * max(0.0, det_bbox[3] - det_bbox[1])
    pa = max(0.0, prompt_box[2] - prompt_box[0]) * max(0.0, prompt_box[3] - prompt_box[1])
    if da <= 0 or pa <= 0:
        return False
    ratio = da / pa
    return 0.02 <= ratio <= 8.0


def _det_contains_point(det, x: float, y: float) -> bool:
    """点提示的结果必须真的包含提示点；否则通常是 grounding 跑偏了。"""
    if det.mask is not None:
        h, w = det.mask.shape
        xi, yi = int(round(x)), int(round(y))
        return 0 <= xi < w and 0 <= yi < h and bool(det.mask[yi, xi])
    return det.bbox[0] <= x <= det.bbox[2] and det.bbox[1] <= y <= det.bbox[3]


def _clip_dets_to_boxes(dets, boxes, width: int, height: int):
    """把框提示的结果裁剪回提示框内（留 2px 容差）。

    框提示是「这个框里有什么」的强约束；SAM 有时会把周围上下文一起分进来，
    导致 mask 比人画的框大一圈。裁剪能明显提升像素精度，同时不会影响框内目标。
    只对纯框提示使用；点提示/文本提示不裁。
    """
    import numpy as np

    keep = np.zeros((height, width), bool)
    for x1, y1, x2, y2 in boxes:
        xa = max(0, int(x1) - 2)
        ya = max(0, int(y1) - 2)
        xb = min(width, int(x2) + 3)
        yb = min(height, int(y2) + 3)
        keep[ya:yb, xa:xb] = True

    bx1 = min(b[0] for b in boxes) - 2
    by1 = min(b[1] for b in boxes) - 2
    bx2 = max(b[2] for b in boxes) + 2
    by2 = max(b[3] for b in boxes) + 2

    out = []
    for det in dets:
        if det.mask is not None:
            clipped = det.mask & keep
            ys, xs = np.nonzero(clipped)
            if xs.size == 0:
                continue
            det.mask = clipped
            det.bbox = (
                float(xs.min()), float(ys.min()),
                float(xs.max() + 1), float(ys.max() + 1),
            )
        else:
            x1 = max(float(det.bbox[0]), bx1)
            y1 = max(float(det.bbox[1]), by1)
            x2 = min(float(det.bbox[2]), bx2)
            y2 = min(float(det.bbox[3]), by2)
            if x2 <= x1 or y2 <= y1:
                continue
            det.bbox = (x1, y1, x2, y2)
        out.append(det)
    return out


# --------------------------------------------------------------------------- #
# 健康 / 管理
# --------------------------------------------------------------------------- #

class ProbeImageIn(BaseModel):
    image_path: str
    prompt: str = "person"


class ProbeRequest(BaseModel):
    model_id: str = ""
    images: list[ProbeImageIn]
    confidence: float = Field(default=0.02, ge=0.001, le=1.0)


@app.post("/probe")
def probe(req: ProbeRequest) -> dict:
    """阶段 2 影子路由探针：按 model_id 跑真实推理，只返回框和分数。

    失败时自动回退基座并在返回值里标明，供路由侧记录；不改项目绑定。
    """
    from annotate_ag.services import model_registry as mr

    rt = _rt()
    requested = (req.model_id or "").strip()
    actual = requested or mr.BASE_MODEL_ID
    fallback = False
    results = []
    with rt.inference(), rt.oom_guard():
        adapter = rt.get("sam3")
        switch = getattr(adapter, "switch_model", None)
        if callable(switch):
            try:
                actual = switch(requested)
            except Exception as exc:  # noqa: BLE001
                logger.warning("probe 模型 %s 加载失败，回退基座: %s", requested, exc)
                actual = switch("")
                fallback = True
        cache = {}
        for item in req.images:
            try:
                if item.prompt not in cache:
                    pass
                image = _load_rgb(item.image_path)
                dets = adapter.annotate(
                    image, text=item.prompt, confidence=req.confidence,
                    label=item.prompt, cache_key=item.image_path,
                    cache_pool="interactive", reset=True,
                )
                results.append({
                    "image_path": item.image_path,
                    "boxes": [
                        {"box": [float(v) for v in d.bbox],
                         "score": float(d.score)}
                        for d in dets
                    ],
                })
            except Exception as exc:  # noqa: BLE001
                results.append({"image_path": item.image_path, "error": str(exc)})
    return {
        "requested_model_id": requested or mr.BASE_MODEL_ID,
        "model_id": actual,
        "fallback": fallback or (bool(requested) and actual != requested),
        "results": results,
    }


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
            "upload_failed": getattr(_puller, "upload_failed", 0),
            "result_queue_depth": (
                _puller.result_queue_depth()
                if hasattr(_puller, "result_queue_depth") else 0
            ),
            "uploading_job_id": getattr(_puller, "uploading_job_id", None),
            "claim_ahead": getattr(_puller, "claim_ahead", False),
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
        raise HTTPException(status_code=503, detail=str(exc)) from exc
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
        with rt.inference(), rt.oom_guard():
            adapter = _base_adapter(rt)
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
        raise HTTPException(status_code=503, detail=f"GPU 显存不足（不是磁盘空间）: {exc}") from exc
    except device_utils.DeviceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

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

    # 像素 xyxy -> 适配器要的归一化 cxcywh
    norm_boxes: list[tuple[float, float, float, float, bool]] = []
    positive_boxes_px: list[tuple[float, float, float, float]] = []
    for (x1, y1, x2, y2, positive) in req.boxes:
        x1, x2 = sorted((
            max(0.0, min(float(width), x1)),
            max(0.0, min(float(width), x2)),
        ))
        y1, y2 = sorted((
            max(0.0, min(float(height), y1)),
            max(0.0, min(float(height), y2)),
        ))
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            continue

        # 小/细目标如果框得太紧，SAM3 的 grounding 会把提示忽略掉，
        # 返回画面里另一个高分目标（实测自行车、交通标志尤其明显）。
        # 自动外扩一点上下文，人不需要自己猜到该留多少边。
        if positive and min(bw, bh) < 32:
            pad = max(4.0, 0.12 * max(bw, bh))
            x1 = max(0.0, x1 - pad)
            y1 = max(0.0, y1 - pad)
            x2 = min(float(width), x2 + pad)
            y2 = min(float(height), y2 + pad)

        norm_boxes.append((
            (x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
            (x2 - x1) / width, (y2 - y1) / height, bool(positive),
        ))
        if positive:
            positive_boxes_px.append((x1, y1, x2, y2))

    try:
        with rt.inference(), rt.oom_guard():
            adapter = _base_adapter(rt)
            dets = adapter.refine(
                image, points=req.points, boxes=norm_boxes, text=req.text,
                confidence=req.confidence, label=req.label or req.text,
                cache_key=req.image_path,
            )
    except OutOfVram as exc:
        raise HTTPException(status_code=503, detail=f"GPU 显存不足（不是磁盘空间）: {exc}") from exc

    # 交互式提示也可能一次召回多个重叠实例，按与批量一致的规则去重/合并
    dets = nms(
        dets, iou_threshold=req.nms_iou,
        containment_threshold=req.nms_containment, merge=True,
    )

    # 提示结果校验：SAM3 的 grounding 在提示太弱/太小时会返回画面里另一个
    # 高分目标。直接把「不覆盖提示点/不与提示框相交」的结果丢掉，比让用户
    # 自己发现框错了要好。点提示要求 mask 真的包含该点，框提示要求有交集。
    positive_points = [
        (float(x), float(y)) for x, y, label in req.points if int(label) > 0
    ]
    if positive_points or positive_boxes_px:
        kept = []
        for det in dets:
            if positive_points and not any(
                _det_contains_point(det, x, y) for x, y in positive_points
            ):
                continue
            if positive_boxes_px and not any(
                _bbox_intersects(det.bbox, b) and _bbox_scale_ok(det.bbox, b)
                for b in positive_boxes_px
            ):
                continue
            kept.append(det)
        if len(kept) != len(dets):
            logger.info(
                "过滤 %d 个与提示不符的分割结果（点=%d 框=%d）",
                len(dets) - len(kept), len(positive_points), len(positive_boxes_px),
            )
        dets = kept

    # 纯框提示：把结果裁回提示框，去掉被带进来的上下文
    if positive_boxes_px and not req.text.strip():
        dets = _clip_dets_to_boxes(dets, positive_boxes_px, width, height)

    if (req.points or req.boxes) and not req.text.strip():
        # 纯点/框提示：SAM3 会给出多个嵌套候选 mask（整体/局部/部件）。
        # 交互场景默认只要最可信的一个，否则一次点击会往图上塞一堆重叠标注。
        limit = max(1, min(int(req.max_results), 16))
        dets = sorted(dets, key=lambda d: d.score, reverse=True)[:limit]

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
    t0 = time.time()
    with rt.inference(), rt.oom_guard():
        adapter = _base_adapter(rt)
        adapter.encode(image, cache_key=req.image_path)
    return {
        "ok": True, "seconds": round(time.time() - t0, 3),
        "cache_size": len(getattr(adapter, "_feature_cache", {})),
        "job_cache_size": len(getattr(adapter, "_job_feature_cache", {})),
        "text_cache_size": len(getattr(adapter, "_text_cache", {})),
    }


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
