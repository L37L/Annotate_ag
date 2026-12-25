"""FastAPI 应用装配。

这一层**不导入 torch**：它只做编排、存储、导出与调 LLM。
GPU 相关的请求全部转发给 worker 的内部 HTTP 服务。
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import db
from .api import activity, models
from .api.http import SelectiveGZipMiddleware
from .config import apply_runtime_env, get_config

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_config()
    # API 会通过 httpx 调 worker（refine/probe）；httpx 的 INFO 日志太吵。
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    apply_runtime_env(cfg)
    db.init_db()
    try:
        from .services import model_registry as mr

        mr.ensure_base(cfg)
        if mr.model_memory_enabled(cfg):
            logger.info("模型记忆已启用：registry_root=%s（仅基座，自动路由关闭）",
                        mr.registry_root_from_config(cfg))
            from .services import model_router

            model_router.resume_pending()
            try:
                from .services import model_training

                model_training.scan_for_training(cfg)
            except Exception as exc:  # noqa: BLE001
                logger.warning("自动训练启动扫描失败：%s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("模型注册表初始化失败：%s", exc)
    try:
        from .services import video_media

        resumed = video_media.resume_pending_proxies()
        if resumed:
            logger.info("恢复 %d 个待生成视频代理", resumed)
        backfilled = video_media.backfill_recommended_proxies()
        if backfilled:
            logger.info("为 %d 个长/大/不可直放视频补排浏览器代理", backfilled)
    except Exception:  # noqa: BLE001 - 代理恢复失败不影响 API 启动
        logger.warning("恢复待生成视频代理失败（忽略）", exc_info=True)
    try:
        from .services import agent_auto

        agent_auto.resume_pending()
    except Exception as exc:  # noqa: BLE001 - 自动续跑恢复失败不影响 API 启动
        logger.warning("恢复 Agent 自动续跑器失败：%s", exc)
    logger.info("Annotate_ag API 启动：data_root=%s", cfg.data_root)
    logger.info("路径白名单：%s", ", ".join(str(r) for r in cfg.allowed_roots))
    host = str(cfg.get("app.host", "127.0.0.1"))
    if host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning(
            "API 监听在 %s 且未启用鉴权。请只在受信网络使用，"
            "远程访问建议用 SSH 隧道而不是直接暴露端口。", host
        )
    # 默认按需加载：纯文本问答不碰 SAM3/VLM，避免白白占显存。
    # 需要提前加载时显式设置 agent.warmup_on_startup: true，或手动调
    # POST /api/agent/warmup。SAM3 在第一次工具调用时懒加载；VLM 由视觉服务
    # 启动后后台预加载（本地 SSD 权重优先），空闲自动卸载。
    if bool(cfg.get("agent.warmup_on_startup", False)):
        try:
            from .services.warmup import warm_async

            warm_async()
        except Exception:  # noqa: BLE001 - 预热失败不影响 API 启动
            logger.warning("Agent 模型预热启动失败（忽略）", exc_info=True)
    yield
    logger.info("Annotate_ag API 关闭")


def create_app() -> FastAPI:
    cfg = get_config()

    app = FastAPI(
        title="Annotate_ag",
        description="视觉标注 Agent：自然语言驱动的目标检测/分割标注",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.get("app.cors_origins", ["*"])),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        # 前端性能面板要读这两个头；跨域部署时不加就读不到。
        expose_headers=["Server-Timing", "X-Response-Time-ms"],
    )
    # 只压缩 JSON 响应（图片/文件/SSE 直通，避免把 WebP 二次 gzip 或卡住 SSE）。
    app.add_middleware(
        SelectiveGZipMiddleware, minimum_size=1024, compresslevel=5,
    )

    @app.middleware("http")
    async def timing_middleware(request, call_next):
        """记录服务端处理耗时，并标记前台活跃。

        ``call_next`` 在响应头就绪时返回，**不包含** FileResponse/流式响应
        的实际网络传输。因此 ``Server-Timing`` 是「服务端处理时间」，与
        «总耗时 - 服务端耗时» 对比即可判断瓶颈在代码还是网络/隧道。

        同时 ``activity.touch()`` 让缩略图后台预热在用户浏览时让路。
        """
        # /internal/* 是 worker 的长轮询/回传，不是用户前台活动；
        # /thumbnail 与 /display 是图库/画布自身的派生图请求，若也算前台活动，
        # 用户滚动图库时后台缩略图预热会被这批请求永久挡住。
        path = request.url.path
        is_internal = path.startswith("/internal/")
        is_derived_image = request.method == "GET" and (
            path.endswith("/thumbnail") or path.endswith("/display")
        )
        if not is_internal and not is_derived_image:
            activity.touch()
        started = time.perf_counter()
        response = await call_next(request)
        if not is_internal and not is_derived_image:
            activity.touch()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.headers["Server-Timing"] = f"app;dur={elapsed_ms:.1f}"
        response.headers["X-Response-Time-ms"] = f"{elapsed_ms:.1f}"

        app_cfg = get_config()
        slow_ms = float(app_cfg.get("app.slow_request_ms", 800) or 800)
        ignore = [str(p) for p in (app_cfg.get("app.slow_request_ignore") or [])]
        if elapsed_ms >= slow_ms and not any(
            path == prefix or path.startswith(prefix.rstrip("/") + "/")
            for prefix in ignore
        ):
            query = f"?{request.url.query}" if request.url.query else ""
            logger.warning(
                "慢请求 %.0fms %s %s%s -> %s",
                elapsed_ms,
                request.method,
                path,
                query[:300],
                response.status_code,
            )
        return response

    # 路由
    from .api import (
        agent,
        annotations,
        assist,
        comparisons,
        exports,
        images,
        imports,
        internal,
        projects,
        quality,
        review,
        tasks,
        videos,
        ws,
    )
    from .api import internal_video

    app.include_router(projects.router, prefix="/api", tags=["projects"])
    app.include_router(images.router, prefix="/api", tags=["images"])
    app.include_router(annotations.router, prefix="/api", tags=["annotations"])
    app.include_router(assist.router, prefix="/api", tags=["assist"])
    app.include_router(quality.router, prefix="/api", tags=["quality"])
    app.include_router(tasks.router, prefix="/api", tags=["tasks"])
    app.include_router(videos.router, prefix="/api", tags=["videos"])
    app.include_router(exports.router, prefix="/api", tags=["exports"])
    app.include_router(review.router, prefix="/api", tags=["review"])
    app.include_router(imports.router, prefix="/api", tags=["imports"])
    app.include_router(comparisons.router, prefix="/api", tags=["comparisons"])
    app.include_router(agent.router, prefix="/api", tags=["agent"])
    app.include_router(models.router, prefix="/api", tags=["models"])
    # worker 的回传接口不挂 /api 前缀，便于在日志里区分内外部流量
    app.include_router(internal.router, prefix="/internal", tags=["internal"])
    app.include_router(internal_video.router, prefix="/internal", tags=["internal"])
    app.include_router(ws.router, tags=["ws"])

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        cfg = get_config()
        counts = {
            "projects": db.query_scalar("SELECT COUNT(*) FROM project", default=0),
            "images": db.query_scalar("SELECT COUNT(*) FROM image", default=0),
            "annotations": db.query_scalar(
                "SELECT COUNT(*) FROM annotation WHERE deleted_at IS NULL", default=0
            ),
            "tasks": db.query_scalar("SELECT COUNT(*) FROM task", default=0),
            "videos": db.query_scalar("SELECT COUNT(*) FROM video", default=0),
        }
        return {
            "status": "ok",
            "app": cfg.get("app.name"),
            "data_root": str(cfg.data_root),
            "counts": counts,
        }

    @app.get("/api/config", tags=["meta"])
    def public_config() -> dict:
        """前端启动时拉一次：拿到类别色板、上传限制、支持的导出格式等。"""
        from .services.exporters import FORMATS
        from .services.exporters.split import SPLITS
        from .services import video_media
        from .services.storage import video_extensions

        cfg = get_config()
        return {
            "name": cfg.get("app.name"),
            "export_formats": list(FORMATS),
            "video_export_formats": ["coco-video", "frame-dataset", "overlay-mp4"],
            "video_extensions": sorted(video_extensions(cfg)),
            "splits": list(SPLITS),
            "allowed_roots": [str(r) for r in cfg.allowed_roots],
            "thumbnail_size": cfg.get("storage.thumbnail_size"),
            "max_images_per_task": cfg.get("tasks.max_images_per_task"),
            "max_video_analysis_frames": cfg.get(
                "worker.video.max_analysis_frames", 6000,
            ),
            "video_proxy_recommend_duration_sec": (
                video_media.PROXY_RECOMMEND_DURATION_SEC
            ),
            "video_proxy_recommend_size_bytes": (
                video_media.PROXY_RECOMMEND_SIZE_BYTES
            ),
            "verify": {
                "low_confidence": cfg.get("verify.low_confidence"),
                "review_score_threshold": cfg.get("verify.review_score_threshold"),
                "vlm_enabled": cfg.get("verify.vlm_enabled"),
            },
        }

    return app


app = create_app()


def main() -> int:
    import uvicorn

    cfg = get_config()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )
    uvicorn.run(
        "annotate_ag.main:app",
        host=str(cfg.get("app.host", "127.0.0.1")),
        port=int(cfg.get("app.port", 8000)),
        reload=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
