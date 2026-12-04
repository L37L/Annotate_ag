"""FastAPI 应用装配。

这一层**不导入 torch**：它只做编排、存储、导出与调 LLM。
GPU 相关的请求全部转发给 worker 的内部 HTTP 服务。
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import db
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
    logger.info("Annotate_ag API 启动：data_root=%s", cfg.data_root)
    logger.info("路径白名单：%s", ", ".join(str(r) for r in cfg.allowed_roots))
    host = str(cfg.get("app.host", "127.0.0.1"))
    if host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning(
            "API 监听在 %s 且未启用鉴权。请只在受信网络使用，"
            "远程访问建议用 SSH 隧道而不是直接暴露端口。", host
        )
    # 首次会话慢的主因是 SAM3/VLM 冷加载。服务刚起时就在后台把权重搬进显存，
    # 等用户打开工作台、敲完需求，探测已经不需要再等模型加载。
    if bool(cfg.get("agent.warmup_on_startup", True)):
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
    )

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
        ws,
    )

    app.include_router(projects.router, prefix="/api", tags=["projects"])
    app.include_router(images.router, prefix="/api", tags=["images"])
    app.include_router(annotations.router, prefix="/api", tags=["annotations"])
    app.include_router(assist.router, prefix="/api", tags=["assist"])
    app.include_router(quality.router, prefix="/api", tags=["quality"])
    app.include_router(tasks.router, prefix="/api", tags=["tasks"])
    app.include_router(exports.router, prefix="/api", tags=["exports"])
    app.include_router(review.router, prefix="/api", tags=["review"])
    app.include_router(imports.router, prefix="/api", tags=["imports"])
    app.include_router(comparisons.router, prefix="/api", tags=["comparisons"])
    app.include_router(agent.router, prefix="/api", tags=["agent"])
    # worker 的回传接口不挂 /api 前缀，便于在日志里区分内外部流量
    app.include_router(internal.router, prefix="/internal", tags=["internal"])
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

        cfg = get_config()
        return {
            "name": cfg.get("app.name"),
            "export_formats": list(FORMATS),
            "splits": list(SPLITS),
            "allowed_roots": [str(r) for r in cfg.allowed_roots],
            "thumbnail_size": cfg.get("storage.thumbnail_size"),
            "max_images_per_task": cfg.get("tasks.max_images_per_task"),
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
