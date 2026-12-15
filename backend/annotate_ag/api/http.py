"""API 响应小工具。"""

from __future__ import annotations

import gzip
import json
from typing import Any

from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response
from starlette.datastructures import Headers, MutableHeaders

#: 小于这个体积不值得压缩，反而多一层 CPU 开销。
GZIP_MIN_BYTES = 1024


class SelectiveGZipMiddleware:
    """只压缩 JSON 响应的 gzip 中间件。

    全局 GZipMiddleware 会在浏览器带 Accept-Encoding: gzip 时把 WebP/原图
    FileResponse 也再压一遍（既费 CPU 又可能变大），而 SSE 需要逐帧直通。
    这里按响应 Content-Type 判断：仅 ``application/json`` / ``+json`` 且未带
    Content-Encoding 的完整响应才压缩；图片/文件/SSE/流式响应直接转发。
    """

    def __init__(
        self, app: Any, *, minimum_size: int = 1024, compresslevel: int = 5,
    ) -> None:
        self.app = app
        self.minimum_size = int(minimum_size)
        self.compresslevel = int(compresslevel)

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        accept = Headers(scope=scope).get("accept-encoding", "").lower()
        if "gzip" not in accept:
            await self.app(scope, receive, send)
            return

        start_message: dict | None = None
        chunks: list[bytes] = []
        passthrough = False
        started = False

        async def send_wrapper(message: dict) -> None:
            nonlocal start_message, passthrough, started
            mtype = message.get("type")
            if mtype == "http.response.start":
                start_message = message
                headers = MutableHeaders(raw=message["headers"])
                content_type = headers.get("content-type", "")
                is_json = content_type.startswith("application/json") or (
                    content_type.endswith("+json")
                )
                has_encoding = "content-encoding" in headers
                if not is_json or has_encoding:
                    passthrough = True
                    started = True
                    await send(message)
                return
            if mtype == "http.response.pathsend" or passthrough or started:
                if not started:
                    started = True
                    if start_message is not None:
                        await send(start_message)
                await send(message)
                return
            if mtype != "http.response.body":
                await send(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body", False):
                return
            assert start_message is not None
            body = b"".join(chunks)
            headers = MutableHeaders(raw=start_message["headers"])
            if len(body) >= self.minimum_size:
                body = gzip.compress(body, compresslevel=self.compresslevel)
                headers["Content-Encoding"] = "gzip"
                headers.add_vary_header("Accept-Encoding")
                headers["Content-Length"] = str(len(body))
            started = True
            await send(start_message)
            await send({
                "type": "http.response.body", "body": body, "more_body": False,
            })

        await self.app(scope, receive, send_wrapper)


def gzip_json_response(request: Request, payload: Any) -> Response:
    """返回 JSON；客户端支持 gzip 且响应足够大时压缩。

    标注/对比详情里是未压缩 RLE（`counts` 为整数数组），JSON 体积很大但重复
    模式极多，gzip 压缩率很高。只压 JSON，不碰图片/缩略图的 FileResponse。

    大多数 payload 已经是数据库/接口里的纯 JSON 类型，直接 json.dumps
    比 jsonable_encoder 递归转换快约 5ms/次；遇到 datetime 等不可直接序列化
    的对象再回退到 jsonable_encoder，语义保持一致。
    """
    try:
        body = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError):
        body = json.dumps(
            jsonable_encoder(payload), ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
    headers = {"Vary": "Accept-Encoding"}
    accepts_gzip = "gzip" in request.headers.get("accept-encoding", "").lower()
    if accepts_gzip and len(body) >= GZIP_MIN_BYTES:
        return Response(
            gzip.compress(body, compresslevel=5),
            media_type="application/json",
            headers={**headers, "Content-Encoding": "gzip"},
        )
    return Response(body, media_type="application/json", headers=headers)
