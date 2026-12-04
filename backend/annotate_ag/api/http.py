"""API 响应小工具。"""

from __future__ import annotations

import gzip
import json
from typing import Any

from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response

#: 小于这个体积不值得压缩，反而多一层 CPU 开销。
GZIP_MIN_BYTES = 1024


def gzip_json_response(request: Request, payload: Any) -> Response:
    """返回 JSON；客户端支持 gzip 且响应足够大时压缩。

    标注/对比详情里是未压缩 RLE（`counts` 为整数数组），JSON 体积很大但重复
    模式极多，gzip 压缩率很高。只压 JSON，不碰图片/缩略图的 FileResponse。
    """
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
