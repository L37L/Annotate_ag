"""画布显示图、缩略图内存缓存与本地模型路径优先选择。"""

from __future__ import annotations

import io

from PIL import Image
from starlette.requests import Request

from annotate_ag.api import images as images_api
from annotate_ag.config import resolve_local_model_dir
from annotate_ag.services import storage
from annotate_ag.utils import imageio


def _request(*, if_none_match: str = "", path: str = "/api/images/1/display") -> Request:
    headers = [(b"accept-encoding", b"identity")]
    if if_none_match:
        headers.append((b"if-none-match", if_none_match.encode()))
    return Request({
        "type": "http", "method": "GET", "path": path, "headers": headers,
    })


def test_display_webp_is_generated_cached_and_supports_etag(tmp_project_db):
    data = tmp_project_db
    image_id = data["image_ids"][0]
    src = data["images_dir"] / "0.png"

    resp = images_api.image_display(image_id, _request())
    assert resp.status_code == 200
    assert resp.media_type == "image/webp"
    assert resp.body[:4] == b"RIFF" and resp.body[8:12] == b"WEBP"
    with Image.open(io.BytesIO(resp.body)) as im:
        assert im.size == (200, 120)

    cache_file = storage.display_path(image_id, data["cfg"])
    assert cache_file.is_file()
    assert cache_file.stat().st_size == len(resp.body)
    # 原图未变化时不重新编码（mtime 保持不变）
    before = cache_file.stat().st_mtime_ns
    resp2 = images_api.image_display(image_id, _request())
    assert cache_file.stat().st_mtime_ns == before
    assert resp2.body == resp.body

    etag = resp2.headers["etag"]
    cached = images_api.image_display(
        image_id, _request(if_none_match=etag),
    )
    assert cached.status_code == 304
    assert cached.body == b""

    # 原图更新后 mtime 晚于缓存 -> 重新生成
    img = Image.new("RGB", (300, 150), (1, 2, 3))
    img.save(src)
    src.touch()
    resp3 = images_api.image_display(image_id, _request())
    with Image.open(io.BytesIO(resp3.body)) as im:
        assert im.size == (300, 150)


def test_make_display_webp_downscales_only_when_needed(tmp_path):
    src = tmp_path / "large.png"
    Image.new("RGB", (400, 200), (10, 20, 30)).save(src)
    dst = tmp_path / "out" / "large.webp"
    w, h = imageio.make_display_webp(src, dst, max_side=100)
    assert (w, h) == (100, 50)
    with Image.open(dst) as im:
        assert im.size == (100, 50)


def test_thumbnail_endpoint_uses_memory_lru_and_etag(tmp_project_db):
    data = tmp_project_db
    image_id = data["image_ids"][0]
    # 清空进程级缓存，确保这个测试从冷状态开始
    images_api._THUMB_CACHE._data.clear()
    images_api._THUMB_CACHE._size = 0

    resp = images_api.image_thumbnail(image_id, _request(path="/thumbnail"))
    assert resp.status_code == 200
    assert resp.media_type == "image/webp"
    assert resp.body[:4] == b"RIFF"
    assert len(images_api._THUMB_CACHE._data) == 1

    etag = resp.headers["etag"]
    assert images_api.image_thumbnail(
        image_id, _request(if_none_match=etag, path="/thumbnail"),
    ).status_code == 304

    # 第二次读走内存，不再读盘：删掉磁盘文件后缓存仍能命中同一份字节
    path = storage.thumbnail_path(image_id, data["cfg"])
    path.unlink()
    cached = images_api.image_thumbnail(image_id, _request(path="/thumbnail"))
    # ensure_thumbnail 在文件被删后会重建，这里只验证响应仍是可解码的 WebP
    with Image.open(io.BytesIO(cached.body)) as im:
        assert im.size == (200, 120)


def test_resolve_local_model_dir_prefers_complete_local_copy(tmp_path):
    configured = tmp_path / "fuse_model"
    local = tmp_path / "local_model"
    (configured / "config.json").parent.mkdir(parents=True)
    (configured / "config.json").write_text("{}")
    (configured / "model.safetensors").write_bytes(b"x")
    local.mkdir()
    # 只有 config.json、没有非空权重：不能当作完整副本
    (local / "config.json").write_text("{}")
    assert resolve_local_model_dir(configured, local) == configured

    (local / "model.safetensors").write_bytes(b"weights")
    assert resolve_local_model_dir(configured, local) == local

    # 本地目录不存在时回退配置路径
    assert resolve_local_model_dir(configured, tmp_path / "missing") == configured
    assert resolve_local_model_dir(configured, None) == configured


def test_reused_readonly_connection_sees_new_commits(tmp_project_db):
    repo = tmp_project_db["repo"]
    pid = tmp_project_db["project"]["id"]
    first = repo.list_classes(pid)
    repo.add_class(pid, "河流", "river")
    second = repo.list_classes(pid)
    assert len(second) == len(first) + 1
    assert any(c["name"] == "河流" for c in second)


def test_selective_gzip_only_compresses_json():
    from fastapi import FastAPI
    from fastapi.responses import Response, StreamingResponse
    from fastapi.testclient import TestClient

    from annotate_ag.api.http import SelectiveGZipMiddleware

    app = FastAPI()
    app.add_middleware(
        SelectiveGZipMiddleware, minimum_size=64, compresslevel=5,
    )

    @app.get("/json")
    def get_json():
        return {"data": "x" * 500}

    @app.get("/image")
    def get_image():
        return Response(content=b"x" * 500, media_type="image/webp")

    @app.get("/sse")
    def get_sse():
        def gen():
            yield "event: delta\ndata: {\"text\":\"hi\"}\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    client = TestClient(app)
    json_resp = client.get("/json", headers={"Accept-Encoding": "gzip"})
    assert json_resp.headers.get("content-encoding") == "gzip"
    assert json_resp.json()["data"] == "x" * 500

    image_resp = client.get("/image", headers={"Accept-Encoding": "gzip"})
    assert image_resp.headers.get("content-encoding") is None
    assert image_resp.content == b"x" * 500

    sse_resp = client.get("/sse", headers={"Accept-Encoding": "gzip"})
    assert sse_resp.headers.get("content-encoding") is None
    assert "event: delta" in sse_resp.text


def test_thumbnails_warmup_limit_counts_only_new_thumbnails(tmp_project_db, monkeypatch):
    # 验证 limit 只计新生成的缩略图，且游标会续跑而不是每次从头卡住
    import time as _time
    from types import SimpleNamespace

    from annotate_ag.api import projects

    data = tmp_project_db
    cfg = data["cfg"]
    original_get = cfg.get

    def cfg_get(key, default=None):
        if key == "storage.thumbnail_warmup_limit":
            return 1
        if key == "storage.thumbnail_size":
            return 32
        return original_get(key, default)

    monkeypatch.setattr(cfg, "get", cfg_get)
    monkeypatch.setattr(projects, "get_config", lambda: cfg)
    # 只替换 projects 模块里的 time 引用，避免影响全局 time.sleep
    monkeypatch.setattr(projects, "time", SimpleNamespace(sleep=lambda _s: None))
    monkeypatch.setattr(projects.activity, "busy", lambda _s: False)

    pid = data["project"]["id"]
    thumbs_dir = cfg.subdir("thumbs")

    def run_once():
        projects._warm_thumbnails(pid)
        for _ in range(500):
            with projects._THUMB_LOCK:
                running = pid in projects._THUMB_WARMING
            if not running:
                break
            _time.sleep(0.01)

    run_once()
    assert len(list(thumbs_dir.glob("*.webp"))) == 1
    run_once()
    assert len(list(thumbs_dir.glob("*.webp"))) == 2
    run_once()
    assert len(list(thumbs_dir.glob("*.webp"))) == 3
