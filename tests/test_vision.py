"""视觉服务客户端与 Agent 视觉工具的离线测试。

不依赖真实模型/服务：HTTP 客户端用假 transport，工具层注入 FakeVision。
"""

from __future__ import annotations

from pathlib import Path

import pytest


class _StubConfig:
    def __init__(self, data: dict):
        self._data = data

    def get(self, dotted: str, default=None):
        # 允许扁平点号键（测试里更直观）和嵌套 dict 两种写法
        if dotted in self._data:
            return self._data[dotted]
        cur = self._data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


# --------------------------------------------------------------------------- #
# VisionClient
# --------------------------------------------------------------------------- #

class _Resp:
    def __init__(self, status: int = 200, data: dict | None = None, text: str = ""):
        self.status_code = status
        self._data = data or {}
        self.text = text or str(self._data)

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=None, response=None,  # type: ignore[arg-type]
            )

    def json(self):
        return self._data


class _Client:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple] = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, url):
        self.calls.append(("GET", url, None))
        return self.handler("GET", url, None)

    def post(self, url, json=None):
        self.calls.append(("POST", url, json))
        return self.handler("POST", url, json)


def test_client_disabled_returns_unavailable(monkeypatch):
    from annotate_ag.services import vision as vision_module

    cfg = _StubConfig({"vision.enabled": False})
    client = vision_module.VisionClient(cfg)
    assert client.health()["available"] is False
    assert client.score(texts=["water"])["available"] is False


def test_client_health_and_score(monkeypatch):
    from annotate_ag.services import vision as vision_module

    def handler(method, url, payload):
        if url.endswith("/health"):
            return _Resp(200, {"status": "ok"})
        if url.endswith("/score"):
            return _Resp(200, {"scores": [{"text": "water", "score": 0.9}]})
        return _Resp(404, text="not found")

    monkeypatch.setattr(
        vision_module.httpx, "Client", lambda **kw: _Client(handler),
    )
    cfg = _StubConfig({
        "vision.enabled": True, "vision.vlm.enabled": True,
        "vision.service.base_url": "http://127.0.0.1:9102",
        "vision.service.timeout": 10,
    })
    client = vision_module.VisionClient(cfg)
    assert client.health(force=True)["available"] is True
    res = client.score(image_path="/x.jpg", box=[0, 0, 10, 10], texts=["water"])
    assert res["available"] is True
    assert res["scores"][0]["score"] == 0.9


def test_client_http_error_is_graceful(monkeypatch):
    from annotate_ag.services import vision as vision_module

    def handler(method, url, payload):
        return _Resp(500, text="boom")

    monkeypatch.setattr(
        vision_module.httpx, "Client", lambda **kw: _Client(handler),
    )
    cfg = _StubConfig({
        "vision.enabled": True, "vision.vlm.enabled": True,
        "vision.service.base_url": "http://127.0.0.1:9102",
    })
    client = vision_module.VisionClient(cfg)
    res = client.verify(image_path="/x.jpg", box=[0, 0, 1, 1], class_name="水")
    assert res["available"] is False
    assert "500" in res["error"]


def test_client_sends_full_image_flag(monkeypatch):
    from annotate_ag.services import vision as vision_module

    captured = {}

    def handler(method, url, payload):
        captured["payload"] = payload
        return _Resp(200, {"verdict": "uncertain", "coverage_issues": ["左下角"]})

    monkeypatch.setattr(
        vision_module.httpx, "Client", lambda **kw: _Client(handler),
    )
    cfg = _StubConfig({
        "vision.enabled": True, "vision.vlm.enabled": True,
        "vision.service.base_url": "http://127.0.0.1:9102",
    })
    client = vision_module.VisionClient(cfg)
    res = client.verify(image_path="/x.jpg", class_name="水", full_image=True)
    assert captured["payload"]["full_image"] is True
    assert res["coverage_issues"] == ["左下角"]


def test_client_sends_mask_rle(monkeypatch):
    from annotate_ag.services import vision as vision_module

    captured = {}

    def handler(method, url, payload):
        captured["payload"] = payload
        return _Resp(200, {"verdict": "accept"})

    monkeypatch.setattr(
        vision_module.httpx, "Client", lambda **kw: _Client(handler),
    )
    cfg = _StubConfig({
        "vision.enabled": True, "vision.vlm.enabled": True,
        "vision.service.base_url": "http://127.0.0.1:9102",
    })
    client = vision_module.VisionClient(cfg)
    mask = {"size": [4, 4], "counts": [0, 16]}
    client.verify(
        image_path="/x.jpg", box=[0, 0, 4, 4], class_name="水",
        class_name_en="water", mask_rle=mask,
    )
    assert captured["payload"]["mask_rle"] == mask
    assert captured["payload"]["class_name"] == "水"


# --------------------------------------------------------------------------- #
# Agent 视觉工具
# --------------------------------------------------------------------------- #

class _FakeVision:
    def __init__(self):
        self.calls: list[tuple] = []

    def health(self, **kwargs):
        return {"available": True}

    def available(self):
        return True

    def score(self, **kwargs):
        self.calls.append(("score", kwargs))
        return {"available": True, "scores": [{"text": "water", "score": 0.91}],
                "top": {"text": "water", "score": 0.91}}

    def score_batch(self, items, **kwargs):
        self.calls.append(("score_batch", items))
        return {"available": True, "results": [
            {"scores": [{"text": "water", "score": 0.8}],
             "top": {"text": "water", "score": 0.8}} for _ in items
        ]}

    def describe(self, **kwargs):
        self.calls.append(("describe", kwargs))
        return {"available": True, "text": "一条河与石桥。", "model": "qwen3-vl"}

    def name_crop(self, **kwargs):
        self.calls.append(("name_crop", kwargs))
        return {"available": True, "name_en": "water", "name_zh": "水",
                "confidence": 0.95, "reason": "大面积水面"}

    def verify(self, **kwargs):
        self.calls.append(("verify", kwargs))
        return {"available": True, "verdict": "accept", "confidence": 0.95,
                "reason": "符合水体特征",
                "clip_scores": [{"text": "water", "score": 0.9}]}


def _tool_registry(monkeypatch, tmp_image: Path, fake):
    pytest.importorskip("pydantic")
    pytest.importorskip("httpx")

    from annotate_ag.agent import tools as tools_module

    monkeypatch.setattr(tools_module, "get_vision_client", lambda *a, **k: fake)
    monkeypatch.setattr(
        tools_module.storage, "resolve_under_roots",
        lambda *a, **k: tmp_image,
    )
    monkeypatch.setattr(
        tools_module.repo, "list_classes",
        lambda *a, **k: [{"id": 32, "name": "水", "name_en": "water"}],
    )
    ctx = tools_module.ToolContext(project_id="p1", session_id="s1")
    return tools_module.ToolRegistry(ctx)


def test_agent_vision_tools(monkeypatch, tmp_image):
    fake = _FakeVision()
    reg = _tool_registry(monkeypatch, tmp_image, fake)

    res = reg.execute("score_crop", {
        "image_path": str(tmp_image), "box": [0, 0, 10, 10],
        "texts": ["water", "sky"],
    })
    assert res["ok"] and res["available"] and res["top"]["text"] == "water"

    res = reg.execute("inspect_image", {
        "image_path": str(tmp_image), "question": "这是什么场景？",
    })
    assert res["ok"] and res["text"] == "一条河与石桥。"

    res = reg.execute("name_crop", {
        "image_path": str(tmp_image), "box": [0, 0, 10, 10],
    })
    assert res["ok"] and res["name_zh"] == "水" and res["class_id"] == 32

    res = reg.execute("verify_annotation", {
        "image_path": str(tmp_image), "box": [0, 0, 10, 10],
        "class_name": "水", "class_name_en": "water",
    })
    assert res["ok"] and res["verdict"] == "accept" and res["used_mask"] is False


def test_verify_by_annotation_id_uses_stored_box_and_mask(monkeypatch, tmp_image):
    """Agent 只传 annotation_id 时，框/类别/mask 都从库里取，不靠它自己拼坐标。"""
    fake = _FakeVision()
    reg = _tool_registry(monkeypatch, tmp_image, fake)
    from annotate_ag.agent import tools as tools_module

    def fake_ann(aid):
        return {
            "id": aid, "project_id": "p1", "image_id": 7, "rel_path": "x.jpg",
            "bbox_x1": 1, "bbox_y1": 2, "bbox_x2": 11, "bbox_y2": 22,
            "class_name": "水", "class_en": "water", "mask_index": 3,
        }

    monkeypatch.setattr(tools_module.repo, "get_annotation", fake_ann)
    monkeypatch.setattr(
        tools_module.repo, "get_image",
        lambda iid: {"id": iid, "project_id": "p1", "abs_path": str(tmp_image)},
    )
    monkeypatch.setattr(
        tools_module.repo, "read_masks",
        lambda pid, iid: [{"size": [2, 2], "counts": [0, 4]}] * 4,
    )

    res = reg.execute("verify_annotation", {"annotation_id": 99})
    assert res["ok"] is True
    assert res["annotation_id"] == 99
    assert res["used_mask"] is True
    assert res["box"] == [1.0, 2.0, 11.0, 22.0]
    assert res["class_name"] == "水"
    kwargs = dict(fake.calls[-1][1])
    assert kwargs["class_name"] == "水"
    assert kwargs["mask_rle"] == {"size": [2, 2], "counts": [0, 4]}
    assert kwargs["full_image"] is False


def test_verify_full_view_passes_full_image_flag(monkeypatch, tmp_image):
    fake = _FakeVision()
    reg = _tool_registry(monkeypatch, tmp_image, fake)
    from annotate_ag.agent import tools as tools_module

    monkeypatch.setattr(
        tools_module.repo, "get_annotation",
        lambda aid: {
            "id": aid, "project_id": "p1", "image_id": 7, "rel_path": "x.jpg",
            "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 10, "bbox_y2": 10,
            "class_name": "水", "class_en": "water", "mask_index": -1,
        },
    )
    monkeypatch.setattr(
        tools_module.repo, "get_image",
        lambda iid: {"id": iid, "project_id": "p1", "abs_path": str(tmp_image)},
    )
    res = reg.execute("verify_annotation", {"annotation_id": 99, "view": "full"})
    assert res["ok"] is True
    assert res["view"] == "full"
    assert res["used_mask"] is False
    kwargs = dict(fake.calls[-1][1])
    assert kwargs["full_image"] is True


def test_agent_vision_tools_degrade(monkeypatch, tmp_image):
    pytest.importorskip("pydantic")
    pytest.importorskip("httpx")

    from annotate_ag.agent import tools as tools_module

    class _Down:
        def health(self, **kwargs):
            return {"available": False, "reason": "连接失败"}

        def available(self):
            return False

    monkeypatch.setattr(tools_module, "get_vision_client", lambda *a, **k: _Down())
    monkeypatch.setattr(
        tools_module.storage, "resolve_under_roots", lambda *a, **k: tmp_image,
    )
    reg = tools_module.ToolRegistry(
        tools_module.ToolContext(project_id="p1", session_id="s1")
    )
    res = reg.execute("inspect_image", {"image_path": str(tmp_image)})
    assert res["ok"] is True          # 工具本身成功，只是视觉不可用
    assert res["available"] is False
    assert res["suggestions"]
