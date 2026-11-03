"""本地视觉服务的客户端（API 进程使用）。

视觉服务单独跑在 `worker/vision_server.py`（默认 :9102），提供：

- embedding 打分：裁剪区域与文本概念的余弦相似度（常开、便宜）；
- VLM 能力：描述、裁剪命名、逐检出 Accept/Reject 查验（按需加载）。

这里的每个方法都**不会抛异常**：服务不可用时返回 `{"available": False, ...}`，
让 Agent 工具把「视觉不可用」如实回灌给模型，而不是让整轮对话失败。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

from ..config import Config, get_config

logger = logging.getLogger(__name__)


class VisionClient:
    def __init__(self, cfg: Config | None = None):
        cfg = cfg or get_config()
        self.enabled = bool(cfg.get("vision.enabled", True)) and bool(
            cfg.get("vision.vlm.enabled", True)
        )
        self.base_url = str(
            cfg.get("vision.service.base_url")
            or cfg.get("vision.vlm.base_url")
            or "http://127.0.0.1:9102"
        ).rstrip("/")
        self.timeout = float(cfg.get("vision.service.timeout", 180))
        self._health_at = 0.0
        self._health: dict[str, Any] | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # 健康检查 / 可用性
    # ------------------------------------------------------------------ #

    def health(self, *, force: bool = False, cache_seconds: float = 10.0) -> dict[str, Any]:
        if not self.enabled:
            return {"available": False, "reason": "vision.enabled=false"}
        now = time.time()
        with self._lock:
            if (not force and self._health is not None
                    and now - self._health_at < cache_seconds):
                return self._health
        try:
            with httpx.Client(timeout=3.0) as cli:
                resp = cli.get(f"{self.base_url}/health")
            resp.raise_for_status()
            data = resp.json()
            data["available"] = True
        except Exception as exc:  # noqa: BLE001
            data = {
                "available": False,
                "reason": f"视觉服务不可用（{self.base_url}）：{exc}",
            }
        with self._lock:
            self._health = data
            self._health_at = now
        return data

    def available(self) -> bool:
        return bool(self.health().get("available"))

    # ------------------------------------------------------------------ #
    # 调用
    # ------------------------------------------------------------------ #

    def _post(self, path: str, payload: dict[str, Any],
              timeout: float | None = None) -> dict[str, Any]:
        if not self.enabled:
            return {"available": False, "reason": "vision.enabled=false"}
        try:
            with httpx.Client(timeout=timeout or self.timeout) as cli:
                resp = cli.post(f"{self.base_url}{path}", json=payload)
            if resp.status_code >= 400:
                detail: Any = resp.text
                try:
                    detail = resp.json().get("detail", detail)
                except Exception:  # noqa: BLE001
                    pass
                return {
                    "available": False,
                    "error": f"视觉服务返回 {resp.status_code}：{detail}",
                }
            data = resp.json()
            data.setdefault("available", True)
            data["backend"] = "vision"
            return data
        except Exception as exc:  # noqa: BLE001
            return {
                "available": False,
                "error": f"视觉服务请求失败（{self.base_url}{path}）：{exc}",
            }

    @staticmethod
    def _image_payload(image_path: str | None, image_b64: str | None,
                       box: list[float] | None) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if image_path:
            payload["image_path"] = image_path
        if image_b64:
            payload["image_b64"] = image_b64
        if box:
            payload["box"] = [float(v) for v in box[:4]]
        return payload

    def score(
        self, *, image_path: str | None = None, image_b64: str | None = None,
        box: list[float] | None = None, texts: list[str] | None = None,
        instruction: str = "",
    ) -> dict[str, Any]:
        payload = self._image_payload(image_path, image_b64, box)
        payload["texts"] = list(texts or [])
        payload["instruction"] = instruction
        return self._post("/score", payload, timeout=min(self.timeout, 60.0))

    def score_batch(self, items: list[dict[str, Any]], *,
                    instruction: str = "") -> dict[str, Any]:
        return self._post(
            "/score_batch", {"items": items, "instruction": instruction},
            timeout=min(self.timeout, 120.0),
        )

    def describe(
        self, *, image_path: str | None = None, image_b64: str | None = None,
        box: list[float] | None = None, question: str = "",
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        payload = self._image_payload(image_path, image_b64, box)
        payload["question"] = question
        payload["max_new_tokens"] = int(max_new_tokens)
        return self._post("/describe", payload)

    def name_crop(
        self, *, image_path: str | None = None, image_b64: str | None = None,
        box: list[float] | None = None, candidates: list[str] | None = None,
        max_new_tokens: int = 160,
    ) -> dict[str, Any]:
        payload = self._image_payload(image_path, image_b64, box)
        payload["candidates"] = list(candidates or [])
        payload["max_new_tokens"] = int(max_new_tokens)
        return self._post("/name_crop", payload)

    def verify(
        self, *, image_path: str | None = None, image_b64: str | None = None,
        box: list[float] | None = None, class_name: str = "",
        class_name_en: str = "", mask_rle: dict | None = None,
        full_image: bool = False, max_new_tokens: int = 160,
    ) -> dict[str, Any]:
        payload = self._image_payload(image_path, image_b64, box)
        payload["class_name"] = class_name
        payload["class_name_en"] = class_name_en
        payload["full_image"] = bool(full_image)
        if mask_rle:
            payload["mask_rle"] = mask_rle
        payload["max_new_tokens"] = int(max_new_tokens)
        return self._post("/verify", payload)


_VISION: VisionClient | None = None
_VISION_LOCK = threading.Lock()


def get_vision_client(cfg: Config | None = None) -> VisionClient:
    global _VISION
    with _VISION_LOCK:
        if _VISION is None:
            _VISION = VisionClient(cfg)
        return _VISION


def reset_vision_client() -> None:
    """测试用：下次重新按配置构造。"""
    global _VISION
    with _VISION_LOCK:
        _VISION = None
