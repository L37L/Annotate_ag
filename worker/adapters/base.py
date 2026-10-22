"""适配器接口与共享类型。

所有视觉模型（SAM3 / CLIP / VLM / 检测器）都实现 Adapter 接口，
由 runtime 统一管理加载、显存预算与卸载。
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Detection:
    """一次检测/分割结果。

    坐标一律是**原图像素坐标**（EXIF 转正之后）。
    mask 为 None 时表示只有框（例如纯检测模型或用户手画的框）。
    """

    bbox: tuple[float, float, float, float]      # x1, y1, x2, y2
    score: float
    mask: np.ndarray | None = None               # bool, shape (H, W)
    label: str = ""
    source: str = "auto"                          # auto | manual | edited
    presence: float | None = None                 # SAM3 的「概念是否存在」分数
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def area(self) -> float:
        if self.mask is not None:
            return float(self.mask.sum())
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def to_dict(self, with_mask: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "bbox": list(self.bbox),
            "score": float(self.score),
            "label": self.label,
            "source": self.source,
            "presence": self.presence,
            "area": self.area,
            "meta": self.meta,
        }
        if with_mask and self.mask is not None:
            d["mask_shape"] = list(self.mask.shape)
        return d


@dataclass
class PromptSpec:
    """一次标注请求的提示词配置。

    三种模式可以组合：
      - text:     文本概念（跨图迁移的主力路径）
      - boxes:    正/负样本框（坐标是**本图**归一化 cxcywh；跨图搬运只在同机位序列下有意义）
      - points:   正/负样本点（坐标是**本图**像素 xy）
    """

    text: str = ""
    boxes: list[tuple[float, float, float, float, bool]] = field(default_factory=list)
    points: list[tuple[float, float, int]] = field(default_factory=list)  # x, y, label(1/0)
    confidence: float = 0.5
    label: str = ""

    def is_empty(self) -> bool:
        return not self.text and not self.boxes and not self.points


class Adapter(abc.ABC):
    """模型适配器基类。"""

    name: str = "base"

    def __init__(self, device: str = "cuda:0", dtype: str = "auto"):
        self.device = device
        self.dtype = dtype
        self._loaded = False

    @abc.abstractmethod
    def load(self) -> None:
        """加载模型到显存。幂等。"""

    @abc.abstractmethod
    def unload(self) -> None:
        """释放显存。幂等。"""

    def is_loaded(self) -> bool:
        return self._loaded

    def vram_estimate_gb(self) -> float:
        """加载后大致占用的显存（GB），用于加载前的预算检查。"""
        return 0.0

    def health(self) -> dict[str, Any]:
        return {"name": self.name, "loaded": self._loaded, "device": self.device,
                "dtype": self.dtype}


def pick_dtype(device: str) -> str:
    """按显卡算力选精度。

    Turing (sm_75, 如 2080 Ti) **没有原生 bf16 支持**，用 bf16 只能靠软件模拟，
    明显更慢——这是照抄 sam3-main/main.py 里全局 `autocast(bfloat16)` 会踩的坑。
    Ampere 及以上 (sm_80+) 用 bf16。
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return "float32"
        index = int(device.split(":")[-1]) if ":" in device else 0
        major, _minor = torch.cuda.get_device_capability(index)
        return "bfloat16" if major >= 8 else "float16"
    except Exception:
        return "float16"


def to_torch_dtype(name: str) -> Any:
    import torch

    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(name, torch.float16)
