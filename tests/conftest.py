"""pytest 公共配置。

测试只依赖 API 侧的轻量环境（numpy / Pillow / opencv / PyYAML / pycocotools），
不需要 torch——这点很重要，否则跑一次单测要等模型加载。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture
def tmp_image(tmp_path):
    """造一张 200x120 的测试图（带一个白色矩形，便于做几何断言）。"""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (200, 120), (20, 30, 40))
    d = ImageDraw.Draw(img)
    d.rectangle([50, 30, 130, 90], fill=(240, 240, 240))
    path = tmp_path / "test.png"
    img.save(path)
    return path


@pytest.fixture
def simple_classes():
    return [
        {"id": 1, "name": "船只", "name_en": "ship", "color": "#22d3ee"},
        {"id": 2, "name": "浮标", "name_en": "buoy", "color": "#f97316"},
    ]
