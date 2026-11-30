"""视觉模型输入图的尺寸约束。

Qwen3-VL 的预处理器默认允许 16MP 输入。一张 12MP 的整图会产生约
49000 个视觉 token，4B 模型光 prefill + 160 token 生成就要几十秒；
任务级 VLM 抽查（20 条裁剪 + 5 张整图）和 Agent 的交互式查验会因此
互相排队，HTTP 客户端容易超时。

这里统一在送模型前按像素预算等比缩小：只缩小、不放大，保持宽高比。
默认 2MP 对「这块区域是不是某类目标 / 整图哪里有漏标」足够，又能把
最坏情况下的视觉 token 数压一个数量级。
"""

from __future__ import annotations

from typing import Any

from PIL import Image

DEFAULT_MAX_PIXELS = 2_097_152  # 2MP


def cap_pixels(image: Image.Image, max_pixels: int | None) -> Image.Image:
    """等比缩小到 ``w*h <= max_pixels``；不放大，``max_pixels<=0`` 不限制。"""
    if not max_pixels or int(max_pixels) <= 0:
        return image
    width, height = image.size
    if width <= 0 or height <= 0 or width * height <= int(max_pixels):
        return image
    scale = (float(max_pixels) / float(width * height)) ** 0.5
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return image.resize(size, Image.LANCZOS)


def cap_message_images(
    messages: list[dict[str, Any]], max_pixels: int | None,
) -> list[dict[str, Any]]:
    """复制消息列表，把其中 PIL 图片按像素预算缩小（文本/其他内容不变）。"""
    if not max_pixels or int(max_pixels) <= 0:
        return messages
    out: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            out.append(message)
            continue
        items: list[Any] = []
        for item in content:
            if (
                isinstance(item, dict)
                and item.get("type") == "image"
                and isinstance(item.get("image"), Image.Image)
            ):
                item = {**item, "image": cap_pixels(item["image"], max_pixels)}
            items.append(item)
        out.append({**message, "content": items})
    return out
