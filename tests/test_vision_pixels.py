"""VLM 输入像素预算的离线测试（不需要模型/服务）。"""

from __future__ import annotations

from PIL import Image

from annotate_ag.utils.vision_input import cap_message_images, cap_pixels


def test_cap_pixels_downscales_large_image_keeping_aspect():
    img = Image.new("RGB", (4000, 3000))
    out = cap_pixels(img, 2_097_152)
    assert out.size != img.size
    assert out.size[0] * out.size[1] <= 2_097_152
    assert abs(out.size[0] / out.size[1] - 4000 / 3000) < 0.01


def test_cap_pixels_leaves_small_image_untouched():
    img = Image.new("RGB", (800, 600))
    assert cap_pixels(img, 2_097_152) is img


def test_cap_pixels_zero_means_no_limit():
    img = Image.new("RGB", (4000, 3000))
    assert cap_pixels(img, 0) is img


def test_cap_message_images_only_touches_pil_images():
    big = Image.new("RGB", (4000, 3000))
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": big},
            {"type": "text", "text": "这是水吗？"},
        ]},
        {"role": "assistant", "content": "先看图"},
    ]
    out = cap_message_images(messages, 1_048_576)
    image_item = out[0]["content"][0]
    assert image_item["image"].size[0] * image_item["image"].size[1] <= 1_048_576
    assert out[0]["content"][1] == {"type": "text", "text": "这是水吗？"}
    assert out[1] == messages[1]
    # 原消息不被就地修改
    assert messages[0]["content"][0]["image"].size == (4000, 3000)
