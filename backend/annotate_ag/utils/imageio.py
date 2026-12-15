"""图像读取、缩略图、拼图、检测结果渲染。

**EXIF 旋转统一在这里处理**：全系统（索引、标注、显示、导出）都必须用
`load_image_rgb` / `image_size`，否则竖屏照片会出现框整体偏移，且极难排查。
数据库里存的 width/height 也是转正之后的尺寸。

只用 Pillow + numpy（不依赖 cv2），API 进程也能用。
"""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

if TYPE_CHECKING:
    pass

# 网格里框的颜色（与前端保持一致）
BOX_COLOR = (255, 64, 64, 255)
MASK_COLOR = (34, 211, 238)
MASK_ALPHA = 90

# 检测框标签用的字号（找不到字体时回退到 PIL 默认位图字体）
_LABEL_FONT_SIZE = 14


#: 字体候选链，**带中文字形的排前面**。
#: 这是个踩过的坑：一开始只用 DejaVuSans，界面文案里的中文全渲染成方框（tofu），
#: 因为 DejaVu 根本不含 CJK 字形。
_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",   # 最后兜底：无中文
)

_FONT_CACHE: dict[int, Any] = {}


def _font(size: int = _LABEL_FONT_SIZE):
    """取一个能渲染中文的字体（带缓存）。"""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for path in _FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[size] = font
            return font
        except Exception:  # noqa: BLE001 - 字体缺失就试下一个
            continue
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def scale_detections(detections: Iterable, sx: float, sy: float) -> list[dict]:
    """把检测结果缩放到另一个分辨率。

    踩过的坑：拼图里先把图 `thumbnail()` 缩小、再画检测，但检测坐标还是**原图**
    尺度的，于是框全画到画布外——成品看上去就像「一个框都没检出」，而字幕
    却写着检出 2 个。必须先把坐标缩放过去。
    """
    out: list[dict] = []
    for det in detections:
        bbox = _get(det, "bbox")
        mask = _get(det, "mask")
        new_mask = None
        if mask is not None:
            arr = np.asarray(mask)
            if arr.ndim == 2:
                h, w = arr.shape
                tw, th = max(1, int(w * sx)), max(1, int(h * sy))
                small = Image.fromarray((arr > 0).astype(np.uint8) * 255).resize(
                    (tw, th), Image.NEAREST
                )
                new_mask = np.asarray(small) > 127
        out.append({
            "bbox": ([bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]
                     if bbox else None),
            "score": _get(det, "score"),
            "label": _get(det, "label", ""),
            "mask": new_mask,
        })
    return out


def load_image_rgb(path: str | Path) -> Image.Image:
    """读取图片为 RGB，并应用 EXIF 旋转。"""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


#: EXIF 里的 Orientation 标签
_EXIF_ORIENTATION = 0x0112


def image_size(path: str | Path) -> tuple[int, int]:
    """返回 (width, height)——**EXIF 转正之后**的尺寸。

    开图只读头部，不解码像素。

    ⚠️ 不要用 `ImageOps.exif_transpose(im)`：它在“不需要转正”时会
    `return image.copy()`，而 `copy()` 会触发完整解码。索引 4500 张
    1920×1080 的图时，这会让一个本该毫秒级的操作变成 2 分半
    （实测约 26~31 ms/张）。这里只读 Orientation 标签：
    5~8 表示旋转了 90°/270°，宽高互换即可，与 exif_transpose 的语义一致。
    """
    with Image.open(path) as im:
        width, height = im.size
        try:
            orientation = int(im.getexif().get(_EXIF_ORIENTATION, 1) or 1)
        except Exception:  # noqa: BLE001 - 坏 EXIF 不该让整张图被跳过
            orientation = 1
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return int(width), int(height)


# --------------------------------------------------------------------------- #
# 缩略图 / 金字塔
# --------------------------------------------------------------------------- #

def make_thumbnail(
    src: str | Path,
    dst: str | Path,
    size: int = 256,
    fmt: str = "WEBP",
    box: tuple[float, float, float, float] | None = None,
) -> tuple[int, int]:
    """生成缩略图。

    Args:
        box: 可选的 (x1,y1,x2,y2)，若给出则在缩略图上画出该框——
             网格里能一眼看出标注效果。
    Returns:
        缩略图的 (width, height)
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")

    # JPEG 用 `draft` 让 libjpeg 直接按 1/2、1/4、1/8 解码（DCT 缩放），
    # 生成 256px 缩略图时不必先把 4K 原图完整解出来。对 PNG 等格式是 no-op。
    try:
        with Image.open(src) as raw:
            try:
                raw.draft("RGB", (size * 2, size * 2))
            except Exception:  # noqa: BLE001 - 某些格式不支持 draft
                pass
            im = ImageOps.exif_transpose(raw).convert("RGB")
    except Exception:  # noqa: BLE001 - 回退到统一加载路径
        im = load_image_rgb(src)

    orig_w, orig_h = im.size
    im.thumbnail((size, size), Image.LANCZOS)

    if box is not None and orig_w > 0 and orig_h > 0:
        sx, sy = im.width / orig_w, im.height / orig_h
        draw = ImageDraw.Draw(im, "RGBA")
        x1, y1, x2, y2 = box
        draw.rectangle(
            [x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=BOX_COLOR, width=2
        )

    save_kwargs = {"quality": 82, "method": 4} if fmt.upper() == "WEBP" else {}
    try:
        im.save(tmp, format=fmt, **save_kwargs)
        os.replace(tmp, dst)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    return im.width, im.height


def make_display_webp(
    src: str | Path,
    dst: str | Path,
    *,
    max_side: int = 2560,
    quality: int = 82,
    method: int = 2,
) -> tuple[int, int]:
    """生成画布显示用的 WebP（缓存到 data/display）。

    原图通常是 2~10MB PNG/JPEG，经 SSH 隧道/公网传给浏览器很慢，浏览器
    还要完整解码；WebP 约 100KB（2048×1024 实测），画布只用于显示，标注
    坐标始终按数据库中的原图尺寸换算。超过 ``max_side`` 时等比缩小（只缩
    不放），EXIF 旋转与缩略图/导出保持同一套转正语义。
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with Image.open(src) as raw:
            try:
                raw.draft("RGB", (max_side * 2, max_side * 2))
            except Exception:  # noqa: BLE001 - 某些格式不支持 draft
                pass
            im = ImageOps.exif_transpose(raw).convert("RGB")
            if max_side > 0 and max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.LANCZOS)
            im.save(tmp, format="WEBP", quality=int(quality),
                    method=int(method))
            os.replace(tmp, dst)
            return im.width, im.height
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------- #
# 检测结果渲染
# --------------------------------------------------------------------------- #

def draw_detections(
    image: Image.Image,
    detections: Iterable,
    *,
    draw_masks: bool = True,
    draw_labels: bool = True,
    numbered: bool = True,
) -> Image.Image:
    """把检测结果画到图上。

    每个检测可以是：
      - `worker.adapters.base.Detection`（有 .bbox / .score / .mask）
      - 或任何带同名属性的对象 / dict
    """
    vis = image.convert("RGB")

    # 先画 mask 的半透明填充，再画框，避免框被盖住
    if draw_masks:
        overlay = Image.new("RGBA", vis.size, (0, 0, 0, 0))
        for det in detections:
            mask = _get(det, "mask")
            if mask is None:
                continue
            alpha = Image.fromarray(
                ((np.asarray(mask) > 0) * MASK_ALPHA).astype(np.uint8), mode="L"
            )
            if alpha.size != vis.size:
                alpha = alpha.resize(vis.size, Image.NEAREST)
            color = Image.new("RGBA", vis.size, (*MASK_COLOR, 255))
            overlay.paste(color, (0, 0), alpha)
        vis = Image.alpha_composite(vis.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(vis, "RGBA")
    font = _font()
    for i, det in enumerate(detections):
        bbox = _get(det, "bbox")
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=3)

        if draw_labels:
            score = _get(det, "score") or 0.0
            label = _get(det, "label") or ""
            tag = f"#{i} {label} {score:.2f}".strip() if numbered else f"{label} {score:.2f}"
            tw = int(draw.textlength(tag, font=font))
            th = _LABEL_FONT_SIZE + 4
            # 靠右/靠上的框要把标签拉回画布内，否则文字被截掉——
            # 这张拼图是**给人看的**，标签读不全就失去了判断依据
            tx = min(float(x1), max(0.0, vis.width - tw - 6.0))
            ty = y1 - th
            if ty < 0:
                ty = min(float(y1), max(0.0, vis.height - th))
            draw.rectangle([tx, ty, tx + tw + 6, ty + th], fill=(255, 64, 64, 210))
            draw.text((tx + 3, ty + 1), tag, fill=(255, 255, 255, 255), font=font)

    return vis


def _get(obj, key, default=None):
    """同时支持对象属性与 dict 取值。"""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# --------------------------------------------------------------------------- #
# 拼图（探测结果给人看的那张图）
# --------------------------------------------------------------------------- #

def make_contact_sheet(
    items: Sequence[tuple[str | Path, Iterable | None]],
    out_path: str | Path,
    *,
    tile: int = 320,
    cols: int = 4,
    title: str = "",
) -> str:
    """把多张「原图 + 检测框」拼成一张图。

    这是**给人看的**：DeepSeek 没有视觉能力，判断提示词是否框对目标这件事
    必须由人扫一眼拼图来完成。所以这张图的信息密度比好看更重要——
    格子够大、框够清楚、每格标出文件名与检出数。

    Args:
        items: [(image_path, detections | None), ...]
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        raise ValueError("拼图需要至少一张图")

    cols = max(1, min(cols, len(items)))
    rows = math.ceil(len(items) / cols)

    header = 22 if title else 0
    caption = 18
    cell_h = tile + caption
    sheet = Image.new(
        "RGB", (cols * tile, header + rows * cell_h), (24, 24, 27)
    )
    draw = ImageDraw.Draw(sheet)
    font = _font(13)
    title_font = _font(16)

    if title:
        draw.text((8, 3), title, fill=(235, 235, 235), font=title_font)

    for idx, (path, dets) in enumerate(items):
        r, c = divmod(idx, cols)
        y0 = header + r * cell_h
        x0 = c * tile

        try:
            im = load_image_rgb(path)
            orig_w, orig_h = im.size
            im.thumbnail((tile, tile), Image.LANCZOS)
            if dets:
                # 坐标必须跟着缩放：dets 是**原图**尺度，缩略图已经变小，
                # 直接画会把所有框画到画布外（见 scale_detections 的说明）
                sx, sy = im.width / orig_w, im.height / orig_h
                im = draw_detections(im, scale_detections(dets, sx, sy),
                                     draw_masks=True, draw_labels=True)
        except Exception as exc:  # noqa: BLE001 - 单张失败不该毁掉整张拼图
            im = Image.new("RGB", (tile, tile), (60, 30, 30))
            ImageDraw.Draw(im).text((8, 8), f"读取失败: {exc}", fill=(255, 200, 200), font=font)

        # 居中贴入格子
        px = x0 + (tile - im.width) // 2
        py = y0 + (tile - im.height) // 2
        sheet.paste(im, (px, py))

        n = len(list(dets)) if dets else 0
        name = Path(path).name
        caption_text = f"{name}  检出 {n}"
        draw.rectangle([x0, y0 + tile, x0 + tile, y0 + cell_h], fill=(38, 38, 42))
        draw.text((x0 + 5, y0 + tile + 2), caption_text[:52],
                  fill=(200, 200, 205), font=font)

    sheet.save(out_path, quality=88)
    return str(out_path)


