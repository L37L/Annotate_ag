"""COCO RLE 编解码。

存储决策（对方案的一点细化）：**存未压缩 RLE**——`counts` 是整数列表而非压缩字节串。
理由：
  1. COCO 规范本身允许未压缩 RLE，pycocotools 与主流框架都能读；
  2. 未压缩形式在 Python 与 JS 里都是几十行就能解码，前端渲染 mask 不需要 pycocotools；
  3. 省掉 API 进程对 pycocotools 的依赖（该依赖只在导出校验的测试里需要）。

坐标约定：COCO 的 RLE 按 **Fortran 顺序**（先列后行）展平，即索引 = x * H + y。
这个顺序搞反是经典 bug——mask 会看起来像是被转置了。所有函数都遵守它。

Worker 侧另有 GPU 加速的编码实现，直接复用 sam3-main 的
`sam3/agent/helpers/rle.py::rle_encode`；本模块是与之兼容的纯 numpy 实现，
供 API 进程与测试使用。
"""

from __future__ import annotations

import math

import numpy as np


def encode(mask: np.ndarray) -> dict:
    """二值 mask -> 未压缩 COCO RLE。

    Args:
        mask: (H, W) 的布尔或 0/1 数组
    Returns:
        {"size": [H, W], "counts": [run_length, ...]}
        偶数下标是 0 的游程，奇数下标是 1 的游程（COCO 约定）。
    """
    if mask.ndim != 2:
        raise ValueError(f"mask 必须是 2D，收到 {mask.shape}")
    binary = (mask > 0).astype(np.uint8)

    # 转 Fortran 顺序（列优先）
    flat = binary.flatten(order="F")
    if flat.size == 0:
        return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": []}

    # 相邻变化点 -> 游程长度
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(boundaries)

    counts = runs.tolist()
    # 若第一个像素是前景，则需要在最前面补一个 0 长度的背景游程
    if flat[0] == 1:
        counts = [0, *counts]

    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def decode(rle: dict) -> np.ndarray:
    """未压缩 COCO RLE -> 布尔 mask (H, W)。"""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle.get("counts", [])
    if isinstance(counts, (bytes, str)):
        raise ValueError(
            "这是压缩形式的 RLE，本模块只处理未压缩形式。"
            "若拿到外部 COCO 文件，请先用 pycocotools 转成未压缩再传入。"
        )

    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    value = False
    for run in counts:
        run = int(run)
        if run < 0:
            raise ValueError(f"游程长度不能为负: {run}")
        if value:
            flat[pos:pos + run] = True
        pos += run
        value = not value

    return flat.reshape((h, w), order="F")


def downsample(rle: dict, max_side: int) -> dict:
    """按中心采样降采样 RLE，使最长边不超过 max_side。

    采样网格与前端播放叠层 ``decodeMaskPixelsScaled`` 一致：
    ``step = ceil(max(w, h) / max_side)``，在 x/y 方向分别从
    ``step // 2`` 起每隔 step 取一个中心像素，输出尺寸为
    ``ceil(w / step) × ceil(h / step)``。播放时前端本来就会降采样到
    320 长边再绘制，后端先降采样可显著减小 /overlay 传输体积。
    """
    h = int(rle["size"][0])
    w = int(rle["size"][1])
    if h <= 0 or w <= 0 or max_side <= 0 or max(w, h) <= max_side:
        return rle
    step = math.ceil(max(w, h) / float(max_side))
    out_h = math.ceil(h / step)
    out_w = math.ceil(w / step)
    ox = min(step >> 1, w - 1)
    oy = min(step >> 1, h - 1)
    mask = decode(rle)
    out = np.zeros((out_h, out_w), dtype=bool)
    sampled = mask[oy::step, ox::step]
    out[:sampled.shape[0], :sampled.shape[1]] = sampled
    return encode(out)


def area(rle: dict) -> float:
    """前景像素数。偶数下标是背景游程，奇数下标是前景。"""
    counts = rle.get("counts", [])
    if isinstance(counts, (bytes, str)):
        raise ValueError("压缩 RLE 请先用 pycocotools 处理")
    return float(sum(int(c) for i, c in enumerate(counts) if i % 2 == 1))


def bbox(rle: dict) -> list[float]:
    """由 RLE 反推 [x, y, w, h]（COCO 格式，左上角 + 宽高）。"""
    mask = decode(rle)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)]


def to_coco(rle: dict, compressed: bool = False) -> dict:
    """转成可直接写进 COCO annotation 的 segmentation 字段。

    compressed=False 时直接用未压缩形式（pycocotools 能读）；
    compressed=True 时需要 pycocotools，用于对体积敏感的场景。
    """
    if not compressed:
        return {"size": rle["size"], "counts": list(rle["counts"])}

    from pycocotools import mask as mask_util

    h, w = int(rle["size"][0]), int(rle["size"][1])
    encoded = mask_util.frPyObjects(rle, h, w)
    return {"size": encoded["size"], "counts": encoded["counts"].decode("utf-8")}


def decode_compressed_counts(raw: str) -> list[int]:
    """解码 COCO 压缩 RLE 的 counts 字符串（纯 Python，不依赖 pycocotools）。

    编码规则：每个值按 6-bit 分组，低 5 位是数据、0x20 表示还有下一组；
    0x10 是符号位。第一个之后的游程要加上「前两个之前那个」的累计值
    （COCO 的 delta 编码）。顺序仍是 Fortran（先列后行）。
    """
    counts: list[int] = []
    p = 0
    n = len(raw)
    while p < n:
        x = 0
        k = 0
        more = True
        while more:
            c = ord(raw[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
            if p >= n and more:
                raise ValueError("压缩 RLE 在分组中间结束")
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def from_coco(segm: dict) -> dict:
    """把 COCO annotation 的 segmentation 统一转成未压缩 RLE。

    支持压缩 RLE / 未压缩 RLE；多边形列表需要尺寸，调用方先 rasterize。
    """
    if isinstance(segm, list):
        raise ValueError(
            "多边形输入的 segmentation 需要图像尺寸才能光栅化，"
            "请改用 polygons.polygon_to_rle(points, height, width)"
        )
    counts = segm.get("counts")
    if isinstance(counts, list):
        return {"size": list(segm["size"]), "counts": list(counts)}
    if isinstance(counts, (bytes, bytearray)):
        raw = counts.decode("ascii")
    elif isinstance(counts, str):
        raw = counts
    else:
        raise ValueError(f"不支持的 COCO RLE counts 类型：{type(counts)!r}")
    return {"size": list(segm["size"]), "counts": decode_compressed_counts(raw)}


def iou(rle_a: dict, rle_b: dict) -> float:
    """两个 RLE 的 mask IoU，用于重叠去重。"""
    a = decode(rle_a)
    b = decode(rle_b)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def merge(rles: list[dict]) -> dict:
    """合并多个 RLE（取并集），用于 multipart mask。"""
    if not rles:
        raise ValueError("rles 不能为空")
    h, w = int(rles[0]["size"][0]), int(rles[0]["size"][1])
    acc = np.zeros((h, w), dtype=bool)
    for r in rles:
        if [int(r["size"][0]), int(r["size"][1])] != [h, w]:
            raise ValueError("合并的 RLE 尺寸必须一致")
        acc |= decode(r)
    return encode(acc)
