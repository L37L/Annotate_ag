"""RLE 编解码测试。

重点验证 Fortran 顺序（列优先）这个最容易搞错的点——顺序错了 mask 会看起来
像是被转置了，而且在只跑单张图时不容易发现。
"""

from __future__ import annotations

import numpy as np

from annotate_ag.utils import rle as R


def test_roundtrip_basic():
    m = np.zeros((10, 8), dtype=bool)
    m[2:5, 3:6] = True
    encoded = R.encode(m)
    assert encoded["size"] == [10, 8]
    assert R.decode(encoded).sum() == 9
    assert np.array_equal(R.decode(encoded), m)


def test_fortran_order_not_transposed():
    """非对称 mask：如果顺序搞反，形状/内容都会变。"""
    m = np.zeros((6, 12), dtype=bool)
    m[0:2, 0:9] = True          # 上边一条横带
    decoded = R.decode(R.encode(m))
    assert decoded.shape == (6, 12)
    assert np.array_equal(decoded, m)
    # 逐行核对：前两行的前 9 列为 True，其余全 False
    assert decoded[0, :9].all() and decoded[1, :9].all()
    assert not decoded[0, 9:].any() and not decoded[1, 9:].any()
    assert not decoded[2:].any()


def test_first_pixel_foreground():
    """首个像素为前景时需要在最前面补一个 0 长度的背景游程。"""
    m = np.zeros((2, 4), dtype=bool)
    m[0, 0] = True
    enc = R.encode(m)
    assert enc["counts"][0] == 0
    assert np.array_equal(R.decode(enc), m)


def test_all_foreground_and_all_background():
    full = np.ones((3, 5), dtype=bool)
    empty = np.zeros((3, 5), dtype=bool)
    assert np.array_equal(R.decode(R.encode(full)), full)
    assert np.array_equal(R.decode(R.encode(empty)), empty)
    assert R.area(R.encode(full)) == 15
    assert R.area(R.encode(empty)) == 0


def test_area_and_bbox():
    m = np.zeros((20, 30), dtype=bool)
    m[5:9, 10:14] = True        # 4x4
    enc = R.encode(m)
    assert R.area(enc) == 16
    # COCO bbox 是 [x, y, w, h]
    assert R.bbox(enc) == [10.0, 5.0, 4.0, 4.0]


def test_iou():
    a = np.zeros((10, 10), dtype=bool)
    a[2:6, 2:6] = True
    b = np.zeros((10, 10), dtype=bool)
    b[4:8, 4:8] = True
    ea, eb = R.encode(a), R.encode(b)
    # 交 4，并 28 -> 1/7
    assert abs(R.iou(ea, eb) - 4 / 28) < 1e-6
    assert R.iou(ea, ea) == 1.0


def test_merge():
    a = np.zeros((6, 6), dtype=bool)
    a[0:2, 0:2] = True
    b = np.zeros((6, 6), dtype=bool)
    b[4:6, 4:6] = True
    merged = R.decode(R.merge([R.encode(a), R.encode(b)]))
    assert merged.sum() == 8
    assert np.array_equal(merged, a | b)


def test_uncompressed_form_is_portable():
    """存的是未压缩 RLE（counts 是 int 列表），这是能省掉 pycocotools 依赖的前提。"""
    m = np.zeros((4, 4), dtype=bool)
    m[1:3, 1:3] = True
    enc = R.encode(m)
    assert isinstance(enc["counts"], list)
    assert all(isinstance(c, int) for c in enc["counts"])


def test_downsample_matches_center_sampling():
    m = np.zeros((20, 24), dtype=bool)
    m[3:12, 2:19] = True
    m[15, 22] = True
    enc = R.encode(m)
    # 长边 24 -> 10，step=3，采样起点为 1，输出 7x8
    out = R.downsample(enc, 10)
    assert out["size"] == [7, 8]
    expect = m[1::3, 1::3]
    assert np.array_equal(R.decode(out), expect)
    # 不需要缩小时原样返回
    assert R.downsample(enc, 64) is enc
    assert R.downsample(enc, 0) is enc


def test_downsample_non_divisible_shape_pads_to_ceil():
    m = np.zeros((7, 11), dtype=bool)
    m[:, -1] = True
    enc = R.encode(m)
    # step=ceil(11/4)=3，out=(ceil(7/3),ceil(11/4))=(3,4)，采样 x=1,4,7,10，
    # y 方向只有 1、4 两行在界内，越界采样点保持空像素（与前端采样网格一致）。
    out = R.downsample(enc, 4)
    assert out["size"] == [3, 4]
    expect = np.zeros((3, 4), dtype=bool)
    sub = m[1::3, 1::3]
    expect[:sub.shape[0], :sub.shape[1]] = sub
    assert np.array_equal(R.decode(out), expect)
