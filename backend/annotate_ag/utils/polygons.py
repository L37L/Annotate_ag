"""Mask → 多边形 的提取与平滑。

移植自 Sam3-AN-main 的两处实现：
  - services/sam3_service.py: `_smooth_mask` / `_mask_to_polygon` / `_adaptive_simplify`
    / `smooth_polygon`（Chaikin 版）
  - exports/yolo_exporter.py: `_smooth_polygon_via_mask`（渲染回 mask 再提轮廓，平滑效果最好）

同时修掉了参考实现的两个缺陷（方案第十节列的）：
  1. **坐标未裁剪**：多边形可能超出图像边界，导出成归一化坐标就会 >1，
     Ultralytics 会直接报错。这里统一提供 `clip_polygon` / `normalize_polygon`。
  2. **无点数上限**：复杂 mask 能提取出上千个点，训练 dataloader 会明显变慢。
     `decimate_polygon` 把点数压到可配置上限。

平滑级别对应关系（与参考实现保持一致）：
    none   kernel 0   epsilon 0.0020
    low    kernel 3   epsilon 0.0015
    medium kernel 5   epsilon 0.0010
    high   kernel 7   epsilon 0.0008
    ultra  kernel 11  epsilon 0.0005
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "多边形提取需要 opencv。请安装 opencv-python-headless：\n"
        "  pip install opencv-python-headless"
    ) from exc


SMOOTH_LEVELS = ("none", "low", "medium", "high", "ultra")

_MASK_KERNEL = {"none": 0, "low": 3, "medium": 5, "high": 7, "ultra": 11}
_SIMPLIFY_EPS = {"none": 0.0020, "low": 0.0015, "medium": 0.0010, "high": 0.0008, "ultra": 0.0005}
_CHAIKIN_ITER = {"none": 0, "low": 1, "medium": 2, "high": 3, "ultra": 4}

# 归一化坐标的合法区间——导出前必须 clip 到这里
_MIN_POINTS = 3


def smooth_mask(mask: np.ndarray, level: str = "medium") -> np.ndarray:
    """在 mask 级别做形态学平滑，从根上消除轮廓锯齿。

    参考实现里效果最好的做法：闭运算填小孔 -> 开运算去毛刺 ->（kernel>=5 时）
    高斯模糊 + 阈值进一步平滑边缘。
    """
    kernel_size = _MASK_KERNEL.get(level, 5)
    if kernel_size == 0:
        return mask

    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    out = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)

    if kernel_size >= 5:
        blur = kernel_size | 1  # 保证奇数
        out = cv2.GaussianBlur(out, (blur, blur), 0)
        _, out = cv2.threshold(out, 127, 255, cv2.THRESH_BINARY)

    return out


def simplify_polygon(points: np.ndarray, epsilon_factor: float) -> np.ndarray:
    """按周长比例做 Douglas-Peucker 简化。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < _MIN_POINTS:
        return pts
    contour = pts.reshape(-1, 1, 2).astype(np.float32)
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon_factor * perimeter, True)
    return approx.reshape(-1, 2).astype(np.float64)


def chaikin_smooth(points: np.ndarray, iterations: int) -> np.ndarray:
    """Chaikin 角切割平滑：每轮把每条边切成 1/4、3/4 两点，角变圆但不会整体收缩。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    for _ in range(max(0, iterations)):
        if len(pts) < _MIN_POINTS:
            break
        nxt = np.roll(pts, -1, axis=0)
        q = 0.75 * pts + 0.25 * nxt
        r = 0.25 * pts + 0.75 * nxt
        pts = np.empty((len(pts) * 2, 2), dtype=np.float64)
        pts[0::2] = q
        pts[1::2] = r
    return pts


def mask_to_polygon(mask: np.ndarray, level: str = "medium") -> list[list[float]]:
    """二值 mask -> 单个多边形点列表（取面积最大的轮廓）。

    与参考实现一致：先平滑 mask，再用 CHAIN_APPROX_TC89_KCOS 提轮廓（比其他
    近似方法更平滑），最后按周长比例做 DP 简化。
    """
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255

    smoothed = smooth_mask(mask, level)
    contours, _ = cv2.findContours(smoothed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
    if not contours:
        return []

    largest = max(contours, key=cv2.contourArea)
    pts = largest.reshape(-1, 2).astype(np.float64)
    simplified = simplify_polygon(pts, _SIMPLIFY_EPS.get(level, 0.001))
    return simplified.tolist()


def mask_to_polygons_multi(mask: np.ndarray, level: str = "medium",
                           min_area: float = 16.0) -> list[list[list[float]]]:
    """提取 mask 的**全部**外部轮廓（不合并）。

    SAM3 偶尔会给出带孔洞或不连通的 mask。导出时如果只取最大轮廓会丢面积，
    这里把所有面积达标的轮廓都返回，由调用方决定用单多边形还是多段。
    """
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    smoothed = smooth_mask(mask, level)
    contours, _ = cv2.findContours(smoothed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)

    out: list[list[list[float]]] = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area:
            continue
        pts = simplify_polygon(c.reshape(-1, 2), _SIMPLIFY_EPS.get(level, 0.001))
        if len(pts) >= _MIN_POINTS:
            out.append(pts.tolist())
    return out


def smooth_polygon(polygon: list | np.ndarray, level: str = "medium") -> list[list[float]]:
    """对已有多边形做平滑。

    参考实现里效果最好的路径是「渲染回 mask -> 形态学平滑 -> 重新提轮廓」，
    而不是直接对顶点做几何平滑——前者能真正消掉锯齿。这里沿用该做法。
    """
    pts = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(pts) < _MIN_POINTS:
        return pts.tolist()

    kernel_size = _MASK_KERNEL.get(level, 5)
    if kernel_size == 0:
        return simplify_polygon(pts, _SIMPLIFY_EPS.get(level, 0.001)).tolist()

    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    margin = kernel_size * 2 + 10
    x0 = max(0, int(x_min) - margin)
    y0 = max(0, int(y_min) - margin)
    x1 = int(x_max) + margin
    y1 = int(y_max) + margin

    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return pts.tolist()

    patch = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(patch, [(pts - [x0, y0]).astype(np.int32)], 255)
    patch = smooth_mask(patch, level)

    contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
    if not contours:
        return pts.tolist()

    largest = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    largest += np.array([x0, y0])

    # 可选：Chaikin 进一步圆化（与参考实现的 smooth_polygon 行为对齐）
    iters = _CHAIKIN_ITER.get(level, 2)
    if iters:
        largest = chaikin_smooth(largest, iters)

    return simplify_polygon(largest, _SIMPLIFY_EPS.get(level, 0.001)).tolist()


# --------------------------------------------------------------------------- #
# 几何工具
# --------------------------------------------------------------------------- #

def polygon_area(points: list | np.ndarray) -> float:
    """鞋带公式算面积（无符号）。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < _MIN_POINTS:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def polygon_bbox(points: list | np.ndarray) -> tuple[float, float, float, float]:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return (float(x0), float(y0), float(x1), float(y1))


def clip_polygon(points: list | np.ndarray, width: int, height: int) -> np.ndarray:
    """把多边形顶点裁进图像范围。

    参考实现缺这一步：mask 轮廓有时会落在边界外一两个像素，归一化后变成
    1.0003 这样的值，导出后 Ultralytics 会直接抛错。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    pts = pts.copy()
    pts[:, 0] = np.clip(pts[:, 0], 0.0, max(0.0, width - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, max(0.0, height - 1))
    return pts


def decimate_polygon(points: list | np.ndarray, max_points: int = 200) -> np.ndarray:
    """把点数压到上限内。超限时用 DP 简化逐步加大 epsilon。

    YOLO-segment 的多边形行过长会让训练 dataloader 明显变慢；
    200 点是精度与体积的常用折衷。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) <= max_points:
        return pts

    eps = 0.001
    for _ in range(24):
        eps *= 1.5
        reduced = simplify_polygon(pts, eps)
        if len(reduced) <= max_points:
            return reduced
    # 兜底：均匀采样（保序）
    idx = np.linspace(0, len(pts) - 1, max_points).round().astype(int)
    return pts[np.unique(idx)]


def normalize_polygon(points: list | np.ndarray, width: int, height: int,
                      max_points: int = 200, min_area_px: float = 4.0
                      ) -> list[list[float]] | None:
    """裁剪 + 抽稀 + 归一化到 [0,1]，返回可直接写进 YOLO-segment 的坐标。

    退化多边形（点数 <3 或面积过小）返回 None，调用方应丢弃该条标注——
    YOLO-segment 要求每行至少 3 个点。
    """
    if width <= 0 or height <= 0:
        return None
    pts = clip_polygon(points, width, height)
    if len(pts) < _MIN_POINTS:
        return None
    if polygon_area(pts) < min_area_px:
        return None

    pts = decimate_polygon(pts, max_points)
    if len(pts) < _MIN_POINTS:
        return None

    norm = np.empty_like(pts)
    norm[:, 0] = np.clip(pts[:, 0] / width, 0.0, 1.0)
    norm[:, 1] = np.clip(pts[:, 1] / height, 0.0, 1.0)
    # 归一化后再 clip 一次，避免浮点误差把值推到 1.0 之外
    return np.clip(norm, 0.0, 1.0).round(6).tolist()


def polygon_to_mask(points: list | np.ndarray, height: int, width: int) -> np.ndarray:
    """多边形 -> 布尔 mask（COCO 多边形光栅化的等价实现）。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(pts) >= _MIN_POINTS:
        cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
    return mask.astype(bool)
