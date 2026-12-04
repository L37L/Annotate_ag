/** 画布视口计算：AnnotationCanvas 与 CompareCanvas 共用同一套滚轮/缩放语义。 */

export interface Point {
  x: number
  y: number
}

export interface Viewport {
  scale: number
  x: number
  y: number
}

export const MIN_SCALE = 0.05
export const MAX_SCALE = 20
export const FIT_PADDING = 12
export const FIT_MAX_SCALE = 4

/** x-AnyLabeling / LabelMe 习惯：只有 Ctrl（macOS 上 Cmd）按下时滚轮才缩放。 */
export function isZoomWheel(evt: WheelEvent): boolean {
  return evt.ctrlKey || evt.metaKey
}

/** 滚轮缩放步长；向上滚放大，向下滚缩小。 */
export function nextZoomScale(oldScale: number, deltaY: number): number {
  const factor = deltaY > 0 ? 0.9 : 1.1
  return Math.max(MIN_SCALE, Math.min(MAX_SCALE, oldScale * factor))
}

/**
 * 普通滚轮平移量。
 *
 * - 纵向滚轮：上下移动；
 * - Shift + 纵向滚轮：左右移动；
 * - 触控板横向 deltaX：左右移动；
 * - deltaMode 归一化成像素（行/页模式在部分鼠标上会给出 1~3 的小值）。
 */
export function wheelPanDelta(evt: WheelEvent): Point {
  const unit = evt.deltaMode === 1 ? 16 : evt.deltaMode === 2 ? 100 : 1
  let dx = evt.deltaX * unit
  let dy = evt.deltaY * unit
  if (evt.shiftKey && Math.abs(dx) < Math.abs(dy)) {
    dx = dy
    dy = 0
  }
  return { x: -dx, y: -dy }
}

/** 以指针为锚点缩放，返回新的画布平移量。 */
export function zoomAtPoint(
  pointer: Point,
  oldScale: number,
  newScale: number,
  pos: Point,
): Point {
  const imageX = (pointer.x - pos.x) / oldScale
  const imageY = (pointer.y - pos.y) / oldScale
  return {
    x: pointer.x - imageX * newScale,
    y: pointer.y - imageY * newScale,
  }
}

/**
 * 适应窗口。留 `padding` 边距；小图允许放大到 `maxScale`，不再硬封 1:1，
 * 这样复核页的小图也能利用整块画布。
 */
export function fitView(
  containerWidth: number,
  containerHeight: number,
  imageWidth: number,
  imageHeight: number,
  padding = FIT_PADDING,
  maxScale = FIT_MAX_SCALE,
): Viewport | null {
  if (containerWidth <= 0 || containerHeight <= 0 || imageWidth <= 0 || imageHeight <= 0) {
    return null
  }
  const scale = Math.min(
    (containerWidth - padding * 2) / imageWidth,
    (containerHeight - padding * 2) / imageHeight,
    maxScale,
  )
  if (!Number.isFinite(scale) || scale <= 0) return null
  return {
    scale,
    x: (containerWidth - imageWidth * scale) / 2,
    y: (containerHeight - imageHeight * scale) / 2,
  }
}
