import type { Rle } from '../api/types'

/**
 * COCO 未压缩 RLE 的解码与渲染。
 *
 * 后端存的是 `counts` 为整数列表的**未压缩**形式，所以浏览器里不需要任何库
 * 就能解码——这正是当初选未压缩格式的理由之一（详见 backend 的 utils/rle.py）。
 *
 * ⚠️ 坐标约定：COCO RLE 按 **Fortran 序**（先列后行）展平，即扁平下标
 * `i = x * height + y`。而 canvas 的 ImageData 是**行优先**的
 * （`i = y * width + x`）。搞反了 mask 会看起来像被转置——必须在解码时换过来。
 */

export interface DecodedMask {
  width: number
  height: number
  /** 行优先的 0/1 掩码，长度 width*height */
  data: Uint8Array
}

export function decodeRleMask(rle: Rle): DecodedMask {
  const [height, width] = rle.size
  const data = new Uint8Array(width * height)

  let pos = 0
  let value = 0
  for (const run of rle.counts) {
    if (value === 1) {
      const end = Math.min(pos + run, width * height)
      for (let i = pos; i < end; i++) {
        const x = Math.floor(i / height)
        const y = i % height
        data[y * width + x] = 1
      }
    }
    pos += run
    value ^= 1
  }

  return { width, height, data }
}

/** 裁剪后的 mask canvas：绘制到画布的 (x, y)，尺寸为 width×height。 */
export interface MaskCanvas {
  canvas: HTMLCanvasElement
  x: number
  y: number
  width: number
  height: number
}

/** mask 外接框（half-open：x1/y1 不含），无像素时返回 null。 */
function maskBounds(rle: Rle): [number, number, number, number] | null {
  const [height, width] = rle.size
  if (!(width > 0) || !(height > 0)) return null
  const total = width * height
  let pos = 0
  let value = 0
  let minX = width
  let minY = height
  let maxX = -1
  let maxY = -1

  for (const run of rle.counts) {
    const len = Math.max(0, Math.min(run, total - pos))
    if (value === 1 && len > 0) {
      const end = pos + len
      let cur = pos
      // 按列遍历（Fortran 序），只迭代 run 覆盖到的列，不逐像素算除法。
      while (cur < end) {
        const x = Math.floor(cur / height)
        const y0 = cur - x * height
        const y1 = Math.min(end - x * height, height)
        if (x < minX) minX = x
        if (x > maxX) maxX = x
        if (y0 < minY) minY = y0
        if (y1 - 1 > maxY) maxY = y1 - 1
        cur = x * height + y1
      }
    }
    pos += run
    value ^= 1
    if (pos >= total) break
  }

  return maxX >= 0 ? [minX, minY, maxX + 1, maxY + 1] : null
}

/** mask 边缘留 1px，避免浮点缩放时轮廓被裁掉。 */
const MASK_PADDING = 1

/**
 * 把 mask 画到离屏 canvas 上，供 Konva.Image 使用。
 *
 * 只分配 mask **自身外接框** 大小的 canvas，而不是整张图：
 * 1920×1080 图里一条 100×100 的小目标，原来要创建 8MB ImageData、
 * 写入 200 万像素；现在只要 100×100，切图时不会再被几十条 mask 卡住。
 * 返回值带 x/y，Konva 按原图坐标贴回去即可。
 */
export function maskToCanvas(
  rle: Rle,
  color: string,
  alpha = 0.38,
): MaskCanvas {
  const [height, width] = rle.size
  const bounds = maskBounds(rle)
  if (!bounds) {
    const empty = document.createElement('canvas')
    empty.width = 1
    empty.height = 1
    return { canvas: empty, x: 0, y: 0, width: 0, height: 0 }
  }

  const [x0, y0, x1, y1] = [
    Math.max(0, bounds[0] - MASK_PADDING),
    Math.max(0, bounds[1] - MASK_PADDING),
    Math.min(width, bounds[2] + MASK_PADDING),
    Math.min(height, bounds[3] + MASK_PADDING),
  ]
  const cropW = x1 - x0
  const cropH = y1 - y0
  const canvas = document.createElement('canvas')
  canvas.width = cropW
  canvas.height = cropH

  const ctx = canvas.getContext('2d')
  if (!ctx) return { canvas, x: x0, y: y0, width: cropW, height: cropH }

  const rgb = hexToRgb(color)
  const img = ctx.createImageData(cropW, cropH)
  const px = img.data
  const a = Math.round(alpha * 255)
  const total = width * height

  let pos = 0
  let value = 0
  for (const run of rle.counts) {
    const len = Math.max(0, Math.min(run, total - pos))
    if (value === 1 && len > 0) {
      const end = pos + len
      let cur = pos
      // 同样按列遍历；只写外接框内的行，外接框外的像素完全不碰。
      while (cur < end) {
        const x = Math.floor(cur / height)
        const yStart = cur - x * height
        const yEnd = Math.min(end - x * height, height)
        if (x >= x0 && x < x1) {
          const yy0 = Math.max(yStart, y0)
          const yy1 = Math.min(yEnd, y1)
          if (yy0 < yy1) {
            let o = ((yy0 - y0) * cropW + (x - x0)) * 4
            const stride = cropW * 4
            for (let yy = yy0; yy < yy1; yy++) {
              px[o] = rgb[0]
              px[o + 1] = rgb[1]
              px[o + 2] = rgb[2]
              px[o + 3] = a
              o += stride
            }
          }
        }
        cur = x * height + yEnd
      }
    }
    pos += run
    value ^= 1
    if (pos >= total) break
  }

  ctx.putImageData(img, 0, 0)
  return { canvas, x: x0, y: y0, width: cropW, height: cropH }
}

export function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace('#', '')
  const full = h.length === 3 ? h.split('').map((c) => c + c).join('') : h
  const n = Number.parseInt(full, 16)
  if (Number.isNaN(n)) return [136, 136, 136]
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** 点是否在多边形内（射线法）。用于点选时判断点到了哪个标注。 */
export function pointInPolygon(px: number, py: number, poly: number[][]): boolean {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i]
    const [xj, yj] = poly[j]
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi
    if (intersect) inside = !inside
  }
  return inside
}

/** 多边形面积（鞋带公式）。 */
export function polygonArea(poly: number[][]): number {
  let s = 0
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    s += poly[j][0] * poly[i][1] - poly[i][0] * poly[j][1]
  }
  return Math.abs(s) / 2
}
