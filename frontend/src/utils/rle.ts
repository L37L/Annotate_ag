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

/**
 * 把 mask 画到离屏 canvas 上，供 Konva.Image 使用。
 *
 * 直接在 Konva 里画几万个矩形是不现实的；先合成到一张 canvas 再作为图像绘制，
 * 是这类标注工具的常规做法，缩放平移都靠 Konva 处理。
 */
export function maskToCanvas(
  rle: Rle,
  color: string,
  alpha = 0.38,
): HTMLCanvasElement {
  const { width, height, data } = decodeRleMask(rle)
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height

  const ctx = canvas.getContext('2d')
  if (!ctx) return canvas

  const rgb = hexToRgb(color)
  const img = ctx.createImageData(width, height)
  const px = img.data

  for (let i = 0; i < data.length; i++) {
    if (data[i] === 1) {
      const o = i * 4
      px[o] = rgb[0]
      px[o + 1] = rgb[1]
      px[o + 2] = rgb[2]
      px[o + 3] = Math.round(alpha * 255)
    }
  }
  ctx.putImageData(img, 0, 0)
  return canvas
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
