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
 *
 * 纯解码函数（decodeMaskPixels）不依赖 DOM，可同时在主线程兜底和 Web Worker
 * 中使用；maskToCanvas 供不支持 Worker/OffscreenCanvas 的环境同步兜底。
 */

/** 裁剪后的 mask canvas：绘制到画布的 (x, y)，尺寸为 width×height。 */
export interface MaskCanvas {
  canvas: HTMLCanvasElement
  x: number
  y: number
  width: number
  height: number
}

/** 裁剪后的 RGBA 像素块，可直接 putImageData 或转成 ImageBitmap。 */
export interface MaskPixels {
  x: number
  y: number
  width: number
  height: number
  data: Uint8ClampedArray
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
 * 解码 RLE 并只生成 mask 外接框内的 RGBA 像素。
 *
 * 1920×1080 图里一条 100×100 的小目标只分配 100×100 的像素，而不是整张图。
 * 返回 null 表示 mask 为空或尺寸非法。不触碰 DOM，可在 Worker 中执行。
 */
export function decodeMaskPixels(
  rle: Rle,
  color: string,
  alpha = 0.38,
): MaskPixels | null {
  const [height, width] = rle.size
  if (!(width > 0) || !(height > 0)) return null
  const bounds = maskBounds(rle)
  if (!bounds) return null

  const [x0, y0, x1, y1] = [
    Math.max(0, bounds[0] - MASK_PADDING),
    Math.max(0, bounds[1] - MASK_PADDING),
    Math.min(width, bounds[2] + MASK_PADDING),
    Math.min(height, bounds[3] + MASK_PADDING),
  ]
  const cropW = x1 - x0
  const cropH = y1 - y0
  const px = new Uint8ClampedArray(cropW * cropH * 4)
  const rgb = hexToRgb(color)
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

  return { x: x0, y: y0, width: cropW, height: cropH, data: px }
}

/** 把像素块画到离屏 canvas 上（主线程用，像素来自 Worker 或同步解码）。 */
export function pixelsToCanvas(px: MaskPixels): MaskCanvas {
  const canvas = document.createElement('canvas')
  canvas.width = px.width
  canvas.height = px.height
  const ctx = canvas.getContext('2d')
  if (ctx) {
    const img = ctx.createImageData(px.width, px.height)
    img.data.set(px.data)
    ctx.putImageData(img, 0, 0)
  }
  return { canvas, x: px.x, y: px.y, width: px.width, height: px.height }
}

/**
 * 播放叠层用的降采样 mask 解码：按步长采样中心像素，只生成低分辨率网格。
 *
 * 后段视频可能有大面积噪点 mask（例如 1280×720 内数千段 RLE），播放中每帧
 * 全分辨率解码会阻塞主线程几十毫秒；这里按最长边限制网格尺寸并把输出裁剪到
 * 有像素的外接框，保持逐帧叠加的同时显著降低 CPU 与内存开销。
 */
export function decodeMaskPixelsScaled(
  rle: Rle,
  color: string,
  alpha = 0.38,
  maxSide = 320,
): (MaskPixels & { gridWidth: number; gridHeight: number }) | null {
  const [height, width] = rle.size
  if (!(width > 0) || !(height > 0)) return null
  const step = Math.max(1, Math.ceil(Math.max(width, height) / Math.max(1, maxSide)))
  const outW = Math.ceil(width / step)
  const outH = Math.ceil(height / step)
  const ox = Math.min(step >> 1, width - 1)
  const oy = Math.min(step >> 1, height - 1)
  const px = new Uint8ClampedArray(outW * outH * 4)
  const rgb = hexToRgb(color)
  const a = Math.round(alpha * 255)
  const total = width * height
  const stride = outW * 4
  let pos = 0
  let value = 0
  let touched = false
  let minSx = outW
  let maxSx = -1
  let minSy = outH
  let maxSy = -1

  for (const run of rle.counts) {
    if (pos >= total) break
    const len = Math.max(0, Math.min(run, total - pos))
    if (value === 1 && len > 0) {
      const end = pos + len
      let cur = pos
      while (cur < end) {
        const x = Math.floor(cur / height)
        const segY0 = cur - x * height
        const segY1 = Math.min(end - x * height, height)
        if (x % step === ox) {
          const sx = (x - ox) / step
          let k0 = Math.ceil((segY0 - oy) / step)
          let k1 = Math.floor((segY1 - 1 - oy) / step)
          if (k0 < 0) k0 = 0
          if (k1 >= outH) k1 = outH - 1
          if (k1 >= k0) {
            touched = true
            if (sx < minSx) minSx = sx
            if (sx > maxSx) maxSx = sx
            if (k0 < minSy) minSy = k0
            if (k1 > maxSy) maxSy = k1
            let o = k0 * stride + sx * 4
            for (let k = k0; k <= k1; k++) {
              px[o] = rgb[0]
              px[o + 1] = rgb[1]
              px[o + 2] = rgb[2]
              px[o + 3] = a
              o += stride
            }
          }
        }
        cur = x * height + segY1
      }
    }
    pos += len
    value ^= 1
  }

  if (!touched || maxSx < minSx || maxSy < minSy) return null
  const cropW = maxSx - minSx + 1
  const cropH = maxSy - minSy + 1
  let data = px
  if (cropW !== outW || cropH !== outH || minSx !== 0 || minSy !== 0) {
    data = new Uint8ClampedArray(cropW * cropH * 4)
    for (let yy = 0; yy < cropH; yy++) {
      const start = ((minSy + yy) * outW + minSx) * 4
      data.set(px.subarray(start, start + cropW * 4), yy * cropW * 4)
    }
  }
  return {
    x: minSx,
    y: minSy,
    width: cropW,
    height: cropH,
    data,
    gridWidth: outW,
    gridHeight: outH,
  }
}

/**
 * 同步解码并画到离屏 canvas（不支持 Worker 时的兜底；也已保留给单元/小结果）。
 */
export function maskToCanvas(
  rle: Rle,
  color: string,
  alpha = 0.38,
): MaskCanvas {
  const px = decodeMaskPixels(rle, color, alpha)
  if (!px) {
    const empty = document.createElement('canvas')
    empty.width = 1
    empty.height = 1
    return { canvas: empty, x: 0, y: 0, width: 0, height: 0 }
  }
  return pixelsToCanvas(px)
}

function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace('#', '')
  const full = h.length === 3 ? h.split('').map((c) => c + c).join('') : h
  const n = Number.parseInt(full, 16)
  if (Number.isNaN(n)) return [136, 136, 136]
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** 多边形面积（鞋带公式）。 */
export function polygonArea(poly: number[][]): number {
  let s = 0
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    s += poly[j][0] * poly[i][1] - poly[i][0] * poly[j][1]
  }
  return Math.abs(s) / 2
}
