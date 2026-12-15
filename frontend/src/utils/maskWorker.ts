import type { Rle } from '../api/types'
import { decodeMaskPixels } from './rle'

/**
 * mask 解码 Worker：把 RLE 扫描与像素生成从 React 主线程移走。
 *
 * 优先在 Worker 里用 OffscreenCanvas 生成 ImageBitmap 后零拷贝传回；
 * 浏览器不支持 OffscreenCanvas 时退回传 RGBA buffer，由主线程 putImageData。
 */

interface DecodeRequest {
  id: number
  rle: Rle
  color: string
  alpha: number
}

type DecodeResponse =
  | { id: number; kind: 'empty' }
  | {
      id: number
      kind: 'bitmap'
      bitmap: ImageBitmap
      x: number
      y: number
      width: number
      height: number
    }
  | {
      id: number
      kind: 'pixels'
      buffer: ArrayBuffer
      x: number
      y: number
      width: number
      height: number
    }
  | { id: number; kind: 'error'; message: string }

const scope = self as unknown as {
  onmessage: ((ev: MessageEvent<DecodeRequest>) => void) | null
  postMessage: (message: DecodeResponse, transfer?: Transferable[]) => void
}

scope.onmessage = (ev: MessageEvent<DecodeRequest>) => {
  const { id, rle, color, alpha } = ev.data
  try {
    const px = decodeMaskPixels(rle, color, alpha)
    if (!px) {
      scope.postMessage({ id, kind: 'empty' })
      return
    }
    if (typeof OffscreenCanvas !== 'undefined') {
      try {
        const canvas = new OffscreenCanvas(px.width, px.height)
        const ctx = canvas.getContext('2d')
        if (ctx) {
          const img = ctx.createImageData(px.width, px.height)
          img.data.set(px.data)
          ctx.putImageData(img, 0, 0)
          const bitmap = canvas.transferToImageBitmap()
          scope.postMessage(
            {
              id,
              kind: 'bitmap',
              bitmap,
              x: px.x,
              y: px.y,
              width: px.width,
              height: px.height,
            },
            [bitmap],
          )
          return
        }
      } catch {
        /* OffscreenCanvas 不可用/失败：走 buffer 传回 */
      }
    }
    const buffer = px.data.buffer as ArrayBuffer
    scope.postMessage(
      {
        id,
        kind: 'pixels',
        buffer,
        x: px.x,
        y: px.y,
        width: px.width,
        height: px.height,
      },
      [buffer],
    )
  } catch (err) {
    scope.postMessage({
      id,
      kind: 'error',
      message: err instanceof Error ? err.message : String(err),
    })
  }
}
