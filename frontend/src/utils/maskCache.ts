import type { Rle } from '../api/types'
import { maskToCanvas, pixelsToCanvas, type MaskCanvas } from './rle'

/**
 * mask 解码结果的共享缓存 + Worker 调度。
 *
 * - 所有画布（工作台、复核分栏、对比页）共用同一个缓存，切回图片/重渲染/
 *   双栏显示不重复扫描 RLE；
 * - LRU 按估算像素内存限制（默认 64MB），避免多张大图 mask 常驻吃满标签页；
 * - Worker 不可用或解码出错时回退同步 decodeMaskPixels/maskToCanvas。
 */

interface WorkerResponse {
  id: number
  kind: 'empty' | 'bitmap' | 'pixels' | 'error'
  bitmap?: ImageBitmap
  buffer?: ArrayBuffer
  x?: number
  y?: number
  width?: number
  height?: number
  message?: string
}

interface PendingRequest {
  resolve: (canvas: MaskCanvas | null) => void
  reject: (err: unknown) => void
}

interface CacheEntry {
  promise: Promise<MaskCanvas | null>
  bytes: number
  settled: boolean
}

const MAX_CACHE_BYTES = 64 * 1024 * 1024
const MAX_CACHE_ENTRIES = 192

const cache = new Map<string, CacheEntry>()
let cacheBytes = 0

let worker: Worker | null = null
let workerFailed = false
let nextRequestId = 1
const pending = new Map<number, PendingRequest>()
const arrayIds = new WeakMap<object, number>()
let nextArrayId = 1

function ensureWorker(): Worker | null {
  if (workerFailed || typeof Worker === 'undefined') return null
  if (worker) return worker
  try {
    const w = new Worker(new URL('./maskWorker.ts', import.meta.url), {
      type: 'module',
    })
    w.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data
      const req = pending.get(msg.id)
      if (!req) {
        // 已取消/过期请求也要释放传回的 ImageBitmap
        if (msg.kind === 'bitmap' && msg.bitmap) msg.bitmap.close()
        return
      }
      pending.delete(msg.id)
      if (msg.kind === 'empty') {
        req.resolve(null)
        return
      }
      if (msg.kind === 'error') {
        req.reject(new Error(msg.message || 'mask 解码失败'))
        return
      }
      try {
        const width = msg.width ?? 0
        const height = msg.height ?? 0
        const x = msg.x ?? 0
        const y = msg.y ?? 0
        if (msg.kind === 'bitmap' && msg.bitmap) {
          const canvas = document.createElement('canvas')
          canvas.width = width
          canvas.height = height
          const ctx = canvas.getContext('2d')
          if (ctx) ctx.drawImage(msg.bitmap, 0, 0)
          msg.bitmap.close()
          req.resolve({ canvas, x, y, width, height })
          return
        }
        if (msg.kind === 'pixels' && msg.buffer) {
          const data = new Uint8ClampedArray(msg.buffer)
          req.resolve(pixelsToCanvas({ x, y, width, height, data }))
          return
        }
        req.reject(new Error('Worker 返回了未知的 mask 数据'))
      } catch (err) {
        req.reject(err)
      }
    }
    w.onerror = () => {
      workerFailed = true
      for (const [, req] of pending) {
        req.reject(new Error('mask Worker 异常'))
      }
      pending.clear()
    }
    worker = w
    return w
  } catch {
    workerFailed = true
    return null
  }
}

function decodeInWorker(
  rle: Rle,
  color: string,
  alpha: number,
): Promise<MaskCanvas | null> {
  const w = ensureWorker()
  if (!w) return Promise.reject(new Error('Worker 不可用'))
  return new Promise((resolve, reject) => {
    const id = nextRequestId++
    pending.set(id, { resolve, reject })
    try {
      w.postMessage({ id, rle, color, alpha })
    } catch (err) {
      pending.delete(id)
      reject(err)
    }
  })
}

function evictIfNeeded(keepKey: string): void {
  while (
    cache.size > MAX_CACHE_ENTRIES ||
    (cacheBytes > MAX_CACHE_BYTES && cache.size > 1)
  ) {
    let removed = false
    for (const [key, entry] of cache) {
      if (!entry.settled || key === keepKey) continue
      cache.delete(key)
      cacheBytes -= entry.bytes
      removed = true
      break
    }
    if (!removed) break
  }
}

/**
 * 取/解码一条 mask。key 必须包含数据版本（图片 id+fingerprint 或局部结果 token）、
 * mask 下标、颜色与透明度，避免换图/重映射后下标撞车。
 */
export function getMaskCanvas(
  key: string,
  rle: Rle | undefined,
  color: string,
  alpha = 0.38,
): Promise<MaskCanvas | null> {
  if (!rle) return Promise.resolve(null)
  const existing = cache.get(key)
  if (existing) {
    // Map 保持插入顺序：删掉再插回去就是「最近使用」
    cache.delete(key)
    cache.set(key, existing)
    return existing.promise
  }

  const promise = decodeInWorker(rle, color, alpha)
    .catch(() => {
      // Worker 解码失败（或环境不支持）时同步兜底
      try {
        const canvas = maskToCanvas(rle, color, alpha)
        return canvas.width > 0 ? canvas : null
      } catch {
        return null
      }
    })
    .then((canvas) => {
      const entry = cache.get(key)
      if (entry) {
        entry.settled = true
        entry.bytes = canvas ? canvas.width * canvas.height * 4 : 0
        cacheBytes += entry.bytes
        evictIfNeeded(key)
      }
      if (canvas && (canvas.width <= 1 || canvas.height <= 1)) {
        // 空 mask 没有必要占内存（1x1 占位 canvas）
        return canvas
      }
      return canvas
    })

  const entry: CacheEntry = { promise, bytes: 0, settled: false }
  cache.set(key, entry)
  evictIfNeeded(key)
  return promise
}

/** 用数组对象身份生成命名空间（换图/新响应的数组会得到新 id）。 */
export function maskArrayNamespace(masks: unknown): string {
  if (typeof masks !== 'object' || masks === null) return 'none'
  let id = arrayIds.get(masks)
  if (id === undefined) {
    id = nextArrayId++
    arrayIds.set(masks, id)
  }
  return `arr:${id}`
}
