/**
 * 图片解码缓存。
 *
 * 换图时的卡顿主要来自两件事：
 *   1. 浏览器要重新下载（缓存命中时也还要从 HTTP cache 取）；
 *   2. `<img>` 解码一张 2K 图要几十到上百毫秒，期间画布是空的。
 *
 * 这里用一个很小的 LRU 保存**已解码完成**的 HTMLImageElement。再次切回
 * 前几张图时可以直接交给 Konva 绘制，不再走下载 + 解码。
 *
 * 容量刻意很小（默认 6 张）：一张 4K 图的 RGBA 位图约 33MB，缓存太多
 * 会把浏览器标签页的内存吃掉，反而更卡。
 */

const MAX_CACHED = 6

// 原图 2~10MB：悬停预取必须限流，否则快速划过图库会同时拖几十张原图，
// 在 SSH 隧道/公网下把带宽占满，真正点开的图反而排在后面。
const MAX_PREFETCH = 2

const cache = new Map<string, HTMLImageElement>()
const pending = new Map<string, Promise<HTMLImageElement>>()
const prefetchQueue: string[] = []
const queued = new Set<string>()
let activePrefetches = 0

function touch(src: string, img: HTMLImageElement): void {
  // Map 保持插入顺序：删掉再插回去就是「最近使用」
  cache.delete(src)
  cache.set(src, img)
  while (cache.size > MAX_CACHED) {
    const oldest = cache.keys().next().value
    if (oldest === undefined) break
    cache.delete(oldest)
  }
}

/** 只读查询（不改变 LRU 顺序），供 render 阶段使用。 */
export function peekCachedImage(src: string): HTMLImageElement | null {
  return cache.get(src) ?? null
}

/** 已解码完成的图片；没有则返回 null。 */
export function getCachedImage(src: string): HTMLImageElement | null {
  const img = cache.get(src)
  if (!img) return null
  touch(src, img)
  return img
}

/**
 * 加载并解码一张图。同一个 src 的并发请求会复用同一个 Promise。
 *
 * 用 `decode()` 而不是只等 `onload`：`onload` 触发时位图可能还没解码完，
 * 直接交给 canvas 绘制会在首帧出现空白。
 */
export function loadImage(src: string): Promise<HTMLImageElement> {
  const cached = cache.get(src)
  if (cached) {
    touch(src, cached)
    return Promise.resolve(cached)
  }
  const inflight = pending.get(src)
  if (inflight) return inflight

  const task = new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new window.Image()
    el.decoding = 'async'
    el.onload = () => {
      if (typeof el.decode === 'function') {
        el.decode().then(() => resolve(el)).catch(() => resolve(el))
      } else {
        resolve(el)
      }
    }
    el.onerror = () => reject(new Error(`图片加载失败: ${src}`))
    el.src = src
  })
    .then((el) => {
      touch(src, el)
      return el
    })
    .finally(() => {
      pending.delete(src)
    })

  pending.set(src, task)
  // 调用方可能不处理拒绝；这里挂一个空 catch，避免 unhandledrejection 噪音。
  // 真正需要错误的地方 await 时仍会拿到 rejected promise。
  task.catch(() => undefined)
  return task
}

type NetworkInformationLike = {
  saveData?: boolean
  effectiveType?: string
}

function isSlowConnection(): boolean {
  const nav = navigator as Navigator & { connection?: NetworkInformationLike }
  const conn = nav.connection
  if (!conn) return false
  if (conn.saveData) return true
  return ['slow-2g', '2g', '3g'].includes(String(conn.effectiveType ?? ''))
}

function pumpPrefetch(): void {
  // 标签页在后台时不做预取；回到前台后用户再次悬停会重新入队。
  if (typeof document !== 'undefined' && document.hidden) {
    prefetchQueue.length = 0
    queued.clear()
    return
  }
  while (activePrefetches < MAX_PREFETCH && prefetchQueue.length > 0) {
    const src = prefetchQueue.shift()
    if (src === undefined) break
    queued.delete(src)
    if (cache.has(src) || pending.has(src)) continue
    activePrefetches += 1
    void loadImage(src)
      .catch(() => undefined)
      .finally(() => {
        activePrefetches -= 1
        pumpPrefetch()
      })
  }
}

/** 后台预取（不等待、不抛错）。并发最多 2 张，慢网络直接跳过。 */
export function prefetchImage(src: string | null | undefined): void {
  if (!src || cache.has(src) || pending.has(src) || queued.has(src)) return
  if (isSlowConnection()) return
  if (typeof document !== 'undefined' && document.hidden) return
  queued.add(src)
  prefetchQueue.push(src)
  pumpPrefetch()
}

/** 取消还没开始的预取（已经发出的请求无法中断，由并发上限兜底）。 */
export function cancelPrefetch(src: string | null | undefined): void {
  if (!src || !queued.has(src)) return
  const idx = prefetchQueue.indexOf(src)
  if (idx >= 0) prefetchQueue.splice(idx, 1)
  queued.delete(src)
}

type IdleWindow = Window & {
  requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number
  cancelIdleCallback?: (id: number) => void
}

/**
 * 在当前渲染空闲时预取一组图片（没有 requestIdleCallback 时短延时回退）。
 * 返回取消函数：快速切图/翻页时取消尚未触发的预取，避免把旧邻居排进队列。
 */
export function prefetchImagesOnIdle(
  srcs: (string | null | undefined)[],
  timeout = 400,
): () => void {
  if (typeof window === 'undefined') return () => undefined
  if (typeof document !== 'undefined' && document.hidden) return () => undefined
  let cancelled = false
  const run = () => {
    if (cancelled) return
    for (const src of srcs) prefetchImage(src)
  }
  const w = window as IdleWindow
  if (typeof w.requestIdleCallback === 'function') {
    const id = w.requestIdleCallback(run, { timeout })
    return () => {
      cancelled = true
      w.cancelIdleCallback?.(id)
    }
  }
  const id = window.setTimeout(run, 120)
  return () => {
    cancelled = true
    window.clearTimeout(id)
  }
}

