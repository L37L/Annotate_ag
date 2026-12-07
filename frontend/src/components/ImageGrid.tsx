import { useVirtualizer } from '@tanstack/react-virtual'
import { useEffect, useRef, useState } from 'react'

import { api } from '../api/client'
import type { ImageRow } from '../api/types'
import { statusMeta } from '../utils/format'
import { cancelPrefetch as cancelImagePrefetch, prefetchImage } from '../utils/imageCache'

const CELL_W = 164
const CELL_H = 150
const GAP = 8

export interface ImageGridProps {
  images: ImageRow[]
  currentId: number | null
  onPick: (id: number) => void
  /** 触底加载下一页 */
  onLoadMore?: () => void
  hasMore?: boolean
}

/**
 * 图片网格。
 *
 * 用**行虚拟化**而不是逐个格子虚拟化：几万张图时只渲染视口内的十几行，
 * 每行内部的格子是普通 DOM。缩略图由后端预生成（256px WebP）并带缓存头，
 * 所以滚动时不会反复请求。
 */
export default function ImageGrid({
  images,
  currentId,
  onPick,
  onLoadMore,
  hasMore = false,
}: ImageGridProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const [width, setWidth] = useState(320)

  useEffect(() => {
    const el = scrollRef.current
    if (!el) return
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) setWidth(e.contentRect.width)
    })
    ro.observe(el)
    setWidth(el.clientWidth)
    return () => ro.disconnect()
  }, [])

  // 左栏可以拖到 140px：此时固定 164px 的格子会横向溢出。
  // 让格子宽度跟着可用宽度收缩（下限 72px），窄栏也能正常显示。
  const cellW = Math.min(CELL_W, Math.max(72, width - GAP))
  const columns = Math.max(1, Math.floor((width + GAP) / (cellW + GAP)))
  const rowCount = Math.ceil(images.length / columns)

  const virtualizer = useVirtualizer({
    count: rowCount,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => CELL_H + GAP,
    overscan: 4,
  })

  const items = virtualizer.getVirtualItems()

  // 中央显示的图片如果滚动出了视口，图库要自动跟过去，否则用户看不到
  // 「当前是哪一张」的高亮框。列数/加载页变化时也重新定位一次。
  const lastActiveRef = useRef<{ id: number; columns: number } | null>(null)
  useEffect(() => {
    if (currentId == null) {
      lastActiveRef.current = null
      return
    }
    const last = lastActiveRef.current
    // 只在切换图片（或列数变化）时定位；翻页加载更多不能把正在浏览的
    // 用户强行拽回当前图片。
    if (last?.id === currentId && last.columns === columns) return
    const index = images.findIndex((img) => img.id === currentId)
    if (index < 0) return
    lastActiveRef.current = { id: currentId, columns }
    virtualizer.scrollToIndex(Math.floor(index / columns), { align: 'auto' })
  }, [columns, currentId, images, virtualizer])

  // 滚到底部时请求下一页
  useEffect(() => {
    const last = items[items.length - 1]
    if (!last || !hasMore || !onLoadMore) return
    if (last.index >= rowCount - 2) onLoadMore()
  }, [items, rowCount, hasMore, onLoadMore])

  return (
    <div className="image-grid" ref={scrollRef}>
      {images.length === 0 ? (
        <div className="empty-hint">还没有图片。先在项目设置里索引一个文件夹。</div>
      ) : (
        <div style={{ height: virtualizer.getTotalSize(), position: 'relative' }}>
          {items.map((row) => {
            const start = row.index * columns
            const rowImages = images.slice(start, start + columns)
            return (
              <div
                key={row.key}
                className="grid-row"
                style={{
                  position: 'absolute',
                  top: row.start,
                  left: 0,
                  right: 0,
                  height: CELL_H,
                  display: 'grid',
                  gridTemplateColumns: `repeat(${columns}, ${cellW}px)`,
                  gap: GAP,
                }}
              >
                {rowImages.map((img) => (
                  <GridCell
                    key={img.id}
                    image={img}
                    active={img.id === currentId}
                    onPick={onPick}
                  />
                ))}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

/**
 * 单个网格单元。
 *
 * 缩略图是懒加载的；在它到达之前先显示骨架，避免出现「文件名/状态标签
 * 先出现、缩略图后出现」的突兀感。加载失败也停止骨架动画，避免一直闪。
 */
function GridCell({
  image,
  active,
  onPick,
}: {
  image: ImageRow
  active: boolean
  onPick: (id: number) => void
}) {
  const [loaded, setLoaded] = useState(false)
  const meta = statusMeta(image.status)
  // 悬停 400ms 后再预取原图：用户点开前图片已经在下载/解码，
  // 快速划过整屏时又不会把带宽和 LRU 缓存冲掉（原图 2~10MB，隧道下很贵）。
  const prefetchTimer = useRef<number | null>(null)
  const prefetchUrl = api.imageFileUrl(image.id)
  const cancelPrefetch = () => {
    if (prefetchTimer.current != null) {
      window.clearTimeout(prefetchTimer.current)
      prefetchTimer.current = null
    }
    // 还没开始的排队请求也撤掉；已经在下载的由全局并发上限兜底。
    cancelImagePrefetch(prefetchUrl)
  }
  useEffect(() => cancelPrefetch, [prefetchUrl])

  return (
    <button
      type="button"
      className={`grid-cell${active ? ' active' : ''}`}
      onClick={() => onPick(image.id)}
      onPointerEnter={() => {
        cancelPrefetch()
        prefetchTimer.current = window.setTimeout(() => {
          prefetchTimer.current = null
          prefetchImage(prefetchUrl)
        }, 400)
      }}
      onPointerLeave={cancelPrefetch}
      title={image.rel_path}
      aria-current={active ? 'true' : undefined}
    >
      <div className={`grid-thumb${loaded ? ' loaded' : ''}`}>
        {!loaded && <div className="thumb-skeleton" />}
        <img
          src={api.thumbnailUrl(image.id)}
          alt={image.rel_path}
          loading="lazy"
          decoding="async"
          onLoad={() => setLoaded(true)}
          onError={() => setLoaded(true)}
        />
        {active && (
          <span className="badge-current" aria-hidden="true">
            当前
          </span>
        )}
        {image.review_score > 0.4 && (
          <span className="badge-review" title={`复核分 ${image.review_score.toFixed(2)}`}>
            复核
          </span>
        )}
      </div>
      <div className="grid-caption">
        <span className="dot" style={{ background: meta.color }} />
        <span className="name">{baseName(image.rel_path)}</span>
        <span className="count">{image.annotation_count ?? 0}</span>
      </div>
    </button>
  )
}

function baseName(p: string): string {
  const i = p.lastIndexOf('/')
  return i >= 0 ? p.slice(i + 1) : p
}
