import { useVirtualizer } from '@tanstack/react-virtual'
import { useEffect, useRef, useState } from 'react'

import { api } from '../api/client'
import type { ImageRow } from '../api/types'
import { statusMeta } from '../utils/format'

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

  const columns = Math.max(1, Math.floor((width + GAP) / (CELL_W + GAP)))
  const rowCount = Math.ceil(images.length / columns)

  const virtualizer = useVirtualizer({
    count: rowCount,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => CELL_H + GAP,
    overscan: 4,
  })

  const items = virtualizer.getVirtualItems()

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
                  gridTemplateColumns: `repeat(${columns}, ${CELL_W}px)`,
                  gap: GAP,
                }}
              >
                {rowImages.map((img) => {
                  const meta = statusMeta(img.status)
                  const active = img.id === currentId
                  return (
                    <button
                      type="button"
                      key={img.id}
                      className={`grid-cell${active ? ' active' : ''}`}
                      onClick={() => onPick(img.id)}
                      title={img.rel_path}
                    >
                      <div className="grid-thumb">
                        <img
                          src={api.thumbnailUrl(img.id)}
                          alt={img.rel_path}
                          loading="lazy"
                          decoding="async"
                        />
                        {img.review_score > 0.4 && (
                          <span className="badge-review" title={`复核分 ${img.review_score.toFixed(2)}`}>
                            复核
                          </span>
                        )}
                      </div>
                      <div className="grid-caption">
                        <span className="dot" style={{ background: meta.color }} />
                        <span className="name">{baseName(img.rel_path)}</span>
                        <span className="count">{img.annotation_count ?? 0}</span>
                      </div>
                    </button>
                  )
                })}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

function baseName(p: string): string {
  const i = p.lastIndexOf('/')
  return i >= 0 ? p.slice(i + 1) : p
}
