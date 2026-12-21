import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type SyntheticEvent,
} from 'react'

import {
  MAX_SCALE,
  MIN_SCALE,
  fitView,
  isZoomWheel,
  nextZoomScale,
  wheelPanDelta,
  zoomAtPoint,
} from './Canvas/viewport'

interface Size {
  width: number
  height: number
}

/**
 * 在中央图片区就地查看探测拼图。
 *
 * 交互与普通画布保持一致（x-AnyLabeling 习惯）：Ctrl/Cmd+滚轮缩放，
 * 普通滚轮上下移动，Shift+滚轮左右移动，拖动平移，F 适应窗口。
 * 拼图通常很宽，原来只能「适应窗口/原始大小」二选一，文字和框都看不清。
 */
export default function SheetViewer({
  url,
  onClose,
  closeLabel = '关闭 (Esc)',
}: {
  url: string
  onClose: () => void
  closeLabel?: string
}) {
  const bodyRef = useRef<HTMLDivElement | null>(null)
  const naturalRef = useRef<Size | null>(null)
  const scaleRef = useRef(1)
  const posRef = useRef({ x: 0, y: 0 })
  const dragRef = useRef<{ x: number; y: number; posX: number; posY: number } | null>(null)
  const userMovedRef = useRef(false)

  const [natural, setNatural] = useState<Size | null>(null)
  const [scale, setScale] = useState(1)
  const [pos, setPos] = useState({ x: 0, y: 0 })
  const [dragging, setDragging] = useState(false)

  const applyView = useCallback((nextScale: number, nextPos: { x: number; y: number }) => {
    scaleRef.current = nextScale
    posRef.current = nextPos
    setScale(nextScale)
    setPos(nextPos)
  }, [])

  const fitWith = useCallback(
    (size: Size) => {
      const el = bodyRef.current
      if (!el) return
      const view = fitView(el.clientWidth, el.clientHeight, size.width, size.height)
      if (!view) return
      userMovedRef.current = false
      applyView(view.scale, { x: view.x, y: view.y })
    },
    [applyView],
  )

  const fit = useCallback(() => {
    const size = naturalRef.current
    if (size) fitWith(size)
  }, [fitWith])

  useEffect(() => {
    const el = bodyRef.current
    if (!el) return
    const observer = new ResizeObserver(() => {
      if (!userMovedRef.current && naturalRef.current) fitWith(naturalRef.current)
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [fitWith])

  useEffect(() => {
    const el = bodyRef.current
    if (!el) return
    const onWheel = (evt: WheelEvent) => {
      evt.preventDefault()
      if (isZoomWheel(evt)) {
        const rect = el.getBoundingClientRect()
        const pointer = { x: evt.clientX - rect.left, y: evt.clientY - rect.top }
        const next = nextZoomScale(scaleRef.current, evt.deltaY)
        if (next === scaleRef.current) return
        const nextPos = zoomAtPoint(pointer, scaleRef.current, next, posRef.current)
        userMovedRef.current = true
        applyView(next, nextPos)
        return
      }
      const delta = wheelPanDelta(evt)
      if (delta.x || delta.y) {
        userMovedRef.current = true
        applyView(scaleRef.current, {
          x: posRef.current.x + delta.x,
          y: posRef.current.y + delta.y,
        })
      }
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [applyView])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        onClose()
      } else if (e.key === 'f' || e.key === 'F') {
        e.preventDefault()
        fit()
      } else if (e.key === '0') {
        e.preventDefault()
        resetActualSize()
      } else if (e.key === '+' || e.key === '=') {
        e.preventDefault()
        zoomBy(1.25)
      } else if (e.key === '-' || e.key === '_') {
        e.preventDefault()
        zoomBy(0.8)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const zoomBy = (factor: number) => {
    const el = bodyRef.current
    if (!el) return
    const next = Math.max(MIN_SCALE, Math.min(MAX_SCALE, scaleRef.current * factor))
    if (next === scaleRef.current) return
    const center = { x: el.clientWidth / 2, y: el.clientHeight / 2 }
    const nextPos = zoomAtPoint(center, scaleRef.current, next, posRef.current)
    userMovedRef.current = true
    applyView(next, nextPos)
  }

  const resetActualSize = () => {
    const el = bodyRef.current
    const size = naturalRef.current
    if (!el || !size) return
    userMovedRef.current = true
    applyView(1, {
      x: (el.clientWidth - size.width) / 2,
      y: (el.clientHeight - size.height) / 2,
    })
  }

  const onImageLoad = (e: SyntheticEvent<HTMLImageElement>) => {
    const img = e.currentTarget
    const size = { width: img.naturalWidth, height: img.naturalHeight }
    naturalRef.current = size
    setNatural(size)
    fitWith(size)
  }

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.button !== 1) return
    e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    dragRef.current = {
      x: e.clientX,
      y: e.clientY,
      posX: posRef.current.x,
      posY: posRef.current.y,
    }
    setDragging(true)
  }

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current
    if (!drag) return
    const next = {
      x: drag.posX + (e.clientX - drag.x),
      y: drag.posY + (e.clientY - drag.y),
    }
    userMovedRef.current = true
    applyView(scaleRef.current, next)
  }

  const endDrag = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragRef.current) return
    dragRef.current = null
    setDragging(false)
    try {
      e.currentTarget.releasePointerCapture(e.pointerId)
    } catch {
      /* 指针已释放 */
    }
  }

  return (
    <div className="sheet-viewer">
      <div className="sheet-viewer-head">
        <span>
          探测拼图
          <span className="muted"> · {Math.round(scale * 100)}%</span>
        </span>
        <div className="sheet-viewer-actions">
          <button type="button" className="btn-ghost tiny" onClick={() => zoomBy(0.8)}>
            缩小
          </button>
          <button type="button" className="btn-ghost tiny" onClick={resetActualSize}>
            100%
          </button>
          <button type="button" className="btn-ghost tiny" onClick={() => zoomBy(1.25)}>
            放大
          </button>
          <button type="button" className="btn-ghost tiny" onClick={fit}>
            适应窗口 (F)
          </button>
          <button
            type="button"
            className="btn-primary tiny"
            title={`${closeLabel} (Esc)`}
            onClick={onClose}
          >
            {closeLabel}
          </button>
        </div>
      </div>
      <div
        ref={bodyRef}
        className={`sheet-viewer-body${dragging ? ' dragging' : ''}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={fit}
      >
        <img
          src={url}
          alt="探测拼图"
          draggable={false}
          onLoad={onImageLoad}
          style={{
            transform: `translate(${pos.x}px, ${pos.y}px) scale(${scale})`,
            visibility: natural ? 'visible' : 'hidden',
          }}
        />
        <div className="sheet-viewer-hud">
          Ctrl+滚轮缩放 · 滚轮上下移动 · Shift+滚轮左右移动 · 拖动平移 · F 适应窗口
        </div>
      </div>
    </div>
  )
}
