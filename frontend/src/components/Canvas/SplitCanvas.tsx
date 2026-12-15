import { useEffect, useRef, useState } from 'react'
import {
  Group, Image as KonvaImage, Label, Layer, Line, Rect, Stage, Tag, Text,
} from 'react-konva'
import type Konva from 'konva'
import type { ReactNode } from 'react'

import type { Rle } from '../../api/types'
import { getCachedImage, loadImage, peekCachedImage } from '../../utils/imageCache'
import { getMaskCanvas, maskArrayNamespace } from '../../utils/maskCache'
import type { MaskCanvas } from '../../utils/rle'
import {
  fitView,
  isZoomWheel,
  nextZoomScale,
  wheelPanDelta,
  zoomAtPoint,
} from './viewport'

/** 一栏里要画的一条标注。 */
export interface SplitShape {
  key: string
  color: string
  bbox: [number, number, number, number]
  polygon?: number[][]
  /** 在该栏 `masks` 数组里的下标；没有 mask 时只画轮廓 */
  maskIndex?: number | null
  /** 选中时显示在图形左上角的小标签 */
  label?: string
  selected?: boolean
  dashed?: boolean
  opacity?: number
}

export interface SplitPane {
  key: string
  title: string
  masks: (Rle | undefined)[]
  shapes: SplitShape[]
  /** 隐藏该栏的标注（底图仍显示），用于对比页的开关 */
  hidden?: boolean
  /** mask 烘焙透明度，默认 0.32 */
  maskAlpha?: number
  /** mask 缓存命名空间（同一图/同一详情版本）；不传则按 masks 数组对象身份 */
  cacheNamespace?: string
  /** mask 在 Konva 上的整体透明度，默认 1 */
  maskOpacity?: number
}

export interface SplitCanvasProps {
  imageUrl: string
  /** 缩略图先垫底，切图时不会先黑屏再出图 */
  thumbUrl?: string
  width: number
  height: number
  /** 固定两栏：上、下 */
  panes: [SplitPane, SplitPane]
  /** HUD 里的操作提示 */
  hint?: string
  /** HUD 里的附加警告（例如对比快照已过期） */
  warning?: string
  /** 画布右上角覆盖层（例如类别颜色图例） */
  overlay?: ReactNode
}

type ImageStatus = 'loading' | 'loaded' | 'error'

/**
 * 和 AnnotationCanvas 一样：换图立刻清空旧图，等 `decode()` 完成再显示。
 */
function useHtmlImage(src: string): { img: HTMLImageElement | null; status: ImageStatus } {
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null)
  const [failedSrc, setFailedSrc] = useState<string | null>(null)

  useEffect(() => {
    setFailedSrc(null)
    const cached = getCachedImage(src)
    if (cached) {
      setImg(cached)
      setLoadedSrc(src)
      return
    }
    setImg(null)
    setLoadedSrc(null)
    let cancelled = false
    loadImage(src)
      .then((el) => {
        if (cancelled) return
        setImg(el)
        setLoadedSrc(src)
      })
      .catch(() => {
        if (!cancelled) setFailedSrc(src)
      })
    return () => { cancelled = true }
  }, [src])

  const cached = peekCachedImage(src)
  const valid = loadedSrc === src || cached != null
  const status: ImageStatus = valid
    ? 'loaded'
    : failedSrc === src
      ? 'error'
      : 'loading'
  return { img: valid ? (loadedSrc === src ? img : cached) : null, status }
}

/**
 * 上下两栏只读画布：同一张底图、同一套缩放/平移，两栏各自画自己的 mask 与轮廓。
 *
 * 对比复核（模型 vs 导入）和工作台的「按来源上下对照」共用这个组件。
 * 两栏的视角由同一份 `view` 状态驱动，所以同一位置始终上下对齐；
 * 缩放锚点用当前指针所在栏的局部坐标，两栏宽度一致，结果不会错位。
 */
export default function SplitCanvas({
  imageUrl,
  thumbUrl,
  width,
  height,
  panes,
  hint,
  warning,
  overlay,
}: SplitCanvasProps) {
  const { img, status } = useHtmlImage(imageUrl)
  const ready = status === 'loaded' && img != null
  const wrapRef = useRef<HTMLDivElement | null>(null)
  const [size, setSize] = useState({ width: 800, height: 600 })
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })
  const panRef = useRef<{ clientX: number; clientY: number; x: number; y: number } | null>(null)
  const [panning, setPanning] = useState(false)

  useEffect(() => {
    const onMove = (ev: PointerEvent) => {
      const pan = panRef.current
      if (!pan) return
      ev.preventDefault()
      setView((v) => ({
        ...v,
        x: pan.x + (ev.clientX - pan.clientX),
        y: pan.y + (ev.clientY - pan.clientY),
      }))
    }
    const onUp = () => {
      if (!panRef.current) return
      panRef.current = null
      setPanning(false)
    }
    window.addEventListener('pointermove', onMove, { passive: false })
    window.addEventListener('pointerup', onUp)
    window.addEventListener('pointercancel', onUp)
    return () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      window.removeEventListener('pointercancel', onUp)
    }
  }, [])

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const sync = () => setSize({ width: Math.max(1, el.clientWidth), height: Math.max(1, el.clientHeight) })
    sync()
    const ro = new ResizeObserver(sync)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // 上下两栏等分高度；PANEL_GAP 与 CSS 的 gap 保持一致
  const PANEL_GAP = 8
  const paneW = size.width
  const paneH = Math.max(1, Math.floor((size.height - PANEL_GAP) / 2))

  const fit = () => {
    if (!width || !height) return
    const next = fitView(paneW, paneH, width, height, 12)
    if (next) setView(next)
  }

  useEffect(() => {
    fit()
    // 图片/尺寸变化时重新适应
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl, width, height, paneW, paneH])

  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault()
    if (isZoomWheel(e.evt)) {
      const stage = e.target.getStage()
      const pointer = stage?.getPointerPosition()
      if (!pointer) return
      setView((v) => {
        const next = nextZoomScale(v.scale, e.evt.deltaY)
        return {
          scale: next,
          ...zoomAtPoint(pointer, v.scale, next, { x: v.x, y: v.y }),
        }
      })
      return
    }
    const delta = wheelPanDelta(e.evt)
    setView((v) => ({ ...v, x: v.x + delta.x, y: v.y + delta.y }))
  }

  // mask 解码比 polygon 重：放到 Worker 并共享全局缓存（见 utils/maskCache），
  // 选框/轮廓先渲染，mask 解码完成后分批补上。
  const maskCacheRef = useRef<Map<string, MaskCanvas>>(new Map())
  const [maskCanvases, setMaskCanvases] = useState<{
    key: string
    paneKey: string
    canvas: HTMLCanvasElement
    x: number
    y: number
    width: number
    height: number
    opacity: number
  }[]>([])

  useEffect(() => {
    let cancelled = false
    let frame: number | null = null
    const cache = maskCacheRef.current
    const alive = new Set<string>()
    const jobs: {
      cacheKey: string
      shapeKey: string
      paneKey: string
      rle: Rle
      color: string
      alpha: number
      opacity: number
    }[] = []

    for (const pane of panes) {
      const alpha = pane.maskAlpha ?? 0.32
      const opacity = pane.maskOpacity ?? 1
      const namespace = pane.cacheNamespace ?? maskArrayNamespace(pane.masks)
      for (const shape of pane.shapes) {
        const idx = shape.maskIndex
        if (idx == null || idx < 0 || idx >= pane.masks.length) continue
        const rle = pane.masks[idx]
        if (!rle) continue
        const cacheKey = `${namespace}|${idx}|${shape.color}|${alpha}`
        alive.add(cacheKey)
        jobs.push({
          cacheKey,
          shapeKey: shape.key,
          paneKey: pane.key,
          rle,
          color: shape.color,
          alpha,
          opacity,
        })
      }
    }
    for (const key of cache.keys()) {
      if (!alive.has(key)) cache.delete(key)
    }

    const flush = () => {
      if (cancelled) return
      const out: {
        key: string
        paneKey: string
        canvas: HTMLCanvasElement
        x: number
        y: number
        width: number
        height: number
        opacity: number
      }[] = []
      for (const job of jobs) {
        const mask = cache.get(job.cacheKey)
        if (!mask || mask.width <= 0) continue
        out.push({
          key: `${job.cacheKey}|${job.shapeKey}`,
          paneKey: job.paneKey,
          canvas: mask.canvas,
          x: mask.x,
          y: mask.y,
          width: mask.width,
          height: mask.height,
          opacity: job.opacity,
        })
      }
      setMaskCanvases(out)
    }
    const scheduleFlush = () => {
      if (cancelled || frame != null) return
      frame = window.requestAnimationFrame(() => {
        frame = null
        flush()
      })
    }

    flush()
    for (const job of jobs) {
      if (cache.has(job.cacheKey)) continue
      void getMaskCanvas(job.cacheKey, job.rle, job.color, job.alpha).then((mask) => {
        if (cancelled || !mask || mask.width <= 0) return
        if (!alive.has(job.cacheKey)) return
        cache.set(job.cacheKey, mask)
        scheduleFlush()
      })
    }
    return () => {
      cancelled = true
      if (frame != null) window.cancelAnimationFrame(frame)
    }
  }, [panes])

  const renderShape = (shape: SplitShape, pane: SplitPane) => {
    const selected = shape.selected === true
    const strokeWidth = (selected ? 4 : 2) / view.scale
    const common = {
      stroke: shape.color,
      strokeWidth,
      dash: shape.dashed ? [8 / view.scale, 5 / view.scale] : undefined,
      fill: selected ? `${shape.color}33` : `${shape.color}18`,
      opacity: shape.opacity ?? 1,
      listening: false,
      shadowColor: selected ? shape.color : undefined,
      shadowBlur: selected ? 10 : 0,
    }
    const pts = shape.polygon?.flat?.() ?? []
    const [x1, y1, x2, y2] = shape.bbox
    const hasBox = (x2 ?? 0) > (x1 ?? 0) && (y2 ?? 0) > (y1 ?? 0)
    let body: ReactNode
    if (pts.length >= 6) {
      // 多边形/mask 之外再画一圈检测框：细虚线、不填充，便于看检测范围。
      body = (
        <Group key={`${pane.key}-${shape.key}`}>
          {hasBox && (
            <Rect
              x={x1}
              y={y1}
              width={x2 - x1}
              height={y2 - y1}
              stroke={shape.color}
              strokeWidth={(selected ? 2 : 1) / view.scale}
              dash={[6 / view.scale, 4 / view.scale]}
              opacity={selected ? 1 : 0.8}
              listening={false}
            />
          )}
          <Line points={pts} closed {...common} />
        </Group>
      )
    } else {
      if (!hasBox) return null
      body = (
        <Rect
          key={`${pane.key}-${shape.key}`}
          x={x1}
          y={y1}
          width={x2 - x1}
          height={y2 - y1}
          {...common}
        />
      )
    }
    if (!selected || !shape.label) return body
    const [bx1, by1] = shape.bbox
    return (
      <Label key={`label-${pane.key}-${shape.key}`} x={bx1} y={Math.max(0, by1 - 20 / view.scale)} listening={false}>
        <Tag
          fill="rgba(255, 255, 255, 0.94)"
          stroke="rgba(15, 23, 42, 0.18)"
          strokeWidth={1 / view.scale}
          cornerRadius={3 / view.scale}
          pointerDirection="down"
          pointerWidth={6 / view.scale}
          pointerHeight={5 / view.scale}
        />
        <Text
          text={shape.label}
          fontSize={13 / view.scale}
          fill="#0f172a"
          padding={4 / view.scale}
        />
      </Label>
    )
  }

  const renderPane = (pane: SplitPane) => (
    <div className={`compare-pane${pane.hidden ? ' is-hidden' : ''}`} key={pane.key}>
      <div className="compare-pane-title">
        <span className={`compare-pane-dot ${pane.key}`} />
        {pane.title}
      </div>
      <Stage
        width={paneW}
        height={paneH}
        draggable
        x={view.x}
        y={view.y}
        scaleX={view.scale}
        scaleY={view.scale}
        onWheel={onWheel}
        onMouseDown={(e) => {
          if (e.evt.button !== 1) return
          e.evt.preventDefault()
          const stage = e.target.getStage()
          if (!stage) return
          panRef.current = {
            clientX: e.evt.clientX,
            clientY: e.evt.clientY,
            x: stage.x(),
            y: stage.y(),
          }
          setPanning(true)
        }}
        onDragMove={(e) => setView((v) => ({ ...v, x: e.target.x(), y: e.target.y() }))}
        onDragEnd={(e) => setView((v) => ({ ...v, x: e.target.x(), y: e.target.y() }))}
        style={{ cursor: panning ? 'grabbing' : 'grab' }}
      >
        <Layer listening={false}>
          {img && <KonvaImage image={img} width={width} height={height} />}
        </Layer>
        {/* 标注层只在当前图片解码完成后渲染，避免「旧标签先叠在新图上」 */}
        {ready && !pane.hidden && (
          <Layer listening={false}>
            {maskCanvases
              .filter((m) => m.paneKey === pane.key)
              .map((m) => (
                <KonvaImage
                  key={m.key}
                  image={m.canvas}
                  x={m.x}
                  y={m.y}
                  width={m.width}
                  height={m.height}
                  opacity={m.opacity}
                />
              ))}
            {pane.shapes.map((shape) => renderShape(shape, pane))}
          </Layer>
        )}
      </Stage>
      {pane.hidden && <div className="compare-pane-off">已隐藏</div>}
    </div>
  )

  return (
    <div className="compare-canvas" ref={wrapRef}>
      <div className="compare-split" style={{ gap: PANEL_GAP }}>
        {panes.map(renderPane)}
      </div>
      {overlay}
      {status === 'loading' && (
        <>
          {thumbUrl && (
            <img
              className="canvas-placeholder"
              src={thumbUrl}
              alt=""
              aria-hidden
              onError={(e) => { e.currentTarget.style.display = 'none' }}
            />
          )}
          <div className="canvas-loading">
            <span className="spinner" />
            图片加载中…
          </div>
        </>
      )}
      {status === 'error' && <div className="canvas-loading err">图片加载失败</div>}
      <div className="compare-canvas-hud">
        <button type="button" className="btn-ghost tiny" onClick={fit}>适应窗口</button>
        {hint && <span className="muted small">{hint}</span>}
        {warning && <span className="warn small">{warning}</span>}
      </div>
    </div>
  )
}
