import { useEffect, useMemo, useRef, useState } from 'react'
import { Image as KonvaImage, Layer, Line, Rect, Stage, Text } from 'react-konva'
import type Konva from 'konva'

import type { ComparisonItemView, Rle } from '../../api/types'
import { getCachedImage, loadImage, peekCachedImage } from '../../utils/imageCache'
import { maskToCanvas } from '../../utils/rle'

export interface CompareCanvasProps {
  imageUrl: string
  /** 缩略图先垫底，切图时不会先黑屏再出图 */
  thumbUrl?: string
  width: number
  height: number
  items: ComparisonItemView[]
  selectedId: number | null
  showBaseline: boolean
  showCandidate: boolean
  /** 当前图的 baseline / 候选 mask；缺失时只画 polygon/bbox */
  baselineMasks?: Rle[]
  candidateMasks?: Rle[]
  stale?: boolean
}

type ImageStatus = 'loading' | 'loaded' | 'error'

/**
 * 和 AnnotationCanvas 一样：换图立刻清空旧图，等 `decode()` 完成再显示。
 *
 * 对比画布以前直接在图片上画 polygon，详情接口先回来时会出现
 * 「新一张图还没加载、旧一张的标注已经叠上来」的错位。这里用
 * 「加载完成的 src」做校验，标注层只在当前图片就绪后渲染。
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

function diffColor(diff: string, side: 'baseline' | 'candidate'): string {
  if (diff === 'missing') return '#ef4444'
  if (diff === 'added') return '#22c55e'
  if (diff === 'class_changed') return '#a855f7'
  if (diff === 'modified') return side === 'baseline' ? '#f59e0b' : '#facc15'
  return '#64748b'
}

/**
 * 只读对比画布：原标注橙色虚线，候选绿色实线；有 mask 时先铺 mask，
 * polygon / bbox 作为轮廓与 fallback。选择通过右侧列表驱动，画布支持
 * 滚轮缩放与拖拽平移。
 */
export default function CompareCanvas({
  imageUrl,
  thumbUrl,
  width,
  height,
  items,
  selectedId,
  showBaseline,
  showCandidate,
  baselineMasks = [],
  candidateMasks = [],
  stale,
}: CompareCanvasProps) {
  const { img, status } = useHtmlImage(imageUrl)
  const ready = status === 'loaded' && img != null
  const wrapRef = useRef<HTMLDivElement | null>(null)
  const stageRef = useRef<Konva.Stage | null>(null)
  const [size, setSize] = useState({ width: 800, height: 600 })
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const sync = () => setSize({ width: Math.max(1, el.clientWidth), height: Math.max(1, el.clientHeight) })
    sync()
    const ro = new ResizeObserver(sync)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const fit = () => {
    if (!width || !height) return
    const scale = Math.min(size.width / width, size.height / height) * 0.95
    setView({
      scale,
      x: (size.width - width * scale) / 2,
      y: (size.height - height * scale) / 2,
    })
  }

  useEffect(() => {
    fit()
    // 图片/尺寸变化时重新适应
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl, width, height, size.width, size.height])

  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault()
    const stage = stageRef.current
    const pointer = stage?.getPointerPosition()
    if (!stage || !pointer) return
    const old = view.scale
    const next = Math.max(0.05, Math.min(20, old * (e.evt.deltaY > 0 ? 0.9 : 1.1)))
    const mx = (pointer.x - view.x) / old
    const my = (pointer.y - view.y) / old
    setView({ scale: next, x: pointer.x - mx * next, y: pointer.y - my * next })
  }

  // mask 解码比 polygon 重；按 (side, mask_index, color) 缓存 canvas，
  // 逐条决策导致 items 数组重建时不需要重新解码整图 mask。
  const maskCacheRef = useRef<Map<string, HTMLCanvasElement>>(new Map())
  const maskCanvases = useMemo(() => {
    const cache = maskCacheRef.current
    const alive = new Set<string>()
    const out: {
      key: string
      side: 'baseline' | 'candidate'
      canvas: HTMLCanvasElement
    }[] = []
    const add = (
      side: 'baseline' | 'candidate',
      masks: Rle[],
    ) => {
      for (const item of items) {
        const obj = side === 'baseline' ? item.baseline : item.candidate
        const idx = obj?.mask_index
        if (obj == null || idx == null || idx < 0 || idx >= masks.length) continue
        const cacheKey = `${side}|${idx}|${obj.color}`
        alive.add(cacheKey)
        let canvas = cache.get(cacheKey)
        if (!canvas) {
          try {
            canvas = maskToCanvas(masks[idx], obj.color, 0.32)
            cache.set(cacheKey, canvas)
          } catch {
            // 单条 mask 坏掉不应让整个对比画布失败
            continue
          }
        }
        out.push({ key: `${cacheKey}|${item.item_id}`, side, canvas })
      }
    }
    add('baseline', baselineMasks)
    add('candidate', candidateMasks)
    for (const key of cache.keys()) {
      if (!alive.has(key)) cache.delete(key)
    }
    return out
  }, [items, baselineMasks, candidateMasks])

  const shape = (
    item: ComparisonItemView,
    side: 'baseline' | 'candidate',
  ) => {
    const obj = side === 'baseline' ? item.baseline : item.candidate
    if (!obj) return null
    const selected = selectedId === item.item_id
    const color = diffColor(item.diff_type, side)
    const strokeWidth = selected ? 4 / view.scale : 2 / view.scale
    const common = {
      stroke: color,
      strokeWidth,
      dash: side === 'baseline' ? [8 / view.scale, 5 / view.scale] : undefined,
      fill: selected ? `${color}33` : `${color}18`,
      opacity: item.state === 'pending' || item.state === 'adopting' || item.state === 'unchanged' ? 1 : 0.45,
      listening: false,
      shadowColor: selected ? color : undefined,
      shadowBlur: selected ? 10 : 0,
    }
    const pts = obj.polygon?.flat?.() ?? []
    const key = `${side}-${item.item_id}`
    if (pts.length >= 6) {
      return <Line key={key} points={pts} closed {...common} />
    }
    const [x1, y1, x2, y2] = obj.bbox
    if ((x2 ?? 0) <= (x1 ?? 0) || (y2 ?? 0) <= (y1 ?? 0)) return null
    return <Rect key={key} x={x1} y={y1} width={x2 - x1} height={y2 - y1} {...common} />
  }

  return (
    <div className="compare-canvas" ref={wrapRef}>
      <Stage
        ref={stageRef}
        width={size.width}
        height={size.height}
        draggable
        x={view.x}
        y={view.y}
        scaleX={view.scale}
        scaleY={view.scale}
        onWheel={onWheel}
        onDragEnd={(e) => setView((v) => ({ ...v, x: e.target.x(), y: e.target.y() }))}
      >
        <Layer listening={false}>
          {img && <KonvaImage image={img} width={width} height={height} />}
        </Layer>
        {/* 标注层只在当前图片解码完成后渲染，避免「旧标签先叠在新图上」 */}
        {ready && (
          <Layer listening={false}>
            {maskCanvases.map((m) =>
              (m.side === 'baseline' && showBaseline)
              || (m.side === 'candidate' && showCandidate) ? (
                <KonvaImage
                  key={m.key}
                  image={m.canvas}
                  x={0}
                  y={0}
                  width={width}
                  height={height}
                />
              ) : null,
            )}
            {showBaseline && items.map((it) => shape(it, 'baseline'))}
            {showCandidate && items.map((it) => shape(it, 'candidate'))}
          </Layer>
        )}
        <Layer listening={false}>
          {ready && items.filter((it) => it.item_id === selectedId).map((it) => {
            const obj = it.candidate ?? it.baseline
            if (!obj) return null
            const x = obj.bbox[0]
            const y = Math.max(0, obj.bbox[1] - 20 / view.scale)
            return (
              <Text
                key={`label-${it.item_id}`}
                x={x}
                y={y}
                text={`${it.diff_type} · IoU ${it.iou.toFixed(2)}`}
                fontSize={13 / view.scale}
                fill="#f8fafc"
                padding={3 / view.scale}
                listening={false}
              />
            )
          })}
        </Layer>
      </Stage>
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
        {stale && <span className="warn small">原标注在对比后被修改/删除，快照可能与当前不同</span>}
      </div>
    </div>
  )
}
