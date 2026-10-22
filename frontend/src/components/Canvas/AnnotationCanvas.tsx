import type Konva from 'konva'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Group, Image as KonvaImage, Layer, Line, Rect, Stage } from 'react-konva'

import { api } from '../../api/client'
import type { EditAnnotation, Rle } from '../../api/types'
import { useEditor } from '../../store/editorStore'
import { maskToCanvas } from '../../utils/rle'
import BoxShape from './BoxShape'
import PolygonShape from './PolygonShape'

/** 仅用 PIL 式的加载，不引入额外依赖。 */
function useHtmlImage(src: string | null): HTMLImageElement | null {
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  useEffect(() => {
    if (!src) {
      setImg(null)
      return
    }
    const el = new window.Image()
    el.decoding = 'async'
    el.onload = () => setImg(el)
    el.onerror = () => setImg(null)
    el.src = src
    return () => {
      el.onload = null
      el.onerror = null
    }
  }, [src])
  return img
}

/** 去掉相邻的重复点（双击闭合时，两次 mousedown 会各加一个几乎同位置的点）。 */
function dedupePoints(points: number[][], eps = 1.5): number[][] {
  const out: number[][] = []
  for (const p of points) {
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue
    const last = out[out.length - 1]
    if (last && Math.abs(last[0] - p[0]) <= eps && Math.abs(last[1] - p[1]) <= eps) continue
    out.push(p)
  }
  // 首尾重合也去掉，避免闭合后多出一个退化边
  if (out.length > 1) {
    const first = out[0]
    const last = out[out.length - 1]
    if (Math.abs(first[0] - last[0]) <= eps && Math.abs(first[1] - last[1]) <= eps) out.pop()
  }
  return out
}

/** 点集的外接框；不用 Math.min(...xs)，点数很多时展开会爆栈。 */
function boundsOf(points: number[][]): [number, number, number, number] {
  let x1 = Infinity
  let y1 = Infinity
  let x2 = -Infinity
  let y2 = -Infinity
  for (const [x, y] of points) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue
    if (x < x1) x1 = x
    if (y < y1) y1 = y
    if (x > x2) x2 = x
    if (y > y2) y2 = y
  }
  return Number.isFinite(x1) ? [x1, y1, x2, y2] : [0, 0, 0, 0]
}

/** 把每条的 mask 合成为一张离屏 canvas，供 Konva 作为图像绘制。 */
function useMaskCanvases(
  masks: Rle[],
  annotations: EditAnnotation[],
  colorOf: (classId: number) => string,
): { canvas: HTMLCanvasElement; uid: string }[] {
  const [rendered, setRendered] = useState<{ canvas: HTMLCanvasElement; uid: string }[]>([])
  // mask 解码 + 建 canvas 是最贵的一步：2K 图单条就 ~8MB 的 ImageData。
  // 按 (maskIndex, color) 复用，新增/删除一条标注时不必把所有 mask 重新分配一遍
  // ——那会造成内存短时间翻倍，大图多标注时浏览器标签页直接崩掉。
  const cacheRef = useRef<Map<string, HTMLCanvasElement>>(new Map())
  const masksRef = useRef<Rle[] | null>(null)

  // 只有 mask 内容或颜色真正变化时才重算。
  // 注意**不要**把 bbox 放进 key：拖动/缩放框、拖动多边形顶点都会改变 bbox，
  // 但 mask 本身没变。之前每次 mousemove 都重新解码全图所有 mask。
  const key = useMemo(
    () => JSON.stringify(annotations.map((a) => [a.uid, a.maskIndex, a.classId])),
    [annotations],
  )

  useEffect(() => {
    // 换图时 masks 数组是新的：旧缓存里的 canvas 属于上一张图，必须清掉，
    // 否则 maskIndex 会撞车，新图会显示旧图的 mask。
    if (masksRef.current !== masks) {
      cacheRef.current.clear()
      masksRef.current = masks
    }
    const cache = cacheRef.current
    const alive = new Set<string>()
    const out: { canvas: HTMLCanvasElement; uid: string }[] = []

    for (const a of annotations) {
      if (a.maskIndex < 0 || a.maskIndex >= masks.length) continue
      const cacheKey = `${a.maskIndex}|${colorOf(a.classId)}`
      alive.add(cacheKey)
      let canvas = cache.get(cacheKey)
      if (!canvas) {
        try {
          canvas = maskToCanvas(masks[a.maskIndex], colorOf(a.classId))
          cache.set(cacheKey, canvas)
        } catch {
          // 单条 mask 渲染失败不该让整张图画不出来
          continue
        }
      }
      out.push({ canvas, uid: a.uid })
    }

    // 丢弃已经不再引用的 canvas，避免内存随编辑操作持续增长
    for (const k of cache.keys()) {
      if (!alive.has(k)) cache.delete(k)
    }
    setRendered(out)
    // colorOf 通过闭包读取，故意只依赖 key / masks 触发重算
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, masks])

  return rendered
}

export default function AnnotationCanvas() {
  const stageRef = useRef<Konva.Stage | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)

  const image = useEditor((s) => s.image)
  const annotations = useEditor((s) => s.annotations)
  const masks = useEditor((s) => s.masks)
  const classes = useEditor((s) => s.classes)
  const selected = useEditor((s) => s.selected)
  const tool = useEditor((s) => s.tool)
  const activeClassId = useEditor((s) => s.activeClassId)
  const {
    select,
    clearSelection,
    addAnnotation,
    updateAnnotationLive,
    beginTransient,
    endTransient,
    deleteSelected,
    undo,
    redo,
    setTool,
  } = useEditor()

  const img = useHtmlImage(image ? api.imageFileUrl(image.id) : null)

  const [scale, setScale] = useState(1)
  const [pos, setPos] = useState({ x: 0, y: 0 })
  const [draftBox, setDraftBox] = useState<[number, number, number, number] | null>(null)
  const [draftPoly, setDraftPoly] = useState<number[][]>([])
  const [draftStart, setDraftStart] = useState<{ x: number; y: number } | null>(null)

  const colorOf = useCallback(
    (classId: number) => classes.find((c) => c.id === classId)?.color ?? '#888888',
    [classes],
  )

  const maskCanvases = useMaskCanvases(masks, annotations, colorOf)

  // ---- 适应窗口 ----
  const fit = useCallback(() => {
    const el = containerRef.current
    if (!el || !image) return
    const pad = 24
    const sx = (el.clientWidth - pad * 2) / image.width
    const sy = (el.clientHeight - pad * 2) / image.height
    // 不放大超过 1:1：小图放大后像素块很难看，且没有信息增益
    const s = Math.min(sx, sy, 1)
    // 布局尚未完成时 clientWidth 可能是 0，此时算出 0/负数缩放会让
    // `strokeWidth={2/scale}` 变成 Infinity，Konva 会直接抛错。
    if (!Number.isFinite(s) || s <= 0) return
    setScale(s)
    setPos({
      x: (el.clientWidth - image.width * s) / 2,
      y: (el.clientHeight - image.height * s) / 2,
    })
  }, [image])

  useEffect(() => {
    fit()
  }, [fit, image?.id])

  // ---- 键盘快捷键 ----
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      // 正在输入框里打字时不要抢快捷键
      if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return

      const mod = e.ctrlKey || e.metaKey
      if (mod && e.key.toLowerCase() === 's') {
        e.preventDefault()
        void useEditor.getState().save()
      } else if (mod && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault()
        deleteSelected()
      } else if (e.key === 'Escape') {
        setDraftBox(null)
        setDraftPoly([])
        setDraftStart(null)
        clearSelection()
      } else if (e.key === 'v' || e.key === 'V') setTool('select')
      else if (e.key === 'b' || e.key === 'B') setTool('box')
      else if (e.key === 'g' || e.key === 'G') setTool('polygon')
      else if (e.key === 'f' || e.key === 'F') fit()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [clearSelection, deleteSelected, fit, redo, setTool, undo])

  // ---- 指针坐标 -> 图像坐标 ----
  const toImageCoords = useCallback(() => {
    const stage = stageRef.current
    const p = stage?.getPointerPosition()
    if (!stage || !p) return null
    return {
      x: (p.x - stage.x()) / stage.scaleX(),
      y: (p.y - stage.y()) / stage.scaleY(),
    }
  }, [])

  const clampToImage = useCallback(
    (p: { x: number; y: number }) => {
      if (!image) return p
      return {
        x: Math.max(0, Math.min(image.width, p.x)),
        y: Math.max(0, Math.min(image.height, p.y)),
      }
    },
    [image],
  )

  // ---- 滚轮缩放 ----
  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault()
    const stage = stageRef.current
    if (!stage) return
    const oldScale = stage.scaleX()
    const pointer = stage.getPointerPosition()
    if (!pointer) return

    const direction = e.evt.deltaY > 0 ? -1 : 1
    const next = Math.max(0.05, Math.min(20, oldScale * (direction > 0 ? 1.08 : 0.926)))
    const mousePointTo = {
      x: (pointer.x - stage.x()) / oldScale,
      y: (pointer.y - stage.y()) / oldScale,
    }
    setScale(next)
    setPos({
      x: pointer.x - mousePointTo.x * next,
      y: pointer.y - mousePointTo.y * next,
    })
  }

  // ---- 空白处按下 ----
  const onStageMouseDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    // 只在点到空白（stage 自身或底图）时生效；形状自己会 cancelBubble
    const isBackground = e.target === e.target.getStage() || e.target.name() === 'base-image'
    if (!isBackground) return

    const p = toImageCoords()
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return

    if (tool === 'box') {
      const c = clampToImage(p)
      setDraftStart(c)
      setDraftBox([c.x, c.y, c.x, c.y])
    } else if (tool === 'polygon') {
      // 裁到图内：点到画布留白处时不要产生负坐标/越界点
      const c = clampToImage(p)
      setDraftPoly((prev) => [...prev, [c.x, c.y]])
    } else {
      clearSelection()
    }
  }

  const onStageMouseMove = () => {
    if (tool !== 'box' || !draftStart) return
    const p = toImageCoords()
    if (!p) return
    const c = clampToImage(p)
    setDraftBox([
      Math.min(draftStart.x, c.x),
      Math.min(draftStart.y, c.y),
      Math.max(draftStart.x, c.x),
      Math.max(draftStart.y, c.y),
    ])
  }

  const onStageMouseUp = () => {
    if (tool !== 'box' || !draftBox || !draftStart) return
    const [x1, y1, x2, y2] = draftBox
    setDraftBox(null)
    setDraftStart(null)
    // 太小的框多半是误点，直接忽略
    if (x2 - x1 < 3 || y2 - y1 < 3) return
    if (activeClassId == null) return
    addAnnotation({
      classId: activeClassId,
      bbox: [x1, y1, x2, y2],
      polygon: [],
      maskIndex: -1,
      score: 1,
      source: 'manual',
    })
    setTool('select')
  }

  /** 双击结束多边形绘制。 */
  const finishPolygon = () => {
    // 双击的两次 mousedown 会各加一个点，去重后再判断点数
    const points = dedupePoints(draftPoly)
    if (points.length < 3 || activeClassId == null) {
      setDraftPoly([])
      return
    }
    addAnnotation({
      classId: activeClassId,
      bbox: boundsOf(points),
      polygon: points,
      maskIndex: -1,
      score: 1,
      source: 'manual',
    })
    setDraftPoly([])
    setTool('select')
  }

  const cursor =
    tool === 'box' || tool === 'polygon' ? 'crosshair' : tool === 'point' ? 'cell' : 'default'

  if (!image) {
    return (
      <div className="canvas-empty" ref={containerRef}>
        <p>从左侧选一张图片开始标注</p>
      </div>
    )
  }

  return (
    <div className="canvas-wrap" ref={containerRef}>
      <Stage
        ref={stageRef}
        width={containerRef.current?.clientWidth ?? 800}
        height={containerRef.current?.clientHeight ?? 600}
        scaleX={scale}
        scaleY={scale}
        x={pos.x}
        y={pos.y}
        draggable={tool === 'select'}
        onWheel={onWheel}
        onMouseDown={onStageMouseDown}
        onMouseMove={onStageMouseMove}
        onMouseUp={onStageMouseUp}
        onDblClick={tool === 'polygon' ? finishPolygon : undefined}
        onDragEnd={(e) => {
          if (e.target === stageRef.current) setPos({ x: e.target.x(), y: e.target.y() })
        }}
        style={{ cursor }}
      >
        <Layer listening={false}>
          <Rect
            x={0}
            y={0}
            width={image.width}
            height={image.height}
            fill="#0b0b0e"
          />
          {img && (
            <KonvaImage
              name="base-image"
              image={img}
              x={0}
              y={0}
              width={image.width}
              height={image.height}
              listening
            />
          )}
        </Layer>

        {/* mask 层：不可交互，避免挡住下面框的点选 */}
        <Layer listening={false}>
          {maskCanvases.map((m) => (
            <KonvaImage
              key={m.uid}
              image={m.canvas}
              x={0}
              y={0}
              width={image.width}
              height={image.height}
              opacity={selected.includes(m.uid) ? 0.85 : 0.55}
            />
          ))}
        </Layer>

        <Layer>
          {annotations.map((a) =>
            a.polygon.length >= 3 ? (
              <PolygonShape
                key={a.uid}
                annotation={a}
                color={colorOf(a.classId)}
                selected={selected.includes(a.uid)}
                scale={scale}
                // 拖动顶点期间走 live 更新（不进撤销栈），松手时 endTransient 压一次
                onChange={(poly) => updateAnnotationLive(a.uid, { polygon: poly })}
                onBegin={beginTransient}
                onSelect={(additive) => select([a.uid], additive)}
                onCommit={endTransient}
              />
            ) : (
              <BoxShape
                key={a.uid}
                annotation={a}
                color={colorOf(a.classId)}
                selected={selected.includes(a.uid)}
                scale={scale}
                draggable={tool === 'select'}
                onChange={(bbox) => updateAnnotationLive(a.uid, { bbox })}
                onBegin={beginTransient}
                onSelect={(additive) => select([a.uid], additive)}
                onCommit={endTransient}
              />
            ),
          )}

          {/* 正在拖出的新框 */}
          {draftBox && (
            <Rect
              x={draftBox[0]}
              y={draftBox[1]}
              width={draftBox[2] - draftBox[0]}
              height={draftBox[3] - draftBox[1]}
              stroke="#22d3ee"
              dash={[8 / scale, 5 / scale]}
              strokeWidth={2 / scale}
              listening={false}
            />
          )}

          {/* 正在点选的多边形 */}
          {draftPoly.length > 0 && (
            <Group listening={false}>
              <Line
                points={draftPoly.flat()}
                stroke="#22d3ee"
                strokeWidth={2 / scale}
                dash={[10 / scale, 6 / scale]}
              />
              {draftPoly.map((p, i) => (
                <Rect
                  key={i}
                  x={p[0] - 3 / scale}
                  y={p[1] - 3 / scale}
                  width={6 / scale}
                  height={6 / scale}
                  fill="#22d3ee"
                />
              ))}
            </Group>
          )}
        </Layer>
      </Stage>

      <div className="canvas-hud">
        <span>{`${image.width}×${image.height}`}</span>
        <span>{`缩放 ${(scale * 100).toFixed(0)}%`}</span>
        <span>{`${annotations.length} 个标注`}</span>
        {tool === 'polygon' && <span className="hint">点击加点，双击闭合</span>}
        <button type="button" onClick={fit}>
          适应窗口 (F)
        </button>
      </div>
    </div>
  )
}
