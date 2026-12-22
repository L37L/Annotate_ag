import type Konva from 'konva'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Circle,
  Group,
  Image as KonvaImage,
  Layer,
  Line,
  Rect,
  Stage,
} from 'react-konva'

import { api, errorText } from '../../api/client'
import type { EditAnnotation, RefineDetection, Rle } from '../../api/types'
import { useEditor } from '../../store/editorStore'
import {
  getCachedImage,
  loadImage,
  peekCachedImage,
} from '../../utils/imageCache'
import { getMaskCanvas, maskArrayNamespace } from '../../utils/maskCache'
import type { MaskCanvas } from '../../utils/rle'
import BoxShape from './BoxShape'
import LegendName from './LegendName'
import PolygonShape from './PolygonShape'
import {
  fitView,
  isZoomWheel,
  nextZoomScale,
  wheelPanDelta,
  zoomAtPoint,
} from './viewport'

type ImageStatus = 'idle' | 'loading' | 'loaded' | 'error'

type DragKind = 'box-move' | 'box-resize' | 'polygon-move' | 'vertex'

interface DragState {
  uid: string
  kind: DragKind
  start: { x: number; y: number }
  originBbox?: [number, number, number, number]
  originPolygon?: number[][]
  handle?: string
  vertexIndex?: number
}

/** 交互式 SAM 的提示点。positive=false 是负样本（Shift+点击）。 */
interface SamPoint {
  x: number
  y: number
  positive: boolean
}

interface SamResult {
  detections: RefineDetection[]
  masks: Rle[]
  /** 本次结果在 mask 文件里的起始下标（detection.mask_index 是绝对下标） */
  maskIndexBase: number
}

const SAM_COLOR = '#ec4899'
/** 浅色画布上的草稿色；原来的青色在白底上几乎看不清。 */
const DRAFT_COLOR = '#2563eb'

/**
 * 加载当前图片，并暴露加载状态。
 *
 * 关键点：
 *  - 换图时立刻把旧图置空，避免新标注画在旧图上；
 *  - 用 `decode()` 等解码完成再显示，减少「图还没出来、标注先出现」；
 *  - 标注层只在 loaded 后渲染，保证图文同步。
 */
function useHtmlImage(src: string | null): {
  img: HTMLImageElement | null
  status: ImageStatus
} {
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null)
  const [failedSrc, setFailedSrc] = useState<string | null>(null)

  useEffect(() => {
    setFailedSrc(null)
    if (!src) {
      setImg(null)
      setLoadedSrc(null)
      return
    }

    // 相邻图片已经预取/解码过：直接显示，不再走下载 + 解码
    const cached = getCachedImage(src)
    if (cached) {
      setImg(cached)
      setLoadedSrc(src)
      return
    }

    // 换图时立刻清空旧图，避免新标注画在旧图上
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
    return () => {
      cancelled = true
    }
  }, [src])

  // 关键：src 刚变化、effect 还没跑完时，不能把上一张图的 img 当成可用的。
  // 用「加载完成的 src」做校验，保证标注层只在当前图片解码完成后渲染。
  // 已预取并解码的图在 render 阶段就能拿到，切换时不会闪一帧 loading。
  const cached = src ? peekCachedImage(src) : null
  const valid = src != null && (loadedSrc === src || cached != null)
  const status: ImageStatus = src == null
    ? 'idle'
    : valid
      ? 'loaded'
      : failedSrc === src
        ? 'error'
        : 'loading'
  const effective = loadedSrc === src ? img : cached
  return { img: valid ? effective : null, status }
}

/**
 * 去掉「双击闭合」造成的重复点。
 *
 * 只处理**末尾连续**的重复点，不要合并中间相邻的顶点——放大到 10× 时，
 * 用户有意放置的两个顶点在图像坐标里可能只差不到 1px，误删会改变形状。
 */
function dedupePoints(points: number[][], eps = 1.5): number[][] {
  const out = points.filter(
    (p) => Number.isFinite(p[0]) && Number.isFinite(p[1]),
  )
  const near = (a: number[], b: number[]) =>
    Math.abs(a[0] - b[0]) <= eps && Math.abs(a[1] - b[1]) <= eps

  while (out.length > 1 && near(out[out.length - 1], out[out.length - 2])) out.pop()
  // 首尾重合也去掉，避免闭合后多出一个退化边
  if (out.length > 1 && near(out[0], out[out.length - 1])) out.pop()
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

/**
 * 把每条的 mask 合成为一张离屏 canvas，供 Konva 作为图像绘制。
 *
 * 解码在 Worker（见 utils/maskCache）完成，结果按 key 走全局 LRU；新结果异步
 * 分批合入 state。选框/多边形不依赖它，因此接口返回后先画框、mask 随后补齐，
 * 换图/编辑时旧请求结果会被取消或忽略。
 */
function useMaskCanvases(
  masks: (Rle | undefined)[],
  annotations: EditAnnotation[],
  colorOf: (classId: number) => string,
  namespace: string,
): (MaskCanvas & { uid: string })[] {
  const [rendered, setRendered] = useState<(MaskCanvas & { uid: string })[]>([])
  const cacheRef = useRef<Map<string, MaskCanvas>>(new Map())

  // 只有 mask 内容或颜色真正变化时才重算。
  // 注意**不要**把 bbox 放进 key：拖动/缩放框、拖动多边形顶点都会改变 bbox，
  // 但 mask 本身没变。
  const key = useMemo(
    () => JSON.stringify(annotations.map((a) => [a.uid, a.maskIndex, a.classId])),
    [annotations],
  )

  useEffect(() => {
    let cancelled = false
    let frame: number | null = null
    const cache = cacheRef.current
    const alive = new Set<string>()
    const jobs: {
      uid: string
      cacheKey: string
      rle: Rle
      color: string
    }[] = []

    for (const a of annotations) {
      if (a.maskIndex < 0 || a.maskIndex >= masks.length) continue
      const rle = masks[a.maskIndex]
      if (!rle) continue
      const color = colorOf(a.classId)
      const cacheKey = `${namespace}|${a.maskIndex}|${color}|0.38`
      alive.add(cacheKey)
      jobs.push({ uid: a.uid, cacheKey, rle, color })
    }
    for (const k of cache.keys()) {
      if (!alive.has(k)) cache.delete(k)
    }

    const flush = () => {
      if (cancelled) return
      const out: (MaskCanvas & { uid: string })[] = []
      for (const job of jobs) {
        const canvas = cache.get(job.cacheKey)
        if (canvas) out.push({ ...canvas, uid: job.uid })
      }
      setRendered(out)
    }
    const scheduleFlush = () => {
      if (cancelled || frame != null) return
      frame = window.requestAnimationFrame(() => {
        frame = null
        flush()
      })
    }

    // 已有的（同 namespace 的）结果可以先显示；换图时 alive 已清理旧缓存，会立即清空。
    flush()
    for (const job of jobs) {
      if (cache.has(job.cacheKey)) continue
      void getMaskCanvas(job.cacheKey, job.rle, job.color, 0.38).then((canvas) => {
        if (cancelled || !canvas || canvas.width <= 0) return
        // 条目可能在等待期间被新 effect 清掉；只恢复仍存活的 key
        if (!alive.has(job.cacheKey)) return
        cache.set(job.cacheKey, canvas)
        scheduleFlush()
      })
    }
    return () => {
      cancelled = true
      if (frame != null) window.cancelAnimationFrame(frame)
    }
    // colorOf 通过闭包读取，故意只依赖 key / masks / namespace 触发重算
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, masks, namespace])

  return rendered
}

/** SAM 辅助预览的 mask：与主 mask 共用 Worker 解码/缓存。 */
function useSamMaskCanvases(samResult: SamResult | null): (MaskCanvas | null)[] {
  const [canvases, setCanvases] = useState<(MaskCanvas | null)[]>([])
  useEffect(() => {
    if (!samResult) {
      setCanvases([])
      return
    }
    let cancelled = false
    const namespace = maskArrayNamespace(samResult.masks)
    const out: (MaskCanvas | null)[] = samResult.detections.map(() => null)
    setCanvases(out.slice())
    samResult.detections.forEach((det, i) => {
      const local = det.mask_index - samResult.maskIndexBase
      if (local < 0 || local >= samResult.masks.length) return
      const cacheKey = `${namespace}|${local}|${SAM_COLOR}|0.38`
      void getMaskCanvas(cacheKey, samResult.masks[local], SAM_COLOR, 0.38).then(
        (canvas) => {
          if (cancelled || !canvas) return
          out[i] = canvas
          setCanvases(out.slice())
        },
      )
    })
    return () => {
      cancelled = true
    }
  }, [samResult])
  return canvases
}

export default function AnnotationCanvas({
  readOnly = false,
  showLegend = false,
  onSaved,
  onRenameClass,
}: {
  readOnly?: boolean
  showLegend?: boolean
  onSaved?: () => void
  onRenameClass?: (classId: number, name: string) => void
} = {}) {
  const stageRef = useRef<Konva.Stage | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)

  const image = useEditor((s) => s.image)
  const annotations = useEditor((s) => s.annotations)
  const masks = useEditor((s) => s.masks)
  const imageId = useEditor((s) => s.imageId)
  const docKey = useEditor((s) => s.docKey)
  const displayUrl = useEditor((s) => s.displayUrl)
  const thumbnailUrl = useEditor((s) => s.thumbnailUrl)
  const refineEnabled = useEditor((s) => s.refineEnabled)
  const mediaKind = useEditor((s) => s.mediaKind)
  const fingerprint = useEditor((s) => s.fingerprint)
  const classes = useEditor((s) => s.classes)
  const selected = useEditor((s) => s.selected)
  const tool = useEditor((s) => s.tool)
  const activeClassId = useEditor((s) => s.activeClassId)
  const annotationLoading = useEditor((s) => s.loading)
  const annotationError = useEditor((s) => s.error)
  const reloadAnnotations = useEditor((s) => s.reload)
  const {
    select,
    clearSelection,
    addAnnotation,
    deleteSelected,
    undo,
    redo,
    setTool,
  } = useEditor()

  const { img, status: imageStatus } = useHtmlImage(
    image ? (displayUrl || api.displayUrl(image.id)) : null,
  )

  const [scale, setScale] = useState(1)
  const [pos, setPos] = useState({ x: 0, y: 0 })
  const [draftBox, setDraftBox] = useState<[number, number, number, number] | null>(null)
  const [draftPoly, setDraftPoly] = useState<number[][]>([])
  const [draftStart, setDraftStart] = useState<{ x: number; y: number } | null>(null)
  const [stageSize, setStageSize] = useState({ width: 800, height: 600 })
  const [notice, setNotice] = useState('')
  // ---- 交互式 SAM（点/框提示）----
  const [samPoints, setSamPoints] = useState<SamPoint[]>([])
  const [samResult, setSamResult] = useState<SamResult | null>(null)
  const [samBusy, setSamBusy] = useState(false)
  // 同一次点击可能触发多个事件；用 ref 立即挡住重入
  const samBusyRef = useRef(false)
  // 请求序号：撤销一个点后，旧请求的结果不能覆盖新提示
  const samSeqRef = useRef(0)
  // 空格 + 拖动平移（点/框/多边形模式下也能平移，不必切回选择工具）
  const [spaceDown, setSpaceDown] = useState(false)
  // 形状拖拽/缩放的手势状态。形状本身不再使用 Konva draggable；
  // 统一由 Stage/窗口级指针事件计算几何，避免节点位置和 React 坐标互相打架。
  const dragRef = useRef<DragState | null>(null)
  const [gestureActive, setGestureActive] = useState(false)
  // 中键拖动平移：形状只响应左键，中键事件交给画布。
  const panRef = useRef<{
    clientX: number
    clientY: number
    x: number
    y: number
  } | null>(null)
  const [panning, setPanning] = useState(false)

  // ⚠️ draftPoly 的同步镜像。Konva 的 mousedown 状态更新到 dblclick 之间
  // 不保证已经 re-render；finishPolygon 如果读 state 闭包，可能少最后两个点，
  // 于是「点数 < 3」被静默丢弃——这就是多边形画完立刻消失的原因。
  const draftPolyRef = useRef<number[][]>([])
  const noticeTimer = useRef<number | null>(null)
  const hasZoomed = useRef(false)

  const showNotice = useCallback((text: string) => {
    setNotice(text)
    if (noticeTimer.current) window.clearTimeout(noticeTimer.current)
    noticeTimer.current = window.setTimeout(() => setNotice(''), 2600)
  }, [])

  useEffect(
    () => () => {
      if (noticeTimer.current) window.clearTimeout(noticeTimer.current)
    },
    [],
  )

  const colorOf = useCallback(
    (classId: number) => classes.find((c) => c.id === classId)?.color ?? '#888888',
    [classes],
  )

  // 当前图片实际出现的类别；工作台只读预览用它做颜色说明。
  const legend = useMemo(() => {
    if (!showLegend || annotations.length === 0) return []
    const counts = new Map<number, number>()
    for (const a of annotations) {
      counts.set(a.classId, (counts.get(a.classId) ?? 0) + 1)
    }
    const known = new Set(classes.map((c) => c.id))
    const items = classes
      .filter((c) => counts.has(c.id))
      .map((c) => ({ id: c.id, name: c.name, color: c.color, count: counts.get(c.id) ?? 0 }))
    // 类别被删除后仍可能有历史标注，别让它们从说明里消失
    for (const [id, count] of counts) {
      if (!known.has(id)) {
        items.push({ id, name: `类别 ${id}`, color: colorOf(id), count })
      }
    }
    return items
  }, [annotations, classes, colorOf, showLegend])

  const maskCanvases = useMaskCanvases(
    masks,
    annotations,
    colorOf,
    `editor:${docKey ?? imageId ?? 0}:${fingerprint}`,
  )
  // SAM 预览 mask：返回的 mask 是本次新增的那一段，detection.mask_index 是绝对下标
  const samCanvases = useSamMaskCanvases(samResult)

  // ---- 适应窗口 ----
  const fit = useCallback(() => {
    const el = containerRef.current
    if (!el || !image) return
    // 布局尚未完成时 clientWidth 可能是 0，此时算出 0/负数缩放会让
    // `strokeWidth={2/scale}` 变成 Infinity，Konva 会直接抛错。
    const next = fitView(el.clientWidth, el.clientHeight, image.width, image.height)
    if (!next) return
    hasZoomed.current = false
    setScale(next.scale)
    setPos({ x: next.x, y: next.y })
  }, [image])

  useEffect(() => {
    fit()
  }, [fit, docKey])

  // 画布容器尺寸变化（拖拽左右分隔条后）时同步 Stage 尺寸。
  // 用户还没手动缩放时顺便重新适应窗口；缩放过的保留当前视角。
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect
      if (!rect) return
      setStageSize({
        width: Math.max(1, Math.round(rect.width)),
        height: Math.max(1, Math.round(rect.height)),
      })
      if (!hasZoomed.current) fit()
    })
    ro.observe(el)
    setStageSize({ width: Math.max(1, el.clientWidth), height: Math.max(1, el.clientHeight) })
    return () => ro.disconnect()
  }, [fit])

  // 换图或换工具时清掉未完成的草稿，避免坐标从上一张图带过来
  useEffect(() => {
    draftPolyRef.current = []
    setDraftPoly([])
    setDraftBox(null)
    setDraftStart(null)
    setSamPoints([])
    setSamResult(null)
    setSamBusy(false)
    samBusyRef.current = false
    samSeqRef.current += 1
    dragRef.current = null
    setGestureActive(false)
    panRef.current = null
    setPanning(false)
  }, [docKey, tool])

  /** 调用 worker 的点/框提示分割。每次点击重算，worker 侧有特征缓存。 */
  const runRefine = useCallback(
    async (points: SamPoint[], boxes: [number, number, number, number, boolean][]) => {
      if (!image || imageId == null || !refineEnabled || samBusyRef.current) return
      const toolAtStart = tool
      const seq = ++samSeqRef.current
      samBusyRef.current = true
      setSamBusy(true)
      try {
        const res = await api.refineImage(imageId, {
          points: points.map((p) => [p.x, p.y, p.positive ? 1 : 0]),
          boxes,
          confidence: 0.3,
        })
        // 用户在等待期间切了图/工具/撤销了点：结果不能落到新状态上
        const state = useEditor.getState()
        if (
          seq !== samSeqRef.current ||
          state.imageId !== imageId ||
          state.tool !== toolAtStart
        ) return
        setSamResult({
          detections: res.detections,
          masks: res.masks,
          maskIndexBase: res.mask_index_base,
        })
        showNotice(
          res.count > 0
            ? `SAM 找到 ${res.count} 个目标，Enter 采用 / Esc 清除`
            : '没有分割出目标，换个点或框再试',
        )
      } catch (err) {
        showNotice(`SAM 分割失败：${errorText(err)}`)
      } finally {
        samBusyRef.current = false
        setSamBusy(false)
      }
    },
    [image, imageId, refineEnabled, showNotice, tool],
  )

  /** 把 SAM 结果写成标注（mask 已由后端落盘，maskIndex 可直接保存）。 */
  const adoptSam = useCallback(() => {
    if (!samResult || samResult.detections.length === 0) return
    if (activeClassId == null) {
      showNotice('请先在右侧选择一个类别，再采用 SAM 结果')
      return
    }
    let n = 0
    for (const det of samResult.detections) {
      if (det.bbox[2] <= det.bbox[0] || det.bbox[3] <= det.bbox[1]) continue
      addAnnotation({
        classId: activeClassId,
        bbox: det.bbox,
        polygon: det.polygon,
        maskIndex: det.mask_index,
        score: det.score,
        source: 'manual',
      })
      n += 1
    }
    samSeqRef.current += 1
    setSamResult(null)
    setSamPoints([])
    setTool('select')
    showNotice(n ? `已添加 ${n} 个标注，按 Ctrl+S 保存` : '没有可添加的结果')
  }, [activeClassId, addAnnotation, samResult, setTool, showNotice])

  /** 闭合多边形。双击、Enter、HUD 按钮都走这里。 */
  const finishPolygon = useCallback(() => {
    // 读 ref 而不是 draftPoly 状态：见上方 draftPolyRef 的说明
    const points = dedupePoints(draftPolyRef.current)
    if (activeClassId == null) {
      showNotice('请先在右侧选择一个类别')
      return // 保留草稿，用户可以选完类别再按 Enter
    }
    if (points.length < 3) {
      showNotice('多边形至少需要 3 个点')
      draftPolyRef.current = []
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
    draftPolyRef.current = []
    setDraftPoly([])
    setTool('select')
    showNotice('已添加标注，按 Ctrl+S 保存')
  }, [activeClassId, addAnnotation, setTool, showNotice])

  // ---- 键盘快捷键 ----
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      // 弹窗/拼图查看器打开时，画布快捷键让位
      if (document.querySelector('.modal-backdrop, .sheet-viewer')) return
      const mod = e.ctrlKey || e.metaKey
      // Ctrl+S 是全局保存：焦点停在类别下拉/输入框里时也必须生效。
      // Ctrl+S 不会往输入框里写字符，提前处理不会影响正常打字。
      if (mod && e.key.toLowerCase() === 's') {
        if (!readOnly) {
          e.preventDefault()
          void useEditor.getState().save().then((ok) => {
            if (ok) onSaved?.()
          })
        }
        return
      }
      // 正在输入框里打字时不要抢其它快捷键
      if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return
      // 只读预览也允许适应窗口；其它编辑快捷键在下面直接返回
      if ((e.key === 'f' || e.key === 'F') && !mod && !e.altKey) {
        e.preventDefault()
        fit()
        return
      }
      if (readOnly) return

      // 空格按住 = 临时平移；不要拦截按钮上的空格（那是键盘激活按钮）
      if (e.code === 'Space' && target?.tagName !== 'BUTTON') {
        e.preventDefault()
        setSpaceDown(true)
        return
      }

      if (mod && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault()
        // 画多边形时：先撤销最后一个顶点；画点时：先撤销最后一个提示点
        if (tool === 'polygon' && draftPolyRef.current.length > 0) {
          const next = draftPolyRef.current.slice(0, -1)
          draftPolyRef.current = next
          setDraftPoly(next)
          return
        }
        if (tool === 'point' && samPoints.length > 0) {
          samSeqRef.current += 1
          const next = samPoints.slice(0, -1)
          setSamPoints(next)
          if (next.length === 0) {
            setSamResult(null)
          } else if (!samBusyRef.current) {
            void runRefine(next, [])
          }
          return
        }
        deleteSelected()
      } else if (e.key === 'Escape') {
        setDraftBox(null)
        draftPolyRef.current = []
        setDraftPoly([])
        setDraftStart(null)
        samSeqRef.current += 1
        setSamPoints([])
        setSamResult(null)
        clearSelection()
      } else if (e.key === 'Enter' && samResult) {
        e.preventDefault()
        adoptSam()
      } else if (e.key === 'Enter' && tool === 'polygon') {
        // 比双击更可靠的闭合方式
        e.preventDefault()
        finishPolygon()
      } else if (e.key === 'v' || e.key === 'V') setTool('select')
      else if (e.key === 'b' || e.key === 'B') {
        // Shift+B 是 SAM 框提示，和手动画框区分开；视频帧暂不支持 SAM 精修
        setTool(e.shiftKey && refineEnabled ? 'prompt_box' : 'box')
      } else if (e.key === 'g' || e.key === 'G') setTool('polygon')
      else if ((e.key === 's' || e.key === 'S') && refineEnabled) setTool('point')
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [
    adoptSam, clearSelection, deleteSelected, finishPolygon, fit, onSaved, readOnly,
    redo, refineEnabled, runRefine, samPoints, samResult, setTool, tool, undo,
  ])

  // 松开空格 / 窗口失焦时结束平移，避免“卡在平移模式”
  useEffect(() => {
    const up = (e: KeyboardEvent) => {
      if (e.code === 'Space') setSpaceDown(false)
    }
    const blur = () => setSpaceDown(false)
    window.addEventListener('keyup', up)
    window.addEventListener('blur', blur)
    return () => {
      window.removeEventListener('keyup', up)
      window.removeEventListener('blur', blur)
    }
  }, [])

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

  /** 客户端坐标 -> 图像坐标。窗口级 pointermove 在画布外也能用。 */
  const clientToImage = useCallback((clientX: number, clientY: number) => {
    const stage = stageRef.current
    const el = containerRef.current
    if (!stage || !el) return null
    const rect = el.getBoundingClientRect()
    return {
      x: (clientX - rect.left - stage.x()) / stage.scaleX(),
      y: (clientY - rect.top - stage.y()) / stage.scaleY(),
    }
  }, [])

  const eventToImage = useCallback(
    (
      e: Konva.KonvaEventObject<MouseEvent | TouchEvent>
        | PointerEvent
        | MouseEvent
        | TouchEvent,
    ) => {
      const native = 'evt' in e ? e.evt : e
      const touch = (native as TouchEvent).touches?.[0]
        ?? (native as TouchEvent).changedTouches?.[0]
      const clientX = touch?.clientX ?? (native as MouseEvent).clientX
      const clientY = touch?.clientY ?? (native as MouseEvent).clientY
      if (!Number.isFinite(clientX) || !Number.isFinite(clientY)) return null
      return clientToImage(clientX, clientY)
    },
    [clientToImage],
  )

  const clampDeltaToBox = useCallback(
    (
      dx: number, dy: number,
      bbox: [number, number, number, number],
      width: number, height: number,
    ): [number, number] => [
      Math.max(-bbox[0], Math.min(width - bbox[2], dx)),
      Math.max(-bbox[1], Math.min(height - bbox[3], dy)),
    ],
    [],
  )

  /** 形状指针按下：只记录起点/原点，实际移动由 window pointermove 统一处理。 */
  const beginShapeDrag = useCallback(
    (
      uid: string,
      kind: DragKind,
      e: Konva.KonvaEventObject<MouseEvent | TouchEvent>,
      extra: { handle?: string; vertexIndex?: number } = {},
    ) => {
      if (tool !== 'select' || !image) return
      // 只响应左键；中键留给画布平移，右键不参与形状拖动
      const native = e.evt as MouseEvent
      if (typeof native.button === 'number' && native.button !== 0) return
      const p = eventToImage(e)
      const state = useEditor.getState()
      const ann = state.annotations.find((a) => a.uid === uid)
      if (!p || !ann) return
      e.cancelBubble = true
      // 形状拖动时不要让 Stage 同时开始平移
      const stage = e.target.getStage()
      stage?.stopDrag()
      dragRef.current = {
        uid,
        kind,
        start: p,
        originBbox: [...ann.bbox] as [number, number, number, number],
        originPolygon: ann.polygon.map((pt) => [...pt]),
        ...extra,
      }
      setGestureActive(true)
      state.select([uid])
      state.beginTransient()
    },
    [eventToImage, image, tool],
  )

  const deletePolygonVertex = useCallback(
    (uid: string, index: number, e: Konva.KonvaEventObject<Event>) => {
      e.cancelBubble = true
      const state = useEditor.getState()
      const ann = state.annotations.find((a) => a.uid === uid)
      if (!ann) return
      const next = ann.polygon.filter((_, i) => i !== index)
      if (next.length < 3) {
        // 多边形退化后没有合法几何可保存；按删除处理
        state.select([uid])
        state.deleteSelected()
        return
      }
      state.updateAnnotation(uid, {
        polygon: next,
        bbox: boundsOf(next),
      })
    },
    [],
  )

  // 形状拖动/缩放的全局指针监听：指针移出画布或移出小圆点也能继续。
  useEffect(() => {
    const onMove = (ev: PointerEvent) => {
      const pan = panRef.current
      if (pan) {
        ev.preventDefault()
        hasZoomed.current = true
        setPos({
          x: pan.x + (ev.clientX - pan.clientX),
          y: pan.y + (ev.clientY - pan.clientY),
        })
        return
      }
      const drag = dragRef.current
      if (!drag) return
      const p = clientToImage(ev.clientX, ev.clientY)
      if (!p) return
      ev.preventDefault()
      const state = useEditor.getState()
      const ann = state.annotations.find((a) => a.uid === drag.uid)
      const img = state.image
      if (!ann || !img) return

      let dx = p.x - drag.start.x
      let dy = p.y - drag.start.y

      if (drag.kind === 'box-move' && drag.originBbox) {
        ;[dx, dy] = clampDeltaToBox(dx, dy, drag.originBbox, img.width, img.height)
        const [x1, y1, x2, y2] = drag.originBbox
        state.updateAnnotationLive(drag.uid, {
          bbox: [x1 + dx, y1 + dy, x2 + dx, y2 + dy],
        })
        return
      }

      if (drag.kind === 'box-resize' && drag.originBbox && drag.handle) {
        let [x1, y1, x2, y2] = drag.originBbox
        if (drag.handle.includes('w')) x1 += dx
        if (drag.handle.includes('e')) x2 += dx
        if (drag.handle.includes('n')) y1 += dy
        if (drag.handle.includes('s')) y2 += dy
        const nx1 = Math.max(0, Math.min(img.width, x1))
        const nx2 = Math.max(0, Math.min(img.width, x2))
        const ny1 = Math.max(0, Math.min(img.height, y1))
        const ny2 = Math.max(0, Math.min(img.height, y2))
        const left = Math.min(nx1, nx2)
        const right = Math.max(nx1, nx2)
        const top = Math.min(ny1, ny2)
        const bottom = Math.max(ny1, ny2)
        if (right - left < 1 || bottom - top < 1) return
        state.updateAnnotationLive(drag.uid, { bbox: [left, top, right, bottom] })
        return
      }

      if (drag.originPolygon && drag.originPolygon.length >= 3) {
        let next: number[][]
        if (drag.kind === 'polygon-move') {
          const xs = drag.originPolygon.map((pt) => pt[0])
          const ys = drag.originPolygon.map((pt) => pt[1])
          dx = Math.max(-Math.min(...xs), Math.min(img.width - Math.max(...xs), dx))
          dy = Math.max(-Math.min(...ys), Math.min(img.height - Math.max(...ys), dy))
          next = drag.originPolygon.map((pt) => [pt[0] + dx, pt[1] + dy])
        } else if (drag.kind === 'vertex' && drag.vertexIndex != null) {
          const clamped = {
            x: Math.max(0, Math.min(img.width, p.x)),
            y: Math.max(0, Math.min(img.height, p.y)),
          }
          next = drag.originPolygon.map((pt) => [...pt])
          next[drag.vertexIndex] = [clamped.x, clamped.y]
        } else {
          return
        }
        state.updateAnnotationLive(drag.uid, {
          polygon: next,
          bbox: boundsOf(next),
        })
      }
    }

    const onUp = () => {
      if (panRef.current) {
        panRef.current = null
        setPanning(false)
        return
      }
      if (!dragRef.current) return
      dragRef.current = null
      setGestureActive(false)
      useEditor.getState().endTransient()
    }

    window.addEventListener('pointermove', onMove, { passive: false })
    window.addEventListener('pointerup', onUp)
    window.addEventListener('pointercancel', onUp)
    return () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      window.removeEventListener('pointercancel', onUp)
    }
  }, [clampDeltaToBox, clientToImage])

  // ---- 滚轮：Ctrl/Cmd 缩放；普通滚轮上下平移；Shift+滚轮左右平移 ----
  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault()
    const stage = stageRef.current
    if (!stage) return
    hasZoomed.current = true

    if (isZoomWheel(e.evt)) {
      const pointer = stage.getPointerPosition()
      if (!pointer) return
      const oldScale = stage.scaleX()
      const next = nextZoomScale(oldScale, e.evt.deltaY)
      const nextPos = zoomAtPoint(pointer, oldScale, next, { x: stage.x(), y: stage.y() })
      setScale(next)
      setPos(nextPos)
      return
    }

    const delta = wheelPanDelta(e.evt)
    setPos((p) => ({ x: p.x + delta.x, y: p.y + delta.y }))
  }

  // ---- 空白处按下 ----
  const onStageMouseDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    // 中键在任何模式下都是平移；形状自身只处理左键，事件会冒泡到这里
    if (e.evt.button === 1 && imageStatus === 'loaded') {
      e.evt.preventDefault()
      const stage = stageRef.current
      if (!stage) return
      panRef.current = {
        clientX: e.evt.clientX,
        clientY: e.evt.clientY,
        x: stage.x(),
        y: stage.y(),
      }
      setPanning(true)
      return
    }
    if (readOnly) return
    if (imageStatus !== 'loaded') return
    // 形状拖动/缩放手势进行中，不要再开始画框或平移
    if (dragRef.current) return
    // 空格按住时交给 Stage 拖动平移，不要加点/画框
    if (spaceDown) return
    // 只在点到空白（stage 自身或底图）时生效；形状自己会 cancelBubble
    const isBackground = e.target === e.target.getStage() || e.target.name() === 'base-image'
    if (!isBackground) return

    const p = toImageCoords()
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return

    if (tool === 'box' || tool === 'prompt_box') {
      const c = clampToImage(p)
      setDraftStart(c)
      setDraftBox([c.x, c.y, c.x, c.y])
    } else if (tool === 'polygon') {
      // 裁到图内：点到画布留白处时不要产生负坐标/越界点
      const c = clampToImage(p)
      // 同步更新 ref：dblclick/Enter 闭合时必须看到全部点
      const next = [...draftPolyRef.current, [c.x, c.y]]
      draftPolyRef.current = next
      setDraftPoly(next)
    } else if (tool === 'point') {
      if (samBusyRef.current) return
      const c = clampToImage(p)
      const next: SamPoint[] = [
        ...samPoints,
        { x: c.x, y: c.y, positive: !e.evt.shiftKey },
      ]
      setSamPoints(next)
      void runRefine(next, [])
    } else {
      clearSelection()
    }
  }

  const onStageMouseMove = () => {
    if (panRef.current) return
    if ((tool !== 'box' && tool !== 'prompt_box') || !draftStart) return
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
    if (panRef.current) return
    if (dragRef.current) return
    if ((tool !== 'box' && tool !== 'prompt_box') || !draftBox || !draftStart) return
    const [x1, y1, x2, y2] = draftBox
    setDraftBox(null)
    setDraftStart(null)
    // 太小的框多半是误点，直接忽略
    if (x2 - x1 < 3 || y2 - y1 < 3) return

    if (tool === 'prompt_box') {
      void runRefine([], [[x1, y1, x2, y2, true]])
      return
    }

    if (activeClassId == null) {
      showNotice('请先在右侧选择一个类别')
      return
    }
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

  const cursor = panning
    ? 'grabbing'
    : spaceDown
      ? 'grab'
      : readOnly
        ? 'grab'
        : tool === 'box' || tool === 'polygon' || tool === 'prompt_box'
          ? 'crosshair'
          : tool === 'point'
            ? 'cell'
            : 'default'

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
        width={stageSize.width}
        height={stageSize.height}
        scaleX={scale}
        scaleY={scale}
        x={pos.x}
        y={pos.y}
        draggable={
          imageStatus === 'loaded'
          && (readOnly || tool === 'select' || spaceDown)
          && !gestureActive
        }
        listening={imageStatus === 'loaded'}
        onWheel={onWheel}
        onMouseDown={onStageMouseDown}
        onMouseMove={onStageMouseMove}
        onMouseUp={onStageMouseUp}
        onDblClick={tool === 'polygon' ? finishPolygon : undefined}
        onDragEnd={(e) => {
          if (e.target === stageRef.current) {
            hasZoomed.current = true
            setPos({ x: e.target.x(), y: e.target.y() })
          }
        }}
        style={{ cursor }}
      >
        <Layer listening={false}>
          <Rect
            x={0}
            y={0}
            width={image.width}
            height={image.height}
            fill="#ffffff"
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

        {/* 图片没加载完之前不画 mask/标注，避免「标签先出现、图片后到」 */}
        {imageStatus === 'loaded' && (
          <Layer listening={false}>
            {maskCanvases.map((m) => (
              <KonvaImage
                key={m.uid}
                image={m.canvas}
                x={m.x}
                y={m.y}
                width={m.width}
                height={m.height}
                opacity={selected.includes(m.uid) ? 0.85 : 0.55}
              />
            ))}
          </Layer>
        )}

        {imageStatus === 'loaded' && (
        <Layer listening={!readOnly && !spaceDown && (tool === 'select' || tool === 'box')}>
          {annotations.map((a) =>
            a.polygon.length >= 3 ? (
              <Group key={a.uid}>
                {/* 多边形/mask 标注也把检测框画出来：细虚线、不接收事件，
                    仅用于看检测范围；多边形本身仍是可编辑主体。 */}
                <Rect
                  x={a.bbox[0]}
                  y={a.bbox[1]}
                  width={Math.max(0, a.bbox[2] - a.bbox[0])}
                  height={Math.max(0, a.bbox[3] - a.bbox[1])}
                  stroke={colorOf(a.classId)}
                  strokeWidth={(selected.includes(a.uid) ? 1.5 : 1) / scale}
                  dash={[6 / scale, 4 / scale]}
                  opacity={selected.includes(a.uid) ? 1 : 0.8}
                  listening={false}
                />
                <PolygonShape
                  annotation={a}
                  color={colorOf(a.classId)}
                  selected={selected.includes(a.uid)}
                  scale={scale}
                  draggable={tool === 'select'}
                  onStartMove={(e) => beginShapeDrag(a.uid, 'polygon-move', e)}
                  onStartVertex={(e, index) => beginShapeDrag(a.uid, 'vertex', e, { vertexIndex: index })}
                  onDeleteVertex={(e, index) => deletePolygonVertex(a.uid, index, e)}
                  onSelect={(additive) => select([a.uid], additive)}
                />
              </Group>
            ) : (
              <BoxShape
                key={a.uid}
                annotation={a}
                color={colorOf(a.classId)}
                selected={selected.includes(a.uid)}
                scale={scale}
                draggable={tool === 'select'}
                onStartMove={(e) => beginShapeDrag(a.uid, 'box-move', e)}
                onStartResize={(e, handle) => beginShapeDrag(a.uid, 'box-resize', e, { handle })}
                onSelect={(additive) => select([a.uid], additive)}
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
              stroke={DRAFT_COLOR}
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
                stroke={DRAFT_COLOR}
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
                  fill={DRAFT_COLOR}
                />
              ))}
            </Group>
          )}
        </Layer>
        )}

        {/* 交互式 SAM 的预览：mask + 轮廓 + 提示点。全部不接收事件，
            这样继续点击可以追加正/负样本点。 */}
        {imageStatus === 'loaded' && (samPoints.length > 0 || samResult) && (
          <Layer listening={false}>
            {samCanvases.map((mask, i) =>
              mask ? (
                <KonvaImage
                  key={`sam-mask-${i}`}
                  image={mask.canvas}
                  x={mask.x}
                  y={mask.y}
                  width={mask.width}
                  height={mask.height}
                  opacity={0.42}
                />
              ) : null,
            )}
            {samResult?.detections.map((det, i) => (
              <Group key={`sam-det-${i}`}>
                {det.polygon.length >= 3 ? (
                  <Line
                    points={det.polygon.flat()}
                    closed
                    fill={`${SAM_COLOR}33`}
                    stroke={SAM_COLOR}
                    strokeWidth={2 / scale}
                    dash={[8 / scale, 4 / scale]}
                  />
                ) : (
                  <Rect
                    x={det.bbox[0]}
                    y={det.bbox[1]}
                    width={det.bbox[2] - det.bbox[0]}
                    height={det.bbox[3] - det.bbox[1]}
                    stroke={SAM_COLOR}
                    strokeWidth={2 / scale}
                    dash={[8 / scale, 4 / scale]}
                  />
                )}
              </Group>
            ))}
            {samPoints.map((p, i) => (
              <Group key={`sam-point-${i}`}>
                <Circle
                  x={p.x}
                  y={p.y}
                  radius={5 / scale}
                  fill={p.positive ? '#4ade80' : '#ff6b6b'}
                  stroke="#ffffff"
                  strokeWidth={1.5 / scale}
                />
                <Circle
                  x={p.x}
                  y={p.y}
                  radius={9 / scale}
                  stroke={p.positive ? '#4ade80' : '#ff6b6b'}
                  strokeWidth={1 / scale}
                  opacity={0.5}
                />
              </Group>
            ))}
          </Layer>
        )}
      </Stage>

      {imageStatus === 'loading' && (
        <>
          {/* 缩略图先垫底：切换大图时立刻有画面，不再是一块黑 */}
          <img
            className="canvas-placeholder"
            src={thumbnailUrl || (image.id > 0 ? api.thumbnailUrl(image.id) : displayUrl)}
            alt=""
            aria-hidden
            onError={(e) => {
              e.currentTarget.style.display = 'none'
            }}
          />
          <div className="canvas-loading">
            <span className="spinner" />
            {mediaKind === 'video_frame' ? '分析帧加载中…' : '图片加载中…'}
          </div>
        </>
      )}
      {imageStatus === 'error' && (
        <div className="canvas-loading err">
          {mediaKind === 'video_frame' ? '分析帧加载失败' : '图片加载失败'}
        </div>
      )}

      <div className="canvas-hud">
        <span>{`${image.width}×${image.height}`}</span>
        <span>{`缩放 ${(scale * 100).toFixed(0)}%`}</span>
        <span>{`${annotations.length} 个标注`}</span>
        {!readOnly && annotationLoading && <span className="hint">标注加载中…</span>}
        {!readOnly && annotationError && (
          <>
            <span className="err small" title={annotationError}>标注加载失败</span>
            <button type="button" onClick={() => void reloadAnnotations()}>重试</button>
          </>
        )}
        {tool === 'polygon' && (
          <span className="hint">
            点击加点，双击 / Enter 闭合
            {draftPoly.length > 0 && `（${draftPoly.length} 点）`}
          </span>
        )}
        {tool === 'polygon' && (
          <button type="button" disabled={draftPoly.length < 3} onClick={finishPolygon}>
            完成多边形 (Enter)
          </button>
        )}
        {tool === 'point' && (
          <span className="hint">
            点击正样本，Shift+点击负样本；细小目标建议用框提示
            {samPoints.length > 0 && `（已 ${samPoints.length} 点）`}
          </span>
        )}
        {tool === 'prompt_box' && <span className="hint">拖出目标框，松开自动分割</span>}
        {(tool === 'point' || tool === 'polygon') && (
          <span className="muted">Backspace 撤销上一个点</span>
        )}
        <span className="muted">Ctrl+滚轮缩放 · 滚轮上下移动 · Shift+滚轮左右移动 · 空格/中键拖动</span>
        {samBusy && (
          <span className="hint">
            <span
              className="spinner"
              style={{ display: 'inline-block', width: 11, height: 11, marginRight: 5 }}
            />
            SAM 分割中…
          </span>
        )}
        {samResult && (
          <>
            <button type="button" onClick={adoptSam}>
              采用结果 (Enter)
            </button>
            <button
              type="button"
              onClick={() => {
                samSeqRef.current += 1
                setSamResult(null)
                setSamPoints([])
              }}
            >
              清除 (Esc)
            </button>
          </>
        )}
        {notice && <span className="hud-notice">{notice}</span>}
        <button type="button" onClick={fit}>
          适应窗口 (F)
        </button>
      </div>

      {legend.length > 0 && (
        <div className="canvas-legend" aria-label="当前图片标注颜色说明">
          <div className="canvas-legend-head">
            标注颜色
            <span>{legend.length} 类</span>
          </div>
          <ul>
            {legend.map((item) => (
              <li key={item.id}>
                <span className="canvas-legend-swatch" style={{ background: item.color }} />
                <LegendName
                  classId={item.id}
                  name={item.name}
                  onRename={onRenameClass}
                />
                <span className="canvas-legend-count">{item.count}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
