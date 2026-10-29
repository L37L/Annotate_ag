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
import { maskToCanvas } from '../../utils/rle'
import BoxShape from './BoxShape'
import PolygonShape from './PolygonShape'

type ImageStatus = 'idle' | 'loading' | 'loaded' | 'error'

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

const SAM_COLOR = '#f472b6'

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

  const { img, status: imageStatus } = useHtmlImage(
    image ? api.imageFileUrl(image.id) : null,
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

  const maskCanvases = useMaskCanvases(masks, annotations, colorOf)

  // SAM 预览 mask：返回的 mask 是本次新增的那一段，detection.mask_index 是绝对下标
  const samCanvases = useMemo(() => {
    if (!samResult) return []
    return samResult.detections.map((det) => {
      const local = det.mask_index - samResult.maskIndexBase
      if (local < 0 || local >= samResult.masks.length) return null
      try {
        return maskToCanvas(samResult.masks[local], SAM_COLOR)
      } catch {
        return null
      }
    })
  }, [samResult])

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
    hasZoomed.current = false
    setScale(s)
    setPos({
      x: (el.clientWidth - image.width * s) / 2,
      y: (el.clientHeight - image.height * s) / 2,
    })
  }, [image])

  useEffect(() => {
    fit()
  }, [fit, image?.id])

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
  }, [image?.id, tool])

  /** 调用 worker 的点/框提示分割。每次点击重算，worker 侧有特征缓存。 */
  const runRefine = useCallback(
    async (points: SamPoint[], boxes: [number, number, number, number, boolean][]) => {
      if (!image || samBusyRef.current) return
      const imageId = image.id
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
    [image, showNotice, tool],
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
      // 正在输入框里打字时不要抢快捷键
      if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return
      // 弹窗/拼图查看器打开时，画布快捷键让位
      if (document.querySelector('.modal-backdrop, .sheet-viewer')) return

      // 空格按住 = 临时平移；不要拦截按钮上的空格（那是键盘激活按钮）
      if (e.code === 'Space' && target?.tagName !== 'BUTTON') {
        e.preventDefault()
        setSpaceDown(true)
        return
      }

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
        // Shift+B 是 SAM 框提示，和手动画框区分开
        setTool(e.shiftKey ? 'prompt_box' : 'box')
      } else if (e.key === 'g' || e.key === 'G') setTool('polygon')
      else if (e.key === 's' || e.key === 'S') setTool('point')
      else if (e.key === 'f' || e.key === 'F') fit()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [
    adoptSam, clearSelection, deleteSelected, finishPolygon, fit, redo,
    runRefine, samPoints, samResult, setTool, tool, undo,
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

  // ---- 滚轮缩放 ----
  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault()
    const stage = stageRef.current
    if (!stage) return
    const oldScale = stage.scaleX()
    const pointer = stage.getPointerPosition()
    if (!pointer) return

    hasZoomed.current = true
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
    if (imageStatus !== 'loaded') return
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

  const cursor = spaceDown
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
        draggable={imageStatus === 'loaded' && (tool === 'select' || spaceDown)}
        listening={imageStatus === 'loaded'}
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

        {/* 图片没加载完之前不画 mask/标注，避免「标签先出现、图片后到」 */}
        {imageStatus === 'loaded' && (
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
        )}

        {imageStatus === 'loaded' && (
        <Layer listening={!spaceDown && (tool === 'select' || tool === 'box')}>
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
        )}

        {/* 交互式 SAM 的预览：mask + 轮廓 + 提示点。全部不接收事件，
            这样继续点击可以追加正/负样本点。 */}
        {imageStatus === 'loaded' && (samPoints.length > 0 || samResult) && (
          <Layer listening={false}>
            {samCanvases.map((canvas, i) =>
              canvas ? (
                <KonvaImage
                  key={`sam-mask-${i}`}
                  image={canvas}
                  x={0}
                  y={0}
                  width={image.width}
                  height={image.height}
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
            src={api.thumbnailUrl(image.id)}
            alt=""
            aria-hidden
            onError={(e) => {
              e.currentTarget.style.display = 'none'
            }}
          />
          <div className="canvas-loading">
            <span className="spinner" />
            图片加载中…
          </div>
        </>
      )}
      {imageStatus === 'error' && (
        <div className="canvas-loading err">图片加载失败</div>
      )}

      <div className="canvas-hud">
        <span>{`${image.width}×${image.height}`}</span>
        <span>{`缩放 ${(scale * 100).toFixed(0)}%`}</span>
        <span>{`${annotations.length} 个标注`}</span>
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
        <span className="muted">空格拖动平移</span>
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
    </div>
  )
}
