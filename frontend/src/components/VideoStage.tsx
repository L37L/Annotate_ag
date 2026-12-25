import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import { api } from '../api/client'
import type {
  Rle,
  VideoFrameAnnotation,
  VideoOverlayAnnotation,
  VideoPlaybackTiming,
  VideoRow,
} from '../api/types'
import { decodeMaskPixelsScaled, maskToCanvas } from '../utils/rle'

export type InteractivePromptPayload =
  | { mode: 'box'; box: [number, number, number, number] }
  | { mode: 'points'; points: { x: number; y: number; label: number }[] }

export interface VideoStageHandle {
  seekFrame: (frameIndex: number, keepPlaying?: boolean) => void
  play: () => void
  pause: () => void
}

export interface VideoStageProps {
  video: VideoRow
  frameIndex: number
  onFrameChange: (frameIndex: number) => void
  annotations: VideoFrameAnnotation[]
  /** annotations 对应的帧号；与 frameIndex 不一致时暂停绘制先保留上一帧叠层，避免错配 */
  annotationsFrame?: number | null
  selectedTrackId: number | null
  onSelectTrack: (trackId: number | null) => void
  promptMode: 'box' | 'points' | null
  promptLabel: string
  submittingPrompt: boolean
  onSubmitPrompt: (payload: InteractivePromptPayload) => void
  onCancelPrompt: () => void
  onPlayingChange?: (playing: boolean) => void
  onProxyStarted?: () => void
  overlayRevision?: number | string
}

interface SourcePoint {
  x: number
  y: number
  label: number
}

const MASK_CACHE_LIMIT = 400
const OVERLAY_CHUNK_CACHE_LIMIT = 10
const OVERLAY_INFLIGHT_LIMIT = 2
const PLAYBACK_MASK_MAX_SIDE = 320
const OVERLAY_RETRY_MS = 800

function analysisFps(video: VideoRow): number {
  return Number(video.analysis_fps || video.fps || 25) || 25
}

function frameToTime(
  video: VideoRow,
  frameIndex: number,
  timing: VideoPlaybackTiming | null = null,
): number {
  const idx = Math.max(0, Math.floor(frameIndex))
  if (timing && timing.seek_times.length > 0) {
    const raw = Number(timing.seek_times[Math.min(idx, timing.seek_times.length - 1)])
    if (Number.isFinite(raw)) return Math.max(0, raw)
  }
  const fps = analysisFps(video)
  const t = Number(video.start_sec || 0) + frameIndex / fps
  const max = Number(video.end_sec ?? video.duration ?? 0) || Number(video.duration || 0)
  if (max > 0) return Math.max(0, Math.min(t, Math.max(0, max - 0.001)))
  return Math.max(0, t)
}

const FRAME_TIME_EPS = 1e-3
// 程序 seek 的保护窗口：超时仍未等到 seeked 就放弃 pending，避免永久抑制帧号回报。
const PENDING_SEEK_TTL_MS = 2000

function timeToFrame(
  video: VideoRow,
  time: number,
  timing: VideoPlaybackTiming | null = null,
): number {
  const last = Math.max(0, Number(video.analysis_frame_count || 1) - 1)
  if (timing && timing.start_times.length > 0) {
    // start_times[i] 是分析帧 i 对应播放帧的起始 PTS：找最后一个 <= time 的边界。
    const arr = timing.start_times
    const capped = Math.min(last, arr.length - 1)
    if (time < arr[0] - FRAME_TIME_EPS) return 0
    let lo = 0
    let hi = capped
    // 加一个略大于浮点误差的 epsilon，避免 mediaTime 与起始 PTS 刚好相等时落到上一帧。
    const probe = time + FRAME_TIME_EPS
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1
      if (arr[mid] <= probe) lo = mid
      else hi = mid - 1
    }
    return Math.max(0, Math.min(last, lo))
  }
  const fps = analysisFps(video)
  const start = Number(video.start_sec || 0)
  return Math.max(0, Math.min(last, Math.floor((time - start) * fps + FRAME_TIME_EPS)))
}

function normalizeBox(a: number, b: number, max: number): [number, number] {
  const lo = Math.max(0, Math.min(a, b))
  const hi = Math.min(max, Math.max(a, b))
  return [lo, hi]
}

/**
 * 视频播放器 + 当前帧叠加层。
 *
 * 视频用原生 <video> 播放（后端 /stream 支持 Range，优先代理），
 * 标注叠加用独立 Canvas 对齐到视频实际渲染区域；暂停时按当前帧按需拉
 * mask RLE，播放时按帧块批量拉 bbox + RLE，并用 requestVideoFrameCallback
 * 跟随浏览器呈现的 mediaTime 逐帧绘制框与降采样后的掩码。
 */
const VideoStage = forwardRef<VideoStageHandle, VideoStageProps>(function VideoStage(
  {
    video,
    frameIndex,
    onFrameChange,
    annotations,
    annotationsFrame,
    selectedTrackId,
    onSelectTrack,
    promptMode,
    promptLabel,
    submittingPrompt,
    onSubmitPrompt,
    onCancelPrompt,
    onPlayingChange,
    onProxyStarted,
    overlayRevision = 0,
  },
  ref,
) {
  const viewportRef = useRef<HTMLDivElement | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const lastReportedRef = useRef(frameIndex)
  const playingRef = useRef(false)
  const pendingSeekRef = useRef<{ frame: number; time: number; at: number } | null>(null)
  const maskCacheRef = useRef<Map<string, Rle | null>>(new Map())
  const [playing, setPlaying] = useState(false)
  const [rate, setRate] = useState(1)
  const [mediaError, setMediaError] = useState('')
  const [reloadNonce, setReloadNonce] = useState(0)
  const [regenerating, setRegenerating] = useState(false)
  const [autoMuted, setAutoMuted] = useState(false)
  const [maskTick, setMaskTick] = useState(0)
  const [layoutTick, setLayoutTick] = useState(0)
  const [timing, setTiming] = useState<VideoPlaybackTiming | null>(null)
  // 播放中 seek 后重建 rVFC 链：部分浏览器会丢弃 seek 时挂起的视频帧回调
  const [playbackEpoch, setPlaybackEpoch] = useState(0)
  const [draftBox, setDraftBox] = useState<[number, number, number, number] | null>(null)
  const [points, setPoints] = useState<SourcePoint[]>([])
  const [pointLabel, setPointLabel] = useState(1)
  const dragStartRef = useRef<{ x: number; y: number } | null>(null)
  // 播放叠层：按约 1 秒的帧块批量拉取 bbox + RLE mask，播放时每帧直接重绘 Canvas
  const overlayCacheRef = useRef<Map<number, Map<number, VideoOverlayAnnotation[]>>>(new Map())
  const overlayInflightRef = useRef<Set<number>>(new Set())
  const overlayFailedAtRef = useRef<Map<number, number>>(new Map())
  const overlayGenRef = useRef(0)
  const playbackFrameRef = useRef(-1)
  // 最近一次由 requestVideoFrameCallback / rAF 确认正在呈现的帧号，用于暂停/侧栏同步
  const presentedFrameRef = useRef(-1)
  // 播放叠层复用一个离屏低分辨率 canvas，逐帧写 mask，避免每帧创建大量 canvas
  const playbackScratchRef = useRef<HTMLCanvasElement | null>(null)
  const playbackScratchImageRef = useRef<ImageData | null>(null)
  const drawPlaybackRef = useRef<(frame: number) => void>(() => undefined)

  const clearOverlayCanvas = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.save()
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.restore()
  }, [])

  const sourceWidth = Number(video.width || 0) || 1
  const sourceHeight = Number(video.height || 0) || 1
  const maxFrame = Math.max(0, Number(video.analysis_frame_count || 1) - 1)
  const overlayChunkFrames = Math.max(
    12,
    Math.min(60, Math.round(analysisFps(video) || 30)),
  )
  const proxyReady = video.proxy_state === 'ready'
  const browserPlayable = video.browser_playable !== false
  const canPlay = proxyReady || browserPlayable
  const streamVersion = `${video.stream_version || `${video.proxy_state || 'none'}-${video.updated_at || 0}`}-${reloadNonce}`
  const prevCanPlayRef = useRef(canPlay)
  const prevProxyReadyRef = useRef(proxyReady)
  const autoPlayOnReadyRef = useRef(false)
  // 在 render 阶段同步记录「等待代理 -> 可播放」/「源视频 -> 代理」的切换：
  // onLoadedMetadata 可能在 passive effect 之前触发，放到 effect 里会错过自动起播。
  // 若源视频原本正在播放、代理就绪后重挂载，也应继续从当前帧播放。
  if (prevProxyReadyRef.current !== proxyReady) {
    if (proxyReady && (playing || !prevCanPlayRef.current)) {
      autoPlayOnReadyRef.current = true
    }
    prevProxyReadyRef.current = proxyReady
  }
  if (prevCanPlayRef.current !== canPlay) {
    if (!prevCanPlayRef.current && canPlay && video.proxy_state === 'ready') {
      autoPlayOnReadyRef.current = true
    }
    if (!canPlay) autoPlayOnReadyRef.current = false
    prevCanPlayRef.current = canPlay
  }

  const reportFrame = useCallback(
    (fi: number) => {
      const clamped = Math.max(0, Math.min(maxFrame, fi))
      if (clamped !== lastReportedRef.current) {
        lastReportedRef.current = clamped
        onFrameChange(clamped)
      }
    },
    [maxFrame, onFrameChange],
  )

  /**
   * 程序化 seek：记录目标帧与目标时间，避免浏览器 seeked/ended 事件把帧号
   * 改回旧值或最后一帧；同时把目标时间限制在媒体末尾之前，防止暂停时定位
   * 靠近结尾触发 ended 自锁。
   */
  const applyVideoSeek = useCallback(
    (v: HTMLVideoElement, frame: number): number => {
      const clamped = Math.max(0, Math.min(maxFrame, Math.floor(frame)))
      const target = frameToTime(video, clamped, timing)
      if (!Number.isFinite(target)) return clamped
      let safe = Math.max(0, target)
      const duration = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : 0
      if (duration > 0) {
        const fps = Math.max(0.1, analysisFps(video))
        const guard = Math.min(0.25, Math.max(0.02, 0.5 / fps))
        const lastSafe = Math.max(0, duration - guard)
        if (safe >= duration - 1e-3 || safe > lastSafe) safe = lastSafe
      }
      const sameTime = Math.abs(v.currentTime - safe) <= 1e-3
      const pending = pendingSeekRef.current
      if (sameTime) {
        if (
          pending &&
          pending.frame === clamped &&
          Date.now() - pending.at < PENDING_SEEK_TTL_MS
        ) {
          return clamped
        }
        pendingSeekRef.current = null
        return clamped
      }
      pendingSeekRef.current = { frame: clamped, time: safe, at: Date.now() }
      v.currentTime = safe
      return clamped
    },
    [maxFrame, timing, video],
  )

  // 拉取实际播放文件（代理/源视频）的帧时序映射；代理就绪/切换源后重新获取。
  useEffect(() => {
    if (!canPlay) {
      setTiming(null)
      return
    }
    let cancelled = false
    setTiming(null)
    void api
      .getVideoTiming(video.id)
      .then((res) => {
        if (cancelled) return
        if (
          res &&
          Array.isArray(res.start_times) &&
          Array.isArray(res.seek_times) &&
          res.start_times.length > 0 &&
          res.start_times.length === res.seek_times.length
        ) {
          setTiming(res)
        }
      })
      .catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [video.id, video.analysis_frame_count, streamVersion, canPlay])

  // 父组件切帧（时间轴、轨道定位、上/下一帧）时同步 <video>。
  // 播放中绝不能根据回报的帧号回写 currentTime：回报到父组件再回流有延迟，
  // currentTime 已前进，回写会反复 seek 导致明显卡顿；仅在暂停时对齐。
  useEffect(() => {
    const v = videoRef.current
    if (!v || playing || playingRef.current) return
    if (frameIndex !== lastReportedRef.current) lastReportedRef.current = frameIndex
    if (v.readyState < 1) {
      // metadata 还没加载完，由 onLoadedMetadata 应用 frameIndex
      lastReportedRef.current = frameIndex
      return
    }
    if (v.seeking) return
    const pending = pendingSeekRef.current
    if (pending) {
      if (pending.frame === frameIndex && Date.now() - pending.at < PENDING_SEEK_TTL_MS) {
        return
      }
      pendingSeekRef.current = null
    }
    if (timing && timing.start_times.length > 0) {
      const idx = Math.max(0, Math.min(timing.start_times.length - 1, frameIndex))
      const lo = Number(timing.start_times[idx])
      const hiRaw =
        idx + 1 < timing.start_times.length
          ? Number(timing.start_times[idx + 1])
          : NaN
      const t = v.currentTime
      // 当前时间已落在该分析帧对应的播放区间内就不要 seek；否则跳到帧中心。
      // 这样既能在时序映射刚到/旧 seek 落在上一帧时自动纠正，也不会在暂停时
      // 因为 currentTime 偏离帧中心半帧而把画面往回跳。
      const inside =
        Number.isFinite(lo) &&
        t >= lo - FRAME_TIME_EPS &&
        (!Number.isFinite(hiRaw) || t < hiRaw - 1e-4)
      if (!inside) applyVideoSeek(v, frameIndex)
      return
    }
    const target = frameToTime(video, frameIndex, timing)
    const fps = analysisFps(video)
    if (Math.abs(v.currentTime - target) > Math.min(1.1 / fps, 0.25)) {
      applyVideoSeek(v, frameIndex)
    }
  }, [frameIndex, video, maxFrame, playing, timing, applyVideoSeek])

  // 播放中定时向父组件汇报帧号（限速约 10 次/秒，避免高频重渲染）。
  // 优先使用 rVFC 回调确认的呈现帧号，而不是可能领先于画面的 currentTime。
  useEffect(() => {
    if (!playing) return
    let raf = 0
    let lastEmit = 0
    const tick = (now: number) => {
      const v = videoRef.current
      if (v && now - lastEmit > 100) {
        lastEmit = now
        const fi =
          presentedFrameRef.current >= 0
            ? presentedFrameRef.current
            : timeToFrame(video, v.currentTime, timing)
        reportFrame(fi)
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, reportFrame, video, timing])

  useEffect(() => {
    onPlayingChange?.(playing)
  }, [playing, onPlayingChange])

  useEffect(() => {
    const v = videoRef.current
    if (v) v.playbackRate = rate
  }, [rate])

  useEffect(() => {
    playingRef.current = playing
  }, [playing])

  useEffect(() => {
    setMediaError('')
    setPlaying(false)
    playingRef.current = false
    setAutoMuted(false)
    presentedFrameRef.current = -1
    pendingSeekRef.current = null
  }, [video.id, streamVersion])


  // 交互提示模式切换时清空草稿
  useEffect(() => {
    setDraftBox(null)
    setPoints([])
    setPointLabel(1)
    dragStartRef.current = null
  }, [promptMode])

  const seekFrame = useCallback(
    (fi: number, keepPlaying = false) => {
      const v = videoRef.current
      const clamped = Math.max(0, Math.min(maxFrame, Math.floor(fi)))
      const wasPlaying = Boolean(keepPlaying && v && !v.paused && !v.ended)
      const changed = clamped !== lastReportedRef.current
      if (v) {
        if (!wasPlaying) {
          if (!v.paused) v.pause()
        }
        if (v.readyState >= 1) {
          applyVideoSeek(v, clamped)
        } else {
          // metadata 未加载时记录目标帧，由 onLoadedMetadata 应用
          pendingSeekRef.current = { frame: clamped, time: 0, at: Date.now() }
        }
      }
      lastReportedRef.current = clamped
      presentedFrameRef.current = clamped
      if (changed) {
        // 目标帧叠层尚未就绪时先清掉旧帧残影，避免新画面配旧框/旧掩码。
        clearOverlayCanvas()
        if (wasPlaying) playbackFrameRef.current = -1
      }
      onFrameChange(clamped)
      // 时间轴跳转时如果正在播放，保持播放状态从新位置继续；
      // 逐帧/定位等操作仍保持暂停，便于检查当前帧。
      if (wasPlaying && v) {
        setPlaybackEpoch((x) => x + 1)
        void v.play().catch(() => undefined)
      }
    },
    [applyVideoSeek, clearOverlayCanvas, maxFrame, onFrameChange],
  )

  useImperativeHandle(
    ref,
    () => ({
      seekFrame,
      play: () => void videoRef.current?.play().catch(() => undefined),
      pause: () => videoRef.current?.pause(),
    }),
    [seekFrame],
  )

  // 轨道/标注变化或切换视频后丢弃播放叠层缓存，避免播放到旧结果
  useEffect(() => {
    overlayGenRef.current += 1
    overlayCacheRef.current.clear()
    overlayInflightRef.current.clear()
    overlayFailedAtRef.current.clear()
    playbackScratchRef.current = null
    playbackScratchImageRef.current = null
    playbackFrameRef.current = -1
  }, [video.id, overlayRevision])

  const ensureOverlayChunk = useCallback(
    (chunkIndex: number) => {
      if (chunkIndex < 0) return
      const start = chunkIndex * overlayChunkFrames
      if (start > maxFrame) return
      const cache = overlayCacheRef.current
      if (cache.has(chunkIndex)) return
      const inflight = overlayInflightRef.current
      if (inflight.has(chunkIndex)) return
      if (inflight.size >= OVERLAY_INFLIGHT_LIMIT) return
      const failedAt = overlayFailedAtRef.current.get(chunkIndex)
      if (failedAt && Date.now() - failedAt < OVERLAY_RETRY_MS) return
      const end = Math.min(maxFrame, start + overlayChunkFrames - 1)
      const gen = overlayGenRef.current
      inflight.add(chunkIndex)
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null
      const timeoutId = controller
        ? window.setTimeout(() => controller.abort(), 6000)
        : 0
      void api
        .getVideoOverlay(
          video.id,
          start,
          end,
          {
            signal: controller?.signal,
            maskMaxSide: PLAYBACK_MASK_MAX_SIDE,
          },
        )
        .then((res) => {
          if (gen !== overlayGenRef.current) return
          const frameMap = new Map<number, VideoOverlayAnnotation[]>()
          for (const [k, arr] of Object.entries(res.frames || {})) {
            frameMap.set(Number(k), arr)
          }
          cache.set(chunkIndex, frameMap)
          overlayFailedAtRef.current.delete(chunkIndex)
          while (cache.size > OVERLAY_CHUNK_CACHE_LIMIT) {
            const currentChunk = Math.floor(
              Math.max(0, playbackFrameRef.current) / overlayChunkFrames,
            )
            let evict: number | null = null
            let farthest = -1
            for (const key of cache.keys()) {
              if (key === chunkIndex || key === currentChunk) continue
              const dist = Math.abs(key - currentChunk)
              if (dist > farthest) {
                farthest = dist
                evict = key
              }
            }
            if (evict === null) break
            cache.delete(evict)
          }
          const cur = playbackFrameRef.current
          const v = videoRef.current
          if (cur >= start && cur <= end && v && !v.paused) {
            drawPlaybackRef.current(cur)
          }
        })
        .catch(() => {
          if (gen === overlayGenRef.current) {
            overlayFailedAtRef.current.set(chunkIndex, Date.now())
          }
        })
        .finally(() => {
          if (timeoutId) window.clearTimeout(timeoutId)
          if (gen === overlayGenRef.current) inflight.delete(chunkIndex)
        })
    },
    [maxFrame, overlayChunkFrames, video.id],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable)) return
      if (promptMode) return
      if (e.code === 'Space') {
        e.preventDefault()
        const v = videoRef.current
        if (!v) return
        if (v.paused) void v.play().catch(() => undefined)
        else v.pause()
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        seekFrame(lastReportedRef.current - 1)
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        seekFrame(lastReportedRef.current + 1)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [promptMode, seekFrame])

  // 布局变化时重绘
  useEffect(() => {
    const el = viewportRef.current
    if (!el || typeof ResizeObserver === 'undefined') return
    const onResize = () => setLayoutTick((v) => v + 1)
    const ro = new ResizeObserver(onResize)
    ro.observe(el)
    window.addEventListener('resize', onResize)
    return () => {
      ro.disconnect()
      window.removeEventListener('resize', onResize)
    }
  }, [])

  // 暂停时为当前帧可见轨道加载 mask（有缓存，LRU 上限）
  useEffect(() => {
    if (playing) return
    if (
      annotationsFrame !== undefined &&
      annotationsFrame !== null &&
      annotationsFrame !== frameIndex
    ) {
      return
    }
    let cancelled = false
    const cache = maskCacheRef.current
    const missing = annotations.filter((a) => {
      if (!a.has_mask) return false
      const key = `${a.track_id}:${a.frame_index}`
      return !cache.has(key)
    })
    if (missing.length === 0) return
    void Promise.all(
      missing.map(async (a) => {
        const key = `${a.track_id}:${a.frame_index}`
        try {
          const res = await api.getVideoTrackMask(a.track_id, a.frame_index)
          cache.set(key, res.rle ?? null)
        } catch {
          // mask 缺失/失败时仍展示框和标签，不反复重试
          cache.set(key, null)
        }
      }),
    ).then(() => {
      if (cancelled) return
      while (cache.size > MASK_CACHE_LIMIT) {
        const first = cache.keys().next().value
        if (first === undefined) break
        cache.delete(first)
      }
      setMaskTick((v) => v + 1)
    })
    return () => {
      cancelled = true
    }
  }, [annotations, annotationsFrame, frameIndex, playing])

  // 高亮当前帧选中轨道时，如果它没有 mask 也要保证重绘
  useEffect(() => {
    setMaskTick((v) => v + 1)
  }, [selectedTrackId, annotations, draftBox, points, promptMode, layoutTick])

  // 核心绘制：暂停时画当前帧标注，播放时由 rAF 按视频帧调用并复用已缓存的 mask canvas
  const paintScene = useCallback(
    (
      items: Array<VideoFrameAnnotation | VideoOverlayAnnotation>,
      fromPlayback: boolean,
    ) => {
      const canvas = canvasRef.current
      const v = videoRef.current
      const viewport = viewportRef.current
      if (!canvas || !v || !viewport) return
      const viewRect = viewport.getBoundingClientRect()
      const vr = v.getBoundingClientRect()
      const width = vr.width
      const height = vr.height
      if (width <= 0 || height <= 0) {
        canvas.width = 0
        canvas.height = 0
        return
      }
      const left = vr.left - viewRect.left
      const top = vr.top - viewRect.top
      canvas.style.left = `${left}px`
      canvas.style.top = `${top}px`
      canvas.style.width = `${width}px`
      canvas.style.height = `${height}px`
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const pw = Math.max(1, Math.round(width * dpr))
      const ph = Math.max(1, Math.round(height * dpr))
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw
        canvas.height = ph
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, width, height)

      const sx = width / sourceWidth
      const sy = height / sourceHeight

      // 1) mask 填充
      if (fromPlayback) {
        for (const raw of items) {
          const a = raw as VideoOverlayAnnotation
          if (
            !a.has_mask ||
            !a.rle ||
            !(a.mask_width > 0) ||
            !(a.mask_height > 0)
          ) {
            continue
          }
          const selected = a.track_id === selectedTrackId
          const color = a.class_color || '#22d3ee'
          const px = decodeMaskPixelsScaled(
            a.rle,
            color,
            selected ? 0.6 : 0.36,
            PLAYBACK_MASK_MAX_SIDE,
          )
          if (!px || !(px.gridWidth > 0) || !(px.gridHeight > 0)) continue
          let scratch = playbackScratchRef.current
          if (!scratch) {
            scratch = document.createElement('canvas')
            playbackScratchRef.current = scratch
          }
          if (scratch.width !== px.width || scratch.height !== px.height) {
            scratch.width = px.width
            scratch.height = px.height
            playbackScratchImageRef.current = null
          }
          const sctx = scratch.getContext('2d')
          if (!sctx) continue
          let img = playbackScratchImageRef.current
          if (!img || img.width !== px.width || img.height !== px.height) {
            img = sctx.createImageData(px.width, px.height)
            playbackScratchImageRef.current = img
          }
          img.data.set(px.data)
          sctx.putImageData(img, 0, 0)
          const mx = width / px.gridWidth
          const my = height / px.gridHeight
          ctx.drawImage(
            scratch,
            px.x * mx,
            px.y * my,
            px.width * mx,
            px.height * my,
          )
        }
      } else {
        const cache = maskCacheRef.current
        for (const raw of items) {
          const a = raw as VideoFrameAnnotation
          const key = `${a.track_id}:${a.frame_index}`
          const rle = cache.get(key)
          const color = a.class_color || '#22d3ee'
          if (rle && a.mask_width > 0 && a.mask_height > 0) {
            const mc = maskToCanvas(
              rle,
              color,
              a.track_id === selectedTrackId ? 0.6 : 0.36,
            )
            if (mc.width > 0 && mc.height > 0) {
              const mx = width / a.mask_width
              const my = height / a.mask_height
              ctx.drawImage(
                mc.canvas,
                mc.x * mx,
                mc.y * my,
                mc.width * mx,
                mc.height * my,
              )
            }
          }
        }
      }

      // 2) 框 + 类别/轨道标签
      for (const a of items) {
        const [x1, y1, x2, y2] = a.bbox
        const selected = a.track_id === selectedTrackId
        const color = a.class_color || '#22d3ee'
        const dx = x1 * sx
        const dy = y1 * sy
        const dw = Math.max(1, (x2 - x1) * sx)
        const dh = Math.max(1, (y2 - y1) * sy)
        ctx.lineWidth = selected ? 3 : 1.5
        ctx.strokeStyle = selected ? '#ffffff' : color
        ctx.strokeRect(dx, dy, dw, dh)
        if (selected) {
          ctx.lineWidth = 1
          ctx.strokeStyle = color
          ctx.strokeRect(dx - 2, dy - 2, dw + 4, dh + 4)
        }
        const label = `${a.class_name || `类${a.class_id}`} #${a.track_id}`
        ctx.font = '11px ui-sans-serif, system-ui, sans-serif'
        const textW = ctx.measureText(label).width
        const ly = Math.max(0, dy - 16)
        ctx.fillStyle = 'rgba(0,0,0,0.72)'
        ctx.fillRect(dx, ly, textW + 8, 16)
        ctx.fillStyle = color
        ctx.fillText(label, dx + 4, ly + 12)
      }

      // 3) 交互新增草稿（仅暂停编辑时显示）
      if (!fromPlayback && promptMode === 'box' && draftBox) {
        const [bx1, by1, bx2, by2] = draftBox
        ctx.save()
        ctx.setLineDash([6, 4])
        ctx.lineWidth = 2
        ctx.strokeStyle = '#facc15'
        ctx.fillStyle = 'rgba(250, 204, 21, 0.12)'
        const dx = bx1 * sx
        const dy = by1 * sy
        const dw = (bx2 - bx1) * sx
        const dh = (by2 - by1) * sy
        ctx.fillRect(dx, dy, dw, dh)
        ctx.strokeRect(dx, dy, dw, dh)
        ctx.restore()
      }
      if (!fromPlayback && promptMode === 'points') {
        for (const p of points) {
          const px = p.x * sx
          const py = p.y * sy
          ctx.beginPath()
          ctx.arc(px, py, 5, 0, Math.PI * 2)
          ctx.fillStyle = p.label > 0 ? '#22c55e' : '#ef4444'
          ctx.fill()
          ctx.lineWidth = 2
          ctx.strokeStyle = '#ffffff'
          ctx.stroke()
          ctx.font = 'bold 12px ui-sans-serif, system-ui, sans-serif'
          ctx.fillStyle = '#ffffff'
          ctx.fillText(p.label > 0 ? '+' : '−', px - 3, py + 4)
        }
      }
    },
    [
      selectedTrackId,
      promptMode,
      draftBox,
      points,
      sourceWidth,
      sourceHeight,
    ],
  )

  // 暂停时绘制当前帧标注（mask 加载完成后 maskTick 会触发重绘）
  useEffect(() => {
    if (playing) return
    if (
      annotationsFrame !== undefined &&
      annotationsFrame !== null &&
      annotationsFrame !== frameIndex
    ) {
      // 当前帧标注还在加载：保留上一帧画面叠层（刚暂停时正好匹配），
      // 不把旧帧的框/标签画到新画面上。
      return
    }
    paintScene(annotations, false)
  }, [
    annotations,
    annotationsFrame,
    frameIndex,
    selectedTrackId,
    maskTick,
    layoutTick,
    playing,
    promptMode,
    draftBox,
    points,
    paintScene,
  ])

  const drawPlaybackFrame = useCallback(
    (fi: number) => {
      const chunkIndex = Math.floor(fi / overlayChunkFrames)
      const chunk = overlayCacheRef.current.get(chunkIndex)
      if (!chunk) {
        // 当前帧块尚未拉取时清掉上一位置残留的叠层，等帧块到达再绘制，
        // 避免画面已经前进而框/掩码停在旧帧。
        clearOverlayCanvas()
        return
      }
      paintScene(chunk.get(fi) ?? [], true)
    },
    [clearOverlayCanvas, overlayChunkFrames, paintScene],
  )
  useEffect(() => {
    drawPlaybackRef.current = drawPlaybackFrame
  }, [drawPlaybackFrame])

  // 暂停定位后立即预取当前与下一帧块，点击播放时叠层立即跟上画面
  useEffect(() => {
    if (playing) return
    const fi = Math.max(0, Math.min(maxFrame, frameIndex))
    const ci = Math.floor(fi / overlayChunkFrames)
    ensureOverlayChunk(ci)
    ensureOverlayChunk(ci + 1)
  }, [frameIndex, playing, overlayChunkFrames, maxFrame, ensureOverlayChunk, overlayRevision])

  // 播放叠层循环：用 requestVideoFrameCallback 跟随浏览器真正呈现的视频帧
  // （mediaTime），避免用 rAF + currentTime 预判导致标签/掩码比画面快或慢一帧。
  // rVFC 链必须可自愈：seek 可能让浏览器丢弃挂起的回调，绘制异常也不能中断循环，
  // 否则视频继续播而叠层永久停在空白/旧帧。
  useEffect(() => {
    if (!playing) return
    playbackFrameRef.current = -1
    presentedFrameRef.current = -1
    let raf = 0
    let rvfcHandle: number | null = null
    let rvfcToken = 0
    let waitingFrame = false
    let lastFrameAt = performance.now()
    let cancelled = false
    type FrameVideo = HTMLVideoElement & {
      requestVideoFrameCallback?: (
        cb: (now: number, meta: { mediaTime?: number }) => void,
      ) => number
      cancelVideoFrameCallback?: (handle: number) => void
    }
    const currentVideo = () => videoRef.current as FrameVideo | null
    const consume = (time: number) => {
      if (cancelled) return
      const pending = pendingSeekRef.current
      if (pending) {
        if (Date.now() - pending.at < PENDING_SEEK_TTL_MS) return
        pendingSeekRef.current = null
      }
      try {
        const fi = timeToFrame(video, time, timing)
        if (fi === playbackFrameRef.current) return
        playbackFrameRef.current = fi
        presentedFrameRef.current = fi
        const ci = Math.floor(fi / overlayChunkFrames)
        ensureOverlayChunk(ci)
        ensureOverlayChunk(ci + 1)
        ensureOverlayChunk(ci + 2)
        drawPlaybackRef.current(fi)
      } catch (err) {
        // 某一帧绘制失败时记录但不终止播放同步链，下一帧继续尝试。
        console.error('绘制视频叠层失败', err)
      }
    }
    const cancelPendingRvfc = () => {
      rvfcToken += 1
      waitingFrame = false
      if (rvfcHandle !== null) {
        const el = currentVideo()
        try {
          el?.cancelVideoFrameCallback?.(rvfcHandle)
        } catch {
          // 忽略卸载/重挂载时的取消失败
        }
        rvfcHandle = null
      }
    }
    const armRvfc = () => {
      if (cancelled || waitingFrame) return
      const el = currentVideo()
      if (!el || typeof el.requestVideoFrameCallback !== 'function') return
      const token = ++rvfcToken
      waitingFrame = true
      rvfcHandle = el.requestVideoFrameCallback((_now, meta) => {
        if (cancelled || token !== rvfcToken) return
        waitingFrame = false
        rvfcHandle = null
        lastFrameAt = performance.now()
        const mediaTime = Number(meta?.mediaTime)
        consume(Number.isFinite(mediaTime) ? mediaTime : el.currentTime)
        armRvfc()
      })
    }
    const v = currentVideo()
    if (v && typeof v.requestVideoFrameCallback === 'function') {
      armRvfc()
      // 看门狗：rVFC 队列被 seek/浏览器取消超过 500ms 时重挂并按当前时间补画。
      const watchdog = () => {
        if (cancelled) return
        const el = currentVideo()
        const now = performance.now()
        if (el && !el.paused && !el.ended) {
          if (!waitingFrame) {
            armRvfc()
          } else if (now - lastFrameAt > 500) {
            cancelPendingRvfc()
            lastFrameAt = now
            armRvfc()
            consume(el.currentTime)
          }
        }
        raf = requestAnimationFrame(watchdog)
      }
      raf = requestAnimationFrame(watchdog)
    } else {
      const tick = () => {
        if (cancelled) return
        const el = videoRef.current
        if (el) consume(el.currentTime)
        raf = requestAnimationFrame(tick)
      }
      raf = requestAnimationFrame(tick)
    }
    return () => {
      cancelled = true
      if (raf) cancelAnimationFrame(raf)
      cancelPendingRvfc()
    }
  }, [playing, video, overlayChunkFrames, ensureOverlayChunk, timing, playbackEpoch])

  const clientToSource = useCallback(
    (clientX: number, clientY: number): { x: number; y: number } | null => {
      const v = videoRef.current
      if (!v) return null
      const vr = v.getBoundingClientRect()
      if (vr.width <= 0 || vr.height <= 0) return null
      const x = ((clientX - vr.left) / vr.width) * sourceWidth
      const y = ((clientY - vr.top) / vr.height) * sourceHeight
      return {
        x: Math.max(0, Math.min(sourceWidth, x)),
        y: Math.max(0, Math.min(sourceHeight, y)),
      }
    },
    [sourceHeight, sourceWidth],
  )

  const onCanvasPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const pt = clientToSource(e.clientX, e.clientY)
    if (!pt) return
    if (!promptMode) {
      // 选择最上层包含点击位置的轨道
      let hit: number | null = null
      for (let i = annotations.length - 1; i >= 0; i--) {
        const a = annotations[i]
        const [x1, y1, x2, y2] = a.bbox
        if (pt.x >= x1 && pt.x <= x2 && pt.y >= y1 && pt.y <= y2) {
          hit = a.track_id
          break
        }
      }
      onSelectTrack(hit)
      return
    }
    if (submittingPrompt) return
    if (promptMode === 'box') {
      e.currentTarget.setPointerCapture(e.pointerId)
      dragStartRef.current = pt
      setDraftBox([pt.x, pt.y, pt.x, pt.y])
    } else {
      setPoints((prev) => [...prev, { x: pt.x, y: pt.y, label: pointLabel }])
    }
  }

  const onCanvasPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (promptMode !== 'box' || !dragStartRef.current) return
    const pt = clientToSource(e.clientX, e.clientY)
    if (!pt) return
    const start = dragStartRef.current
    const [x1, x2] = normalizeBox(start.x, pt.x, sourceWidth)
    const [y1, y2] = normalizeBox(start.y, pt.y, sourceHeight)
    setDraftBox([x1, y1, x2, y2])
  }

  const finishBoxDrag = () => {
    if (!dragStartRef.current) return
    dragStartRef.current = null
    setDraftBox((prev) => {
      if (!prev) return null
      if (prev[2] - prev[0] < 2 || prev[3] - prev[1] < 2) return null
      return prev
    })
  }

  const onCanvasContextMenu = (e: ReactMouseEvent<HTMLCanvasElement>) => {
    if (promptMode !== 'points') return
    e.preventDefault()
    const pt = clientToSource(e.clientX, e.clientY)
    if (!pt || submittingPrompt) return
    setPoints((prev) => [...prev, { x: pt.x, y: pt.y, label: -1 }])
  }

  const submitPrompt = () => {
    if (promptMode === 'box') {
      if (!draftBox) return
      onSubmitPrompt({ mode: 'box', box: draftBox })
    } else if (promptMode === 'points') {
      if (points.length === 0) return
      onSubmitPrompt({ mode: 'points', points })
    }
  }

  const step = (delta: number) => seekFrame(frameIndex + delta)
  const startRegenerateProxy = async () => {
    if (regenerating) return
    setRegenerating(true)
    setMediaError('')
    try {
      await api.regenerateVideoProxy(video.id)
      onProxyStarted?.()
    } catch (err) {
      setMediaError(err instanceof Error ? err.message : '重新生成代理失败')
    } finally {
      setRegenerating(false)
    }
  }

  return (
    <>
      <div className="video-stage">
        <div className="video-stage-viewport" ref={viewportRef}>
          {canPlay ? (
            <video
              ref={videoRef}
              key={`${video.id}:${streamVersion}`}
              src={api.videoStreamUrl(video.id, streamVersion)}
              preload="metadata"
              playsInline
              onLoadedMetadata={(e) => {
                const v = e.currentTarget
                v.playbackRate = rate
                const pending = pendingSeekRef.current
                const targetFrame =
                  pending && Date.now() - pending.at < PENDING_SEEK_TTL_MS
                    ? pending.frame
                    : frameIndex
                applyVideoSeek(v, targetFrame)
                setLayoutTick((x) => x + 1)
                if (autoPlayOnReadyRef.current) {
                  autoPlayOnReadyRef.current = false
                  // 浏览器默认拦截无用户手势的有声自动播放：先静音起播；
                  // 成功后保持静音并显示「开启声音」按钮（用户点击即有手势可取消静音）。
                  const wasMuted = v.muted
                  v.muted = true
                  void v.play().then(() => {
                    if (!wasMuted) setAutoMuted(true)
                  }).catch(() => {
                    v.muted = wasMuted
                  })
                }
              }}
              onLoadedData={() => setLayoutTick((x) => x + 1)}
              onPlay={() => {
                playingRef.current = true
                setPlaying(true)
              }}
              onPause={() => {
                playingRef.current = false
                setPlaying(false)
                const v = videoRef.current
                if (!v || v.ended) return
                const pending = pendingSeekRef.current
                if (pending && Date.now() - pending.at < PENDING_SEEK_TTL_MS) return
                if (v.seeking) return
                if (presentedFrameRef.current >= 0) {
                  reportFrame(presentedFrameRef.current)
                } else {
                  reportFrame(timeToFrame(video, v.currentTime, timing))
                }
              }}
              onTimeUpdate={(e) => {
                if (playingRef.current) return
                const v = e.currentTarget
                if (v.seeking) return
                const pending = pendingSeekRef.current
                if (pending) {
                  if (Date.now() - pending.at < PENDING_SEEK_TTL_MS) return
                  pendingSeekRef.current = null
                }
                reportFrame(timeToFrame(video, v.currentTime, timing))
              }}
              onSeeked={(e) => {
                const v = e.currentTarget
                const pending = pendingSeekRef.current
                if (pending) {
                  const age = Date.now() - pending.at
                  const fps = Math.max(0.1, analysisFps(video))
                  const tolerance = Math.max(0.05, 0.5 / fps)
                  if (age > PENDING_SEEK_TTL_MS) {
                    pendingSeekRef.current = null
                  } else if (Math.abs(v.currentTime - pending.time) > tolerance) {
                    // 旧 seek 的 seeked 事件或浏览器还未到达最新目标：忽略，
                    // 等目标时间对应的 seeked 再回报，避免把帧号改回最后一帧。
                    return
                  } else {
                    pendingSeekRef.current = null
                    presentedFrameRef.current = pending.frame
                    reportFrame(pending.frame)
                    return
                  }
                }
                // 播放中 seek 由 rVFC/消费循环汇报呈现帧，避免用过期的 currentTime；
                // 暂停时 onSeeked 用于校准帧号。
                if (!playingRef.current) {
                  const fi = timeToFrame(video, v.currentTime, timing)
                  presentedFrameRef.current = fi
                  reportFrame(fi)
                }
              }}
              onEnded={() => {
                playingRef.current = false
                setPlaying(false)
                const pending = pendingSeekRef.current
                if (pending && Date.now() - pending.at < PENDING_SEEK_TTL_MS) {
                  // 程序化 seek 触发的 ended（如定位到末尾附近）：保持目标帧，
                  // 不无条件跳到最后一帧造成时间轴自锁。
                  return
                }
                pendingSeekRef.current = null
                presentedFrameRef.current = maxFrame
                reportFrame(maxFrame)
              }}
              onError={() =>
                setMediaError(
                  !proxyReady && !browserPlayable
                    ? `浏览器无法直接解码该视频（${video.codec || '未知编码'}），代理状态：${video.proxy_state || '未生成'}。`
                    : '视频加载失败：源文件可能已移动，或代理仍在生成中。',
                )
              }
            />
          ) : (
            <div className="video-stage-waiting">
              <img
                src={api.videoThumbUrl(video.id, video.updated_at)}
                alt=""
                onError={(e) => {
                  ;(e.currentTarget as HTMLImageElement).style.display = 'none'
                }}
              />
              <div className="video-stage-waiting-text">
                <strong>
                  {video.proxy_state === 'pending'
                    ? '正在生成浏览器可播放代理…'
                    : video.proxy_state === 'failed'
                      ? '视频代理生成失败'
                      : '浏览器无法直接播放该视频'}
                </strong>
                <span className="muted small">
                  {video.proxy_state === 'pending'
                    ? `源视频编码 ${video.codec || '未知'} 浏览器不支持，生成完成后会自动开始播放。`
                    : video.proxy_state === 'failed'
                      ? (video.proxy_error || `源编码 ${video.codec || '未知'} 无法在浏览器播放`)
                      : `源视频编码 ${video.codec || '未知'} 浏览器不支持，请生成 H.264 代理。`}
                </span>
                <button
                  type="button"
                  className="btn-primary tiny"
                  disabled={regenerating || video.proxy_state === 'pending'}
                  onClick={() => void startRegenerateProxy()}
                >
                  {regenerating ? '提交中…' : video.proxy_state === 'pending' ? '生成中…' : '重新生成代理'}
                </button>
              </div>
            </div>
          )}
          <canvas
            ref={canvasRef}
            className={`video-overlay-canvas${promptMode ? ' prompting' : ''}`}
            onPointerDown={onCanvasPointerDown}
            onPointerMove={onCanvasPointerMove}
            onPointerUp={finishBoxDrag}
            onPointerCancel={finishBoxDrag}
            onContextMenu={onCanvasContextMenu}
          />
          {promptMode && (
            <div className="video-prompt-toolbar" onPointerDown={(e) => e.stopPropagation()}>
              <span className="video-prompt-label">{promptLabel}</span>
              {promptMode === 'box' ? (
                <span className="muted small">在画面上拖动框选目标</span>
              ) : (
                <>
                  <span className="muted small">左键添加点（右键为负点）</span>
                  <button
                    type="button"
                    className={`btn-ghost tiny${pointLabel > 0 ? ' active' : ''}`}
                    onClick={() => setPointLabel(1)}
                  >
                    正点 +
                  </button>
                  <button
                    type="button"
                    className={`btn-ghost tiny${pointLabel < 0 ? ' active' : ''}`}
                    onClick={() => setPointLabel(-1)}
                  >
                    负点 −
                  </button>
                </>
              )}
              <button
                type="button"
                className="btn-primary tiny"
                disabled={
                  submittingPrompt ||
                  (promptMode === 'box' ? !draftBox : points.length === 0)
                }
                onClick={submitPrompt}
              >
                {submittingPrompt ? 'SAM3 跟踪中…' : '提交'}
              </button>
              <button
                type="button"
                className="btn-ghost tiny"
                disabled={submittingPrompt}
                onClick={() => {
                  setDraftBox(null)
                  setPoints([])
                }}
              >
                清除
              </button>
              <button
                type="button"
                className="btn-ghost tiny"
                disabled={submittingPrompt}
                onClick={onCancelPrompt}
              >
                取消
              </button>
            </div>
          )}
          {mediaError && (
            <div className="video-media-error">
              <span>{mediaError}</span>
              <button
                type="button"
                className="btn-ghost tiny"
                onClick={() => {
                  setMediaError('')
                  setLayoutTick((x) => x + 1)
                  setReloadNonce((n) => n + 1)
                }}
              >
                重试
              </button>
            </div>
          )}
        </div>
        <div className="video-controls">
          <button
            type="button"
            className="btn-ghost tiny"
            title="上一帧 (←)"
            onClick={() => step(-1)}
            disabled={frameIndex <= 0}
          >
            ◀ 帧
          </button>
          <button
            type="button"
            className="btn-primary tiny"
            disabled={!canPlay}
            onClick={() => {
              const v = videoRef.current
              if (!v) return
              if (v.paused) void v.play().catch(() => undefined)
              else v.pause()
            }}
          >
            {playing ? '暂停' : '播放'}
          </button>
          <button
            type="button"
            className="btn-ghost tiny"
            title="下一帧 (→)"
            onClick={() => step(1)}
            disabled={!canPlay || frameIndex >= maxFrame}
          >
            帧 ▶
          </button>
          <span className="video-frame-readout">
            帧 <strong>{frameIndex}</strong> / {maxFrame}
            <span className="muted small">
              {' '}
              · {frameToTime(video, frameIndex, timing).toFixed(2)}s · {analysisFps(video).toFixed(2)} fps
            </span>
          </span>
          <span className="video-controls-right">
            <select
              value={rate}
              onChange={(e) => setRate(Number(e.target.value))}
              aria-label="播放速度"
            >
              {[0.25, 0.5, 1, 2, 4].map((r) => (
                <option key={r} value={r}>{r}×</option>
              ))}
            </select>
            {autoMuted && (
              <button
                type="button"
                className="btn-ghost tiny"
                onClick={() => {
                  const v = videoRef.current
                  if (v) v.muted = false
                  setAutoMuted(false)
                }}
              >
                开启声音
              </button>
            )}
            {!proxyReady && browserPlayable && video.proxy_state !== 'pending' && (
              <button
                type="button"
                className="btn-ghost tiny"
                disabled={regenerating}
                title={
                  video.proxy_recommend_reason
                    ? `源视频${video.proxy_recommend_reason}，生成 H.264 代理可减少播放卡顿`
                    : '生成 H.264 低码率代理以提升播放流畅度'
                }
                onClick={() => void startRegenerateProxy()}
              >
                {regenerating
                  ? '提交中…'
                  : video.proxy_state === 'failed'
                    ? '重新生成加速代理'
                    : '生成加速代理'}
              </button>
            )}
            {!proxyReady && browserPlayable && video.proxy_state === 'pending' && (
              <span className="muted small">加速代理生成中…</span>
            )}
            <span className="muted small">
              {!canPlay
                ? video.proxy_state === 'pending' ? '代理生成中…' : '不可播放'
                : proxyReady ? '代理播放' : '源视频播放'}
            </span>
          </span>
        </div>
      </div>
    </>
  )
})

export default VideoStage
