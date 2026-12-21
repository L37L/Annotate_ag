import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import { Link, useParams } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type {
  ClassLabel,
  Project,
  Task,
  VideoFrameAnnotation,
  VideoOperation,
  VideoRow,
  VideoTrack,
} from '../api/types'
import ErrorBoundary from '../components/ErrorBoundary'
import SheetViewer from '../components/SheetViewer'
import TaskProgress from '../components/TaskProgress'
import VideoStage, {
  type InteractivePromptPayload,
  type VideoStageHandle,
} from '../components/VideoStage'
import VideoTimeline from '../components/VideoTimeline'
import { formatBytes } from '../utils/format'

// Agent 面板依赖 react-markdown、各类卡片和流式组件，单独懒加载，
// 先渲染视频播放区与轨道面板，避免拖慢视频页首屏。
const AgentPanel = lazy(() => import('../components/AgentPanel'))

const SOURCE_LABEL: Record<string, string> = {
  auto: '自动',
  manual: '人工',
  edited: '已改',
  verified: '已确认',
  imported: '导入',
}

function fmtDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return '0:00'
  const m = Math.floor(sec / 60)
  const s = sec - m * 60
  return `${m}:${s.toFixed(1).padStart(4, '0')}`
}

// ---- 三栏宽度（与图片工作台一致：左右可拖拽并记住宽度，中间自适应）----
const MIN_CENTER = 320
const SPLITTER_TOTAL = 12
const LEFT_KEY = 'annotate.video.workspace.leftWidth'
const RIGHT_KEY = 'annotate.video.workspace.rightWidth'
const LEFT_MIN = 240
const LEFT_MAX = 640
const LEFT_DEFAULT = 330
const RIGHT_MIN = 280
const RIGHT_MAX = 760
const RIGHT_DEFAULT = 400
type ResizeSide = 'left' | 'right'

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v))
}

function readStoredWidth(key: string, fallback: number, min: number, max: number): number {
  try {
    const v = Number(window.localStorage.getItem(key))
    return Number.isFinite(v) && v >= min && v <= max ? v : fallback
  } catch {
    return fallback
  }
}

export default function VideoWorkspacePage() {
  const { projectId = '' } = useParams()
  const [project, setProject] = useState<Project | null>(null)
  const [classes, setClasses] = useState<ClassLabel[]>([])
  const [video, setVideo] = useState<VideoRow | null>(null)
  const [ready, setReady] = useState(false)
  const [viewerUrl, setViewerUrl] = useState<string | null>(null)

  const [frameIndex, setFrameIndex] = useState(0)
  const [annotations, setAnnotations] = useState<VideoFrameAnnotation[]>([])
  // annotations 对应的帧号：暂停时避免把上一帧的框/标签画到已跳转的新画面上
  const [annotationsFrame, setAnnotationsFrame] = useState<number | null>(null)
  const [tracks, setTracks] = useState<VideoTrack[]>([])
  const [includeDeleted, setIncludeDeleted] = useState(false)
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null)
  const [trackFilter, setTrackFilter] = useState('all')
  const [trackSearch, setTrackSearch] = useState('')
  const [refreshTick, setRefreshTick] = useState(0)

  const [promptMode, setPromptMode] = useState<'box' | 'points' | null>(null)
  const [promptClassId, setPromptClassId] = useState<number | null>(null)
  const [promptOpId, setPromptOpId] = useState<number | null>(null)
  const [promptOp, setPromptOp] = useState<VideoOperation | null>(null)
  const [playing, setPlaying] = useState(false)

  const [tasks, setTasks] = useState<Task[]>([])
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  // ---- 三栏宽度（可拖拽，localStorage 记忆）----
  const [leftWidth, setLeftWidth] = useState(() =>
    readStoredWidth(LEFT_KEY, LEFT_DEFAULT, LEFT_MIN, LEFT_MAX),
  )
  const [rightWidth, setRightWidth] = useState(() =>
    readStoredWidth(RIGHT_KEY, RIGHT_DEFAULT, RIGHT_MIN, RIGHT_MAX),
  )
  const bodyRef = useRef<HTMLDivElement | null>(null)
  const widthsRef = useRef({ left: leftWidth, right: rightWidth })
  const resizeCleanup = useRef<(() => void) | null>(null)

  const stageRef = useRef<VideoStageHandle | null>(null)
  const frameReqRef = useRef(0)
  const frameAbortRef = useRef<AbortController | null>(null)
  const tasksLoadingRef = useRef(false)
  const videoId = video?.id ?? null
  const videoIdRef = useRef<number | null>(null)
  const prevTaskSigRef = useRef<string>('')
  const promptDoneRef = useRef<(op: VideoOperation) => void>(() => undefined)

  useEffect(() => {
    videoIdRef.current = videoId
  }, [videoId])

  useEffect(() => {
    widthsRef.current = { left: leftWidth, right: rightWidth }
  }, [leftWidth, rightWidth])

  useEffect(() => () => resizeCleanup.current?.(), [])

  const clampWidths = useCallback(() => {
    const bodyWidth = bodyRef.current?.clientWidth || window.innerWidth
    const { left, right } = widthsRef.current
    const nextRight = clamp(
      right,
      RIGHT_MIN,
      Math.min(RIGHT_MAX, Math.max(RIGHT_MIN, bodyWidth - left - MIN_CENTER - SPLITTER_TOTAL)),
    )
    const nextLeft = clamp(
      left,
      LEFT_MIN,
      Math.min(LEFT_MAX, Math.max(LEFT_MIN, bodyWidth - nextRight - MIN_CENTER - SPLITTER_TOTAL)),
    )
    if (nextRight !== right) {
      widthsRef.current.right = nextRight
      setRightWidth(nextRight)
    }
    if (nextLeft !== left) {
      widthsRef.current.left = nextLeft
      setLeftWidth(nextLeft)
    }
  }, [])

  useEffect(() => {
    clampWidths()
    window.addEventListener('resize', clampWidths)
    return () => window.removeEventListener('resize', clampWidths)
  }, [clampWidths])

  const saveWidths = useCallback(() => {
    try {
      localStorage.setItem(LEFT_KEY, String(widthsRef.current.left))
      localStorage.setItem(RIGHT_KEY, String(widthsRef.current.right))
    } catch {
      /* 隐私模式忽略 */
    }
  }, [])

  const resetWidth = (side: ResizeSide) => {
    if (side === 'left') {
      widthsRef.current.left = LEFT_DEFAULT
      setLeftWidth(LEFT_DEFAULT)
    } else {
      widthsRef.current.right = RIGHT_DEFAULT
      setRightWidth(RIGHT_DEFAULT)
    }
    saveWidths()
  }

  const startResize = (side: ResizeSide) => (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return
    e.preventDefault()
    resizeCleanup.current?.()
    const startX = e.clientX
    const startWidth = side === 'left' ? widthsRef.current.left : widthsRef.current.right
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'

    const finish = () => {
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', finish)
      window.removeEventListener('pointercancel', finish)
      saveWidths()
      resizeCleanup.current = null
    }

    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - startX
      const bodyWidth = bodyRef.current?.clientWidth ?? window.innerWidth
      const other = side === 'left' ? widthsRef.current.right : widthsRef.current.left
      const maxAllowed = Math.max(
        side === 'left' ? LEFT_MIN : RIGHT_MIN,
        bodyWidth - other - MIN_CENTER - SPLITTER_TOTAL,
      )
      if (side === 'left') {
        const next = clamp(startWidth + dx, LEFT_MIN, Math.min(LEFT_MAX, maxAllowed))
        widthsRef.current.left = next
        setLeftWidth(next)
      } else {
        const next = clamp(startWidth - dx, RIGHT_MIN, Math.min(RIGHT_MAX, maxAllowed))
        widthsRef.current.right = next
        setRightWidth(next)
      }
    }

    resizeCleanup.current = finish
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', finish)
    window.addEventListener('pointercancel', finish)
  }

  const openSheet = useCallback((url: string) => {
    stageRef.current?.pause()
    setViewerUrl(url)
  }, [])

  const loadProject = useCallback(async () => {
    try {
      const data = await api.getProject(projectId)
      setProject(data.project)
      setClasses(data.project.classes ?? [])
      const pv = data.project.video ?? null
      setVideo((prev) => {
        if (!pv) return prev
        return prev && prev.id === pv.id ? { ...prev, ...pv } : pv
      })
      try {
        const cls = await api.listClasses(projectId)
        setClasses(cls.classes)
      } catch {
        /* 项目详情通常已经带类别 */
      }
      setError('')
      if (pv) {
        try {
          const latest = await api.getVideo(pv.id)
          setVideo((prev) => (
            prev && prev.id === latest.video.id ? { ...prev, ...latest.video } : latest.video
          ))
        } catch {
          /* 项目摘要已够用，详情失败不致命 */
        }
      }
    } catch (e) {
      setError(errorText(e))
    } finally {
      setReady(true)
    }
  }, [projectId])

  useEffect(() => {
    void loadProject()
  }, [loadProject])

  // 视频详情（代理/可播放状态随 refreshTick 更新）
  useEffect(() => {
    const vid = videoId
    if (vid == null) return
    let cancelled = false
    void api.getVideo(vid).then((r) => {
      if (cancelled || videoIdRef.current !== vid) return
      setVideo((prev) => (
        prev && prev.id === r.video.id ? { ...prev, ...r.video } : r.video
      ))
    }).catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [videoId, refreshTick])

  // 代理生成中时轮询视频详情；就绪后刷新轨道/帧标注，播放器按新版本自动重挂载
  useEffect(() => {
    const vid = videoId
    if (vid == null || video?.proxy_state !== 'pending') return
    let stopped = false
    const timer = window.setInterval(() => {
      void api.getVideo(vid).then((r) => {
        if (stopped || videoIdRef.current !== vid) return
        setVideo((prev) => (
          prev && prev.id === r.video.id ? { ...prev, ...r.video } : r.video
        ))
        if (r.video.proxy_state !== 'pending') {
          window.clearInterval(timer)
          setRefreshTick((v) => v + 1)
        }
      }).catch(() => undefined)
    }, 1500)
    return () => {
      stopped = true
      window.clearInterval(timer)
    }
  }, [videoId, video?.proxy_state])

  // 切换视频时清空帧/轨道/交互/操作状态
  useEffect(() => {
    setFrameIndex(0)
    setAnnotations([])
    setAnnotationsFrame(null)
    setTracks([])
    setSelectedTrackId(null)
    setPromptMode(null)
    setPromptOpId(null)
    setPromptOp(null)
    setPlaying(false)
    setError('')
    frameReqRef.current += 1
    frameAbortRef.current?.abort()
    frameAbortRef.current = null
  }, [videoId])

  // 默认交互类别
  useEffect(() => {
    if (promptClassId != null && classes.some((c) => c.id === promptClassId)) return
    setPromptClassId(classes[0]?.id ?? null)
  }, [classes, promptClassId])

  const maxFrame = video
    ? Math.max(0, Number(video.analysis_frame_count || 1) - 1)
    : 0
  const safeFrame = Math.max(0, Math.min(frameIndex, maxFrame))
  const analysisFrameCount = Number(video?.analysis_frame_count || 0)

  // 轨道列表
  const loadTracks = useCallback(async () => {
    const vid = videoId
    if (vid == null) {
      setTracks([])
      return
    }
    try {
      const r = await api.listVideoTracks(vid, includeDeleted)
      if (videoIdRef.current !== vid) return
      setTracks(r.tracks)
    } catch (e) {
      if (videoIdRef.current === vid) setError(errorText(e))
    }
  }, [videoId, includeDeleted, refreshTick])

  useEffect(() => {
    void loadTracks()
  }, [loadTracks])

  // 当前帧标注（轻量 bbox/元数据，不含大 mask）
  const loadAnnotations = useCallback(async () => {
    const vid = videoId
    if (vid == null || analysisFrameCount <= 0) {
      setAnnotations([])
      setAnnotationsFrame(null)
      return
    }
    if (safeFrame < 0 || safeFrame >= analysisFrameCount) {
      setAnnotations([])
      setAnnotationsFrame(safeFrame)
      return
    }
    const req = ++frameReqRef.current
    frameAbortRef.current?.abort()
    const controller = new AbortController()
    frameAbortRef.current = controller
    try {
      const r = await api.getVideoFrameAnnotations(vid, safeFrame, {
        signal: controller.signal,
      })
      if (req !== frameReqRef.current || videoIdRef.current !== vid) return
      setAnnotations((prev) =>
        prev.length === 0 && r.annotations.length === 0 ? prev : r.annotations,
      )
      setAnnotationsFrame(safeFrame)
    } catch {
      if (req === frameReqRef.current) {
        setAnnotations([])
        setAnnotationsFrame(safeFrame)
      }
    } finally {
      if (frameAbortRef.current === controller) frameAbortRef.current = null
    }
  }, [videoId, analysisFrameCount, safeFrame, refreshTick])

  // 播放期间由 VideoStage 的 /overlay 分块逐帧绘制叠层，父组件不再按 300ms
  // 轮询当前帧 annotations（远程访问时每轮请求都会排队并触发重新渲染）；
  // 暂停/结束/定位后 playing 变 false，立即拉取精确当前帧标注。
  useEffect(() => {
    if (playing) return
    void loadAnnotations()
  }, [playing, loadAnnotations])

  // 任务列表轮询；任务状态/完成数变化时刷新轨道、视频状态
  const loadTasks = useCallback(async () => {
    if (tasksLoadingRef.current) return
    tasksLoadingRef.current = true
    try {
      const r = await api.listTasks(projectId, 20)
      setTasks(r.tasks)
      const sig = r.tasks
        .slice(0, 8)
        .map((t) => `${t.id}:${t.state}:${t.done}:${t.failed}`)
        .join('|')
      const prev = prevTaskSigRef.current
      prevTaskSigRef.current = sig
      if (prev && prev !== sig) setRefreshTick((v) => v + 1)
    } catch {
      /* 任务列表失败不影响工作台主流程 */
    } finally {
      tasksLoadingRef.current = false
    }
  }, [projectId])

  useEffect(() => {
    void loadTasks()
    const timer = window.setInterval(() => {
      if (!document.hidden) void loadTasks()
    }, 4000)
    return () => window.clearInterval(timer)
  }, [loadTasks])

  const refreshWorkspace = useCallback(() => {
    void loadProject()
    void loadTasks()
    setRefreshTick((v) => v + 1)
  }, [loadProject, loadTasks])

  const handleTasksChanged = useCallback(() => {
    void loadTasks()
    setRefreshTick((v) => v + 1)
  }, [loadTasks])

  const handleTaskCreated = useCallback((_taskId: string) => {
    void loadTasks()
    window.setTimeout(() => refreshWorkspace(), 3000)
  }, [loadTasks, refreshWorkspace])

  const finishPromptOperation = useCallback((op: VideoOperation) => {
    setPromptOpId(null)
    if (op.state === 'failed') {
      setError(op.error || '交互新增轨道失败')
      return
    }
    const result = (op.result_json || {}) as Record<string, unknown>
    const trackId = Number(result.track_id || 0)
    const frames = Number(result.frames || 0)
    setPromptMode(null)
    setNotice(
      trackId > 0
        ? `已新增人工轨道 #${trackId}（${frames} 帧）`
        : `已新增人工轨道（${frames} 帧）`,
    )
    setRefreshTick((v) => v + 1)
    const vid = videoIdRef.current
    if (vid == null) return
    void api.listVideoTracks(vid, false).then((r) => {
      if (videoIdRef.current !== vid) return
      setTracks(r.tracks)
      if (trackId > 0) {
        const track = r.tracks.find((t) => t.id === trackId)
        setSelectedTrackId(trackId)
        if (track) stageRef.current?.seekFrame(track.start_frame)
      }
    }).catch(() => undefined)
  }, [])

  promptDoneRef.current = finishPromptOperation

  // 轮询交互新增操作
  useEffect(() => {
    if (promptOpId == null) return
    let stopped = false
    let timer = 0
    const poll = async () => {
      try {
        const r = await api.getVideoOperation(promptOpId)
        if (stopped) return
        const op = r.operation
        setPromptOp(op)
        if (op.state === 'done' || op.state === 'failed') {
          stopped = true
          window.clearInterval(timer)
          promptDoneRef.current(op)
        }
      } catch (e) {
        if (stopped) return
        stopped = true
        window.clearInterval(timer)
        setPromptOpId(null)
        setError(errorText(e))
      }
    }
    void poll()
    timer = window.setInterval(() => void poll(), 1500)
    return () => {
      stopped = true
      window.clearInterval(timer)
    }
  }, [promptOpId])

  const submitPrompt = useCallback(
    async (payload: InteractivePromptPayload) => {
      const vid = videoId
      if (vid == null || promptClassId == null) {
        setError('请先选择类别')
        return
      }
      setError('')
      setNotice('')
      try {
        const r = await api.promptVideoTrack(vid, {
          class_id: promptClassId,
          frame_index: safeFrame,
          mode: payload.mode,
          box: payload.mode === 'box' ? payload.box : undefined,
          points: payload.mode === 'points' ? payload.points : undefined,
          confidence: 0.35,
        })
        setPromptOp(r.job)
        setPromptOpId(r.operation_id)
      } catch (e) {
        setError(errorText(e))
      }
    },
    [videoId, promptClassId, safeFrame],
  )

  const seekFrame = useCallback((fi: number, keepPlaying = false) => {
    stageRef.current?.seekFrame(fi, keepPlaying)
  }, [])

  const seekFromTimeline = useCallback((fi: number) => {
    stageRef.current?.seekFrame(fi, true)
  }, [])

  const changeTrackClass = async (track: VideoTrack, classId: number) => {
    if (classId === track.class_id) return
    try {
      await api.patchVideoTrack(track.id, { class_id: classId })
      setRefreshTick((v) => v + 1)
    } catch (e) {
      setError(errorText(e))
    }
  }

  const toggleVerify = async (track: VideoTrack) => {
    try {
      await api.patchVideoTrack(track.id, { verified: track.source !== 'verified' })
      setRefreshTick((v) => v + 1)
    } catch (e) {
      setError(errorText(e))
    }
  }

  const removeTrack = async (track: VideoTrack) => {
    if (!window.confirm(`删除轨道 #${track.id}「${track.class_name || ''}」？可在“显示已删除”里恢复。`)) {
      return
    }
    try {
      await api.deleteVideoTrack(track.id)
      if (selectedTrackId === track.id) setSelectedTrackId(null)
      setRefreshTick((v) => v + 1)
    } catch (e) {
      setError(errorText(e))
    }
  }

  const restoreTrack = async (track: VideoTrack) => {
    try {
      await api.restoreVideoTrack(track.id)
      setRefreshTick((v) => v + 1)
    } catch (e) {
      setError(errorText(e))
    }
  }

  const visibleTracks = useMemo(
    () => tracks.filter((t) => !t.deleted_at),
    [tracks],
  )

  const filteredTracks = useMemo(() => {
    const q = trackSearch.trim().toLowerCase()
    return tracks.filter((t) => {
      if (!includeDeleted && t.deleted_at) return false
      if (includeDeleted && !t.deleted_at && trackFilter === 'deleted') return false
      if (trackFilter === 'deleted') {
        if (!t.deleted_at) return false
      } else if (trackFilter === 'verified') {
        if (t.source !== 'verified') return false
      } else if (trackFilter === 'unverified') {
        if (t.source === 'verified') return false
      } else if (['auto', 'manual', 'edited', 'imported'].includes(trackFilter)) {
        if (t.source !== trackFilter) return false
      }
      if (q) {
        const hay = `${t.id} ${t.class_name || ''} ${t.track_key} ${t.prompt}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [tracks, includeDeleted, trackFilter, trackSearch])

  const trackStats = useMemo(() => {
    let verified = 0
    let auto = 0
    for (const t of tracks) {
      if (t.deleted_at) continue
      if (t.source === 'verified') verified += 1
      if (t.source === 'auto' || t.source === 'edited') auto += 1
    }
    return { total: visibleTracks.length, verified, auto }
  }, [tracks, visibleTracks.length])

  const promptClass = classes.find((c) => c.id === promptClassId) ?? null
  const promptBusy = promptOpId != null

  return (
    <div className="workspace video-workspace">
      <header className="topbar">
        <div className="topbar-left">
          <Link to="/" className="brand">
            Annotate_ag
          </Link>
          <span className="project-title">{project?.name ?? '…'}</span>
          <span className="media-badge">视频</span>
        </div>
        <div className="topbar-right">
          <Link className="btn-ghost" to={`/p/${projectId}/export`}>
            导出数据
          </Link>
        </div>
      </header>

      {error && (
        <div className="err top-err">
          <span>{error}</span>
          <button type="button" className="btn-ghost tiny" onClick={() => setError('')}>
            知道了
          </button>
        </div>
      )}
      {notice && (
        <div className="notice top-err">
          <span>{notice}</span>
          <button type="button" className="btn-ghost tiny" onClick={() => setNotice('')}>
            知道了
          </button>
        </div>
      )}

      <div className="video-workspace-body" ref={bodyRef}>
        {/* ------------------------------ 左：轨道复核面板 ------------------------------ */}
        <aside
          className="video-tracks-panel video-tracks-left"
          style={{ width: leftWidth, flexBasis: leftWidth }}
        >
          <div className="video-tracks-head">
            <div className="panel-title">轨道</div>
            <span className="muted small">
              {trackStats.total} 条
              {trackStats.verified > 0 ? ` · 已确认 ${trackStats.verified}` : ''}
            </span>
          </div>

          {video && (
            <>
              <div className="video-interactive-box">
                <div className="video-section-title">交互新增轨道</div>
                <div className="video-interactive-row">
                  <select
                    value={promptClassId ?? ''}
                    onChange={(e) => setPromptClassId(Number(e.target.value) || null)}
                    disabled={promptBusy || classes.length === 0}
                    aria-label="交互新增类别"
                  >
                    {classes.length === 0 && <option value="">请先添加类别</option>}
                    {classes.map((c) => (
                      <option key={c.id} value={c.id}>{c.name}</option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className={`btn-ghost tiny${promptMode === 'box' ? ' active' : ''}`}
                    disabled={promptBusy || classes.length === 0}
                    onClick={() => {
                      stageRef.current?.pause()
                      setSelectedTrackId(null)
                      setPromptMode(promptMode === 'box' ? null : 'box')
                    }}
                  >
                    框选新增
                  </button>
                  <button
                    type="button"
                    className={`btn-ghost tiny${promptMode === 'points' ? ' active' : ''}`}
                    disabled={promptBusy || classes.length === 0}
                    onClick={() => {
                      stageRef.current?.pause()
                      setSelectedTrackId(null)
                      setPromptMode(promptMode === 'points' ? null : 'points')
                    }}
                  >
                    点选新增
                  </button>
                </div>
                <p className="muted small">
                  在暂停画面框选目标或点选正/负点，SAM3 会从当前帧向两侧传播为一条人工轨道。
                </p>
              </div>

              <div className="video-current-frame-box">
                <div className="video-section-title">
                  当前帧 {safeFrame}
                  <span className="muted small"> · {annotations.length} 个目标</span>
                </div>
                {annotations.length === 0 ? (
                  <div className="muted small video-empty-line">当前帧没有轨道观测</div>
                ) : (
                  <div className="video-current-targets">
                    {annotations.map((a) => (
                      <button
                        key={`${a.track_id}:${a.frame_index}`}
                        type="button"
                        className={`video-target-row${a.track_id === selectedTrackId ? ' selected' : ''}`}
                        onClick={() => setSelectedTrackId(a.track_id)}
                      >
                        <span className="dot" style={{ background: a.class_color || '#22d3ee' }} />
                        <span className="ellipsis">{a.class_name || `类${a.class_id}`}</span>
                        <span className="muted">#{a.track_id}</span>
                        <span className="muted small">{Number(a.score || 0).toFixed(2)}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="video-track-filters">
                <select
                  value={trackFilter}
                  onChange={(e) => setTrackFilter(e.target.value)}
                  aria-label="轨道筛选"
                >
                  <option value="all">全部状态</option>
                  <option value="unverified">未确认</option>
                  <option value="verified">已确认</option>
                  <option value="auto">自动</option>
                  <option value="edited">已改</option>
                  <option value="manual">人工</option>
                  {includeDeleted && <option value="deleted">已删除</option>}
                </select>
                <input
                  value={trackSearch}
                  onChange={(e) => setTrackSearch(e.target.value)}
                  placeholder="搜索类别 / #ID"
                />
                <label className="check small">
                  <input
                    type="checkbox"
                    checked={includeDeleted}
                    onChange={(e) => {
                      setIncludeDeleted(e.target.checked)
                      if (!e.target.checked && trackFilter === 'deleted') setTrackFilter('all')
                    }}
                  />
                  含已删除
                </label>
              </div>

              <div className="video-track-list">
                {filteredTracks.length === 0 ? (
                  <div className="empty-hint small">
                    {tracks.length === 0
                      ? '还没有轨道。请在右侧 Agent 对话中创建视频跟踪任务，或用上方交互新增。'
                      : '没有符合筛选条件的轨道'}
                  </div>
                ) : (
                  filteredTracks.map((t) => {
                    const selected = t.id === selectedTrackId
                    const deleted = Boolean(t.deleted_at)
                    const verified = t.source === 'verified'
                    return (
                      <div
                        key={t.id}
                        className={`video-track-row${selected ? ' selected' : ''}${deleted ? ' deleted' : ''}`}
                        onClick={() => !deleted && setSelectedTrackId(t.id)}
                        role="button"
                        tabIndex={0}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && !deleted) setSelectedTrackId(t.id)
                        }}
                      >
                        <div className="video-track-row-top">
                          <span
                            className="dot"
                            style={{ background: t.class_color || '#22d3ee' }}
                          />
                          <span className="video-track-id">#{t.id}</span>
                          <select
                            className="video-track-class-select"
                            value={t.class_id}
                            disabled={deleted}
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) => void changeTrackClass(t, Number(e.target.value))}
                            aria-label={`轨道 ${t.id} 类别`}
                          >
                            {!classes.some((c) => c.id === t.class_id) && (
                              <option value={t.class_id}>{t.class_name || t.class_id}</option>
                            )}
                            {classes.map((c) => (
                              <option key={c.id} value={c.id}>{c.name}</option>
                            ))}
                          </select>
                          <span className={`video-source-badge s-${t.source}`}>
                            {SOURCE_LABEL[t.source] || t.source}
                          </span>
                        </div>
                        <div className="video-track-row-meta muted small">
                          帧 {t.start_frame}–{t.end_frame}（{t.frame_count} 帧） · 分数{' '}
                          {Number(t.score || 0).toFixed(2)}
                          {t.prompt ? ` · ${t.prompt}` : ''}
                        </div>
                        <div className="video-track-row-actions">
                          <button
                            type="button"
                            className="btn-ghost tiny"
                            disabled={deleted}
                            onClick={(e) => {
                              e.stopPropagation()
                              setSelectedTrackId(t.id)
                              seekFrame(t.start_frame)
                            }}
                          >
                            定位
                          </button>
                          {!deleted && (
                            <button
                              type="button"
                              className={`btn-ghost tiny${verified ? ' active' : ''}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                void toggleVerify(t)
                              }}
                            >
                              {verified ? '取消确认' : '确认'}
                            </button>
                          )}
                          {deleted ? (
                            <button
                              type="button"
                              className="btn-ghost tiny"
                              onClick={(e) => {
                                e.stopPropagation()
                                void restoreTrack(t)
                              }}
                            >
                              恢复
                            </button>
                          ) : (
                            <button
                              type="button"
                              className="btn-ghost tiny danger"
                              onClick={(e) => {
                                e.stopPropagation()
                                void removeTrack(t)
                              }}
                            >
                              删除
                            </button>
                          )}
                        </div>
                      </div>
                    )
                  })
                )}
              </div>
            </>
          )}
        </aside>

        <div
          className="splitter"
          role="separator"
          aria-label="调整轨道栏宽度"
          title="拖动调整轨道栏宽度，双击恢复默认"
          onPointerDown={startResize('left')}
          onDoubleClick={() => resetWidth('left')}
        />

        {/* ------------------------------ 中：播放器/时间轴 ------------------------------ */}
        <main className="video-main">
          {!video ? (
            <div className="video-main-empty">
              <div className="empty-hint">
                {!ready
                  ? '正在加载视频…'
                  : '项目里没有视频。请回到主页新建视频项目，并在文件夹中选择一个视频文件。'}
              </div>
            </div>
          ) : (
            <>
              <div className="video-main-head">
                <div className="ellipsis" title={video.abs_path || video.rel_path}>
                  <strong>{video.rel_path}</strong>
                </div>
                <div className="muted small video-main-meta">
                  {video.width}×{video.height} · 源 {Number(video.fps).toFixed(2)} fps ·{' '}
                  {fmtDuration(video.duration)} · {formatBytes(video.size_bytes)} ·{' '}
                  分析 {video.analysis_width}×{video.analysis_height} @{' '}
                  {Number(video.analysis_fps).toFixed(2)} fps（{video.analysis_frame_count} 帧）
                </div>
              </div>

              <VideoStage
                key={video.id}
                onProxyStarted={() => setRefreshTick((v) => v + 1)}
                ref={stageRef}
                video={video}
                frameIndex={safeFrame}
                onFrameChange={setFrameIndex}
                onPlayingChange={setPlaying}
                overlayRevision={refreshTick}
                annotations={annotations}
                annotationsFrame={annotationsFrame}
                selectedTrackId={selectedTrackId}
                onSelectTrack={setSelectedTrackId}
                promptMode={promptMode}
                promptLabel={
                  promptClass
                    ? `${promptClass.name} · ${promptMode === 'box' ? '框选新增' : '点选新增'}`
                    : '交互新增'
                }
                submittingPrompt={promptBusy}
                onSubmitPrompt={(payload) => void submitPrompt(payload)}
                onCancelPrompt={() => {
                  if (promptBusy) return
                  setPromptMode(null)
                }}
              />

              <VideoTimeline
                video={video}
                frameIndex={safeFrame}
                tracks={visibleTracks}
                selectedTrackId={selectedTrackId}
                onSeek={seekFromTimeline}
                onSelectTrack={setSelectedTrackId}
              />

              {(promptOp && promptBusy) && (
                <div className="video-operation-banner">
                  <span className="pulse">●</span> SAM3 正在跟踪新增轨道：
                  阶段 {promptOp.stage || promptOp.state}
                  {typeof promptOp.progress === 'number' && promptOp.progress > 0
                    ? ` · ${Math.round(promptOp.progress * 100)}%`
                    : ''}
                  {promptOp.state === 'queued' && '（等待视频 worker 认领）'}
                </div>
              )}

              {viewerUrl && (
                <SheetViewer
                  url={viewerUrl}
                  onClose={() => setViewerUrl(null)}
                  closeLabel="返回视频"
                />
              )}
            </>
          )}
        </main>

        <div
          className="splitter"
          role="separator"
          aria-label="调整 Agent 栏宽度"
          title="拖动调整 Agent 栏宽度，双击恢复默认"
          onPointerDown={startResize('right')}
          onDoubleClick={() => resetWidth('right')}
        />

        {/* ------------------------------ 右：任务进度 + Agent ------------------------------ */}
        <aside
          className="col-right video-agent-col"
          style={{ width: rightWidth, flexBasis: rightWidth }}
        >
          {tasks.length > 0 && (
            <TaskProgress
              tasks={tasks}
              onChanged={handleTasksChanged}
            />
          )}
          <ErrorBoundary label="Agent 面板">
            <Suspense fallback={<div className="empty-hint">正在加载 Agent 面板…</div>}>
              <AgentPanel
                projectId={projectId}
                mediaType="video"
                onOpenSheet={openSheet}
                onDataChanged={refreshWorkspace}
                onTaskCreated={handleTaskCreated}
              />
            </Suspense>
          </ErrorBoundary>
        </aside>
      </div>
    </div>
  )
}
