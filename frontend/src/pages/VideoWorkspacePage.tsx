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
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'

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
import AnnotationList from '../components/AnnotationList'
import AnnotationCanvas from '../components/Canvas/AnnotationCanvas'
import ClassPanel from '../components/ClassPanel'
import EditorToolbar from '../components/EditorToolbar'
import ErrorBoundary from '../components/ErrorBoundary'
import ModelStateCard from '../components/ModelStateCard'
import SheetViewer from '../components/SheetViewer'
import TaskProgress from '../components/TaskProgress'
import TrainingProgress from '../components/TrainingProgress'
import VideoStage, {
  type InteractivePromptPayload,
  type VideoStageHandle,
} from '../components/VideoStage'
import VideoTimeline from '../components/VideoTimeline'
import { useEditor } from '../store/editorStore'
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
type CenterMode = 'play' | 'edit'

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
  const nav = useNavigate()
  const [searchParams] = useSearchParams()
  const frameQuery = searchParams.get('frame') || ''
  const [project, setProject] = useState<Project | null>(null)
  const [classes, setClasses] = useState<ClassLabel[]>([])
  const [video, setVideo] = useState<VideoRow | null>(null)
  const [ready, setReady] = useState(false)
  const [viewerUrl, setViewerUrl] = useState<string | null>(null)
  const [centerMode, setCenterMode] = useState<CenterMode>('play')
  const [classDialogOpen, setClassDialogOpen] = useState(false)
  const [frameJumpInput, setFrameJumpInput] = useState('0')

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
  const promptBusy = promptOpId != null

  const [tasks, setTasks] = useState<Task[]>([])
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  // 帧编辑复用图片编辑内核（editorStore + AnnotationCanvas/EditorToolbar/AnnotationList）。
  const editorMediaKind = useEditor((s) => s.mediaKind)
  const editorDocMeta = useEditor((s) => s.docMeta)
  const editorLoading = useEditor((s) => s.loading)
  const editorSaving = useEditor((s) => s.saving)
  const editorError = useEditor((s) => s.error)
  const editorDirty = useEditor((s) => s.dirty)
  const editorAnnotations = useEditor((s) => s.annotations)
  const editorSelected = useEditor((s) => s.selected)
  const loadVideoFrame = useEditor((s) => s.loadVideoFrame)
  const setEditorClasses = useEditor((s) => s.setClasses)
  const selectEditor = useEditor((s) => s.select)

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
  const pendingSelectTrackRef = useRef<number | null>(null)
  const selectedTrackIdRef = useRef<number | null>(null)

  useEffect(() => {
    videoIdRef.current = videoId
  }, [videoId])

  useEffect(() => {
    selectedTrackIdRef.current = selectedTrackId
  }, [selectedTrackId])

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

  // 切换视频时清空帧/轨道/交互/操作状态；支持 ?frame= 定位
  useEffect(() => {
    const parsed = frameQuery !== '' ? Number(frameQuery) : NaN
    setFrameIndex(Number.isFinite(parsed) ? Math.max(0, Math.floor(parsed)) : 0)
    setAnnotations([])
    setAnnotationsFrame(null)
    setTracks([])
    setSelectedTrackId(null)
    setPromptMode(null)
    setPromptOpId(null)
    setPromptOp(null)
    setPlaying(false)
    setCenterMode('play')
    setClassDialogOpen(false)
    pendingSelectTrackRef.current = null
    setError('')
    frameReqRef.current += 1
    frameAbortRef.current?.abort()
    frameAbortRef.current = null
  }, [videoId, frameQuery])

  // 默认交互类别
  useEffect(() => {
    if (promptClassId != null && classes.some((c) => c.id === promptClassId)) return
    setPromptClassId(classes[0]?.id ?? null)
  }, [classes, promptClassId])

  // 工作台类别列表作为编辑器共享类别源（ClassPanel/EditorToolbar/AnnotationList 共用）
  useEffect(() => {
    setEditorClasses(classes)
  }, [classes, setEditorClasses])

  const maxFrame = video
    ? Math.max(0, Number(video.analysis_frame_count || 1) - 1)
    : 0
  const safeFrame = Math.max(0, Math.min(frameIndex, maxFrame))
  const analysisFrameCount = Number(video?.analysis_frame_count || 0)

  useEffect(() => {
    setFrameJumpInput(String(safeFrame))
  }, [safeFrame])

  const editorFrameReady = Boolean(
    centerMode === 'edit' && videoId != null && video
    && editorMediaKind === 'video_frame' && editorDocMeta
    && editorDocMeta.videoId === videoId
    && editorDocMeta.frameIndex === safeFrame,
  )

  // 进入编辑模式或切帧后加载当前规范分析帧（loadToken 在 store 内防止旧响应覆盖）
  useEffect(() => {
    if (centerMode !== 'edit' || videoId == null) return
    if (analysisFrameCount > 0 && (safeFrame < 0 || safeFrame >= analysisFrameCount)) return
    void loadVideoFrame(videoId, safeFrame)
  }, [centerMode, videoId, safeFrame, analysisFrameCount, loadVideoFrame])

  // 进入帧编辑/轨道定位后，帧数据就绪时选中目标轨道
  useEffect(() => {
    if (!editorFrameReady || editorLoading) return
    const tid = pendingSelectTrackRef.current
    if (tid == null) return
    pendingSelectTrackRef.current = null
    const target = editorAnnotations.find((a) => a.id === tid)
    if (target) selectEditor([target.uid])
  }, [editorAnnotations, editorFrameReady, editorLoading, selectEditor])

  // 画布/标注列表选中的轨道同步高亮到左侧轨道列表
  useEffect(() => {
    if (centerMode !== 'edit' || editorSelected.length !== 1) return
    const target = editorAnnotations.find((a) => a.uid === editorSelected[0])
    if (target?.id != null) setSelectedTrackId(target.id)
  }, [centerMode, editorAnnotations, editorSelected])

  // 未保存帧编辑离开页面提醒
  useEffect(() => {
    if (!editorDirty) return
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', handler)
    return () => window.removeEventListener('beforeunload', handler)
  }, [editorDirty])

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
    if (playing || centerMode === 'edit') return
    void loadAnnotations()
  }, [playing, centerMode, loadAnnotations])

  const refreshClasses = useCallback(async () => {
    try {
      const cls = await api.listClasses(projectId)
      setClasses(cls.classes)
    } catch (e) {
      setError(errorText(e))
    }
  }, [projectId])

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

  /** 帧编辑有未保存修改时先保存；promptText 用于切换帧/退出编辑等可取消动作。 */
  const saveEditorIfDirty = useCallback(async (promptText?: string): Promise<boolean> => {
    const state = useEditor.getState()
    if (centerMode !== 'edit' || !state.dirty) return true
    if (promptText && !window.confirm(promptText)) return false
    const ok = await state.save(false)
    if (!ok) {
      setError(useEditor.getState().error || '当前帧保存失败，请重试')
      return false
    }
    setError('')
    setNotice('当前帧标注已保存')
    setRefreshTick((v) => v + 1)
    return true
  }, [centerMode])

  /** 轨道级操作（确认/改类/删除/恢复）后刷新编辑器里的当前帧数据。 */
  const refreshEditorFrameIfNeeded = useCallback(async (
    preserveTrackId?: number | null,
  ) => {
    if (centerMode !== 'edit' || videoId == null) return
    await loadVideoFrame(videoId, safeFrame)
    const tid = preserveTrackId === undefined
      ? selectedTrackIdRef.current
      : preserveTrackId
    if (tid == null) return
    const st = useEditor.getState()
    const target = st.annotations.find((a) => a.id === tid)
    if (target) st.select([target.uid])
  }, [centerMode, videoId, safeFrame, loadVideoFrame])

  const handleEditorSaved = useCallback(() => {
    setError('')
    setNotice('当前帧标注已保存')
    setRefreshTick((v) => v + 1)
    const tid = selectedTrackIdRef.current
    if (tid == null) return
    const st = useEditor.getState()
    const target = st.annotations.find((a) => a.id === tid)
    if (target) st.select([target.uid])
  }, [])

  const enterFrameEdit = useCallback(async (
    targetFrame?: number,
    trackId?: number | null,
  ) => {
    if (videoId == null || !video) return
    if (promptBusy) {
      setError('交互新增轨道进行中，请等待完成后再编辑当前帧')
      return
    }
    const raw = targetFrame ?? safeFrame
    const fi = Math.max(0, Math.min(maxFrame, Math.floor(raw)))
    if (!Number.isFinite(fi)) return
    if (centerMode === 'edit') {
      if (fi !== safeFrame) {
        if (!(await saveEditorIfDirty('当前帧有未保存修改，是否保存后切换帧？'))) return
        pendingSelectTrackRef.current = trackId ?? selectedTrackIdRef.current ?? null
        setFrameIndex(fi)
        return
      }
      if (trackId != null) {
        setSelectedTrackId(trackId)
        const st = useEditor.getState()
        if (
          st.mediaKind === 'video_frame' && st.docMeta
          && st.docMeta.videoId === videoId && st.docMeta.frameIndex === fi
        ) {
          const target = st.annotations.find((a) => a.id === trackId)
          if (target) st.select([target.uid])
        }
      }
      return
    }
    stageRef.current?.pause()
    setPlaying(false)
    if (promptMode) setPromptMode(null)
    setError('')
    setNotice('')
    pendingSelectTrackRef.current = trackId ?? selectedTrackIdRef.current ?? null
    setCenterMode('edit')
    if (fi !== safeFrame) setFrameIndex(fi)
  }, [videoId, video, promptBusy, safeFrame, maxFrame, centerMode, saveEditorIfDirty, promptMode])

  const exitFrameEdit = useCallback(async () => {
    if (centerMode !== 'edit') return
    if (!(await saveEditorIfDirty('当前帧有未保存修改，是否保存后返回播放？'))) return
    pendingSelectTrackRef.current = null
    setCenterMode('play')
  }, [centerMode, saveEditorIfDirty])

  const goToEditFrame = useCallback(async (target: number) => {
    const fi = Math.max(0, Math.min(maxFrame, Math.floor(target)))
    if (!Number.isFinite(fi) || fi === safeFrame) return
    if (!(await saveEditorIfDirty('当前帧有未保存修改，是否保存后切换帧？'))) return
    pendingSelectTrackRef.current = selectedTrackIdRef.current
    setNotice('')
    setFrameIndex(fi)
  }, [maxFrame, safeFrame, saveEditorIfDirty])

  const seekFrame = useCallback((fi: number, keepPlaying = false) => {
    if (centerMode === 'edit') {
      void goToEditFrame(fi)
      return
    }
    stageRef.current?.seekFrame(fi, keepPlaying)
  }, [centerMode, goToEditFrame])

  const seekFromTimeline = useCallback((fi: number) => {
    if (centerMode === 'edit') {
      void goToEditFrame(fi)
      return
    }
    stageRef.current?.seekFrame(fi, true)
  }, [centerMode, goToEditFrame])

  const jumpToFrameInput = useCallback(() => {
    const n = Number(frameJumpInput)
    if (!Number.isFinite(n)) return
    if (centerMode === 'edit') void goToEditFrame(n)
    else stageRef.current?.seekFrame(n)
  }, [frameJumpInput, centerMode, goToEditFrame])

  const handleSelectTrack = useCallback((trackId: number) => {
    setSelectedTrackId(trackId)
    if (centerMode !== 'edit') return
    const st = useEditor.getState()
    if (
      st.mediaKind !== 'video_frame' || !st.docMeta
      || st.docMeta.videoId !== videoId || st.docMeta.frameIndex !== safeFrame
    ) return
    const target = st.annotations.find((a) => a.id === trackId)
    if (target) st.select([target.uid])
    else st.clearSelection()
  }, [centerMode, videoId, safeFrame])

  const leaveWorkspace = useCallback(async (path: string) => {
    if (!(await saveEditorIfDirty('当前帧有未保存修改，是否保存后离开？'))) return
    nav(path)
  }, [nav, saveEditorIfDirty])

  const changeTrackClass = async (track: VideoTrack, classId: number) => {
    if (classId === track.class_id) return
    if (!(await saveEditorIfDirty('当前帧有未保存修改，是否保存后再修改轨道类别？'))) return
    try {
      await api.patchVideoTrack(track.id, { class_id: classId })
      setRefreshTick((v) => v + 1)
      await refreshEditorFrameIfNeeded(track.id)
    } catch (e) {
      setError(errorText(e))
    }
  }

  const toggleVerify = async (track: VideoTrack) => {
    if (!(await saveEditorIfDirty('当前帧有未保存修改，是否保存后再确认轨道？'))) return
    try {
      await api.patchVideoTrack(track.id, { verified: track.source !== 'verified' })
      setRefreshTick((v) => v + 1)
      await refreshEditorFrameIfNeeded(track.id)
    } catch (e) {
      setError(errorText(e))
    }
  }

  const removeTrack = async (track: VideoTrack) => {
    if (!window.confirm(`删除轨道 #${track.id}「${track.class_name || ''}」？可在“显示已删除”里恢复。`)) {
      return
    }
    if (!(await saveEditorIfDirty('当前帧有未保存修改，是否保存后再删除轨道？'))) return
    try {
      await api.deleteVideoTrack(track.id)
      if (selectedTrackIdRef.current === track.id) setSelectedTrackId(null)
      setRefreshTick((v) => v + 1)
      await refreshEditorFrameIfNeeded(null)
    } catch (e) {
      setError(errorText(e))
    }
  }

  const restoreTrack = async (track: VideoTrack) => {
    if (!(await saveEditorIfDirty('当前帧有未保存修改，是否保存后再恢复轨道？'))) return
    try {
      await api.restoreVideoTrack(track.id)
      setRefreshTick((v) => v + 1)
      await refreshEditorFrameIfNeeded()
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

  return (
    <div className="workspace video-workspace">
      <header className="topbar">
        <div className="topbar-left">
          <Link
            to="/"
            className="brand"
            onClick={(e) => {
              if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return
              e.preventDefault()
              void leaveWorkspace('/')
            }}
          >
            Annotate_ag
          </Link>
          <span className="project-title">{project?.name ?? '…'}</span>
          <span className="media-badge">视频</span>
        </div>
        <div className="topbar-right">
          <Link
            className="btn-ghost"
            to={`/p/${projectId}/export`}
            onClick={(e) => {
              if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return
              e.preventDefault()
              void leaveWorkspace(`/p/${projectId}/export`)
            }}
          >
            导出数据
          </Link>
        </div>
      </header>
      <ModelStateCard projectId={projectId} />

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
            <div className="video-tracks-head-actions">
              <span className="muted small">
                {trackStats.total} 条
                {trackStats.verified > 0 ? ` · 已确认 ${trackStats.verified}` : ''}
              </span>
              <button
                type="button"
                className="btn-ghost tiny"
                onClick={() => setClassDialogOpen(true)}
                title="管理类别"
              >
                类别
              </button>
            </div>
          </div>

          {video && (
            <>
              {centerMode === 'play' && (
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
              )}

              {centerMode === 'edit' ? (
                <div className="video-edit-ann-panel">
                  <AnnotationList classes={classes} />
                </div>
              ) : (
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
                          onClick={() => handleSelectTrack(a.track_id)}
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
              )}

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
                        onClick={() => !deleted && handleSelectTrack(t.id)}
                        role="button"
                        tabIndex={0}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && !deleted) handleSelectTrack(t.id)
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
                              if (centerMode === 'edit') {
                                void enterFrameEdit(t.start_frame, t.id)
                              } else {
                                setSelectedTrackId(t.id)
                                seekFrame(t.start_frame)
                              }
                            }}
                          >
                            定位
                          </button>
                          {!deleted && (
                            <button
                              type="button"
                              className="btn-ghost tiny"
                              disabled={promptBusy}
                              onClick={(e) => {
                                e.stopPropagation()
                                void enterFrameEdit(t.start_frame, t.id)
                              }}
                              title="在工作台编辑当前帧标注并定位此轨道"
                            >
                              帧编辑
                            </button>
                          )}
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
                <div className="video-main-head-row">
                  <div className="ellipsis" title={video.abs_path || video.rel_path}>
                    <strong>{video.rel_path}</strong>
                  </div>
                  <div className="video-main-mode-switch" role="group" aria-label="中间区域模式">
                    <button
                      type="button"
                      className={`btn-ghost tiny${centerMode === 'play' ? ' active' : ''}`}
                      disabled={centerMode === 'edit' && editorSaving}
                      onClick={() => {
                        if (centerMode === 'play') return
                        void exitFrameEdit()
                      }}
                    >
                      播放
                    </button>
                    <button
                      type="button"
                      className={`btn-ghost tiny${centerMode === 'edit' ? ' active' : ''}`}
                      disabled={(centerMode === 'play' && promptBusy) || editorSaving}
                      onClick={() => {
                        if (centerMode === 'edit') return
                        void enterFrameEdit(safeFrame, selectedTrackId)
                      }}
                    >
                      编辑本帧
                    </button>
                  </div>
                </div>
                <div className="muted small video-main-meta">
                  {video.width}×{video.height} · 源 {Number(video.fps).toFixed(2)} fps ·{' '}
                  {fmtDuration(video.duration)} · {formatBytes(video.size_bytes)} ·{' '}
                  分析 {video.analysis_width}×{video.analysis_height} @{' '}
                  {Number(video.analysis_fps).toFixed(2)} fps（{video.analysis_frame_count} 帧）
                </div>
              </div>

              {centerMode === 'edit' ? (
                <div className="video-frame-edit-pane">
                  <div className="video-frame-edit-bar">
                    <button
                      type="button"
                      className="btn-ghost tiny"
                      disabled={safeFrame <= 0 || editorSaving}
                      onClick={() => void goToEditFrame(safeFrame - 1)}
                    >
                      ← 上一帧
                    </button>
                    <span className="muted small">
                      帧 <strong>{safeFrame}</strong> / {maxFrame}
                    </span>
                    <input
                      className="frame-jump-input"
                      type="number"
                      min={0}
                      max={maxFrame}
                      value={frameJumpInput}
                      aria-label="跳转帧号"
                      onChange={(e) => setFrameJumpInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') jumpToFrameInput()
                      }}
                    />
                    <button
                      type="button"
                      className="btn-ghost tiny"
                      disabled={editorSaving}
                      onClick={jumpToFrameInput}
                    >
                      跳转
                    </button>
                    <button
                      type="button"
                      className="btn-ghost tiny"
                      disabled={safeFrame >= maxFrame || editorSaving}
                      onClick={() => void goToEditFrame(safeFrame + 1)}
                    >
                      下一帧 →
                    </button>
                    <span className="muted small video-frame-edit-hint">
                      改框/轮廓/增删仅保存当前帧；确认在左侧按整条轨道执行
                    </span>
                  </div>
                  <EditorToolbar onSaved={handleEditorSaved} />
                  <div className="video-frame-editor-wrap">
                    {editorFrameReady ? (
                      <AnnotationCanvas onSaved={handleEditorSaved} />
                    ) : editorError ? (
                      <div className="canvas-loading interactive">
                        <span>分析帧加载失败：{editorError}</span>
                        <button
                          type="button"
                          className="btn-ghost tiny"
                          onClick={() => {
                            useEditor.setState({ error: '' })
                            if (videoId != null) void loadVideoFrame(videoId, safeFrame)
                          }}
                        >
                          重新加载当前帧
                        </button>
                      </div>
                    ) : (
                      <div className="canvas-loading">
                        <span className="spinner" />
                        分析帧与标注加载中…
                      </div>
                    )}
                  </div>
                </div>
              ) : (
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
                  onSelectTrack={(trackId) => {
                    if (trackId == null) setSelectedTrackId(null)
                    else handleSelectTrack(trackId)
                  }}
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
              )}

              <VideoTimeline
                video={video}
                frameIndex={safeFrame}
                tracks={visibleTracks}
                selectedTrackId={selectedTrackId}
                onSeek={seekFromTimeline}
                onSelectTrack={handleSelectTrack}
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
          <TrainingProgress projectId={projectId} />
          <ErrorBoundary label="Agent 面板">
            <Suspense fallback={<div className="empty-hint">正在加载 Agent 面板…</div>}>
              <AgentPanel
                projectId={projectId}
                mediaType="video"
                initialFrame={safeFrame}
                onOpenSheet={openSheet}
                onDataChanged={refreshWorkspace}
                onTaskCreated={handleTaskCreated}
              />
            </Suspense>
          </ErrorBoundary>
        </aside>
      </div>

      {classDialogOpen && (
        <div className="modal-backdrop" onClick={() => setClassDialogOpen(false)}>
          <div
            className="modal video-class-modal"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="video-class-modal-head">
              <h2>类别管理</h2>
              <button
                type="button"
                className="btn-ghost tiny"
                onClick={() => setClassDialogOpen(false)}
              >
                关闭
              </button>
            </div>
            <ClassPanel
              projectId={projectId}
              classes={classes}
              onClassesChanged={() => void refreshClasses()}
            />
          </div>
        </div>
      )}
    </div>
  )
}
