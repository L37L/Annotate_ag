import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import ModelStateCard from '../components/ModelStateCard'
import { Link, useLocation, useNavigate, useParams, useSearchParams } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type { ClassLabel, ImageRow, Project, Task } from '../api/types'
import AddImagesDialog, { type AddImagesResult } from '../components/AddImagesDialog'
import AgentPanel from '../components/AgentPanel'
import WorkspaceSplitCanvas from '../components/Canvas/WorkspaceSplitCanvas'
import ImportDialog from '../components/ImportDialog'
import ErrorBoundary from '../components/ErrorBoundary'
import ImageGrid from '../components/ImageGrid'
import SheetViewer from '../components/SheetViewer'
import TaskProgress from '../components/TaskProgress'
import { useEditor } from '../store/editorStore'
import { prefetchImage, prefetchImagesOnIdle } from '../utils/imageCache'

const PAGE_SIZE = 500
const MIN_CENTER = 320

const LEFT_KEY = 'annotate.workspace.leftWidth'
const RIGHT_KEY = 'annotate.workspace.rightWidth'
/** 左栏可以拖到很窄；继续往左拖过这个阈值就直接隐藏。 */
const LEFT_MIN = 140
const LEFT_HIDE_AT = 120

type ResizeSide = 'left' | 'right'

const TASK_NOTICE_STATE: Record<Task['state'], string> = {
  pending: '等待中',
  running: '进行中',
  done: '已完成',
  partial: '部分失败',
  failed: '失败',
  cancelled: '已取消',
}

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

function readStoredBool(key: string, fallback: boolean): boolean {
  try {
    const v = window.localStorage.getItem(key)
    return v == null ? fallback : v === '1'
  } catch {
    return fallback
  }
}

interface ComparisonDoneNotice {
  name: string
  adopted: number
  kept: number
  unchanged: number
  ignored: number
  deleted: number
}

export default function WorkspacePage() {
  const { projectId = '' } = useParams()
  const nav = useNavigate()
  const location = useLocation()
  const [searchParams] = useSearchParams()
  const focusId = Number(searchParams.get('focus') || '') || null
  // ?task=xxx 时左侧网格切换为「某个小批量任务的图片批次」
  const batchTaskId = searchParams.get('task') || ''

  const comparisonDone = (
    location.state as { comparisonDone?: ComparisonDoneNotice } | null
  )?.comparisonDone ?? null

  const [viewerUrl, setViewerUrl] = useState<string | null>(null)
  const [showImport, setShowImport] = useState(false)
  const [showAddImages, setShowAddImages] = useState(false)
  const [addImagesNotice, setAddImagesNotice] = useState('')
  const [showGrid, setShowGrid] = useState(() =>
    readStoredBool('annotate.workspace.showGrid', true),
  )

  const [project, setProject] = useState<Project | null>(null)
  const [classes, setClasses] = useState<ClassLabel[]>([])
  const [images, setImages] = useState<ImageRow[]>([])
  const [cursor, setCursor] = useState<number | null>(0)
  const [total, setTotal] = useState(0)
  const [statusFilter, setStatusFilter] = useState('')
  const [search, setSearch] = useState('')
  const [tasks, setTasks] = useState<Task[]>([])
  const [completionNotices, setCompletionNotices] = useState<Task[]>([])
  const prevTaskStates = useRef<Map<string, Task['state']>>(new Map())
  const taskPollInitialized = useRef(false)
  const [error, setError] = useState('')
  const [loadingImages, setLoadingImages] = useState(false)

  const imageId = useEditor((s) => s.imageId)
  const loadImage = useEditor((s) => s.loadImage)
  const setProjectId = useEditor((s) => s.setProject)
  const setClassesInStore = useEditor((s) => s.setClasses)
  const dirty = useEditor((s) => s.dirty)
  const editorLoading = useEditor((s) => s.loading)
  const editorError = useEditor((s) => s.error)
  const annotationCount = useEditor((s) => s.annotations.length)

  const searchTimer = useRef<number | null>(null)

  // ---- 左右侧栏宽度（可拖拽，记住上次的选择）----
  const [leftWidth, setLeftWidth] = useState(() => readStoredWidth(LEFT_KEY, 340, LEFT_MIN, 640))
  const [rightWidth, setRightWidth] = useState(() => readStoredWidth(RIGHT_KEY, 380, 280, 760))
  const bodyRef = useRef<HTMLDivElement | null>(null)
  const widthsRef = useRef({ left: leftWidth, right: rightWidth })
  const resizeCleanup = useRef<(() => void) | null>(null)

  useEffect(() => {
    widthsRef.current = { left: leftWidth, right: rightWidth }
  }, [leftWidth, rightWidth])

  useEffect(() => {
    try {
      localStorage.setItem('annotate.workspace.showGrid', showGrid ? '1' : '0')
    } catch {
      /* 忽略 */
    }
  }, [showGrid])

  useEffect(() => () => resizeCleanup.current?.(), [])

  // 窗口变小（或从复核页返回时视口不同）时重新夹紧两栏宽度，
  // 保证中栏至少 MIN_CENTER，避免右栏被挤出/内容错位。
  const clampWidths = useCallback(() => {
    // 用 || 而不是 ??：元素存在但布局尚未完成时 clientWidth 可能是 0
    const bodyWidth = bodyRef.current?.clientWidth || window.innerWidth
    const { left, right } = widthsRef.current
    const nextRight = clamp(
      right, 280, Math.min(760, Math.max(280, bodyWidth - left - MIN_CENTER - 12)),
    )
    const nextLeft = clamp(
      left, LEFT_MIN, Math.min(640, Math.max(LEFT_MIN, bodyWidth - nextRight - MIN_CENTER - 12)),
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
  }, [clampWidths, showGrid])

  const startResize = (side: ResizeSide) => (e: ReactPointerEvent<HTMLDivElement>) => {
    e.preventDefault()
    resizeCleanup.current?.()
    const startX = e.clientX
    const startWidth = side === 'left' ? leftWidth : rightWidth
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'

    const finish = () => {
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', finish)
      try {
        localStorage.setItem(LEFT_KEY, String(widthsRef.current.left))
        localStorage.setItem(RIGHT_KEY, String(widthsRef.current.right))
      } catch {
        /* 隐私模式下 localStorage 可能不可用，忽略 */
      }
      resizeCleanup.current = null
    }

    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - startX
      const bodyWidth = bodyRef.current?.clientWidth ?? window.innerWidth
      const other = side === 'left' ? widthsRef.current.right : widthsRef.current.left
      const maxAllowed = Math.max(
        side === 'left' ? LEFT_MIN : 280,
        bodyWidth - other - MIN_CENTER - 12,
      )
      if (side === 'left') {
        const raw = startWidth + dx
        // 继续往左拖过阈值：直接隐藏图库，而不是卡在一个几乎不可用的宽度
        if (raw <= LEFT_HIDE_AT) {
          widthsRef.current.left = Math.max(240, Math.min(340, startWidth))
          setShowGrid(false)
          finish()
          return
        }
        const next = clamp(raw, LEFT_MIN, Math.min(640, maxAllowed))
        widthsRef.current.left = next
        setLeftWidth(next)
      } else {
        const next = clamp(startWidth - dx, 280, Math.min(760, maxAllowed))
        widthsRef.current.right = next
        setRightWidth(next)
      }
    }

    resizeCleanup.current = finish
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', finish)
  }

  // 从复核队列「去修改」跳转过来时，直接打开对应图片
  const focusApplied = useRef<number | null>(null)
  useEffect(() => {
    if (focusId == null || focusApplied.current === focusId) return
    focusApplied.current = focusId
    setStatusFilter('')
    setSearch('')
    prefetchImage(api.displayUrl(focusId))
    void loadImage(focusId, images.find((i) => i.id === focusId))
  }, [focusId, images, loadImage])

  // 从复核页返回时不要保留上一页的滚动位置
  useEffect(() => {
    window.scrollTo(0, 0)
  }, [projectId])

  // 关闭/刷新标签页时提醒有未保存标注（切图会自动保存，但关页面不会）
  useEffect(() => {
    if (!dirty) return
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', handler)
    return () => window.removeEventListener('beforeunload', handler)
  }, [dirty])

  // 离开工作台（去复核/导出/首页）前提醒；留在本页则什么都不做
  const guardLeave = (e: React.MouseEvent) => {
    if (dirty && !window.confirm('当前图片有未保存的标注，离开会丢失。确定离开？')) {
      e.preventDefault()
    }
  }

  // ---- 项目与类别 ----
  const loadProject = useCallback(async () => {
    try {
      const data = await api.getProject(projectId)
      setProject(data.project)
      const cls = data.project.classes ?? []
      setClasses(cls)
      setClassesInStore(cls)
      setProjectId(projectId)
    } catch (e) {
      setError(errorText(e))
    }
  }, [projectId, setClassesInStore, setProjectId])

  useEffect(() => {
    void loadProject()
  }, [loadProject])

  // 图例双击改名：全项目同步（后端 PATCH 会改 class_label 并在未完成任务里替换类别名）
  const renameClass = useCallback(
    async (classId: number, name: string) => {
      try {
        const data = await api.updateClass(projectId, classId, { name })
        const apply = (list: ClassLabel[]) =>
          list.map((c) => (c.id === classId ? data.class : c))
        setClasses(apply)
        setClassesInStore(apply(useEditor.getState().classes))
        setError('')
      } catch (e) {
        setError(errorText(e))
      }
    },
    [projectId, setClassesInStore],
  )

  // ---- 图片列表（游标分页）----
  const loadImages = useCallback(
    async (reset: boolean) => {
      if (loadingImages) return
      setLoadingImages(true)
      try {
        const cur = reset ? 0 : (cursor ?? 0)
        const data = batchTaskId
          ? await api.listTaskImages(batchTaskId, { cursor: cur, limit: PAGE_SIZE })
          : await api.listImages(projectId, {
              status: statusFilter || undefined,
              search: search || undefined,
              cursor: cur,
              limit: PAGE_SIZE,
            })
        setImages((prev) => (reset ? data.images : [...prev, ...data.images]))
        setCursor(data.next_cursor)
        setTotal(data.total)
      } catch (e) {
        setError(errorText(e))
      } finally {
        setLoadingImages(false)
      }
    },
    [projectId, batchTaskId, statusFilter, search, cursor, loadingImages],
  )

  useEffect(() => {
    setCursor(0)
    if (batchTaskId) {
      // 批次视图不支持状态/搜索筛选，进入时清掉旧条件
      setStatusFilter('')
      setSearch('')
    }
    void loadImages(true)
    // 只在筛选/批次条件变化时重置加载
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, statusFilter, batchTaskId])

  // 搜索防抖
  useEffect(() => {
    if (searchTimer.current) window.clearTimeout(searchTimer.current)
    searchTimer.current = window.setTimeout(() => {
      setCursor(0)
      void loadImages(true)
    }, 350)
    return () => {
      if (searchTimer.current) window.clearTimeout(searchTimer.current)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [search])

  // ---- 任务轮询 ----
  const loadTasks = useCallback(async () => {
    try {
      const data = await api.listTasks(projectId, 8)
      setTasks(data.tasks)
      // 只在本次页面会话里“从运行中变为终态”时提醒；首次加载不为历史任务补弹。
      const terminal = new Set(['done', 'partial', 'failed', 'cancelled'])
      const additions: Task[] = []
      for (const t of data.tasks) {
        const prev = prevTaskStates.current.get(t.id)
        if (taskPollInitialized.current
          && prev != null
          && (prev === 'pending' || prev === 'running')
          && terminal.has(t.state)) {
          additions.push(t)
        }
        prevTaskStates.current.set(t.id, t.state)
      }
      taskPollInitialized.current = true
      if (additions.length) {
        setCompletionNotices((prev) => {
          const seen = new Set(prev.map((t) => t.id))
          return [...prev, ...additions.filter((t) => !seen.has(t.id))].slice(-3)
        })
      }
    } catch {
      /* 任务列表失败不影响主流程 */
    }
  }, [projectId])

  useEffect(() => {
    void loadTasks()
    const t = window.setInterval(() => void loadTasks(), 4000)
    return () => window.clearInterval(t)
  }, [loadTasks])

  // ---- 切图：自动保存当前修改，失败则不切换 ----
  const pick = useCallback(
    async (id: number) => {
      // 同一张图加载失败后，再点一次应该是重试，而不是被提前 return 吃掉
      if (id === imageId && !useEditor.getState().error) return
      // 先把目标图放进缓存，和「保存当前图」并行；大图切起来会明显更快
      prefetchImage(api.displayUrl(id))
      if (dirty) {
        // 马上要切走，不需要再回读当前图的标注；省一次往返
        const ok = await useEditor.getState().save(false)
        if (!ok) {
          setError(useEditor.getState().error || '保存失败，已取消切换图片')
          return
        }
      }
      setViewerUrl(null)
      // 带上图库行：store 会立刻切换底图元信息、开始下载新图，
      // 不必等 annotations 接口回来才换图。
      await loadImage(id, images.find((i) => i.id === id))
    },
    [dirty, imageId, images, loadImage],
  )

  const retryAnnotations = useCallback(() => {
    if (imageId == null) return
    void loadImage(imageId, images.find((i) => i.id === imageId))
  }, [imageId, images, loadImage])

  // 只预取前后各一张：←/→ 连续切图基本秒开，又不至于一次拖 3 张原图。
  // 当前图开始加载后的空闲时段就预取（不必固定等 500ms）；全局队列限 2 并发，
  // 慢网络/省流量模式会自动跳过（见 imageCache）。
  useEffect(() => {
    if (imageId == null || images.length === 0) return
    const idx = images.findIndex((i) => i.id === imageId)
    if (idx < 0) return
    return prefetchImagesOnIdle(
      [images[idx + 1], images[idx - 1]].map((n) => (n ? api.displayUrl(n.id) : null)),
    )
  }, [imageId, images])

  // ←/→ 在当前列表（项目或任务批次）里切换；输入框/多边形绘制时不抢键
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable)) return
      if (e.key === 'Escape' && viewerUrl) {
        setViewerUrl(null)
        return
      }
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
      // 正在绘制/提示时方向键留给当前工具，避免误切图
      if (['polygon', 'point', 'prompt_box'].includes(useEditor.getState().tool)) return
      const idx = images.findIndex((i) => i.id === imageId)
      if (idx < 0) return
      const next = images[idx + (e.key === 'ArrowLeft' ? -1 : 1)]
      if (!next) return
      e.preventDefault()
      void pick(next.id)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [images, imageId, pick, viewerUrl])

  const openSheet = useCallback((url: string) => {
    setViewerUrl(url)
  }, [])

  const toggleGrid = () => setShowGrid((v) => !v)

  const saveBeforeDialog = async () => {
    if (!useEditor.getState().dirty) return true
    return useEditor.getState().save(false)
  }

  const openImport = async () => {
    if (!(await saveBeforeDialog())) return
    setShowImport(true)
  }

  const openAddImages = async () => {
    if (!(await saveBeforeDialog())) return
    setShowAddImages(true)
  }

  const onImagesAdded = async (result: AddImagesResult) => {
    setShowAddImages(false)
    const added = result.added ?? result.indexed
    setAddImagesNotice(
      added > 0
        ? `已添加 ${added} 张图片，项目共 ${result.total} 张。`
        : `没有发现新图片，项目共 ${result.total} 张。`,
    )
    await loadProject()
    void loadImages(true)
  }

  const counts = project?.image_counts ?? {}
  const reviewCount = (project?.review_counts?.pending ?? 0)

  return (
    <div className="workspace">
      <header className="topbar">
        <div className="topbar-left">
          <Link to="/" className="brand" onClick={guardLeave}>
            Annotate_ag
          </Link>
          <span className="project-title">{project?.name ?? '…'}</span>
        </div>
        <div className="topbar-right">
          <button type="button" className="btn-ghost tiny" onClick={toggleGrid}>
            {showGrid ? '隐藏图库' : '显示图库'}
          </button>
          <button type="button" className="btn-ghost" onClick={() => void openAddImages()}>
            添加图片
          </button>
          <button type="button" className="btn-ghost" onClick={() => void openImport()}>
            导入标签
          </button>
          <Link
            className="btn-primary"
            to={`/p/${projectId}/review${imageId ? `?image=${imageId}` : ''}`}
            onClick={guardLeave}
            title={imageId ? '直接编辑当前图片，不需要先在复核队列里' : '打开复核队列'}
          >
            {imageId ? '编辑当前图' : `复核队列${reviewCount > 0 ? ` (${reviewCount})` : ''}`}
          </Link>
          <Link className="btn-ghost" to={`/p/${projectId}/export`} onClick={guardLeave}>
            导出数据集
          </Link>
        </div>
      </header>
      <ModelStateCard projectId={projectId} />

      {showImport && (
        <ImportDialog
          projectId={projectId}
          classes={classes}
          initialPath={project?.root_dir ?? ''}
          onClose={() => setShowImport(false)}
          onImported={async () => {
            setShowImport(false)
            await loadProject()
            void loadImages(true)
            if (!useEditor.getState().dirty) {
              void useEditor.getState().reload()
            }
          }}
        />
      )}

      {showAddImages && (
        <AddImagesDialog
          projectId={projectId}
          projectRoot={project?.root_dir ?? ''}
          onClose={() => setShowAddImages(false)}
          onAdded={(result) => void onImagesAdded(result)}
        />
      )}

      {error && <div className="err top-err">{error}</div>}

      {addImagesNotice && (
        <div className="notice top-err">
          <span>{addImagesNotice}</span>
          <button type="button" className="btn-ghost tiny" onClick={() => setAddImagesNotice('')}>
            知道了
          </button>
        </div>
      )}

      {comparisonDone && (
        <div className="notice top-err compare-done">
          <span>
            对比「{comparisonDone.name}」已完成：采用新 {comparisonDone.adopted} 条，
            保留原 {comparisonDone.kept} 条，一致 {comparisonDone.unchanged} 条，
            忽略 {comparisonDone.ignored} 条
            {comparisonDone.deleted > 0 ? `，删除原标注 ${comparisonDone.deleted} 条` : ''}。
            工作台显示的是最终标注。
          </span>
          <button
            type="button"
            className="btn-ghost tiny"
            onClick={() => nav(`${location.pathname}${location.search}`, { replace: true, state: null })}
          >
            知道了
          </button>
        </div>
      )}

      {completionNotices.length > 0 && (
        <div className="task-completion-notices">
          {completionNotices.map((t) => {
            const progress = t.progress ?? {
              total: t.total, done: t.done, failed: t.failed, running: 0,
            }
            return (
              <div key={t.id} className="notice task-completion-notice">
                <span>
                  任务「{t.name || t.id}」{TASK_NOTICE_STATE[t.state]}：
                  {progress.done + progress.failed}/{progress.total}
                  {progress.failed > 0 ? `，失败 ${progress.failed}` : ''}
                </span>
                <span className="task-completion-actions">
                  <button
                    type="button"
                    className="btn-ghost tiny"
                    onClick={() => nav(`/p/${projectId}?task=${t.id}`)}
                  >
                    查看结果
                  </button>
                  <button
                    type="button"
                    className="btn-ghost tiny"
                    aria-label="关闭任务完成提醒"
                    onClick={() => setCompletionNotices((prev) => prev.filter((x) => x.id !== t.id))}
                  >
                    关闭
                  </button>
                </span>
              </div>
            )
          })}
        </div>
      )}

      <div className="workspace-body" ref={bodyRef}>
        {showGrid && (
          <aside className="col-left" style={{ width: leftWidth }}>
            {batchTaskId ? (
              <div className="batch-banner">
                <div className="batch-title">
                  任务批次 <span className="muted small">{total} 张</span>
                </div>
                <div className="muted small">←/→ 切换图片，切换时自动保存</div>
                <button
                  type="button"
                  className="btn-ghost tiny"
                  onClick={() => nav(`/p/${projectId}`)}
                >
                  返回全部图片
                </button>
              </div>
            ) : (
              <div className="grid-filters">
                <input
                  className="search"
                  placeholder="搜索文件名…"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
                <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
                  <option value="">全部状态</option>
                  <option value="unlabeled">未标注 ({(counts.unlabeled ?? 0)})</option>
                  <option value="auto">自动标注 ({(counts.auto ?? 0)})</option>
                  <option value="manual">已改过 ({(counts.manual ?? 0)})</option>
                  <option value="verified">已确认 ({(counts.verified ?? 0)})</option>
                  <option value="imported">导入 ({(counts.imported ?? 0)})</option>
                  <option value="needs_review">待复核 ({(counts.needs_review ?? 0)})</option>
                  <option value="empty">无检出 ({(counts.empty ?? 0)})</option>
                </select>
              </div>
            )}
            <div className="grid-stat muted small">
              {batchTaskId ? '本批' : '共'} {total} 张，已加载 {images.length} 张
              {!batchTaskId && <span> · ←/→ 切图自动保存</span>}
            </div>
            <ImageGrid
              images={images}
              currentId={imageId}
              onPick={(id) => void pick(id)}
              hasMore={cursor !== null}
              onLoadMore={() => void loadImages(false)}
            />
          </aside>
        )}

        {showGrid && (
          <div
            className="splitter"
            role="separator"
            aria-label="调整图片栏宽度"
            title="拖动调整宽度；拖到最窄或双击可隐藏"
            onPointerDown={startResize('left')}
            onDoubleClick={() => setShowGrid(false)}
          />
        )}

        <main className="col-center">
          <ErrorBoundary label="画布">
            <WorkspaceSplitCanvas onRenameClass={renameClass} />
          </ErrorBoundary>
          {imageId != null && (editorLoading || (editorError && annotationCount === 0)) && (
            <div className={`canvas-status${editorError ? ' err' : ''}`} role="status">
              {editorError ? (
                <>
                  <span className="ellipsis" title={editorError}>
                    标注加载失败：{editorError}
                  </span>
                  <button type="button" className="btn-ghost tiny" onClick={retryAnnotations}>
                    重试
                  </button>
                </>
              ) : (
                <>
                  <span className="spinner" />
                  标注加载中…
                </>
              )}
            </div>
          )}
          {imageId != null && (
            <Link
              className="canvas-edit-fab"
              to={`/p/${projectId}/review?image=${imageId}`}
              onClick={guardLeave}
              title="直接编辑当前图片，不需要先在复核队列里"
            >
              编辑此图
            </Link>
          )}
          {viewerUrl && (
            <SheetViewer url={viewerUrl} onClose={() => setViewerUrl(null)} />
          )}
        </main>

        <div
          className="splitter"
          role="separator"
          aria-label="调整标注/Agent 栏宽度"
          onPointerDown={startResize('right')}
        />

        <aside className="col-right" style={{ width: rightWidth }}>
          {tasks.length > 0 && <TaskProgress tasks={tasks} />}
          <ErrorBoundary label="Agent 面板">
            <AgentPanel
              projectId={projectId}
              onOpenSheet={openSheet}
              onDataChanged={() => {
                void loadProject()
                void loadTasks()
                void loadImages(true)
                void useEditor.getState().reload()
              }}
              onTaskCreated={() => {
                void loadTasks()
                // 任务跑完会有新标注，过一会儿刷新网格状态
                window.setTimeout(() => void loadImages(true), 3000)
              }}
            />
          </ErrorBoundary>
        </aside>
      </div>
    </div>
  )
}
