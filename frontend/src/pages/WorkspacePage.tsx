import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type { ClassLabel, ImageRow, Project, Task } from '../api/types'
import AgentPanel from '../components/AgentPanel'
import AnnotationList from '../components/AnnotationList'
import AnnotationCanvas from '../components/Canvas/AnnotationCanvas'
import ClassPanel from '../components/ClassPanel'
import ErrorBoundary from '../components/ErrorBoundary'
import ImageGrid from '../components/ImageGrid'
import TaskProgress from '../components/TaskProgress'
import { useEditor } from '../store/editorStore'

const PAGE_SIZE = 300

type RightTab = 'edit' | 'agent'

export default function WorkspacePage() {
  const { projectId = '' } = useParams()

  const [project, setProject] = useState<Project | null>(null)
  const [classes, setClasses] = useState<ClassLabel[]>([])
  const [images, setImages] = useState<ImageRow[]>([])
  const [cursor, setCursor] = useState<number | null>(0)
  const [total, setTotal] = useState(0)
  const [statusFilter, setStatusFilter] = useState('')
  const [search, setSearch] = useState('')
  const [tasks, setTasks] = useState<Task[]>([])
  const [tab, setTab] = useState<RightTab>('edit')
  const [error, setError] = useState('')
  const [loadingImages, setLoadingImages] = useState(false)

  const imageId = useEditor((s) => s.imageId)
  const loadImage = useEditor((s) => s.loadImage)
  const setProjectId = useEditor((s) => s.setProject)
  const setClassesInStore = useEditor((s) => s.setClasses)
  const dirty = useEditor((s) => s.dirty)

  const searchTimer = useRef<number | null>(null)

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

  // ---- 图片列表（游标分页）----
  const loadImages = useCallback(
    async (reset: boolean) => {
      if (loadingImages) return
      setLoadingImages(true)
      try {
        const cur = reset ? 0 : (cursor ?? 0)
        const data = await api.listImages(projectId, {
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
    [projectId, statusFilter, search, cursor, loadingImages],
  )

  useEffect(() => {
    setCursor(0)
    void loadImages(true)
    // 只在筛选条件变化时重置加载
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, statusFilter])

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
    } catch {
      /* 任务列表失败不影响主流程 */
    }
  }, [projectId])

  useEffect(() => {
    void loadTasks()
    const t = window.setInterval(() => void loadTasks(), 4000)
    return () => window.clearInterval(t)
  }, [loadTasks])

  // ---- 切图时提示未保存 ----
  const pick = async (id: number) => {
    if (id === imageId) return
    if (dirty) {
      const ok = window.confirm('当前图片有未保存的修改，切换会丢失。要先保存吗？')
      if (ok) await useEditor.getState().save()
    }
    await loadImage(id)
  }

  const counts = project?.image_counts ?? {}
  const reviewCount = (project?.review_counts?.pending ?? 0)

  return (
    <div className="workspace">
      <header className="topbar">
        <div className="topbar-left">
          <Link to="/" className="brand">
            Annotate_ag
          </Link>
          <span className="project-title">{project?.name ?? '…'}</span>
        </div>
        <div className="topbar-right">
          <Link className="btn-ghost" to={`/p/${projectId}/review`}>
            复核队列{reviewCount > 0 ? ` (${reviewCount})` : ''}
          </Link>
          <Link className="btn-ghost" to={`/p/${projectId}/export`}>
            导出数据集
          </Link>
        </div>
      </header>

      {error && <div className="err top-err">{error}</div>}

      <div className="workspace-body">
        <aside className="col-left">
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
              <option value="empty">无检出 ({(counts.empty ?? 0)})</option>
            </select>
          </div>
          <div className="grid-stat muted small">
            共 {total} 张，已加载 {images.length} 张
          </div>
          <ImageGrid
            images={images}
            currentId={imageId}
            onPick={(id) => void pick(id)}
            hasMore={cursor !== null}
            onLoadMore={() => void loadImages(false)}
          />
        </aside>

        <main className="col-center">
          <ErrorBoundary label="画布">
            <AnnotationCanvas />
          </ErrorBoundary>
        </main>

        <aside className="col-right">
          <div className="tabs">
            <button
              type="button"
              className={tab === 'edit' ? 'active' : ''}
              onClick={() => setTab('edit')}
            >
              标注
            </button>
            <button
              type="button"
              className={tab === 'agent' ? 'active' : ''}
              onClick={() => setTab('agent')}
            >
              Agent
            </button>
          </div>

          {tasks.length > 0 && <TaskProgress tasks={tasks} />}

          <div className="tab-body">
            {/* 两个页签都保持挂载：切走再切回不会丢 Agent 的对话、
                正在进行的请求和本地输入；隐藏用 hidden 而不是卸载。 */}
            <div className="tab-pane" hidden={tab !== 'edit'}>
              <ClassPanel
                projectId={projectId}
                classes={classes}
                onClassesChanged={() => void loadProject()}
              />
              <AnnotationList classes={classes} />
            </div>
            <div className="tab-pane" hidden={tab !== 'agent'}>
              <ErrorBoundary label="Agent 面板">
                <AgentPanel
                  projectId={projectId}
                  onTaskCreated={() => {
                    void loadTasks()
                    // 任务跑完会有新标注，过一会儿刷新网格状态
                    window.setTimeout(() => void loadImages(true), 3000)
                  }}
                />
              </ErrorBoundary>
            </div>
          </div>
        </aside>
      </div>
    </div>
  )
}
