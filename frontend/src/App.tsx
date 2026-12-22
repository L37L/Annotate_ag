import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { lazy, Suspense, useEffect, useState } from 'react'
import { BrowserRouter, Navigate, Route, Routes, useLocation, useParams } from 'react-router-dom'

import { api, errorText } from './api/client'
import ProjectsPage from './pages/ProjectsPage'

// 各工作台/导出/复核页按路由懒加载，主页不再预拉 Konva/AgentPanel 等重型模块。
const ExportPage = lazy(() => import('./pages/ExportPage'))
const ReviewPage = lazy(() => import('./pages/ReviewPage'))
const VideoWorkspacePage = lazy(() => import('./pages/VideoWorkspacePage'))
const WorkspacePage = lazy(() => import('./pages/WorkspacePage'))

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      // 标注时频繁切图，窗口失焦重拉会很吵
      refetchOnWindowFocus: false,
      retry: 1,
      staleTime: 5_000,
    },
  },
})

/** 读取项目媒体类型，决定进入图片工作台还是视频工作台。 */
function useProjectMedia(projectId: string) {
  const [state, setState] = useState<{
    loading: boolean
    media: 'image' | 'video' | null
    error: string
  }>({ loading: true, media: null, error: '' })

  useEffect(() => {
    let cancelled = false
    setState({ loading: true, media: null, error: '' })
    void api.getProject(projectId).then((r) => {
      if (cancelled) return
      setState({
        loading: false,
        media: r.project.media_type === 'video' ? 'video' : 'image',
        error: '',
      })
    }).catch((e) => {
      if (cancelled) return
      setState({ loading: false, media: null, error: errorText(e) })
    })
    return () => {
      cancelled = true
    }
  }, [projectId])
  return state
}

function ProjectWorkspaceRoute() {
  const { projectId = '' } = useParams()
  const { loading, media, error } = useProjectMedia(projectId)
  if (loading) return <div className="page"><div className="empty-hint">加载中…</div></div>
  if (error) return <div className="page"><div className="err">{error}</div></div>
  if (media === 'video') return <VideoWorkspacePage />
  return <WorkspacePage />
}

/** 视频项目不再有独立复核页：旧链接回工作台，保留 frame/track 等查询参数。 */
function VideoReviewRedirect() {
  const { projectId = '' } = useParams()
  const location = useLocation()
  return <Navigate to={`/p/${projectId}${location.search}`} replace />
}

function ProjectReviewRoute() {
  const { projectId = '' } = useParams()
  const { loading, media, error } = useProjectMedia(projectId)
  if (loading) return <div className="page"><div className="empty-hint">加载中…</div></div>
  if (error) return <div className="page"><div className="err">{error}</div></div>
  // 图片项目保留独立复核页；视频项目统一回工作台（逐帧编辑在工作台内切换）。
  if (media === 'video') return <VideoReviewRedirect />
  return <ReviewPage />
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Suspense
          fallback={<div className="page"><div className="empty-hint">加载中…</div></div>}
        >
          <Routes>
            <Route path="/" element={<ProjectsPage />} />
            <Route path="/p/:projectId" element={<ProjectWorkspaceRoute />} />
            <Route path="/p/:projectId/review" element={<ProjectReviewRoute />} />
            <Route path="/p/:projectId/export" element={<ExportPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </QueryClientProvider>
  )
}
