import type {
  AgentMessage,
  AgentReply,
  AgentSession,
  AgentHealth,
  AnnotationsResponse,
  ClassLabel,
  Comparison,
  ComparisonImageDetail,
  ComparisonResolveAllResult,
  ComparisonResolveResult,
  ExportPreview,
  ExportResult,
  ExportSpecPayload,
  ImageRow,
  ImportBatch,
  ImportPreview,
  Project,
  QualityReport,
  RefineResponse,
  ReviewItem,
  RuntimeConfig,
  Task,
  TaskImagesResponse,
  TaskSummary,
} from './types'

/**
 * 后端 API 客户端。
 *
 * 走 vite 的代理（见 vite.config.ts），所以这里用相对路径；
 * 生产构建时前端与后端同源，也同样成立。
 */

export class ApiError extends Error {
  status: number
  detail: unknown
  constructor(status: number, detail: unknown) {
    super(typeof detail === 'string' ? detail : `HTTP ${status}`)
    this.status = status
    this.detail = detail
  }
}

type PerfEntry = {
  path: string
  method: string
  status: number
  total_ms: number
  server_ms: number | null
  at: number
}

const perfEntries: PerfEntry[] = []

function recordPerf(entry: PerfEntry): void {
  perfEntries.push(entry)
  if (perfEntries.length > 50) perfEntries.shift()
  if (typeof window !== 'undefined') {
    ;(window as Window & { __annotatePerf?: PerfEntry[] }).__annotatePerf = perfEntries
  }
  const meta = import.meta as ImportMeta & { env?: { DEV?: boolean } }
  let verbose = Boolean(meta.env?.DEV)
  try {
    verbose = verbose || localStorage.getItem('annotate.perf') === '1'
  } catch {
    /* 隐私模式下 localStorage 可能抛错 */
  }
  // 只提示慢请求；Server-Timing 缺失（旧 API / 静态资源）时不刷屏
  if (verbose && entry.total_ms >= 800) {
    console.warn(
      `[perf] ${entry.method} ${entry.path} ${entry.total_ms.toFixed(0)}ms` +
      `（服务端 ${entry.server_ms == null ? '?' : entry.server_ms.toFixed(0)}ms）`,
      entry,
    )
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const started = performance.now()
  let status = 0
  let serverMs: number | null = null
  try {
    const res = await fetch(path, {
      ...init,
      // 项目/标注这类元信息随时可能被别的窗口或 Agent 修改；
      // 禁止浏览器用旧的 GET 响应（否则删除项目后刷新列表还会看到它）。
      cache: init?.cache ?? 'no-store',
      headers: {
        ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
        ...(init?.headers ?? {}),
      },
    })
    status = res.status
    const timing = res.headers.get('Server-Timing') ?? ''
    const match = /dur=([\d.]+)/.exec(timing)
    serverMs = match ? Number(match[1]) : null

    if (!res.ok) {
      let detail: unknown = res.statusText
      try {
        const body = await res.json()
        // FastAPI 的错误体是 {detail: "..."} / {detail: {...}}
        detail = body?.detail ?? body
      } catch {
        /* 非 JSON 响应，用 statusText */
      }
      throw new ApiError(res.status, detail)
    }

    if (res.status === 204) return undefined as T
    return (await res.json()) as T
  } finally {
    recordPerf({
      path,
      method: (init?.method ?? 'GET').toUpperCase(),
      status,
      total_ms: performance.now() - started,
      server_ms: serverMs,
      at: Date.now(),
    })
  }
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) })
const put = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'PUT', body: body === undefined ? undefined : JSON.stringify(body) })
const patch = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'PATCH', body: body === undefined ? undefined : JSON.stringify(body) })
const del = <T>(path: string) => request<T>(path, { method: 'DELETE' })

export const api = {
  // ---------------- 元信息 ----------------
  runtimeConfig: () => request<RuntimeConfig>('/api/config'),

  browse: (path?: string, includeFiles = false) => {
    const qs = new URLSearchParams()
    if (path) qs.set('path', path)
    if (includeFiles) qs.set('include_files', '1')
    const suffix = qs.toString()
    return request<{
      path: string
      parent: string | null
      dirs: { name: string; path: string; has_subdirs: boolean }[]
      files: { name: string; path: string }[]
      image_count_here: number
      roots: string[]
    }>(`/api/browse${suffix ? `?${suffix}` : ''}`)
  },

  // ---------------- 项目 ----------------
  listProjects: () => request<{ projects: Project[] }>('/api/projects'),

  createProject: (body: {
    name: string
    root_dir?: string
    description?: string
    classes?: { name: string; name_en?: string; color?: string; synonyms?: string[] }[]
  }) => post<{ project: Project }>('/api/projects', body),

  getProject: (id: string) => request<{ project: Project }>(`/api/projects/${id}`),
  patchProject: (id: string, body: Partial<Pick<Project, 'name' | 'root_dir' | 'description'>>) =>
    patch<{ project: Project }>(`/api/projects/${id}`, body),
  deleteProject: (id: string) => del<{ ok: boolean }>(`/api/projects/${id}`),

  indexProject: (id: string, body: { path?: string; recursive?: boolean; limit?: number }) =>
    post<{ indexed: number; total: number; counts: Record<string, number> }>(
      `/api/projects/${id}/index`,
      body,
    ),

  folderStats: (id: string) => request<Record<string, unknown>>(`/api/projects/${id}/folder_stats`),

  // ---------------- 类别 ----------------
  listClasses: (projectId: string) =>
    request<{ classes: ClassLabel[] }>(`/api/projects/${projectId}/classes`),
  addClass: (projectId: string, body: { name: string; name_en?: string; color?: string }) =>
    post<{ class: ClassLabel }>(`/api/projects/${projectId}/classes`, body),
  updateClass: (
    projectId: string,
    classId: number,
    body: { name?: string; name_en?: string; color?: string; synonyms?: string[] },
  ) =>
    request<{ class: ClassLabel }>(`/api/projects/${projectId}/classes/${classId}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  deleteClass: (classId: number) => del<{ ok: boolean }>(`/api/classes/${classId}`),

  // ---------------- 图片 ----------------
  listImages: (
    projectId: string,
    params: { status?: string; split?: string; search?: string; cursor?: number; limit?: number } = {},
  ) => {
    const q = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') q.set(k, String(v))
    })
    return request<{
      images: ImageRow[]
      next_cursor: number | null
      total: number
      counts: Record<string, number>
    }>(`/api/projects/${projectId}/images?${q.toString()}`)
  },

  getImage: (id: number) => request<{ image: ImageRow }>(`/api/images/${id}`),
  imageFileUrl: (id: number) => `/api/images/${id}/file`,
  thumbnailUrl: (id: number) => `/api/images/${id}/thumbnail`,
  sheetUrl: (url: string) => url,

  buildThumbnails: (projectId: string, body: { only_missing?: boolean; limit?: number } = {}) =>
    post<{ made: number; failed: number; skipped: number; scanned: number }>(
      `/api/projects/${projectId}/thumbnails`,
      body,
    ),

  // ---------------- 标注 ----------------
  getAnnotations: (imageId: number) =>
    request<AnnotationsResponse>(`/api/images/${imageId}/annotations`),

  replaceAnnotations: (
    imageId: number,
    body: {
      annotations: {
        class_id: number
        bbox: number[]
        polygon: number[][]
        mask_index: number
        area?: number
        score?: number
        source?: string
        import_id?: string | null
        external_id?: string | null
        external_class?: string | null
      }[]
      expected_version?: number | null
      expected_fingerprint?: string | null
    },
  ) => put<{
    ok: boolean
    count: number
    unchanged?: boolean
    fingerprint?: string
  }>(`/api/images/${imageId}/annotations`, body),

  patchAnnotation: (
    annotationId: number,
    body: { class_id?: number; bbox?: number[]; polygon?: number[][]; score?: number; expected_version?: number },
  ) => patch<{ ok: boolean }>(`/api/annotations/${annotationId}`, body),

  deleteAnnotation: (annotationId: number) =>
    del<{ ok: boolean }>(`/api/annotations/${annotationId}`),
  restoreAnnotation: (annotationId: number) =>
    post<{ ok: boolean }>(`/api/annotations/${annotationId}/restore`),

  /** 交互式 SAM：点/框提示重新分割。坐标是原图像素。 */
  refineImage: (
    imageId: number,
    body: {
      points?: [number, number, number][]
      boxes?: [number, number, number, number, boolean][]
      text?: string
      confidence?: number
      label?: string
      precise?: boolean
      return_masks?: boolean
    },
  ) => post<RefineResponse>(`/api/images/${imageId}/refine`, body),

  // ---------------- 质量 ----------------
  analyzeAnnotations: (
    projectId: string,
    body: {
      task_id?: string | null
      image_ids?: number[]
      same_class_only?: boolean
      iou_threshold?: number
      containment_threshold?: number
      limit_images?: number
    } = {},
  ) => post<QualityReport>(`/api/projects/${projectId}/annotations/analyze`, body),

  dedupeAnnotations: (
    projectId: string,
    body: {
      task_id?: string | null
      image_ids?: number[]
      same_class_only?: boolean
      limit_images?: number
      dry_run?: boolean
      confirm?: boolean
    } = {},
  ) => post<QualityReport>(`/api/projects/${projectId}/annotations/dedupe`, body),

  // ---------------- 任务 ----------------
  createTask: (
    projectId: string,
    body: { spec: Record<string, unknown>; name?: string; image_ids?: number[] },
    idempotencyKey?: string,
  ) =>
    request<{ task: Task }>(`/api/projects/${projectId}/tasks`, {
      method: 'POST',
      body: JSON.stringify(body),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : undefined,
    }),
  getTask: (taskId: string) => request<{ task: Task }>(`/api/tasks/${taskId}`),
  listTasks: (projectId: string, limit = 50) =>
    request<{ tasks: Task[] }>(`/api/projects/${projectId}/tasks?limit=${limit}`),
  cancelTask: (taskId: string) => post<{ ok: boolean; cancelled: number }>(`/api/tasks/${taskId}/cancel`),
  retryTask: (taskId: string) => post<{ ok: boolean; requeued: number }>(`/api/tasks/${taskId}/retry`),
  taskSummary: (taskId: string) => request<{ summary: TaskSummary }>(`/api/tasks/${taskId}/summary`),
  listTaskImages: (taskId: string, params: { cursor?: number; limit?: number } = {}) => {
    const q = new URLSearchParams()
    if (params.cursor != null) q.set('cursor', String(params.cursor))
    if (params.limit != null) q.set('limit', String(params.limit))
    return request<TaskImagesResponse>(
      `/api/tasks/${taskId}/images${q.toString() ? `?${q}` : ''}`,
    )
  },
  discardTaskResults: (taskId: string) =>
    post<{ ok: boolean; annotations: number; images: number; review_items: number }>(
      `/api/tasks/${taskId}/discard`,
      {},
    ),

  // ---------------- 导出 ----------------
  previewExport: (
    projectId: string,
    body: {
      export: ExportSpecPayload
      only_verified?: boolean
      image_ids?: number[]
      class_names?: Record<number, string>
    },
  ) => post<ExportPreview>(`/api/projects/${projectId}/export/preview`, body),
  runExport: (
    projectId: string,
    body: {
      export: ExportSpecPayload
      output_name?: string
      image_ids?: number[]
      class_names?: Record<number, string>
    },
    idempotencyKey?: string,
  ) =>
    request<ExportResult>(`/api/projects/${projectId}/export`, {
      method: 'POST',
      body: JSON.stringify(body),
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : undefined,
    }),
  listExports: () =>
    request<{ exports: { name: string; path: string; size_bytes: number; modified: number }[] }>('/api/exports'),

  // ---------------- 复核 ----------------
  listReview: (projectId: string, state = 'pending', limit = 200, comparisonId?: string) =>
    request<{ items: ReviewItem[]; counts: Record<string, number> }>(
      `/api/projects/${projectId}/review?state=${state}&limit=${limit}` +
        (comparisonId ? `&comparison_id=${encodeURIComponent(comparisonId)}` : ''),
    ),
  resolveReview: (reviewId: number, state: 'accepted' | 'fixed' | 'ignored') =>
    post<{
      ok: boolean
      state: string
      image_id: number
      counts: Record<string, number>
      comparison?: boolean
      comparison_view?: Comparison | null
    }>(
      `/api/review/${reviewId}/resolve`,
      { state },
    ),

  // ---------------- 导入已有标签 ----------------
  previewImport: (
    projectId: string,
    body: { path: string; format: string; classes_path?: string },
  ) => post<ImportPreview>(`/api/projects/${projectId}/imports/preview`, body),
  runImport: (
    projectId: string,
    body: {
      path: string
      format: string
      class_map: Record<string, unknown>
      source_names?: Record<string, string>
      replace_existing?: boolean
      name?: string
      classes_path?: string
    },
  ) => post<{ import: ImportBatch; stats: Record<string, unknown> }>(
    `/api/projects/${projectId}/imports`, body,
  ),
  listImports: (projectId: string) =>
    request<{ imports: ImportBatch[] }>(`/api/projects/${projectId}/imports`),
  deleteImport: (projectId: string, importId: string) =>
    del<{ ok: boolean; removed: number; images: number }>(
      `/api/projects/${projectId}/imports/${importId}`,
    ),

  // ---------------- 对比任务 ----------------
  createComparison: (
    projectId: string,
    body: {
      import_id?: string | null
      name?: string
      scope: 'baseline' | 'all'
      class_ids: number[]
      spec: Record<string, unknown>
      match_iou?: number
      unchanged_iou?: number
    },
  ) => post<{ comparison: Comparison }>(`/api/projects/${projectId}/comparisons`, body),
  listComparisons: (projectId: string) =>
    request<{ comparisons: Comparison[] }>(`/api/projects/${projectId}/comparisons`),
  getComparison: (comparisonId: string) =>
    request<{ comparison: Comparison }>(`/api/comparisons/${comparisonId}`),
  listComparisonImages: (comparisonId: string, onlyPending = false) =>
    request<{ items: Record<string, number>[] }>(
      `/api/comparisons/${comparisonId}/images?only_pending=${onlyPending ? 'true' : 'false'}`,
    ),
  getComparisonImage: (comparisonId: string, imageId: number) =>
    request<ComparisonImageDetail>(
      `/api/comparisons/${comparisonId}/images/${imageId}`,
    ),
  resolveComparisonItem: (
    comparisonId: string,
    itemId: number,
    action: 'adopt_new' | 'keep_original' | 'keep_both' | 'delete_baseline' | 'ignore',
  ) => post<ComparisonResolveResult>(
    `/api/comparisons/${comparisonId}/items/${itemId}/resolve`, { action },
  ),
  resolveComparisonImage: (
    comparisonId: string,
    imageId: number,
    action: 'adopt_new' | 'keep_original' | 'ignore',
  ) => post<ComparisonResolveAllResult>(
    `/api/comparisons/${comparisonId}/images/${imageId}/resolve-all`, { action },
  ),
  finalizeComparison: (
    comparisonId: string,
    pendingAction: 'keep_original' | 'adopt_new' = 'keep_original',
  ) => post<{ comparison: Comparison }>(
    `/api/comparisons/${comparisonId}/finalize`,
    { pending_action: pendingAction },
  ),
  cancelComparison: (comparisonId: string) =>
    post<{ comparison: Comparison }>(`/api/comparisons/${comparisonId}/cancel`, {}),
  retryComparison: (comparisonId: string) =>
    post<{ comparison: Comparison }>(`/api/comparisons/${comparisonId}/retry`, {}),
  deleteComparison: (comparisonId: string) =>
    del<{ ok: boolean }>(`/api/comparisons/${comparisonId}`),

  // ---------------- Agent ----------------
  agentHealth: () => request<AgentHealth>('/api/agent/health'),
  /** 后台预热 SAM3 / VLM / Mem0；立即返回，不阻塞界面。 */
  warmupAgent: () =>
    post<{ ok: boolean; running: boolean; success?: boolean | null; detail?: string; started_at?: number | null; finished_at?: number | null}>('/api/agent/warmup', {}),
  createSession: (projectId: string, title = '') =>
    post<{ session: AgentSession }>(`/api/projects/${projectId}/agent/sessions`, { title }),
  listSessions: (projectId: string) =>
    request<{ sessions: AgentSession[] }>(`/api/projects/${projectId}/agent/sessions`),
  getSession: (sessionId: string) =>
    request<{ session: AgentSession; messages: AgentMessage[]; pending: AgentSession['pending_json'] }>(
      `/api/agent/sessions/${sessionId}`,
    ),
  sendMessage: (sessionId: string, content: string) =>
    post<AgentReply>(`/api/agent/sessions/${sessionId}/messages`, { content }),
  cancelAgentSession: (sessionId: string) =>
    post<{ ok: boolean; message: string }>(`/api/agent/sessions/${sessionId}/cancel`, {}),
  confirmSession: (sessionId: string, body: {
    approved?: boolean
    spec?: Record<string, unknown>
    answer?: string
    /** 同一张确认卡片重试时保持不变；服务端据此返回第一次的结果 */
    idempotency_key?: string
  }) => post<AgentReply>(`/api/agent/sessions/${sessionId}/confirm`, body),
}

export type Api = typeof api

/** 从异常里取出给用户看的可读信息。 */
export function errorText(err: unknown): string {
  if (err instanceof ApiError) {
    if (typeof err.detail === 'string') return err.detail
    if (err.detail && typeof err.detail === 'object') {
      const d = err.detail as { error?: string; detail?: string }
      return d.error ?? d.detail ?? JSON.stringify(err.detail)
    }
    return err.message
  }
  if (err instanceof Error) return err.message
  return String(err)
}
