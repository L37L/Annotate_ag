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
  ExportListResponse,
  ExportPreview,
  ExportResult,
  ExportSpecPayload,
  ImageRow,
  ImportBatch,
  ImportPreview,
  MasksResponse,
  Project,
  QualityReport,
  RefineResponse,
  Rle,
  ReviewItem,
  RuntimeConfig,
  Task,
  TaskImagesResponse,
  TaskSummary,
  TrainingHint,
  TrainingRun,
  VideoExportPreview,
  VideoExportResult,
  VideoExportSpecPayload,
  VideoFrameAnnotation,
  VideoFrameEditResult,
  VideoFrameEditorPayload,
  VideoOperation,
  VideoOverlayAnnotation,
  VideoPlaybackTiming,
  VideoPlanPreview,
  VideoImportOptions,
  VideoRow,
  VideoTrack,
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

const GET_TIMEOUT_MS = 10000
const GET_MAX_ATTEMPTS = 3
const EXPORT_PREVIEW_TIMEOUT_MS = 120000
const RETRYABLE_GET_STATUS = new Set([502, 503, 504])

export interface RequestOptions {
  /** 传 null 关闭超时；不传时 GET 用 10s、非 GET 不设超时。 */
  timeoutMs?: number | null
  maxAttempts?: number
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms))
}

async function request<T>(
  path: string,
  init?: RequestInit,
  opts?: RequestOptions,
): Promise<T> {
  const started = performance.now()
  const method = (init?.method ?? 'GET').toUpperCase()
  // 只对幂等 GET 做超时+重试，避免 POST/PUT 重复提交或把长耗时导出误杀；
  // POST 等非 GET 默认不设总超时（导出/预览/质量检查可能远超 10s），
  // 需要限制的调用方可通过 opts.timeoutMs 显式指定。
  // 调用方 signal（例如叠层分块的 6s AbortController、切换帧时取消旧注解请求）
  // 仍然生效：外部主动 abort 时立即停止且不再重试；网络错误/超时才重试。
  const externalSignal = init?.signal ?? null
  const canRetry = method === 'GET'
  const maxAttempts = opts?.maxAttempts ?? (canRetry ? GET_MAX_ATTEMPTS : 1)
  const timeoutMs = opts?.timeoutMs === undefined
    ? (canRetry ? GET_TIMEOUT_MS : null)
    : opts.timeoutMs
  let status = 0
  let serverMs: number | null = null
  let lastError: unknown = null
  try {
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      const controller =
        typeof AbortController !== 'undefined' ? new AbortController() : null
      const onExternalAbort = () => controller?.abort()
      if (controller && externalSignal) {
        if (externalSignal.aborted) controller.abort()
        else externalSignal.addEventListener('abort', onExternalAbort, { once: true })
      }
      const timer = controller && timeoutMs != null
        ? window.setTimeout(() => controller.abort(), timeoutMs)
        : 0
      try {
        const res = await fetch(path, {
          ...init,
          ...(controller ? { signal: controller.signal } : {}),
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
          const apiErr = new ApiError(res.status, detail)
          if (
            canRetry &&
            attempt < maxAttempts &&
            !externalSignal?.aborted &&
            RETRYABLE_GET_STATUS.has(res.status)
          ) {
            lastError = apiErr
            await sleep(300 * attempt)
            continue
          }
          throw apiErr
        }

        if (res.status === 204) return undefined as T
        return (await res.json()) as T
      } catch (err) {
        if (err instanceof ApiError) throw err
        const externalAborted = Boolean(externalSignal?.aborted)
        const timedOut = Boolean(controller?.signal.aborted) && !externalAborted
        const failure: unknown = timedOut
          ? new Error(`请求超时（${(timeoutMs ?? GET_TIMEOUT_MS) / 1000}s）`)
          : err
        lastError = failure
        if (!externalAborted && canRetry && attempt < maxAttempts) {
          status = 0
          serverMs = null
          await sleep(300 * attempt)
          continue
        }
        throw failure
      } finally {
        if (timer) window.clearTimeout(timer)
        if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort)
      }
    }
    throw lastError instanceof Error ? lastError : new Error('请求失败')
  } finally {
    recordPerf({
      path,
      method,
      status,
      total_ms: performance.now() - started,
      server_ms: serverMs,
      at: Date.now(),
    })
  }
}

const post = <T>(path: string, body?: unknown, opts?: RequestOptions) =>
  request<T>(
    path,
    { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) },
    opts,
  )
const put = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'PUT', body: body === undefined ? undefined : JSON.stringify(body) })
const patch = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'PATCH', body: body === undefined ? undefined : JSON.stringify(body) })
const del = <T>(path: string) => request<T>(path, { method: 'DELETE' })

export type SseHandler = (event: string, data: unknown) => void

/**
 * 解析 `text/event-stream` 响应并逐事件回调。
 *
 * 用 fetch + ReadableStream（EventSource 只支持 GET，而 Agent 发送/确认是
 * POST + JSON body）。支持 `event:`/`data:`、多行 data、注释心跳（`: ping`）、
 * 非 2xx 响应解析 FastAPI 的 `{detail}` 并抛 ApiError。
 */
async function streamSSE(
  path: string,
  body: unknown,
  onEvent: SseHandler,
  signal?: AbortSignal,
): Promise<void> {
  const started = performance.now()
  let status = 0
  try {
    const res = await fetch(path, {
      method: 'POST',
      cache: 'no-store',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(body),
      signal,
    })
    status = res.status
    if (!res.ok) {
      let detail: unknown = res.statusText
      try {
        const errBody = await res.json()
        detail = errBody?.detail ?? errBody
      } catch {
        /* 非 JSON 错误体 */
      }
      throw new ApiError(res.status, detail)
    }
    if (!res.body) throw new Error('浏览器不支持流式响应')

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    const dispatch = (frame: string) => {
      if (!frame) return
      let event = 'message'
      const dataLines: string[] = []
      for (const rawLine of frame.split(/\r?\n/)) {
        if (!rawLine || rawLine.startsWith(':')) continue
        if (rawLine.startsWith('event:')) {
          event = rawLine.slice(6).trim()
        } else if (rawLine.startsWith('data:')) {
          dataLines.push(rawLine.slice(5).replace(/^ /, ''))
        }
      }
      if (dataLines.length === 0) return
      const raw = dataLines.join('\n')
      let data: unknown = raw
      try {
        data = JSON.parse(raw)
      } catch {
        /* 非 JSON 数据原样交给上层 */
      }
      onEvent(event, data)
    }

    const processBuffer = (flush = false) => {
      const frames = buffer.split(/\r?\n\r?\n/)
      buffer = frames.pop() ?? ''
      for (const frame of frames) dispatch(frame)
      if (flush && buffer.trim()) {
        dispatch(buffer)
        buffer = ''
      }
    }

    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      processBuffer()
    }
    buffer += decoder.decode()
    processBuffer(true)
  } finally {
    recordPerf({
      path,
      method: 'POST',
      status,
      total_ms: performance.now() - started,
      server_ms: null,
      at: Date.now(),
    })
  }
}

export const api = {
  // ---------------- 元信息 ----------------
  runtimeConfig: () => request<RuntimeConfig>('/api/config'),

  browse: (path?: string, includeFiles = false, media = 'image') => {
    const qs = new URLSearchParams()
    if (path) qs.set('path', path)
    if (includeFiles) qs.set('include_files', '1')
    if (media !== 'image') qs.set('media', media)
    const suffix = qs.toString()
    return request<{
      path: string
      parent: string | null
      dirs: { name: string; path: string; has_subdirs: boolean }[]
      files: { name: string; path: string; size_bytes?: number }[]
      image_count_here: number
      video_count_here?: number
      media?: string
      roots: string[]
    }>(`/api/browse${suffix ? `?${suffix}` : ''}`)
  },

  // ---------------- 项目 ----------------
  listProjects: () => request<{ projects: Project[] }>('/api/projects'),
  // ---------------- 模型记忆 ----------------
  listModels: () => request<{ enabled: boolean; base_model_id: string; models: any[] }>('/api/models'),
  getModelDisplay: (id: string) => request<{ project_id: string; models: { model_id: string; label: string; source_label: string; classes?: string[] }[] }>(`/api/projects/${id}/model-display`),
  getModelState: (id: string) => request<any>(`/api/projects/${id}/model-state`),
  getTrainingHint: (id: string) => request<TrainingHint>(`/api/projects/${id}/training-hint`),
  listTrainingRuns: (id: string, limit = 8) =>
    request<{ runs: TrainingRun[] }>(`/api/projects/${id}/training-runs?limit=${limit}`),

  createProject: (body: {
    name: string
    root_dir?: string
    description?: string
    media_type?: 'image' | 'video'
    video_options?: Partial<VideoImportOptions>
    paths?: string[]
    classes?: { name: string; name_en?: string; color?: string; synonyms?: string[] }[]
  }) => post<{ project: Project }>('/api/projects', body),

  getProject: (id: string) => request<{ project: Project }>(`/api/projects/${id}`),
  patchProject: (id: string, body: Partial<Pick<Project, 'name' | 'root_dir' | 'description'>>) =>
    patch<{ project: Project }>(`/api/projects/${id}`, body),
  deleteProject: (id: string) => del<{ ok: boolean }>(`/api/projects/${id}`),

  indexProject: (id: string, body: {
    path?: string
    paths?: string[]
    recursive?: boolean
    limit?: number
    options?: Partial<VideoImportOptions>
  }) =>
    post<{
      indexed: number
      added?: number
      total: number
      counts: Record<string, number>
      media_type?: string
      /** 项目根之外的新目录会作为额外来源，返回它的短别名 */
      source_alias?: string | null
    }>(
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
  /** 画布/对比页显示用 WebP（服务端缓存，约 100KB；原图 2~10MB） */
  displayUrl: (id: number) => `/api/images/${id}/display`,
  thumbnailUrl: (id: number) => `/api/images/${id}/thumbnail`,
  sheetUrl: (url: string) => url,

  buildThumbnails: (projectId: string, body: { only_missing?: boolean; limit?: number } = {}) =>
    post<{ made: number; failed: number; skipped: number; scanned: number }>(
      `/api/projects/${projectId}/thumbnails`,
      body,
    ),

  // ---------------- 标注 ----------------
  getAnnotations: (imageId: number, opts: { masks?: boolean } = {}) =>
    request<AnnotationsResponse>(
      `/api/images/${imageId}/annotations${opts.masks === false ? '?masks=0' : ''}`,
    ),
  /** 只取当前未删除标注引用的 mask（key 为绝对下标），与元数据接口分开加载 */
  getMasks: (imageId: number) =>
    request<MasksResponse>(`/api/images/${imageId}/masks`),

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

  // ---------------- 视频 ----------------
  getVideo: (videoId: number) => request<{ video: VideoRow }>(`/api/videos/${videoId}`),
  getVideoTiming: (videoId: number) =>
    request<VideoPlaybackTiming>(`/api/videos/${videoId}/timing`),
  regenerateVideoProxy: (videoId: number) =>
    post<{ ok: boolean; video: VideoRow }>(`/api/videos/${videoId}/proxy`, {}),
  previewVideoPlan: (body: { path: string; options: Partial<VideoImportOptions> }) =>
    post<VideoPlanPreview>('/api/video-plan-preview', body),
  videoStreamUrl: (videoId: number, version?: string) =>
    `/api/videos/${videoId}/stream${version ? `?v=${encodeURIComponent(version)}` : ''}`,
  videoThumbUrl: (videoId: number, bust?: number) =>
    `/api/videos/${videoId}/thumbnail${bust ? `?t=${bust}` : ''}`,
  listVideoTracks: (videoId: number, includeDeleted = false) =>
    request<{ video_id: number; tracks: VideoTrack[]; counts: Record<string, number> }>(
      `/api/videos/${videoId}/tracks${includeDeleted ? '?include_deleted=1' : ''}`,
    ),
  getVideoFrameAnnotations: (
    videoId: number,
    frameIndex: number,
    options?: { signal?: AbortSignal },
  ) =>
    request<{
      video_id: number
      frame_index: number
      timestamp: number
      orig_frame_index: number
      annotations: VideoFrameAnnotation[]
    }>(
      `/api/videos/${videoId}/frames/${frameIndex}/annotations`,
      options?.signal ? { signal: options.signal } : undefined,
    ),
  getVideoOverlay: (
    videoId: number,
    startFrame: number,
    endFrame: number,
    options?: { signal?: AbortSignal; maskMaxSide?: number },
  ) =>
    request<{
      video_id: number
      start_frame: number
      end_frame: number
      include_masks: boolean
      mask_max_side?: number
      frames: Record<string, VideoOverlayAnnotation[]>
    }>(
      `/api/videos/${videoId}/overlay?start_frame=${startFrame}&end_frame=${endFrame}${
        options?.maskMaxSide ? `&mask_max_side=${options.maskMaxSide}` : ''
      }`,
      options?.signal ? { signal: options.signal } : undefined,
    ),
  videoFrameImageUrl: (videoId: number, frameIndex: number) =>
    `/api/videos/${videoId}/frames/${frameIndex}/image`,
  getVideoFrameEditor: (videoId: number, frameIndex: number) =>
    request<VideoFrameEditorPayload>(
      `/api/videos/${videoId}/frames/${frameIndex}/editor`,
    ),
  saveVideoFrameEditor: (
    videoId: number,
    frameIndex: number,
    body: {
      annotations: {
        track_id: number | null
        class_id: number
        bbox: number[]
        polygon: number[][]
        score?: number
      }[]
      expected_fingerprint?: string | null
    },
  ) => put<VideoFrameEditResult>(
    `/api/videos/${videoId}/frames/${frameIndex}/editor`,
    body,
  ),
  getVideoTrackMask: (trackId: number, frameIndex: number) =>
    request<{
      track_id: number
      frame_index: number
      rle: Rle | null
      width: number
      height: number
      bbox: number[]
      area: number
      score: number
      class_id?: number
      polygon?: number[][]
    }>(`/api/video-tracks/${trackId}/frames/${frameIndex}/mask`),
  patchVideoTrack: (trackId: number, body: { class_id?: number; verified?: boolean }) =>
    patch<{ track: VideoTrack }>(`/api/video-tracks/${trackId}`, body),
  deleteVideoTrack: (trackId: number) => del<{ ok: boolean }>(`/api/video-tracks/${trackId}`),
  restoreVideoTrack: (trackId: number) =>
    post<{ ok: boolean; track: VideoTrack }>(`/api/video-tracks/${trackId}/restore`),
  promptVideoTrack: (
    videoId: number,
    body: {
      class_id: number
      frame_index: number
      mode: 'box' | 'points'
      box?: number[]
      points?: { x: number; y: number; label?: number }[]
      confidence?: number
    },
  ) => post<{ operation_id: number; job: VideoOperation }>(
    `/api/videos/${videoId}/tracks/prompt`, body,
  ),
  getVideoOperation: (opId: number) =>
    request<{ operation: VideoOperation }>(`/api/video-operations/${opId}`),
  previewVideoExport: (
    projectId: string,
    body: {
      export: VideoExportSpecPayload
      output_name?: string
      video_ids?: number[]
      class_names?: Record<number, string>
    },
    signal?: AbortSignal,
  ) => request<VideoExportPreview>(
    `/api/projects/${projectId}/export/preview`,
    { method: 'POST', body: JSON.stringify(body), signal },
    { timeoutMs: EXPORT_PREVIEW_TIMEOUT_MS },
  ),
  runVideoExport: (
    projectId: string,
    body: {
      export: VideoExportSpecPayload
      output_name?: string
      video_ids?: number[]
      class_names?: Record<number, string>
    },
    idempotencyKey?: string,
  ) => request<VideoExportResult>(`/api/projects/${projectId}/export`, {
    method: 'POST',
    body: JSON.stringify(body),
    headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : undefined,
  }),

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
    body: { spec: Record<string, unknown>; name?: string; image_ids?: number[]; video_ids?: number[] },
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
      output_name?: string
      only_verified?: boolean
      image_ids?: number[]
      class_names?: Record<number, string>
    },
    signal?: AbortSignal,
  ) => request<ExportPreview>(
    `/api/projects/${projectId}/export/preview`,
    { method: 'POST', body: JSON.stringify(body), signal },
    { timeoutMs: EXPORT_PREVIEW_TIMEOUT_MS },
  ),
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
  listExports: (projectId?: string, limit?: number) => {
    const q = new URLSearchParams()
    if (projectId) q.set('project_id', projectId)
    if (limit != null) q.set('limit', String(limit))
    return request<ExportListResponse>(
      `/api/exports${q.toString() ? `?${q.toString()}` : ''}`,
    )
  },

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
  previewDatasetImport: (
    projectId: string,
    body: { path: string; format: string; classes_path?: string },
  ) => post<ImportPreview>(`/api/projects/${projectId}/dataset-import/preview`, body),
  runDatasetImport: (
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
  ) => post<{
    mode: string
    indexed: number
    new_images: number
    total_images: number
    source_alias: string | null
    dataset_images: number
    import: ImportBatch | null
  }>(`/api/projects/${projectId}/dataset-import/run`, body),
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
  createSession: (projectId: string, title = '', mode: 'manual' | 'auto' = 'manual') =>
    post<{ session: AgentSession }>(
      `/api/projects/${projectId}/agent/sessions`, { title, mode },
    ),
  listSessions: (projectId: string) =>
    request<{ sessions: AgentSession[] }>(`/api/projects/${projectId}/agent/sessions`),
  getSession: (sessionId: string) =>
    request<{ session: AgentSession; messages: AgentMessage[]; pending: AgentSession['pending_json'] }>(
      `/api/agent/sessions/${sessionId}`,
    ),
  sendMessage: (sessionId: string, content: string) =>
    post<AgentReply>(`/api/agent/sessions/${sessionId}/messages`, { content }),
  /** 流式发送消息（SSE）：delta 增量、工具进度、最终 done 带完整 AgentReply */
  streamMessage: (
    sessionId: string,
    content: string,
    onEvent: SseHandler,
    signal?: AbortSignal,
  ) => streamSSE(`/api/agent/sessions/${sessionId}/messages/stream`, { content }, onEvent, signal),
  cancelAgentSession: (sessionId: string) =>
    post<{ ok: boolean; message: string }>(`/api/agent/sessions/${sessionId}/cancel`, {}),
  setSessionMode: (sessionId: string, mode: 'manual' | 'auto') =>
    put<{ ok: boolean; session: AgentSession }>(
      `/api/agent/sessions/${sessionId}/mode`, { mode },
    ),
  confirmSession: (sessionId: string, body: {
    approved?: boolean
    spec?: Record<string, unknown>
    answer?: string
    /** 同一张确认卡片重试时保持不变；服务端据此返回第一次的结果 */
    idempotency_key?: string
  }) => post<AgentReply>(`/api/agent/sessions/${sessionId}/confirm`, body),
  /** 流式确认（SSE）；保留服务端 pending/幂等语义 */
  streamConfirm: (
    sessionId: string,
    body: {
      approved?: boolean
      spec?: Record<string, unknown>
      answer?: string
      idempotency_key?: string
    },
    onEvent: SseHandler,
    signal?: AbortSignal,
  ) => streamSSE(`/api/agent/sessions/${sessionId}/confirm/stream`, body, onEvent, signal),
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
