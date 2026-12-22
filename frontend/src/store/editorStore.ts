import { create } from 'zustand'

import { api, errorText } from '../api/client'
import type { ClassLabel, EditAnnotation, ImageRow, Rle } from '../api/types'
import { nextUid } from '../utils/format'

export type ToolMode = 'select' | 'box' | 'polygon' | 'point' | 'prompt_box'
export type EditorMediaKind = 'image' | 'video_frame'

export interface VideoFrameDocMeta {
  videoId: number
  frameIndex: number
  timestamp: number
  origFrameIndex: number
  frameCount: number
  sourceWidth: number
  sourceHeight: number
}

/** 切图时可以先传的最小底图信息（复核队列项也够用）。 */
export type ImageHint = Pick<ImageRow, 'id' | 'rel_path' | 'width' | 'height'>
  & Partial<ImageRow>

/** 撤销栈深度上限。标注一张图的操作量不大，50 步足够且不会吃内存。 */
const HISTORY_LIMIT = 50

/** 防止快速切图时旧图的 annotations/masks 响应覆盖新图。 */
let loadToken = 0

/** 最近的 mask 响应缓存（按 imageId+fingerprint），切回前几张图少一次请求。 */
const MASK_CACHE_LIMIT = 3
const maskResponseCache = new Map<string, Record<string, Rle>>()

function cacheMaskResponse(key: string, masks: Record<string, Rle>): void {
  maskResponseCache.delete(key)
  maskResponseCache.set(key, masks)
  while (maskResponseCache.size > MASK_CACHE_LIMIT) {
    const oldest = maskResponseCache.keys().next().value
    if (oldest === undefined) break
    maskResponseCache.delete(oldest)
  }
}

/** `/masks` 的绝对下标 map → 稀疏数组；AnnotationCanvas 按原下标取。 */
function sparseMasks(map: Record<string, Rle>): (Rle | undefined)[] {
  const arr: (Rle | undefined)[] = []
  for (const [rawIndex, rle] of Object.entries(map)) {
    const idx = Number(rawIndex)
    if (Number.isInteger(idx) && idx >= 0) arr[idx] = rle
  }
  return arr
}

interface EditorState {
  projectId: string | null
  mediaKind: EditorMediaKind
  /** 当前文档的唯一键（image:ID / video:VID:frame），用于画布重置与 mask 缓存命名 */
  docKey: string | null
  imageId: number | null
  videoId: number | null
  frameIndex: number | null
  image: ImageRow | null
  /** 画布底图与占位缩略图 URL（图片模式走 /display、/thumbnail；视频帧走分析帧接口） */
  displayUrl: string
  thumbnailUrl: string
  /** 当前媒体是否支持图片 SAM 点/框精修 */
  refineEnabled: boolean
  docMeta: VideoFrameDocMeta | null
  classes: ClassLabel[]
  annotations: EditAnnotation[]
  /** 稀疏数组：只加载当前标注引用的 mask，未加载/无 mask 的下标可能是 undefined */
  masks: (Rle | undefined)[]
  /** 打开图片时的标注内容指纹，保存时带回做并发校验 */
  fingerprint: string

  /** 选中的标注 uid 集合 */
  selected: string[]
  tool: ToolMode
  /** 新建标注时用的类别 */
  activeClassId: number | null

  loading: boolean
  /** 元数据已加载，正在补拉 mask（不阻塞选框/轮廓显示与编辑） */
  masksLoading: boolean
  saving: boolean
  dirty: boolean
  error: string

  past: EditAnnotation[][]
  future: EditAnnotation[][]

  /** 连续操作开始时的快照，见 beginTransient / endTransient */
  transientSnapshot: EditAnnotation[] | null

  // ---- 生命周期 ----
  setProject: (projectId: string) => void
  /**
   * 加载图片标注。
   *
   * 传入图库里的 `imageRow` 时，先立刻把底图元信息切过去（画布马上开始
   * 下载/显示新图），再等 annotations 返回；不传时保持旧行为（等接口回来
   * 才换图，供保存后 reload 使用）。
   */
  loadImage: (imageId: number, imageRow?: ImageHint) => Promise<void>
  /** 加载视频项目某一规范分析帧的逐帧编辑数据（轨道观测的帧级覆盖编辑）。 */
  loadVideoFrame: (videoId: number, frameIndex: number) => Promise<void>
  reload: () => Promise<void>
  setClasses: (classes: ClassLabel[]) => void

  // ---- 交互 ----
  setTool: (tool: ToolMode) => void
  setActiveClass: (classId: number | null) => void
  select: (uids: string[], additive?: boolean) => void
  clearSelection: () => void

  // ---- 编辑 ----
  addAnnotation: (a: Omit<EditAnnotation, 'uid' | 'id'>) => string
  appendPolygonPoint: (uid: string, point: [number, number]) => void
  finalizePolygon: (uid: string) => void
  /** 离散修改（改类别等）：立即进撤销栈 */
  updateAnnotation: (uid: string, patch: Partial<EditAnnotation>) => void
  /**
   * 拖动过程中的实时修改：**不入撤销栈**。
   *
   * 拖框时每次 mousemove 都会调到这里。如果每次都压一份快照，撤销栈会被
   * 几十份中间状态填满，「撤销」一次只回退一个像素——等于废掉撤销功能。
   * 正确做法是拖动开始记一份快照、结束时压一次，见 beginTransient / endTransient。
   */
  updateAnnotationLive: (uid: string, patch: Partial<EditAnnotation>) => void
  /** 开始一次连续操作（拖拽/拉手柄/拖顶点），记录操作前的快照 */
  beginTransient: () => void
  /** 结束连续操作，把操作前的快照压入撤销栈（只压这一次） */
  endTransient: () => void
  deleteSelected: () => void
  clearAll: () => void
  setAllClasses: (classId: number) => void

  // ---- 历史 ----
  undo: () => void
  redo: () => void

  // ---- 持久化 ----
  /**
   * 保存当前图。
   * @param reload 是否在保存后回读标注（拿新 id/版本号）。默认 true；
   *   切换图片前可以传 false——马上要换图了，回读当前图是浪费一次往返。
   */
  save: (reload?: boolean) => Promise<boolean>
}

function snapshot(state: EditorState): EditAnnotation[] {
  // 深拷贝：撤销栈里存的必须是当时的形状，不能被后续编辑改到
  return state.annotations.map((a) => ({
    ...a,
    bbox: [...a.bbox] as [number, number, number, number],
    polygon: a.polygon.map((p) => [...p]),
  }))
}

export const useEditor = create<EditorState>((set, get) => ({
  projectId: null,
  mediaKind: 'image',
  docKey: null,
  imageId: null,
  videoId: null,
  frameIndex: null,
  image: null,
  displayUrl: '',
  thumbnailUrl: '',
  refineEnabled: true,
  docMeta: null,
  classes: [],
  annotations: [],
  masks: [],
  fingerprint: '',
  selected: [],
  tool: 'select',
  activeClassId: null,
  loading: false,
  masksLoading: false,
  saving: false,
  dirty: false,
  error: '',
  past: [],
  future: [],
  transientSnapshot: null,

  // ------------------------------------------------------------------ //

  setProject: (projectId) => set({ projectId }),

  setClasses: (classes) =>
    set((s) => ({
      classes,
      // 类别被删掉时，当前选中类别要跟着失效，否则新画的框挂不上类别
      activeClassId:
        s.activeClassId && classes.some((c) => c.id === s.activeClassId)
          ? s.activeClassId
          : (classes[0]?.id ?? null),
    })),

  loadImage: async (imageId, imageRow) => {
    const token = ++loadToken
    // 图库已知这张图的尺寸/路径：先把底图切过去，画布不必等接口返回
    // 才开始下载/解码。旧标注同时清空，避免叠在新图上。
    set({
      loading: true,
      masksLoading: false,
      error: '',
      mediaKind: 'image',
      docKey: `image:${imageId}`,
      videoId: null,
      frameIndex: null,
      displayUrl: api.displayUrl(imageId),
      thumbnailUrl: api.thumbnailUrl(imageId),
      refineEnabled: true,
      docMeta: null,
      ...(imageRow
        ? {
            imageId,
            image: imageRow as ImageRow,
            annotations: [],
            masks: [],
            selected: [],
            dirty: false,
            past: [],
            future: [],
            transientSnapshot: null,
          }
        : {}),
    })
    // 元数据与 mask 并行请求：mask 响应体积大但互不依赖，不必等元数据
    // 回来才开始下一趟往返。结果先包成不 reject 的 Promise，避免元数据
    // 失败时留下 unhandledrejection。
    const masksTask = api.getMasks(imageId).then(
      (res) => ({ ok: true as const, res }),
      (err) => ({ ok: false as const, err }),
    )
    try {
      // 元数据（框/多边形/类别/指纹）先渲染：首帧不必等 RLE 的 JSON 解析
      // 与前端解码。
      const data = await api.getAnnotations(imageId, { masks: false })
      if (token !== loadToken) return
      const fingerprint = data.fingerprint ?? ''
      set({
        mediaKind: 'image',
        docKey: `image:${imageId}`,
        imageId,
        videoId: null,
        frameIndex: null,
        docMeta: null,
        displayUrl: api.displayUrl(data.image.id),
        thumbnailUrl: api.thumbnailUrl(data.image.id),
        refineEnabled: true,
        image: data.image,
        classes: data.classes.length ? data.classes : get().classes,
        masks: [],
        annotations: data.annotations.map((a) => ({
          uid: nextUid('srv'),
          id: a.id,
          classId: a.class_id,
          bbox: [a.bbox_x1, a.bbox_y1, a.bbox_x2, a.bbox_y2] as [number, number, number, number],
          polygon: a.polygon_json ?? [],
          maskIndex: a.mask_index,
          score: a.score,
          source: a.source,
          importId: a.import_id ?? null,
          externalId: a.external_id ?? null,
          externalClass: a.external_class ?? null,
          version: a.version,
          dirty: false,
        })),
        fingerprint,
        selected: [],
        dirty: false,
        past: [],
        future: [],
        transientSnapshot: null,
        loading: false,
        activeClassId:
          get().activeClassId ?? (data.classes[0]?.id ?? null),
      })

      const needsMasks = data.annotations.some((a) => a.mask_index >= 0)
      if (!needsMasks) {
        void masksTask
        return
      }
      const cacheKey = `${imageId}:${fingerprint}`
      const cached = maskResponseCache.get(cacheKey)
      if (cached) {
        maskResponseCache.delete(cacheKey)
        maskResponseCache.set(cacheKey, cached)
        set({ masks: sparseMasks(cached), masksLoading: false })
        void masksTask
        return
      }
      set({ masksLoading: true })
      void (async () => {
        try {
          const result = await masksTask
          if (token !== loadToken) return
          if (get().imageId !== imageId) return
          if (!result.ok) throw result.err
          const res = result.res
          if (res.fingerprint !== fingerprint) {
            // 打开元数据之后标注又被改了（任务/另一个窗口）：不拿旧 mask 配新图。
            // 用户还没改过就自动重载元数据；正在编辑则留给保存时的指纹冲突提示。
            if (!get().dirty) {
              void get().loadImage(imageId)
            } else {
              set({ masksLoading: false })
            }
            return
          }
          cacheMaskResponse(cacheKey, res.masks)
          set({ masks: sparseMasks(res.masks), masksLoading: false })
        } catch (err) {
          if (token !== loadToken) return
          // mask 失败不阻塞编辑/保存，保留框/轮廓显示；可 reload 重试
          set({
            masksLoading: false,
            error: `mask 加载失败：${errorText(err)}`,
          })
        }
      })()
    } catch (err) {
      if (token === loadToken) {
        set({ loading: false, masksLoading: false, error: errorText(err) })
      }
    }
  },

  loadVideoFrame: async (videoId, frameIndex) => {
    const token = ++loadToken
    const frameUrl = api.videoFrameImageUrl(videoId, frameIndex)
    set({
      loading: true,
      masksLoading: false,
      error: '',
      mediaKind: 'video_frame',
      docKey: `video:${videoId}:${frameIndex}`,
      imageId: null,
      videoId,
      frameIndex,
      displayUrl: frameUrl,
      thumbnailUrl: frameUrl,
      refineEnabled: false,
      docMeta: null,
      image: null,
      annotations: [],
      masks: [],
      selected: [],
      dirty: false,
      past: [],
      future: [],
      transientSnapshot: null,
      tool: 'select',
    })
    try {
      const data = await api.getVideoFrameEditor(videoId, frameIndex)
      if (token !== loadToken) return
      if (get().videoId !== videoId || get().frameIndex !== frameIndex) return
      const classes = data.classes.length ? data.classes : get().classes
      const active =
        get().activeClassId && classes.some((c) => c.id === get().activeClassId)
          ? get().activeClassId
          : (classes[0]?.id ?? null)
      set({
        mediaKind: 'video_frame',
        docKey: `video:${videoId}:${frameIndex}`,
        imageId: null,
        videoId,
        frameIndex,
        image: {
          id: 0,
          project_id: data.project_id,
          rel_path: `video #${videoId} · frame ${frameIndex}`,
          abs_path: '',
          width: data.width,
          height: data.height,
          thumb_path: '',
          split: '',
          status: 'unlabeled',
          review_score: 0,
        },
        displayUrl: data.image_url || frameUrl,
        thumbnailUrl: data.image_url || frameUrl,
        refineEnabled: false,
        docMeta: {
          videoId,
          frameIndex,
          timestamp: data.timestamp,
          origFrameIndex: data.orig_frame_index,
          frameCount: data.frame_count,
          sourceWidth: data.source_width,
          sourceHeight: data.source_height,
        },
        classes,
        annotations: data.annotations.map((a) => ({
          uid: nextUid('srv'),
          id: a.track_id,
          classId: a.class_id,
          bbox: [...a.bbox] as [number, number, number, number],
          polygon: a.polygon.map((p) => [...p]),
          maskIndex: a.mask_index,
          score: a.score,
          source: a.source,
          version: a.version,
          dirty: false,
          trackStartFrame: a.track_start_frame,
          trackEndFrame: a.track_end_frame,
          trackFrameCount: a.track_frame_count,
          trackPrompt: a.track_prompt,
          trackKey: a.track_key,
        })),
        masks: sparseMasks(data.masks || {}),
        fingerprint: data.fingerprint ?? '',
        selected: [],
        dirty: false,
        past: [],
        future: [],
        transientSnapshot: null,
        loading: false,
        activeClassId: active,
      })
    } catch (err) {
      if (token === loadToken) {
        set({
          loading: false,
          masksLoading: false,
          error: errorText(err),
        })
      }
    }
  },

  reload: async () => {
    const state = get()
    if (state.mediaKind === 'video_frame') {
      if (state.videoId != null && state.frameIndex != null) {
        await state.loadVideoFrame(state.videoId, state.frameIndex)
      }
      return
    }
    const id = state.imageId
    if (id != null) await state.loadImage(id)
  },

  // ------------------------------------------------------------------ //

  setTool: (tool) => set({ tool, selected: tool === 'select' ? get().selected : [] }),
  setActiveClass: (activeClassId) => set({ activeClassId }),

  select: (uids, additive = false) =>
    set((s) => {
      if (!additive) return { selected: uids }
      const merged = new Set(s.selected)
      uids.forEach((u) => (merged.has(u) ? merged.delete(u) : merged.add(u)))
      return { selected: [...merged] }
    }),

  clearSelection: () => set({ selected: [] }),

  // ------------------------------------------------------------------ //

  addAnnotation: (a) => {
    const uid = nextUid()
    set((s) => ({
      past: [...s.past, snapshot(s)].slice(-HISTORY_LIMIT),
      future: [],
      annotations: [...s.annotations, { ...a, uid, id: null }],
      selected: [uid],
      dirty: true,
    }))
    return uid
  },

  appendPolygonPoint: (uid, point) =>
    set((s) => ({
      annotations: s.annotations.map((a) =>
        a.uid === uid
          ? { ...a, polygon: [...a.polygon, point], dirty: true }
          : a,
      ),
      dirty: true,
    })),

  finalizePolygon: (uid) =>
    set((s) => {
      const target = s.annotations.find((a) => a.uid === uid)
      if (!target) return s
      // 点数不足 3 的多边形不是合法标注（导出 YOLO-segment 时也会被丢弃），
      // 与其存进去让后端和导出器各自再判一次，不如在这里就丢掉
      if (target.polygon.length < 3) {
        return {
          annotations: s.annotations.filter((a) => a.uid !== uid),
          selected: s.selected.filter((u) => u !== uid),
        }
      }
      return {
        past: [...s.past, snapshot(s)].slice(-HISTORY_LIMIT),
        future: [],
        dirty: true,
      }
    }),

  updateAnnotation: (uid, patch) =>
    set((s) => ({
      past: [...s.past, snapshot(s)].slice(-HISTORY_LIMIT),
      future: [],
      annotations: s.annotations.map((a) =>
        a.uid === uid ? { ...a, ...patch, dirty: true } : a,
      ),
      dirty: true,
    })),

  updateAnnotationLive: (uid, patch) =>
    set((s) => ({
      // 刻意不动 past：连续拖拽期间的每一步都不该成为独立的撤销点
      annotations: s.annotations.map((a) =>
        a.uid === uid ? { ...a, ...patch, dirty: true } : a,
      ),
      dirty: true,
    })),

  beginTransient: () => set((s) => ({ transientSnapshot: snapshot(s) })),

  endTransient: () =>
    set((s) => {
      const before = s.transientSnapshot
      if (!before) return {}
      // 只有几何真的变了才压栈，避免「点一下没动」也产生一个撤销点
      const changed =
        JSON.stringify(before.map((a) => [a.uid, a.bbox, a.polygon])) !==
        JSON.stringify(s.annotations.map((a) => [a.uid, a.bbox, a.polygon]))
      return {
        past: changed ? [...s.past, before].slice(-HISTORY_LIMIT) : s.past,
        future: changed ? [] : s.future,
        transientSnapshot: null,
        dirty: changed ? true : s.dirty,
      }
    }),

  deleteSelected: () =>
    set((s) => {
      if (!s.selected.length) return s
      const sel = new Set(s.selected)
      return {
        past: [...s.past, snapshot(s)].slice(-HISTORY_LIMIT),
        future: [],
        annotations: s.annotations.filter((a) => !sel.has(a.uid)),
        selected: [],
        dirty: true,
      }
    }),

  clearAll: () =>
    set((s) => ({
      past: [...s.past, snapshot(s)].slice(-HISTORY_LIMIT),
      future: [],
      annotations: [],
      selected: [],
      dirty: true,
    })),

  setAllClasses: (classId) =>
    set((s) => ({
      past: [...s.past, snapshot(s)].slice(-HISTORY_LIMIT),
      future: [],
      // 只改选中的；没选中就全改
      annotations: s.annotations.map((a) =>
        s.selected.length === 0 || s.selected.includes(a.uid)
          ? { ...a, classId, dirty: true }
          : a,
      ),
      dirty: true,
    })),

  // ------------------------------------------------------------------ //

  undo: () =>
    set((s) => {
      if (!s.past.length) return s
      const prev = s.past[s.past.length - 1]
      return {
        past: s.past.slice(0, -1),
        future: [snapshot(s), ...s.future].slice(0, HISTORY_LIMIT),
        annotations: prev,
        selected: [],
        dirty: true,
      }
    }),

  redo: () =>
    set((s) => {
      if (!s.future.length) return s
      const nxt = s.future[0]
      return {
        past: [...s.past, snapshot(s)].slice(-HISTORY_LIMIT),
        future: s.future.slice(1),
        annotations: nxt,
        selected: [],
        dirty: true,
      }
    }),

  // ------------------------------------------------------------------ //

  save: async (reload = true) => {
    const {
      mediaKind, imageId, videoId, frameIndex, annotations, fingerprint,
    } = get()
    if (mediaKind === 'video_frame') {
      if (videoId == null || frameIndex == null) {
        set({ error: '帧尚未加载完成，无法保存' })
        return false
      }
      set({ saving: true, error: '' })
      try {
        const r = await api.saveVideoFrameEditor(videoId, frameIndex, {
          annotations: annotations.map((a) => ({
            track_id: a.id,
            class_id: a.classId,
            bbox: a.bbox,
            polygon: a.polygon,
            score: a.score,
          })),
          expected_fingerprint: fingerprint || null,
        })
        if (reload) {
          await get().loadVideoFrame(videoId, frameIndex)
        } else if (r.fingerprint) {
          set({ fingerprint: r.fingerprint })
        }
        set({ saving: false, dirty: false })
        return true
      } catch (err) {
        set({ saving: false, error: errorText(err) })
        return false
      }
    }
    if (imageId == null) {
      // 调用方（保存按钮/离开页面）需要一条明确的失败原因，不能静默返回 false。
      set({ error: '图片尚未加载完成，无法保存' })
      return false
    }
    set({ saving: true, error: '' })
    try {
      const r = await api.replaceAnnotations(imageId, {
        annotations: annotations.map((a) => ({
          class_id: a.classId,
          bbox: a.bbox,
          polygon: a.polygon,
          mask_index: a.maskIndex,
          score: a.score,
          import_id: a.importId ?? null,
          external_id: a.externalId ?? null,
          external_class: a.externalClass ?? null,
          // 只把「真正被用户改过」的 auto/verified/imported 降级为 edited。
          // 没动过的保持原来源，避免一次保存把整图的来源统计洗成 manual。
          source:
            a.source === 'auto'
              ? (a.dirty ? 'edited' : 'auto')
              : a.source === 'verified'
                ? (a.dirty ? 'edited' : 'verified')
                : a.source === 'imported'
                  ? (a.dirty ? 'edited' : 'imported')
                  : a.source,
        })),
        expected_fingerprint: fingerprint || null,
      })
      // 重新拉一次拿到后端的新 id / 版本号 / 指纹。
      // 切换图片时调用方会传 false：马上要换图，这次回读没有意义。
      if (reload) {
        await get().loadImage(imageId)
      } else if (r.fingerprint) {
        set({ fingerprint: r.fingerprint })
      }
      set({ saving: false, dirty: false })
      return true
    } catch (err) {
      set({ saving: false, error: errorText(err) })
      return false
    }
  },
}))
