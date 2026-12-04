import { create } from 'zustand'

import { api, errorText } from '../api/client'
import type { ClassLabel, EditAnnotation, ImageRow, Rle } from '../api/types'
import { nextUid } from '../utils/format'

export type ToolMode = 'select' | 'box' | 'polygon' | 'point' | 'prompt_box'

/** 撤销栈深度上限。标注一张图的操作量不大，50 步足够且不会吃内存。 */
const HISTORY_LIMIT = 50

/** 防止快速切图时旧图的 annotations 响应覆盖新图。 */
let loadToken = 0

interface EditorState {
  projectId: string | null
  imageId: number | null
  image: ImageRow | null
  classes: ClassLabel[]
  annotations: EditAnnotation[]
  masks: Rle[]
  /** 打开图片时的标注内容指纹，保存时带回做并发校验 */
  fingerprint: string

  /** 选中的标注 uid 集合 */
  selected: string[]
  tool: ToolMode
  /** 新建标注时用的类别 */
  activeClassId: number | null

  loading: boolean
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
  loadImage: (imageId: number, imageRow?: ImageRow) => Promise<void>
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
  imageId: null,
  image: null,
  classes: [],
  annotations: [],
  masks: [],
  fingerprint: '',
  selected: [],
  tool: 'select',
  activeClassId: null,
  loading: false,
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
    // 图库已知这张图的尺寸/路径：先把底图切过去，画布不必等 annotations
    // 接口返回才开始下载/解码。旧标注同时清空，避免叠在新图上。
    set({
      loading: true,
      error: '',
      ...(imageRow
        ? {
            imageId,
            image: imageRow,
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
    try {
      const data = await api.getAnnotations(imageId)
      // 快速切图/复核队列连续切换时，旧请求可能后返回；只接受最新一次
      if (token !== loadToken) return
      set({
        imageId,
        image: data.image,
        classes: data.classes.length ? data.classes : get().classes,
        masks: data.masks,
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
        fingerprint: data.fingerprint ?? '',
        selected: [],
        dirty: false,
        past: [],
        future: [],
        transientSnapshot: null,
        loading: false,
        activeClassId:
          get().activeClassId ?? (data.classes[0]?.id ?? null),
      })
    } catch (err) {
      if (token === loadToken) {
        set({ loading: false, error: errorText(err) })
      }
    }
  },

  reload: async () => {
    const id = get().imageId
    if (id != null) await get().loadImage(id)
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
    const { imageId, annotations, fingerprint } = get()
    if (imageId == null) return false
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
