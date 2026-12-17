import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useNavigate, useSearchParams } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type {
  Comparison,
  ComparisonImageDetail,
  ComparisonItemView,
  ReviewItem,
} from '../api/types'
import AnnotationCanvas from '../components/Canvas/AnnotationCanvas'
import CompareCanvas from '../components/Canvas/CompareCanvas'
import AnnotationList from '../components/AnnotationList'
import ClassPanel from '../components/ClassPanel'
import EditorToolbar from '../components/EditorToolbar'
import { useEditor } from '../store/editorStore'
import { prefetchImagesOnIdle } from '../utils/imageCache'
import { useTrainingHint } from '../utils/useTrainingHint'

const DIFF_LABEL: Record<string, string> = {
  unchanged: '基本一致',
  modified: '几何修改',
  class_changed: '类别变化',
  added: '新增候选（疑似误检）',
  missing: '原标注未匹配（疑似漏检）',
}

const STATE_LABEL: Record<string, string> = {
  pending: '待处理',
  adopting: '处理中',
  unchanged: '一致',
  adopted: '已采用新',
  kept_original: '保留原',
  kept_both: '两者都留',
  deleted_baseline: '已删原标注',
  ignored: '已忽略',
}

const QUEUE_KEY = 'annotate.review.showQueue'

type InspectorTab = 'review' | 'edit'

function readShowQueue(): boolean {
  try {
    const stored = window.localStorage.getItem(QUEUE_KEY)
    if (stored != null) return stored === '1'
  } catch {
    /* localStorage 不可用时按窗口宽度决定 */
  }
  return window.innerWidth >= 1600
}

function basename(path: string): string {
  const parts = path.split(/[\\/]/)
  return parts[parts.length - 1] || path
}

/** `reason` 里可能由后端拼了 `；VLM...`，队列和原因卡片只展示前半句。 */
function readableReason(reason: string): string {
  return reason.split(/；VLM/)[0].replace(/\bprobe\b\s*/g, '抽样探测').trim()
}

/** 把 VLM 证据压成一句人话；不展示原始 signal 键值。 */
function vlmSummary(signals: Record<string, unknown> | undefined): string {
  if (!signals) return ''
  const verdict = signals.vlm_verdict
  if (verdict !== 'accept' && verdict !== 'reject' && verdict !== 'uncertain') return ''
  const label = verdict === 'accept' ? '通过' : verdict === 'reject' ? '可疑' : '不确定'
  const confidence = Number(signals.vlm_confidence)
  const reason = typeof signals.vlm_reason === 'string' ? signals.vlm_reason.trim() : ''
  const conf = Number.isFinite(confidence) && confidence > 0
    ? `（${Math.round(confidence * 100)}%）`
    : ''
  return `AI 抽查：${label}${conf}${reason ? ` · ${reason}` : ''}`
}

function comparisonIdOf(item: ReviewItem | null): string {
  if (!item) return ''
  const signals = item.signals_json ?? {}
  return signals.kind === 'comparison' && signals.comparison_id
    ? String(signals.comparison_id)
    : ''
}

function diffActions(item: ComparisonItemView): {
  action: 'adopt_new' | 'keep_original' | 'keep_both' | 'delete_baseline' | 'ignore'
  label: string
  primary?: boolean
}[] {
  if (item.state !== 'pending') return []
  if (item.diff_type === 'modified' || item.diff_type === 'class_changed') {
    return [
      { action: 'adopt_new', label: '采用新', primary: true },
      { action: 'keep_original', label: '保留原' },
      { action: 'keep_both', label: '两者都留' },
    ]
  }
  if (item.diff_type === 'added') {
    return [
      { action: 'adopt_new', label: '采用新', primary: true },
      { action: 'ignore', label: '忽略' },
    ]
  }
  if (item.diff_type === 'missing') {
    return [
      { action: 'keep_original', label: '保留原', primary: true },
      { action: 'delete_baseline', label: '删除原标注' },
    ]
  }
  return []
}

/**
 * 复核 / 编辑页。
 *
 * 三栏布局：左边待复核队列，中间画布，右边复核信息与标注属性。
 * 普通项可直接编辑；对比项在对比未收尾前保持只读逐实例决策。
 * 队列切换前会自动保存当前编辑；保存失败则不切换。
 */
export default function ReviewPage() {
  const { projectId = '' } = useParams()
  const nav = useNavigate()
  const [searchParams] = useSearchParams()
  const comparisonFilter = searchParams.get('comparison') || ''
  const focusImageId = Number(searchParams.get('image') || '') || null

  const [items, setItems] = useState<ReviewItem[]>([])
  const [directItem, setDirectItem] = useState<ReviewItem | null>(null)
  const [index, setIndex] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [showQueue, setShowQueue] = useState(readShowQueue)
  const [tab, setTab] = useState<InspectorTab>('review')
  const trainingHint = useTrainingHint(projectId)

  const [compare, setCompare] = useState<Comparison | null>(null)
  const [detail, setDetail] = useState<ComparisonImageDetail | null>(null)
  const [compareError, setCompareError] = useState('')
  const [compareBusy, setCompareBusy] = useState(false)
  // 详情加载失败后重试：只增加这个计数，不重建整个页面
  const [compareReload, setCompareReload] = useState(0)
  const [selectedItem, setSelectedItem] = useState<number | null>(null)
  const [showBaseline, setShowBaseline] = useState(true)
  const [showCandidate, setShowCandidate] = useState(true)
  const [finalizeAsk, setFinalizeAsk] = useState(false)
  // 处理完最后一条对比项后仍保留对比横幅，保证「完成对比」入口还在
  const [retainedComparisonId, setRetainedComparisonId] = useState(comparisonFilter)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const data = await api.listReview(
        projectId, 'pending', 500, comparisonFilter || undefined,
      )
      setItems(data.items)
      setIndex(0)
      setError('')
    } catch (e) {
      setError(errorText(e))
    } finally {
      setLoading(false)
    }
  }, [projectId, comparisonFilter])

  useEffect(() => {
    void load()
  }, [load])

  // ?image=<id>：从工作台「复核 / 编辑」或 Agent 结果进入。
  // 如果该图在待复核队列里就跳到该项；否则拉图片信息，进入直接编辑模式。
  useEffect(() => {
    if (!focusImageId) {
      setDirectItem(null)
      return
    }
    const found = items.findIndex((it) => it.image_id === focusImageId)
    if (found >= 0) {
      setDirectItem(null)
      setIndex(found)
      return
    }
    let cancelled = false
    api.getImage(focusImageId)
      .then(({ image }) => {
        if (cancelled) return
        setDirectItem({
          id: -image.id,
          image_id: image.id,
          task_id: null,
          reason: '直接编辑（该图没有待复核项）',
          score: 0,
          signals_json: {},
          state: 'pending',
          rel_path: image.rel_path,
          width: image.width,
          height: image.height,
          thumb_path: image.thumb_path,
        })
      })
      .catch((e) => { if (!cancelled) setError(errorText(e)) })
    return () => { cancelled = true }
  }, [focusImageId, items])

  // 直接编辑模式优先：队列里即使还有其它 pending 项，也不能把 ?image= 指到别的图。
  const current = directItem ?? items[index] ?? null
  const currentComparisonId = comparisonIdOf(current)
  const activeComparisonId = currentComparisonId || retainedComparisonId
  const comparisonMode = Boolean(currentComparisonId)
  const loadEditorImage = useEditor((s) => s.loadImage)
  const editorClasses = useEditor((s) => s.classes)
  const editorDirty = useEditor((s) => s.dirty)
  const saveEditor = useEditor((s) => s.save)
  const setEditorClasses = useEditor((s) => s.setClasses)
  const canEdit = Boolean(current && !currentComparisonId)
  const isComparison = Boolean(detail)

  /**
   * 离开页面前的保存。以前只有「切换队列项/接受/忽略」会保存，
   * 顶栏「完成编辑」和「返回工作台」是直接离开——用户画完框/多边形、
   * 采用 SAM 结果后点这两个按钮，标注就静默丢了。这里统一成：
   * 有未保存修改就先落库，失败则留在原地并显示原因。
   */
  const saveBeforeLeave = useCallback(async (): Promise<boolean> => {
    if (!useEditor.getState().dirty) return true
    const ok = await saveEditor(false)
    if (!ok) {
      setError(useEditor.getState().error || '保存失败，已取消离开')
      return false
    }
    return true
  }, [saveEditor])

  useEffect(() => {
    try {
      localStorage.setItem(QUEUE_KEY, showQueue ? '1' : '0')
    } catch {
      /* 隐私模式忽略 */
    }
  }, [showQueue])

  // 队列很长时，键盘/按钮切到下一项后让当前行保持在可视区域
  useEffect(() => {
    if (!showQueue) return
    const row = document.querySelector<HTMLElement>('.review-queue .queue-row.active')
    row?.scrollIntoView({ block: 'nearest' })
  }, [current?.id, showQueue])

  // 普通图片默认看编辑分页，对比项默认看复核分页；切图时重新判断。
  useEffect(() => {
    setTab(currentComparisonId ? 'review' : 'edit')
  }, [current?.id, currentComparisonId])

  useEffect(() => {
    if (!editorDirty) return
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', handler)
    return () => window.removeEventListener('beforeunload', handler)
  }, [editorDirty])

  // 普通复核项用 editorStore 拉 annotations + masks，再由 AnnotationCanvas 绘制；
  // 对比项走 CompareCanvas，不碰编辑 store。
  useEffect(() => {
    if (!current || currentComparisonId) return
    // 复核队列项自带尺寸/缩略图：立刻切底图与占位缩略图，不等 annotations
    void loadEditorImage(current.image_id, {
      id: current.image_id,
      rel_path: current.rel_path,
      width: current.width,
      height: current.height,
      thumb_path: current.thumb_path,
    })
  }, [current?.image_id, currentComparisonId, loadEditorImage])

  // 换项目/换筛选时不要沿用上一个对比的横幅
  useEffect(() => {
    setRetainedComparisonId(comparisonFilter)
  }, [comparisonFilter, projectId])

  useEffect(() => {
    if (currentComparisonId) setRetainedComparisonId(currentComparisonId)
  }, [currentComparisonId])

  // 对比进度横幅（运行中轮询）；跑完后自动刷新一次队列，避免用户手动点刷新
  const comparisonStateRef = useRef('')
  useEffect(() => {
    if (!activeComparisonId) {
      setCompare(null)
      comparisonStateRef.current = ''
      return
    }
    let cancelled = false
    let timer: number | undefined
    const tick = async () => {
      try {
        const r = await api.getComparison(activeComparisonId)
        if (cancelled) return
        const prev = comparisonStateRef.current
        comparisonStateRef.current = r.comparison.state
        setCompare(r.comparison)
        if (
          comparisonFilter
          && prev && prev !== 'ready' && r.comparison.state === 'ready'
        ) {
          void load()
        }
        if (r.comparison.state === 'running' || r.comparison.state === 'created') {
          timer = window.setTimeout(tick, 3000)
        }
      } catch {
        if (!cancelled) setCompare(null)
      }
    }
    void tick()
    return () => {
      cancelled = true
      if (timer) window.clearTimeout(timer)
    }
  }, [activeComparisonId, comparisonFilter, load])

  // 当前复核项对应的对比详情
  useEffect(() => {
    setSelectedItem(null)
    setCompareError('')
    // 换图先清空：图片还没加载完时绝不能把上一张的标注叠上来
    setDetail(null)
    const cid = currentComparisonId
    if (!current || !cid) return
    let cancelled = false
    api.getComparisonImage(cid, current.image_id)
      .then((d) => {
        if (cancelled) return
        setDetail(d)
        const first = d.items.find((i) => i.state === 'pending')
          ?? d.items.find((i) => i.state === 'adopting')
          ?? d.items[0]
        setSelectedItem(first?.item_id ?? null)
      })
      .catch((e) => {
        if (!cancelled) {
          setDetail(null)
          setCompareError(errorText(e))
        }
      })
    return () => { cancelled = true }
  }, [current?.id, current?.image_id, currentComparisonId, compareReload])

  // 预取前后各一张复核图，←/→ 切换基本秒开。
  // 当前图渲染后的空闲时段预取；快速翻页时取消尚未触发的旧邻居。
  useEffect(() => {
    return prefetchImagesOnIdle(
      [items[index - 1], items[index + 1]].map((neighbor) =>
        neighbor ? api.displayUrl(neighbor.image_id) : null,
      ),
    )
  }, [items, index])

  const dropCurrentReview = useCallback(() => {
    if (!current) return
    if (current.id < 0) {
      // 直接编辑模式没有复核项可收尾。保存后留在当前图，方便继续修改；
      // 离开由顶栏「完成编辑」负责。
      return
    }
    setItems((prev) => prev.filter((i) => i.id !== current.id))
    setIndex((i) => Math.min(i, Math.max(0, items.length - 2)))
    setDetail(null)
    // ?image=<id> 指向的就是刚保存/处理的这张图时，清掉参数；
    // 否则 items 更新后 effect 会把它当成“不在队列里的图片”重新打开成直接编辑。
    if (focusImageId && current.image_id === focusImageId) {
      nav(`/p/${projectId}/review`, { replace: true })
    }
  }, [current, items.length, focusImageId, nav, projectId])

  /**
   * 打开队列里的某一项。
   *
   * 先保存当前图；保存后当前 pending 项会被后端标为 fixed，
   * 因此必须从列表移除后再按 **item id** 找目标。继续用旧下标会跳项。
   */
  const openItem = useCallback(async (target: ReviewItem) => {
    if (current && target.id === current.id && !directItem) return

    const wasDirty = useEditor.getState().dirty
    if (wasDirty) {
      const ok = await saveEditor(false)
      if (!ok) {
        setError(useEditor.getState().error || '保存失败，已取消切换')
        return
      }
    }

    const currentId = current?.id ?? null
    let nextItems = items
    if (wasDirty && currentId != null && currentId > 0) {
      nextItems = items.filter((i) => i.id !== currentId)
      setItems(nextItems)
      setDetail(null)
    }

    const found = nextItems.findIndex((i) => i.id === target.id)
    setIndex(found >= 0 ? found : Math.max(0, Math.min(index, nextItems.length - 1)))
    setDirectItem(null)
    if (focusImageId) nav(`/p/${projectId}/review`, { replace: true })
  }, [
    current, directItem, focusImageId, index, items, nav, projectId, saveEditor,
  ])

  const goTo = useCallback(async (nextIndex: number) => {
    const target = items[nextIndex]
    if (target) await openItem(target)
  }, [items, openItem])

  const resolve = useCallback(
    async (state: 'accepted' | 'fixed' | 'ignored') => {
      if (!current || current.id < 0) return
      if (editorDirty) {
        const ok = await saveEditor(false)
        if (!ok) {
          setError(useEditor.getState().error || '保存失败，未处理复核项')
          return
        }
      }
      try {
        const res = await api.resolveReview(current.id, state)
        dropCurrentReview()
        if (res.comparison_view) setCompare(res.comparison_view)
      } catch (e) {
        setError(errorText(e))
      }
    },
    [current, dropCurrentReview, editorDirty, saveEditor],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return
      if (finalizeAsk) return
      if (e.key === 'ArrowRight' || e.key === 'j') {
        void goTo(index + 1)
      } else if (e.key === 'ArrowLeft' || e.key === 'k') {
        void goTo(index - 1)
      } else if (e.key === 'a' || e.key === 'A') void resolve('accepted')
      else if (e.key === 'i' || e.key === 'I') void resolve('ignored')
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [resolve, goTo, index, finalizeAsk])

  const applyComparison = (comparison: Comparison) => {
    setCompare(comparison)
  }

  /** 用接口返回值更新本图剩余状态，不重新请求详情。 */
  const patchDetail = (
    comparison: Comparison,
    pending: number,
    states: Map<number, ComparisonItemView['state']>,
  ) => {
    setDetail((d) => d ? {
      ...d,
      comparison,
      pending_count: pending,
      items: d.items.map((x) => (
        states.has(x.item_id) ? { ...x, state: states.get(x.item_id)! } : x
      )),
    } : d)
  }

  const act = async (
    item: ComparisonItemView,
    action: 'adopt_new' | 'keep_original' | 'keep_both' | 'delete_baseline' | 'ignore',
  ) => {
    const cid = detail?.comparison.id
    if (!cid) return
    setCompareBusy(true)
    setCompareError('')
    try {
      const resp = await api.resolveComparisonItem(cid, item.item_id, action)
      applyComparison(resp.comparison)
      if (resp.pending === 0) {
        dropCurrentReview()
      } else {
        patchDetail(resp.comparison, resp.pending, new Map([[item.item_id, resp.state]]))
        // 处理完自动选中下一条待处理差异，连续操作不用回头找
        const next = detail?.items.find(
          (x) => x.item_id !== item.item_id && x.state === 'pending',
        ) ?? detail?.items.find(
          (x) => x.item_id !== item.item_id && x.state === 'adopting',
        )
        setSelectedItem(next?.item_id ?? null)
      }
    } catch (e) {
      setCompareError(errorText(e))
    } finally {
      setCompareBusy(false)
    }
  }

  const actAll = async (action: 'adopt_new' | 'keep_original') => {
    const cid = detail?.comparison.id
    if (!cid || !current) return
    setCompareBusy(true)
    setCompareError('')
    try {
      const resp = await api.resolveComparisonImage(cid, current.image_id, action)
      applyComparison(resp.comparison)
      if (resp.pending === 0) {
        dropCurrentReview()
      } else {
        // skipped（missing 没有候选）和 failed 项后端仍是 pending，
        // 不要把内部状态直接显示成差异状态
        const settled = new Set([
          'adopted', 'kept_original', 'kept_both', 'deleted_baseline', 'ignored',
        ])
        const states = new Map<number, ComparisonItemView['state']>(
          resp.results
            .filter((r) => settled.has(r.state))
            .map((r) => [r.item_id, r.state as ComparisonItemView['state']]),
        )
        patchDetail(resp.comparison, resp.pending, states)
        const next = detail?.items.find(
          (x) => (states.get(x.item_id) ?? x.state) === 'pending',
        )
        setSelectedItem(next?.item_id ?? null)
      }
    } catch (e) {
      setCompareError(errorText(e))
    } finally {
      setCompareBusy(false)
    }
  }

  const pendingTotal = compare?.stats?.pending ?? detail?.pending_count ?? 0

  const openFinalize = () => {
    if (!activeComparisonId) return
    if (pendingTotal > 0) {
      setFinalizeAsk(true)
      return
    }
    void doFinalize('keep_original')
  }

  const doFinalize = async (action: 'keep_original' | 'adopt_new') => {
    const cid = detail?.comparison.id || activeComparisonId
    if (!cid) return
    setCompareBusy(true)
    setCompareError('')
    try {
      const r = await api.finalizeComparison(cid, action)
      setCompare(r.comparison)
      setFinalizeAsk(false)
      setDetail(null)
      // 收尾后回工作台：最终标注（含刚采用的候选）已经在标注表里
      const by = r.comparison.stats?.by_state ?? {}
      nav(`/p/${projectId}`, {
        state: {
          comparisonDone: {
            name: r.comparison.name,
            adopted: (by.adopted ?? 0) + (by.kept_both ?? 0),
            kept: by.kept_original ?? 0,
            unchanged: by.unchanged ?? 0,
            ignored: by.ignored ?? 0,
            deleted: by.deleted_baseline ?? 0,
          },
        },
      })
    } catch (e) {
      setCompareError(errorText(e))
    } finally {
      setCompareBusy(false)
    }
  }

  const compareStats = detail?.comparison.stats ?? compare?.stats
  const diffItems = useMemo(() => detail?.items ?? [], [detail])
  const comparisonClosed = compare?.state === 'closed'
  const vlmNote = vlmSummary(current?.signals_json)

  if (loading) {
    return (
      <div className="review-page review-loading">
        <span className="spinner" />
        加载复核队列…
      </div>
    )
  }

  return (
    <div className="review-page">
      <header className="review-topbar">
        <div className="review-topbar-left">
          <Link
            to={`/p/${projectId}`}
            className="review-back"
            onClick={(e) => {
              // 交给我们自己处理：先保存再离开；按住修饰键/中键时保留浏览器默认新开页行为
              if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return
              e.preventDefault()
              void (async () => {
                if (await saveBeforeLeave()) nav(`/p/${projectId}`)
              })()
            }}
          >
            ← 工作台
          </Link>
          <span className="review-title">复核 / 编辑</span>
          <span className="chip">待复核 {items.length}</span>
          {trainingHint?.ready && (
            <span className="chip ok" title={trainingHint.message}>
              {trainingHint.message}
            </span>
          )}
          {current && (
            <span className="review-filename" title={current.rel_path}>
              {basename(current.rel_path)}
            </span>
          )}
        </div>

        <div className="review-topbar-actions">
          <button
            type="button"
            className="btn-ghost tiny"
            onClick={() => setShowQueue((v) => !v)}
            title={showQueue ? '收起待复核队列' : '展开待复核队列'}
          >
            {showQueue ? '收起队列' : '队列'}
          </button>
          {current && current.id > 0 && (
            <span className="queue-pos">
              第 {index + 1} / {items.length} 项
            </span>
          )}
          {canEdit && (
            <span className={`save-state${editorDirty ? ' dirty' : ''}`}>
              {editorDirty ? '未保存' : '已保存'}
            </span>
          )}
          {current && current.id > 0 && (
            <>
              <button
                type="button"
                className="icon-btn"
                disabled={index === 0}
                onClick={() => void goTo(index - 1)}
                title="上一项（←）"
              >
                ←
              </button>
              <button
                type="button"
                className="icon-btn"
                disabled={index >= items.length - 1}
                onClick={() => void goTo(index + 1)}
                title="下一项（→）"
              >
                →
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={() => void resolve('accepted')}
              >
                {comparisonMode ? '全部保留原 (A)' : '接受 (A)'}
              </button>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => void resolve('ignored')}
              >
                {comparisonMode ? '忽略本图 (I)' : '忽略 (I)'}
              </button>
            </>
          )}
          {current && current.id < 0 && (
            <>
              <span className="muted small">直接编辑模式 · 保存后不会离开</span>
              <button
                type="button"
                className="btn-primary tiny"
                onClick={() => {
                  // 「完成编辑」= 保存并返回；保存失败时留在当前图并显示原因。
                  void (async () => {
                    if (await saveBeforeLeave()) nav(`/p/${projectId}`)
                  })()
                }}
              >
                完成编辑
              </button>
            </>
          )}
        </div>
      </header>

      {activeComparisonId && (
        <div className="compare-banner">
          <div className="compare-banner-main">
            <strong>数据集对比</strong>
            <span className={`chip state-${compare?.state ?? 'running'}`}>
              {compare?.state ?? '加载中'}
            </span>
            {compareStats && (
              <>
                <span className="chip">待处理 {compareStats.pending}</span>
                <span className="chip">新增 {compareStats.by_type.added ?? 0}</span>
                <span className="chip">缺失 {compareStats.by_type.missing ?? 0}</span>
                <span className="chip">修改 {compareStats.by_type.modified ?? 0}</span>
                <span className="chip">类别变化 {compareStats.by_type.class_changed ?? 0}</span>
                <span className="chip">一致 {compareStats.by_type.unchanged ?? 0}</span>
              </>
            )}
          </div>
          <div className="compare-banner-actions">
            {comparisonClosed ? (
              <span className="chip ok">对比已完成</span>
            ) : compare && (compare.state === 'running' || compare.state === 'created') ? (
              <span className="chip">任务运行中，结束后才能收尾</span>
            ) : (
              <button
                type="button"
                className="btn-ghost tiny"
                disabled={compareBusy || !compare}
                onClick={openFinalize}
              >
                完成对比
              </button>
            )}
          </div>
        </div>
      )}

      {error && <div className="err review-error">{error}</div>}

      <div className="review-body">
        {showQueue && (
          <aside className="review-queue">
            <div className="review-queue-head">
              <span>待复核</span>
              <strong>{items.length}</strong>
            </div>
            <div className="review-queue-list">
              {directItem && (
                <button type="button" className="queue-row active">
                  <img src={api.thumbnailUrl(directItem.image_id)} alt="" loading="lazy" />
                  <span className="queue-text">
                    <span className="queue-name" title={directItem.rel_path}>
                      {basename(directItem.rel_path)}
                    </span>
                    <span className="queue-reason">当前图片 · 直接编辑</span>
                  </span>
                </button>
              )}
              {items.map((it, i) => (
                <button
                  type="button"
                  key={it.id}
                  className={`queue-row${current?.id === it.id ? ' active' : ''}`}
                  onClick={() => void openItem(it)}
                  title={`${readableReason(it.reason)} · ${it.rel_path}`}
                >
                  <img src={api.thumbnailUrl(it.image_id)} alt="" loading="lazy" />
                  <span className="queue-text">
                    <span className="queue-name">{basename(it.rel_path)}</span>
                    <span className="queue-reason">{readableReason(it.reason) || '待复核'}</span>
                  </span>
                  <span className="queue-index">{i + 1}</span>
                </button>
              ))}
              {items.length === 0 && !directItem && (
                <div className="empty-hint small">队列已清空</div>
              )}
            </div>
          </aside>
        )}

        <main className="review-center">
          {canEdit && <EditorToolbar onSaved={dropCurrentReview} />}
          <div className="review-canvas-wrap">
            {!current ? (
              <div className="review-empty">
                <h2>队列已清空 🎉</h2>
                {comparisonFilter && !comparisonClosed && (
                  <p className="muted small">本次对比没有待处理项；可在上方“完成对比”收尾。</p>
                )}
                {comparisonClosed && (
                  <p className="muted small">本次对比已完成，候选数据已清理，最终标注见工作台。</p>
                )}
              </div>
            ) : comparisonMode ? (
              <>
                {/* 先显示底图：对比详情里的 mask 可能很大，不能等它回来才有画面 */}
                <CompareCanvas
                  imageUrl={api.displayUrl(current.image_id)}
                  thumbUrl={api.thumbnailUrl(current.image_id)}
                  width={current.width}
                  height={current.height}
                  items={diffItems}
                  selectedId={selectedItem}
                  showBaseline={showBaseline}
                  showCandidate={showCandidate}
                  baselineMasks={detail?.baseline_masks}
                  candidateMasks={detail?.candidate_masks}
                  stale={detail?.stale}
                />
                {!detail && !compareError && (
                  <div className="canvas-loading">
                    <span className="spinner" />
                    对比标注加载中…（图片已可缩放/拖动）
                  </div>
                )}
                {compareError && (
                  <div className="canvas-loading err interactive">
                    <span>{compareError}</span>
                    <button
                      type="button"
                      className="btn-ghost tiny"
                      onClick={() => setCompareReload((v) => v + 1)}
                    >
                      重试
                    </button>
                  </div>
                )}
              </>
            ) : (
              <AnnotationCanvas readOnly={!canEdit} onSaved={dropCurrentReview} />
            )}
          </div>
        </main>

        <aside className="review-inspector">
          <div className="review-tabs">
            <button
              type="button"
              className={tab === 'review' ? 'active' : ''}
              onClick={() => setTab('review')}
            >
              复核
            </button>
            {canEdit && (
              <button
                type="button"
                className={tab === 'edit' ? 'active' : ''}
                onClick={() => setTab('edit')}
              >
                标注
              </button>
            )}
          </div>

          <div className="review-tab-body">
            {!current ? (
              <div className="empty-hint small">队列已清空</div>
            ) : tab === 'review' ? (
              <>
                <div className="inspector-section">
                  <div className="panel-title">当前图片</div>
                  <div className="review-meta-path" title={current.rel_path}>
                    {current.rel_path}
                  </div>
                  <div className="muted small">
                    {current.width}×{current.height}
                    {current.id > 0
                      ? ` · 第 ${index + 1}/${items.length} 项`
                      : ' · 直接编辑'}
                  </div>
                </div>

                <div className="inspector-section">
                  <div className="panel-title">复核原因</div>
                  <div className="reason-card">
                    {readableReason(current.reason) || '系统将该图标记为待复核样本'}
                  </div>
                  {vlmNote && <div className="vlm-note">{vlmNote}</div>}
                </div>

                {compareError && <div className="err small">{compareError}</div>}

                {isComparison && detail && (
                  <div className="compare-panel">
                    <div className="compare-toolbar">
                      <label className="inline-check">
                        <input
                          type="checkbox"
                          checked={showBaseline}
                          onChange={(e) => setShowBaseline(e.target.checked)}
                        />
                        导入标注
                      </label>
                      <label className="inline-check">
                        <input
                          type="checkbox"
                          checked={showCandidate}
                          onChange={(e) => setShowCandidate(e.target.checked)}
                        />
                        模型标注
                      </label>
                      <span className="muted small">待处理 {detail.pending_count}</span>
                    </div>
                    <div className="compare-bulk">
                      <button
                        type="button" className="btn-ghost tiny" disabled={compareBusy}
                        onClick={() => void actAll('adopt_new')}
                      >
                        本图全部采用新
                      </button>
                      <button
                        type="button" className="btn-ghost tiny" disabled={compareBusy}
                        onClick={() => void actAll('keep_original')}
                      >
                        本图全部保留原
                      </button>
                    </div>

                    <div className="diff-list">
                      {diffItems.map((item) => {
                        const active = selectedItem === item.item_id
                        return (
                          <div
                            key={item.item_id}
                            className={`diff-row${active ? ' active' : ''} diff-${item.diff_type}`}
                            onClick={() => setSelectedItem(item.item_id)}
                          >
                            <div className="diff-head">
                              <span className={`diff-badge diff-${item.diff_type}`}>
                                {DIFF_LABEL[item.diff_type] ?? item.diff_type}
                              </span>
                              <span className="muted small">
                                IoU {item.iou.toFixed(2)} · {item.iou_kind}
                              </span>
                              <span className={`diff-state state-${item.state}`}>
                                {STATE_LABEL[item.state] ?? item.state}
                              </span>
                            </div>
                            <div className="diff-geom">
                              <span>
                                原：{item.baseline ? item.baseline.class_name : '—'}
                                {item.baseline?.deleted ? '（已删除）' : ''}
                                {item.baseline?.stale ? '（已改动）' : ''}
                              </span>
                              <span>
                                新：{item.candidate ? item.candidate.class_name : '—'}
                                {item.candidate ? ` · ${(item.candidate.score * 100).toFixed(0)}%` : ''}
                              </span>
                            </div>
                            {diffActions(item).length > 0 && (
                              <div className="diff-actions">
                                {diffActions(item).map((a) => (
                                  <button
                                    key={a.action}
                                    type="button"
                                    className={a.primary ? 'btn-primary tiny' : 'btn-ghost tiny'}
                                    disabled={compareBusy}
                                    onClick={(e) => {
                                      e.stopPropagation()
                                      void act(item, a.action)
                                    }}
                                  >
                                    {a.label}
                                  </button>
                                ))}
                              </div>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  </div>
                )}

                {!comparisonMode && (
                  <div className="inspector-section muted small">
                    在画布上方选择工具和类别；切到「标注」分页可管理类别、查看本图标注与 AI 精修。
                  </div>
                )}
              </>
            ) : (
              <div className="review-edit-pane">
                <ClassPanel
                  projectId={projectId}
                  classes={editorClasses}
                  onClassesChanged={() => {
                    void api.getProject(projectId).then((d) => {
                      setEditorClasses(d.project.classes ?? [])
                    })
                  }}
                />
                <AnnotationList classes={editorClasses} />
              </div>
            )}
          </div>
        </aside>
      </div>

      {finalizeAsk && (
        <div className="modal-backdrop" onClick={() => !compareBusy && setFinalizeAsk(false)}>
          <div className="modal finalize-modal" onClick={(e) => e.stopPropagation()}>
            <h2>完成对比</h2>
            <p>
              还有 <strong>{pendingTotal}</strong> 条差异未处理。
              完成后会删除候选数据，工作台只保留最终标注。
            </p>
            <ul className="muted small">
              <li>全部保留原标注：新增候选忽略，修改/缺失保留原标注（默认）。</li>
              <li>全部采用新推理：有候选的差异采用新推理；缺失的原标注保留。</li>
              <li>采用新推理需要逐图写入 mask，差异很多时可能要几十秒。</li>
            </ul>
            {compareError && <div className="err">{compareError}</div>}
            <div className="modal-actions">
              <button
                type="button"
                className="btn-ghost"
                disabled={compareBusy}
                onClick={() => setFinalizeAsk(false)}
              >
                取消
              </button>
              <button
                type="button"
                className="btn-ghost"
                disabled={compareBusy}
                onClick={() => void doFinalize('adopt_new')}
              >
                全部采用新推理
              </button>
              <button
                type="button"
                className="btn-primary"
                disabled={compareBusy}
                onClick={() => void doFinalize('keep_original')}
              >
                {compareBusy ? '处理中…' : '全部保留原标注（默认）'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
