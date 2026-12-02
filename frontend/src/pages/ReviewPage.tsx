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
import { useEditor } from '../store/editorStore'
import { prefetchImage } from '../utils/imageCache'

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
 * 复核队列。
 *
 * 普通项：A 接受 / I 忽略 / F 去修改。
 * 对比项（signals.kind='comparison'）：左栏变成两组只读标注叠加，
 * 右栏逐实例选择“采用新 / 保留原 / 两者都留”。
 *
 * 对比的逐实例决策直接在接口返回值上更新局部状态，不再每次重拉整页详情和
 * 500 条复核列表；「本图全部采用新」在后端是一个事务、一次 mask 写入。
 */
export default function ReviewPage() {
  const { projectId = '' } = useParams()
  const nav = useNavigate()
  const [searchParams] = useSearchParams()
  const comparisonFilter = searchParams.get('comparison') || ''
  const focusImageId = Number(searchParams.get('image') || '') || null

  const [items, setItems] = useState<ReviewItem[]>([])
  const [counts, setCounts] = useState<Record<string, number>>({})
  const [directItem, setDirectItem] = useState<ReviewItem | null>(null)
  const [index, setIndex] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const [compare, setCompare] = useState<Comparison | null>(null)
  const [detail, setDetail] = useState<ComparisonImageDetail | null>(null)
  const [compareError, setCompareError] = useState('')
  const [compareBusy, setCompareBusy] = useState(false)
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
      setCounts(data.counts ?? {})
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

  // ?image=<id>：从工作台「编辑此图」或 Agent 结果进入。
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
  const loadEditorImage = useEditor((s) => s.loadImage)
  const editorClasses = useEditor((s) => s.classes)
  const editorDirty = useEditor((s) => s.dirty)
  const saveEditor = useEditor((s) => s.save)
  const setEditorClasses = useEditor((s) => s.setClasses)
  const canEdit = Boolean(current && !currentComparisonId)

  useEffect(() => {
    if (!editorDirty) return
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', handler)
    return () => window.removeEventListener('beforeunload', handler)
  }, [editorDirty])

  // 普通复核项用 editorStore 拉 annotations + masks，再由只读 AnnotationCanvas
  // 统一绘制；对比项走 CompareCanvas，不碰编辑 store。
  useEffect(() => {
    if (!current || currentComparisonId) return
    void loadEditorImage(current.image_id)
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
  }, [current?.id, current?.image_id, currentComparisonId])

  // 预取前后各一张复核图，←/→ 切换基本秒开
  useEffect(() => {
    for (const neighbor of [items[index - 1], items[index + 1]]) {
      if (neighbor) prefetchImage(api.imageFileUrl(neighbor.image_id))
    }
  }, [items, index])

  const dropCurrentReview = useCallback(() => {
    if (!current) return
    if (current.id < 0) {
      // 直接编辑模式没有复核项可收尾，保存后回到队列
      setDirectItem(null)
      if (focusImageId) nav(`/p/${projectId}/review`, { replace: true })
      return
    }
    setItems((prev) => prev.filter((i) => i.id !== current.id))
    setIndex((i) => Math.min(i, Math.max(0, items.length - 2)))
    setDetail(null)
  }, [current, items.length, focusImageId, nav, projectId])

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
        setCounts(res.counts ?? {})
        if (res.comparison_view) setCompare(res.comparison_view)
      } catch (e) {
        setError(errorText(e))
      }
    },
    [current, dropCurrentReview, editorDirty, saveEditor],
  )

  /** 切队列前先把本图改完的标注保存；保存失败就不切，避免丢修改。 */
  const goTo = useCallback(
    async (next: number) => {
      if (!current) return
      if (editorDirty) {
        const ok = await saveEditor(false)
        if (!ok) {
          setError(useEditor.getState().error || '保存失败，已取消切换')
          return
        }
        // 保存后 replace_annotations 已把本项标成 fixed，从队列移除
        dropCurrentReview()
      }
      setIndex(Math.max(0, Math.min(next, items.length - 1)))
    },
    [current, dropCurrentReview, editorDirty, items.length, saveEditor],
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
      else if (e.key === 'f' || e.key === 'F') {
        if (current && !currentComparisonId) {
          setError('')
          document.querySelector('.review-edit-panel')?.scrollIntoView({ block: 'nearest' })
        }
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [
    items.length, resolve, current, currentComparisonId, goTo, index,
    finalizeAsk,
  ])

  const applyComparison = (comparison: Comparison, countsUpdate?: Record<string, number>) => {
    setCompare(comparison)
    if (countsUpdate) setCounts(countsUpdate)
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
      applyComparison(resp.comparison, resp.counts)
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
      applyComparison(resp.comparison, resp.counts)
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
  const isComparison = Boolean(detail)
  const comparisonClosed = compare?.state === 'closed'

  if (loading) return <div className="page empty-hint">加载中…</div>

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <Link
            to={`/p/${projectId}`}
            className="muted"
            onClick={(e) => {
              if (editorDirty && !window.confirm('当前图片有未保存的标注，离开会丢失。确定离开？')) {
                e.preventDefault()
              }
            }}
          >
            ← 返回工作台
          </Link>
          <h1>复核队列</h1>
          <p className="muted small">
            剩余 <strong>{items.length}</strong> 项 · 快捷键：A 接受 · I 忽略 · F 去修改 · ←/→ 切换
            {comparisonFilter && <span className="chip">仅本次对比</span>}
          </p>
        </div>
        <div className="review-head-actions">
          <span className="chip">待复核 {counts.pending ?? items.length}</span>
          <span className="chip">已接受 {counts.accepted ?? 0}</span>
          <span className="chip">已修正 {counts.fixed ?? 0}</span>
          <span className="chip">已忽略 {counts.ignored ?? 0}</span>
          <button type="button" className="btn-ghost tiny" onClick={() => void load()}>
            刷新
          </button>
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

      <details className="review-help">
        <summary>复核队列是做什么的？</summary>
        <ul>
          <li>
            系统会自动把「模型不太确定」的图挑进来：低置信目标、极小目标、
            异常长宽比、零检出、概念存在性低等。每项的分数与原因都在右侧列出。
          </li>
          <li>
            <strong>接受 (A)</strong>：保留自动标注，把这张图标记为「已确认」。
            <strong>忽略 (I)</strong>：保留标注，但不再提示。
          </li>
          <li>
            <strong>去修改 (F)</strong>：回到工作台直接打开这张图手工调整；
            保存后该图的待复核项会自动标记为「已修正」。
          </li>
          <li>
            对比项不一样：左侧同时显示原标注与新推理，右侧逐实例选择
            “采用新 / 保留原 / 两者都留”，会修改标注本身。
          </li>
          <li>
            点「完成对比」会收尾本次对比：未处理差异按你选择的策略处理，
            候选数据删除，最终标注直接显示在工作台。
          </li>
        </ul>
      </details>

      {error && <div className="err">{error}</div>}
      {compareError && <div className="err">{compareError}</div>}

      {items.length === 0 && !directItem ? (
        <div className="empty-hint">
          队列已清空 🎉
          {comparisonFilter && !comparisonClosed && (
            <div className="muted small">本次对比没有待处理项；可在上方“完成对比”收尾。</div>
          )}
          {comparisonClosed && (
            <div className="muted small">本次对比已完成，候选数据已清理，最终标注见工作台。</div>
          )}
        </div>
      ) : (
        <div className="review-layout">
          <div className={`review-image${isComparison ? ' compare' : ' editor'}`}>
            {isComparison && detail ? (
              <CompareCanvas
                imageUrl={api.imageFileUrl(current!.image_id)}
                thumbUrl={api.thumbnailUrl(current!.image_id)}
                width={current!.width}
                height={current!.height}
                items={diffItems}
                selectedId={selectedItem}
                showBaseline={showBaseline}
                showCandidate={showCandidate}
                baselineMasks={detail.baseline_masks}
                candidateMasks={detail.candidate_masks}
                stale={detail.stale}
              />
            ) : (
              <div className="review-editor-shell">
                <AnnotationCanvas readOnly={!canEdit} />
              </div>
            )}
          </div>

          <aside className="review-side">
            <div className="review-meta">
              <div className="ellipsis" title={current!.rel_path}>
                {current!.rel_path}
              </div>
              <div className="muted small">
                {current!.width}×{current!.height}
                {current!.id > 0 ? ` · 第 ${index + 1}/${items.length} 项` : ' · 直接编辑'}
              </div>
            </div>

            <div className="review-score">
              <div className="score-bar">
                <div className="score-fill" style={{ width: `${Math.min(100, current!.score * 100)}%` }} />
              </div>
              <span className="muted small">复核分 {current!.score.toFixed(2)}</span>
            </div>

            <div className="review-reason">
              <div className="panel-title">为什么需要复核</div>
              <p>{current!.reason || '（未记录原因）'}</p>
              {!isComparison && (
                <ul className="signal-list">
                  {Object.entries(current!.signals_json ?? {})
                    .filter(([k, v]) => v !== 0 && v !== null && v !== '' && k !== 'reason')
                    .map(([k, v]) => (
                      <li key={k}>
                        <code>{k}</code> = {String(v)}
                      </li>
                    ))}
                </ul>
              )}
            </div>

            {isComparison && detail && (
              <div className="compare-panel">
                <div className="compare-toolbar">
                  <label className="inline-check">
                    <input
                      type="checkbox"
                      checked={showBaseline}
                      onChange={(e) => setShowBaseline(e.target.checked)}
                    />
                    原标注
                  </label>
                  <label className="inline-check">
                    <input
                      type="checkbox"
                      checked={showCandidate}
                      onChange={(e) => setShowCandidate(e.target.checked)}
                    />
                    新推理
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

            <div className="review-actions">
              {current!.id > 0 ? (
                <>
                  <button type="button" className="btn-primary" onClick={() => void resolve('accepted')}>
                    {isComparison ? '全部保留原 (A)' : '接受 (A)'}
                  </button>
                  {!isComparison && canEdit && (
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => {
                        document.querySelector('.review-edit-panel')
                          ?.scrollIntoView({ block: 'nearest' })
                      }}
                    >
                      编辑标注 (F)
                    </button>
                  )}
                  <button type="button" className="btn-ghost" onClick={() => void resolve('ignored')}>
                    {isComparison ? '忽略本图 (I)' : '忽略 (I)'}
                  </button>
                </>
              ) : (
                <span className="muted small">
                  直接编辑模式：没有待复核项，保存后返回队列。
                </span>
              )}
            </div>

            {current!.id > 0 && (
              <div className="review-nav">
                <button type="button" disabled={index === 0} onClick={() => void goTo(index - 1)}>
                  ← 上一项
                </button>
                <button
                  type="button"
                  disabled={index >= items.length - 1}
                  onClick={() => void goTo(index + 1)}
                >
                  下一项 →
                </button>
              </div>
            )}

            {canEdit && (
              <details className="review-edit-panel" open>
                <summary>编辑标注（画框 / 多边形 / SAM 辅助）</summary>
                <ClassPanel
                  projectId={projectId}
                  classes={editorClasses}
                  onClassesChanged={() => {
                    void api.getProject(projectId).then((d) => {
                      setEditorClasses(d.project.classes ?? [])
                    })
                  }}
                  onSaved={() => dropCurrentReview()}
                />
                <AnnotationList classes={editorClasses} />
              </details>
            )}
          </aside>
        </div>
      )}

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
