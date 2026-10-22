import { useCallback, useEffect, useState } from 'react'
import { Link, useParams, useNavigate } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type { ReviewItem } from '../api/types'

/**
 * 复核队列。
 *
 * 设计成**键盘优先**：复核的瓶颈在人的注意力，鼠标找按钮的每一秒都是浪费。
 *   A 接受 · F 需修改（跳去工作台） · I 忽略 · ←/→ 前后切换
 *
 * 每一项都展示「为什么被判为需要复核」（signals），而不是只给一个红点——
 * 人只有知道原因才能快速判断，否则每张都要从头看一遍。
 */
export default function ReviewPage() {
  const { projectId = '' } = useParams()
  const nav = useNavigate()

  const [items, setItems] = useState<ReviewItem[]>([])
  const [index, setIndex] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const data = await api.listReview(projectId, 'pending', 500)
      setItems(data.items)
      setIndex(0)
      setError('')
    } catch (e) {
      setError(errorText(e))
    } finally {
      setLoading(false)
    }
  }, [projectId])

  useEffect(() => {
    void load()
  }, [load])

  const current = items[index] ?? null

  const resolve = useCallback(
    async (state: 'accepted' | 'fixed' | 'ignored') => {
      if (!current) return
      try {
        await api.resolveReview(current.id, state)
        // 本地先移除，避免等一次完整重载——复核时节奏很重要
        setItems((prev) => prev.filter((i) => i.id !== current.id))
        setIndex((i) => Math.min(i, Math.max(0, items.length - 2)))
      } catch (e) {
        setError(errorText(e))
      }
    },
    [current, items.length],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return
      if (e.key === 'ArrowRight' || e.key === 'j') {
        setIndex((i) => Math.min(i + 1, items.length - 1))
      } else if (e.key === 'ArrowLeft' || e.key === 'k') {
        setIndex((i) => Math.max(i - 1, 0))
      } else if (e.key === 'a' || e.key === 'A') void resolve('accepted')
      else if (e.key === 'i' || e.key === 'I') void resolve('ignored')
      else if (e.key === 'f' || e.key === 'F') {
        if (current) nav(`/p/${projectId}?focus=${current.image_id}`)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [items.length, resolve, current, nav, projectId])

  if (loading) return <div className="page empty-hint">加载中…</div>

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <Link to={`/p/${projectId}`} className="muted">
            ← 返回工作台
          </Link>
          <h1>复核队列</h1>
          <p className="muted small">
            剩余 <strong>{items.length}</strong> 项 · 快捷键：A 接受 · I 忽略 · F 去修改 · ←/→ 切换
          </p>
        </div>
      </header>

      {error && <div className="err">{error}</div>}

      {items.length === 0 ? (
        <div className="empty-hint">队列已清空 🎉</div>
      ) : (
        <div className="review-layout">
          <div className="review-image">
            <img src={api.imageFileUrl(current!.image_id)} alt={current!.rel_path} />
          </div>

          <aside className="review-side">
            <div className="review-meta">
              <div className="ellipsis" title={current!.rel_path}>
                {current!.rel_path}
              </div>
              <div className="muted small">
                {current!.width}×{current!.height} · 第 {index + 1}/{items.length} 项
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
              <ul className="signal-list">
                {Object.entries(current!.signals_json ?? {})
                  .filter(([k, v]) => v !== 0 && v !== null && v !== '' && k !== 'reason')
                  .map(([k, v]) => (
                    <li key={k}>
                      <code>{k}</code> = {String(v)}
                    </li>
                  ))}
              </ul>
            </div>

            <div className="review-actions">
              <button type="button" className="btn-primary" onClick={() => void resolve('accepted')}>
                接受 (A)
              </button>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => nav(`/p/${projectId}?focus=${current!.image_id}`)}
              >
                去修改 (F)
              </button>
              <button type="button" className="btn-ghost" onClick={() => void resolve('ignored')}>
                忽略 (I)
              </button>
            </div>

            <div className="review-nav">
              <button type="button" disabled={index === 0} onClick={() => setIndex((i) => i - 1)}>
                ← 上一项
              </button>
              <button
                type="button"
                disabled={index >= items.length - 1}
                onClick={() => setIndex((i) => i + 1)}
              >
                下一项 →
              </button>
            </div>
          </aside>
        </div>
      )}
    </div>
  )
}
