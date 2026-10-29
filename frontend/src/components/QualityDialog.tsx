import { useCallback, useEffect, useState } from 'react'

import { api, errorText } from '../api/client'
import type { QualityReport } from '../api/types'

/**
 * 重复标注检查 / 清理。
 *
 * 这是唯一会真正删除重复标注的入口：Agent 只能做只读分析，删除必须由人在这里
 * 看过统计并二次确认。删除前会展示类别、重复簇和可删除数量。
 */
export default function QualityDialog({
  projectId,
  onClose,
  onChanged,
}: {
  projectId: string
  onClose: () => void
  onChanged: () => void
}) {
  const [report, setReport] = useState<QualityReport | null>(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const analyze = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const r = await api.analyzeAnnotations(projectId, { limit_images: 200 })
      setReport(r)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setLoading(false)
    }
  }, [projectId])

  useEffect(() => {
    void analyze()
  }, [analyze])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const removeDuplicates = async () => {
    if (!report || report.removable <= 0 || busy) return
    if (
      !window.confirm(
        `删除 ${report.removable} 条重复标注？\n\n` +
          '人工标注会优先保留；此操作会软删除其余重复项，可在撤销栈外通过重新标注恢复需求。',
      )
    ) {
      return
    }
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const r = await api.dedupeAnnotations(projectId, {
        limit_images: 200,
        dry_run: false,
        confirm: true,
      })
      setNotice(`已删除 ${r.removed ?? 0} 条重复标注（人工标注优先保留）`)
      onChanged()
      await analyze()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal quality-modal" onClick={(e) => e.stopPropagation()}>
        <div className="quality-head">
          <h2>检查重复标注</h2>
          <button type="button" className="btn-ghost tiny" onClick={onClose}>
            关闭
          </button>
        </div>

        <p className="muted small" style={{ margin: 0 }}>
          扫描最近 200 张有标注的图，按类别内 IoU / 包含度判重。
          人工标注优先保留；这里不会删除原始图片。
        </p>

        {loading && <div className="empty-hint">分析中…（图片多时可能需要十几秒）</div>}
        {error && <div className="err small">{error}</div>}
        {notice && <div className="notice small">{notice}</div>}

        {report && !loading && (
          <>
            <div className="quality-stats">
              <span>扫描 <strong>{report.images_scanned}</strong> 张</span>
              <span>含重复 <strong>{report.images_with_duplicates}</strong> 张</span>
              <span>重复簇 <strong>{report.duplicate_groups}</strong></span>
              <span className="quality-removable">
                可删除 <strong>{report.removable}</strong> 条
              </span>
            </div>

            <div className="muted small">
              贴边 {report.quality.border_touching} · 极小 {report.quality.tiny} · 低置信{' '}
              {report.quality.low_confidence}
            </div>
            {report.recommendation && (
              <div className="warn-box small">{report.recommendation}</div>
            )}

            {report.clusters.length > 0 && (
              <div className="quality-clusters">
                <div className="stats-title">前 10 个重复簇</div>
                <table className="quality-table">
                  <thead>
                    <tr>
                      <th>图片</th>
                      <th>保留</th>
                      <th>可删</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.clusters.slice(0, 10).map((c) => (
                      <tr key={`${c.image_id}-${c.keep_id}`}>
                        <td className="ellipsis" title={c.rel_path}>{c.rel_path}</td>
                        <td>#{c.keep_id}（{c.keep_source}）</td>
                        <td>{c.drop_ids.map((id) => `#${id}`).join(', ')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {report.truncated_clusters > 0 && (
                  <div className="muted small">
                    另有 {report.truncated_clusters} 个簇未展示
                  </div>
                )}
              </div>
            )}

            <div className="modal-actions">
              <button type="button" className="btn-ghost" onClick={() => void analyze()} disabled={busy}>
                重新分析
              </button>
              <button
                type="button"
                className="btn-primary danger-primary"
                disabled={busy || report.removable === 0}
                onClick={() => void removeDuplicates()}
              >
                {busy ? '删除中…' : `删除 ${report.removable} 条重复标注`}
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
