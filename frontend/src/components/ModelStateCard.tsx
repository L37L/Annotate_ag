import { useEffect, useState } from 'react'

import { api } from '../api/client'
import { useTrainingHint } from '../utils/useTrainingHint'

interface CurrentModelGroup {
  model_id: string
  label: string
  source_label: string
  classes?: string[]
}

/** 只展示当前标注使用的模型与来源；模型操作统一通过 Agent 对话完成。 */
export default function ModelStateCard({ projectId }: { projectId: string }) {
  const [groups, setGroups] = useState<CurrentModelGroup[] | null>(null)
  const [error, setError] = useState('')
  const trainingHint = useTrainingHint(projectId)

  useEffect(() => {
    let cancelled = false
    const load = async () => {
      try {
        const s = await api.getModelDisplay(projectId)
        if (cancelled) return
        setGroups(Array.isArray(s?.models) ? s.models : [])
        setError('')
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e))
      }
    }
    void load()
    const timer = window.setInterval(() => void load(), 5000)
    const onFocus = () => void load()
    window.addEventListener('focus', onFocus)
    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener('focus', onFocus)
    }
  }, [projectId])

  if (groups === null) return null

  return (
    <div
      className="model-state-card"
      title={error || undefined}
      style={{
        padding: '4px 12px', borderBottom: '1px solid var(--border)',
        fontSize: 12, lineHeight: '22px', display: 'flex',
        flexWrap: 'wrap', columnGap: 8, rowGap: 2,
      }}
    >
      {groups.length === 0 ? (
        <span><strong>当前标注模型：</strong>未绑定</span>
      ) : groups.map((g, idx) => (
        <span
          key={`${g.model_id}:${g.source_label}`}
          title={(g.classes ?? []).join('、') || undefined}
        >
          {idx > 0 && <span className="muted" style={{ marginRight: 8 }}>；</span>}
          <strong>当前标注模型：</strong>{g.label}
          <span className="muted"> · 来源：{g.source_label}</span>
        </span>
      ))}
      <span className="muted">· 可询问 Agent 查看标注模型相关信息、切换标注模型</span>
      {trainingHint?.ready && (
        <span
          className="chip ok"
          title={trainingHint.message}
          style={{ fontSize: 11.5, lineHeight: '18px' }}
        >
          {trainingHint.message}
        </span>
      )}
    </div>
  )
}
