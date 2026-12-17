import { useCallback, useEffect, useState } from 'react'

import { api, errorText } from '../api/client'

/** 项目当前模型与自动绑定状态（阶段 3）。 */
export default function ModelStateCard({ projectId }: { projectId: string }) {
  const [state, setState] = useState<any>(null)
  const [models, setModels] = useState<any[]>([])
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState('')

  const load = useCallback(async () => {
    try {
      const [s, m] = await Promise.all([api.getModelState(projectId), api.listModels()])
      setState(s)
      setModels(m.models ?? [])
    } catch (e) {
      setMsg(errorText(e))
    }
  }, [projectId])

  useEffect(() => { void load() }, [load])

  const run = async (fn: () => Promise<unknown>, ok: string) => {
    setBusy(true); setMsg('')
    try { await fn(); setMsg(ok); await load() } catch (e) { setMsg(errorText(e)) }
    finally { setBusy(false) }
  }

  if (!state) return null
  const cur = state.current
  const runInfo = state.latest_run?.result_json ?? {}
  const auto = state.auto_route ?? {}
  const enabled = Boolean(auto.global_enabled && auto.project_enabled)
  return (
    <div className="model-state-card" style={{ padding: '6px 12px', borderBottom: '1px solid var(--border)', fontSize: 12 }}>
      <strong>当前模型：</strong>{cur?.model_id ?? '未绑定'}
      <span className="muted"> · 阈值 {cur ? Number(cur.threshold).toFixed(2) : '-'}</span>
      <span className="muted"> · 来源 {cur?.source ?? '-'}</span>
      {cur?.reason && <span className="muted" title={cur.reason}> · {cur.reason}</span>}
      {runInfo.recommended_model_id && (
        <span className="muted"> · 推荐 {runInfo.recommended_model_id}（{runInfo.recommended_decision}）</span>
      )}
      <span style={{ marginLeft: 12 }}>
        自动路由：{enabled ? '已启用' : '已关闭'}
        <button disabled={busy} className="btn-ghost tiny" style={{ marginLeft: 6 }}
          onClick={() => void run(() => api.setProjectAutoRoute(projectId, !auto.project_enabled), '项目自动绑定已更新')}>
          {auto.project_enabled ? '禁用自动绑定' : '启用自动绑定'}
        </button>
      </span>
      <span style={{ marginLeft: 8 }}>
        <button disabled={busy} className="btn-ghost tiny"
          onClick={() => void run(() => api.rollbackModel(projectId, '*', 'manual rollback from UI'), '已回滚基座')}>
          回滚基座
        </button>
        <button disabled={busy} className="btn-ghost tiny" style={{ marginLeft: 4 }}
          onClick={() => {
            const id = window.prompt('手动切换模型 ID', cur?.model_id ?? models[0]?.model_id ?? 'base-sam3')
            if (id) void run(() => api.bindModel(projectId, id.trim(), '*', 'manual switch from UI'), `已切换到 ${id}`)
          }}>
          手动切换
        </button>
      </span>
      {msg && <span className="muted" style={{ marginLeft: 8 }}>{msg}</span>}
    </div>
  )
}
