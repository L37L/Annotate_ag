import { useCallback, useEffect, useState } from 'react'

import { api, errorText } from '../api/client'

/** 项目当前模型、来源说明与项目级训练状态（阶段 4 修正）。 */
export default function ModelStateCard({ projectId }: { projectId: string }) {
  const [state, setState] = useState<any>(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState('')
  const [selected, setSelected] = useState('')
  const [showTrainConfirm, setShowTrainConfirm] = useState(false)

  const load = useCallback(async () => {
    try {
      const s = await api.getModelState(projectId)
      setState(s)
      setSelected((prev) => prev || s.current?.model_id || 'base-sam3')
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
  const model = cur?.model ?? {}
  const auto = state.auto_route ?? {}
  const enabled = Boolean(auto.global_enabled && auto.project_enabled)
  const training = state.training ?? {}
  const options = state.model_options ?? []
  const trainingRun = training.latest_run
  const trainBusy = Boolean(training.active_run)
  const covered = training.covered_classes ?? []
  const counts = training.counts ?? {}
  const confirmed = Number(training.confirmed_images ?? 0)
  const minImages = Number(training.min_images ?? 100)
  const trainStatus = training.status
  const trainLabel = trainStatus === 'training' ? '训练中'
    : trainStatus === 'queued' ? '排队中'
    : trainStatus === 'ready' ? '可训练'
    : `不可训练（${training.reason || `已确认 ${confirmed}/${minImages} 张`}）`
  const trainDetail = [
    covered.length ? `覆盖类别：${covered.join('、')}` : '',
    counts.train !== undefined ? `训练/验证/gate：${counts.train ?? 0}/${counts.val ?? 0}/${counts.gate ?? 0} 张` : '',
  ].filter(Boolean).join(' · ')
  const selectedOption = options.find((o: any) => o.model_id === selected)
  const currentLabel = model.kind === 'base'
    ? 'SAM3 基座模型'
    : (model.label || cur?.model_id || '未绑定')

  const switchModel = async () => {
    if (!selected) return
    if (selected === cur?.model_id) {
      setMsg(selected === 'base-sam3' ? '当前已是基座模型' : '当前已是该模型')
      return
    }
    await run(() => api.selectModel(projectId, selected, '手动选择模型'), `已切换到 ${selected}`)
  }

  const submitTraining = async () => {
    setShowTrainConfirm(false)
    await run(() => api.triggerTraining(projectId), '已提交项目多类模型训练任务')
  }

  return (
    <div className="model-state-card" style={{ padding: '6px 12px', borderBottom: '1px solid var(--border)', fontSize: 12 }}>
      <div>
        <strong>当前模型：</strong>{currentLabel}
        {model.kind !== 'base' && cur?.model_id && (
          <span className="muted"> · {cur.model_id}</span>
        )}
        <span className="muted"> · 阈值 {cur ? Number(cur.threshold).toFixed(2) : '-'}</span>
        <span className="muted"> · 来源 {cur?.source_label ?? cur?.source ?? '-'}</span>
        {(cur?.reason_label ?? cur?.reason) && (cur?.reason_label ?? cur?.reason) !== (cur?.source_label ?? cur?.source) && (
          <span className="muted" title={cur?.reason}> · {cur?.reason_label ?? cur?.reason}</span>
        )}
        {model.description && <span className="muted" title={model.description}> · {model.description}</span>}
        {state.latest_run?.result_json?.recommended_model_id && (
          <span className="muted"> · 推荐 {state.latest_run.result_json.recommended_model_id}（{state.latest_run.result_json.recommended_decision}）</span>
        )}
        <span style={{ marginLeft: 12 }}>
          自动路由：{enabled ? '已启用' : '已关闭'}
          <button disabled={busy} className="btn-ghost tiny" style={{ marginLeft: 6 }}
            onClick={() => void run(() => api.setProjectAutoRoute(projectId, !auto.project_enabled), '项目自动绑定已更新')}>
            {auto.project_enabled ? '禁用自动绑定' : '启用自动绑定'}
          </button>
        </span>
      </div>
      <div style={{ marginTop: 4 }}>
        <strong>手动切换：</strong>
        <select value={selected} onChange={(e) => setSelected(e.target.value)} disabled={busy}
          style={{ marginLeft: 4, maxWidth: 520 }}>
          {options.map((o: any) => (
            <option key={o.model_id} value={o.model_id} disabled={Boolean(o.disabled)}>
              {o.label} · {o.kind === 'base' ? '未微调' : `${o.status} · ${(o.classes ?? []).join('/') || '—'} · ${o.kind === 'shared' ? '共享' : '本项目'}`}
              {o.disabled ? `（${o.disabled_reason}）` : ''}
            </option>
          ))}
        </select>
        <button disabled={busy || !selected} className="btn-ghost tiny" style={{ marginLeft: 4 }}
          onClick={() => void switchModel()}>切换</button>
        {selectedOption?.description && (
          <span className="muted" style={{ marginLeft: 6 }} title={selectedOption.description}>
            {selectedOption.description}
          </span>
        )}
        <button disabled={busy} className="btn-ghost tiny" style={{ marginLeft: 8 }}
          onClick={() => void run(() => api.rollbackModel(projectId, '*', '手动回退基座'), '已回滚基座')}>
          回滚基座
        </button>
      </div>
      <div style={{ marginTop: 4 }} className="muted">
        <strong>模型训练：</strong>{trainLabel}
        {trainStatus === 'ready' && training.reason ? `（${training.reason}）` : ''}
        {trainDetail ? ` · ${trainDetail}` : ''}
        {trainingRun && (
          <> · 最近 #{trainingRun.id} {trainingRun.state}
            {trainingRun.state === 'done' && (trainingRun.gate_passed ? ' 有类别通过闸门' : ' 闸门未通过')}
            {trainingRun.model_id ? ` ${trainingRun.model_id}` : ''}
          </>
        )}
        <button disabled={busy || trainBusy || !training.can_manual} className="btn-ghost tiny"
          style={{ marginLeft: 6 }} title={training.manual_reason || ''}
          onClick={() => setShowTrainConfirm(true)}>
          {trainBusy ? '训练排队/进行中' : '手动训练'}
        </button>
        {!training.can_manual && training.manual_reason && trainStatus !== 'not_ready' && (
          <span className="muted" style={{ marginLeft: 6 }}>{training.manual_reason}</span>
        )}
      </div>
      {msg && <span className="muted" style={{ marginLeft: 8 }}>{msg}</span>}
      {showTrainConfirm && (
        <div className="modal-backdrop" onClick={() => setShowTrainConfirm(false)}>
          <div className="modal" style={{ maxWidth: 520, padding: 16 }} onClick={(e) => e.stopPropagation()}>
            <h3 style={{ marginTop: 0 }}>确认训练项目多类模型</h3>
            <p>已确认图片：{confirmed} 张（门槛 {minImages} 张）</p>
            <p>覆盖类别：{covered.length ? covered.join('、') : '—'}</p>
            <p>训练/验证/gate：{counts.train ?? 0}/{counts.val ?? 0}/{counts.gate ?? 0} 张</p>
            <p className="muted">数据指纹：{training.data_fingerprint || '—'}</p>
            <p className="muted">将训练一个覆盖以上全部类别的模型；按类别闸门通过后自动绑定，失败或样本不足的类别继续使用原模型。</p>
            <div style={{ marginTop: 12, textAlign: 'right' }}>
              <button className="btn-ghost" onClick={() => setShowTrainConfirm(false)}>取消</button>
              <button className="btn-primary" style={{ marginLeft: 8 }} onClick={() => void submitTraining()}>确认提交训练</button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
