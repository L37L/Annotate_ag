import { api, errorText } from '../api/client'
import type { Task } from '../api/types'

const STATE_LABEL: Record<Task['state'], string> = {
  pending: '等待中',
  running: '进行中',
  done: '已完成',
  partial: '部分失败',
  failed: '失败',
  cancelled: '已取消',
}

export interface TaskProgressProps {
  tasks: Task[]
  onChanged?: () => void
}

/**
 * 任务进度条。
 *
 * 除了进度本身，这里还要能**取消**和**重跑失败项**——批量标注跑几万张时，
 * 中途发现提示词不对却停不下来是最糟糕的体验。
 */
export default function TaskProgress({ tasks, onChanged }: TaskProgressProps) {
  if (tasks.length === 0) return null

  const act = async (fn: () => Promise<unknown>) => {
    try {
      await fn()
      onChanged?.()
    } catch (e) {
      window.alert(errorText(e))
    }
  }

  return (
    <div className="task-panel">
      <div className="panel-title">任务</div>
      {tasks.slice(0, 4).map((t) => {
        const p = t.progress ?? { total: t.total, done: t.done, failed: t.failed, running: 0 }
        const finished = p.done + p.failed
        const pct = p.total ? Math.round((finished / p.total) * 100) : 0
        const active = t.state === 'running' || t.state === 'pending'
        return (
          <div key={t.id} className="task-row">
            <div className="task-head">
              <span className="task-name" title={t.name}>
                {t.name || t.id}
              </span>
              <span className={`task-state s-${t.state}`}>{STATE_LABEL[t.state]}</span>
            </div>
            <div className="progress-bar">
              <div
                className={`progress-fill${t.state === 'partial' || t.state === 'failed' ? ' warn' : ''}`}
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className="task-meta small muted">
              {finished}/{p.total}（{pct}%）
              {p.failed > 0 && <span className="err-inline"> · 失败 {p.failed}</span>}
            </div>
            <div className="task-actions">
              {active && (
                <button type="button" className="btn-ghost tiny" onClick={() => void act(() => api.cancelTask(t.id))}>
                  取消
                </button>
              )}
              {p.failed > 0 && (
                <button type="button" className="btn-ghost tiny" onClick={() => void act(() => api.retryTask(t.id))}>
                  重跑失败项
                </button>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}
