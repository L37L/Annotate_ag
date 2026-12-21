import { api, errorText } from '../api/client'
import type { Task } from '../api/types'
import ProgressPanel, { type ProgressItem } from './ProgressPanel'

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
  // 已完成/失败/取消的任务由 WorkspacePage 的一次性提醒展示；
  // 这里只保留正在跑的任务，避免截图里那一排 100% 进度条一直占着面板。
  const activeTasks = tasks.filter(
    (t) => t.state === 'pending' || t.state === 'running',
  )
  if (activeTasks.length === 0) return null

  const act = async (fn: () => Promise<unknown>) => {
    try {
      await fn()
      onChanged?.()
    } catch (e) {
      window.alert(errorText(e))
    }
  }

  const items: ProgressItem[] = activeTasks.map((t) => {
    const p = t.progress ?? { total: t.total, done: t.done, failed: t.failed, running: 0 }
    const finished = p.done + p.failed
    const pct = p.total ? Math.round((finished / p.total) * 100) : 0
    return {
      key: t.id,
      name: t.name || t.id,
      title: t.name,
      stateLabel: STATE_LABEL[t.state],
      stateClass: t.state,
      percent: pct,
      warn: t.state === 'partial' || t.state === 'failed',
      meta: (
        <>
          {finished}/{p.total}（{pct}%）
          {p.failed > 0 && <span className="err-inline"> · 失败 {p.failed}</span>}
        </>
      ),
      actions: (
        <>
          <button type="button" className="btn-ghost tiny" onClick={() => void act(() => api.cancelTask(t.id))}>
            取消
          </button>
          {p.failed > 0 && (
            <button type="button" className="btn-ghost tiny" onClick={() => void act(() => api.retryTask(t.id))}>
              重跑失败项
            </button>
          )}
        </>
      ),
    }
  })

  return <ProgressPanel title="任务" items={items} />
}
