import { memo } from 'react'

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

const STAGE_LABEL: Record<string, string> = {
  prepare: '准备',
  detect: '检测',
  track: '跟踪',
  done: '完成',
  export: '导出',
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
 * 图片任务与视频任务共用 ProgressPanel 的行结构与样式；
 * 视频任务只有一个视频时优先显示运行中 job 的阶段/真实进度。
 */
function TaskProgress({ tasks, onChanged }: TaskProgressProps) {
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
    const active = t.state === 'running' || t.state === 'pending'
    const isVideo = t.media_type === 'video' || (p.videos?.length ?? 0) > 0
    const job = p.videos?.[0]
    const failedJobs = (t.jobs ?? []).filter((j) => j.error)
    const jobProgress = job ? Math.max(0, Math.min(1, Number(job.progress || 0))) : 0
    // 视频任务只有一个视频时不再显示 "0/1"：用运行中 job 的真实进度/阶段；
    // 兼容多视频的旧数据仍按视频数量计算整体百分比。
    const computedPct = p.total
      ? Math.round(((finished + (isVideo ? jobProgress : 0)) / p.total) * 100)
      : 0
    const pct = isVideo
      ? Math.max(Math.round(Number(p.percent ?? computedPct)), computedPct)
      : computedPct
    const stage = STAGE_LABEL[job?.stage || ''] || job?.stage || ''
    const indeterminate = isVideo && active && pct === 0
    let videoMeta = `${STATE_LABEL[t.state]} · ${pct}%`
    if (job) {
      if (job.state === 'failed') videoMeta = `处理失败${stage ? ` · ${stage}` : ''}`
      else if (job.state === 'done') videoMeta = '已完成'
      else if (job.state === 'queued' || job.state === 'pending') {
        videoMeta = `等待执行${stage ? ` · ${stage}` : ''}`
      } else {
        videoMeta = `${stage || '处理中'} · ${pct}%`
      }
    }
    return {
      key: t.id,
      name: t.name || t.id,
      title: t.name,
      stateLabel: STATE_LABEL[t.state],
      stateClass: t.state,
      percent: indeterminate ? null : pct,
      warn: t.state === 'partial' || t.state === 'failed',
      meta: (
        <>
          {isVideo ? videoMeta : `${finished}/${p.total}（${pct}%）`}
          {!isVideo && job?.stage && <span> · 阶段 {job.stage}</span>}
          {p.failed > 0 && <span className="err-inline"> · 失败 {p.failed}</span>}
          {failedJobs.length > 0 && (
            <span
              className="err-inline ellipsis"
              title={failedJobs[0].error}
            >
              {' · '}
              {failedJobs[0].video_rel_path || `视频 #${failedJobs[0].video_id}`}：
              {failedJobs[0].error}
            </span>
          )}
        </>
      ),
      actions: (
        <>
          <button
            type="button"
            className="btn-ghost tiny"
            onClick={() => void act(() => api.cancelTask(t.id))}
          >
            取消
          </button>
          {p.failed > 0 && (
            <button
              type="button"
              className="btn-ghost tiny"
              onClick={() => void act(() => api.retryTask(t.id))}
            >
              {isVideo ? '重跑失败视频' : '重跑失败项'}
            </button>
          )}
        </>
      ),
    }
  })

  return <ProgressPanel title="任务" items={items} />
}

export default memo(TaskProgress)
