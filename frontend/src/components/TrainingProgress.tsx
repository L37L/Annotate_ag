import { useEffect, useState } from 'react'

import { api } from '../api/client'
import type { TrainingProgress as TrainingProgressState, TrainingRun } from '../api/types'
import ProgressPanel, { type ProgressItem } from './ProgressPanel'

const STATE_META: Record<TrainingRun['state'], { label: string; stateClass: string }> = {
  queued: { label: '等待中', stateClass: 'pending' },
  running: { label: '训练中', stateClass: 'running' },
  done: { label: '已完成', stateClass: 'done' },
  failed: { label: '失败', stateClass: 'failed' },
}

function classesOf(run: TrainingRun): string[] {
  const fromClasses = Array.isArray(run.classes_json) ? run.classes_json : []
  if (fromClasses.length) return fromClasses
  const fromConfig = run.config_json?.classes
  return Array.isArray(fromConfig) ? fromConfig : []
}

function progressOf(run: TrainingRun): TrainingProgressState {
  if (run.progress && typeof run.progress === 'object') return run.progress
  if (run.progress_json && typeof run.progress_json === 'object') return run.progress_json
  return {}
}

function clampPercent(v: unknown): number | null {
  if (typeof v !== 'number' || !Number.isFinite(v)) return null
  return Math.max(0, Math.min(100, Math.round(v * 10) / 10))
}

function metaText(run: TrainingRun, pct: number | null): string {
  const p = progressOf(run)
  if (run.state === 'queued') {
    const epochs = p.epochs ?? run.config_json?.epochs
    const counts = run.config_json?.selection_counts ?? run.config_json?.counts
    const train = counts?.train
    const unit = run.config_json?.media_type === 'video' ? '帧' : '张'
    const plan = epochs
      ? `计划 ${epochs} 轮${train ? ` / ${train} ${unit}` : ''}`
      : ''
    return plan ? `等待 runner 领取 · ${plan}` : '等待 runner 领取'
  }
  if (run.state === 'failed') {
    return run.error || p.message || '训练失败'
  }
  const step = p.step
  const total = p.total_steps
  if (step != null && total != null) {
    const epoch = p.epoch != null ? `第 ${p.epoch}/${p.epochs ?? '—'} 轮 · ` : ''
    return `${epoch}${step}/${total} 步（${pct ?? 0}%）`
  }
  if (p.precompute_done != null && p.precompute_total != null) {
    return `特征预计算 ${p.precompute_done}/${p.precompute_total}（${pct ?? 0}%）`
  }
  if (p.message) return `${p.message}${pct != null ? `（${pct}%）` : ''}`
  return pct != null ? `训练中（${pct}%）` : '训练中…'
}

/**
 * 模型训练进度面板：只展示排队/运行中的训练任务，
 * 与标注任务进度共用 ProgressPanel 的行结构和进度条样式。
 */
export default function TrainingProgress({
  projectId,
  intervalMs = 3000,
}: {
  projectId: string
  intervalMs?: number
}) {
  const [runs, setRuns] = useState<TrainingRun[]>([])

  useEffect(() => {
    let cancelled = false
    const load = async () => {
      try {
        const data = await api.listTrainingRuns(projectId, 8)
        if (!cancelled) setRuns(data.runs ?? [])
      } catch {
        /* 模型记忆关闭或瞬时失败不影响标注主流程 */
      }
    }
    void load()
    const timer = window.setInterval(() => void load(), intervalMs)
    const onFocus = () => void load()
    window.addEventListener('focus', onFocus)
    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener('focus', onFocus)
    }
  }, [projectId, intervalMs])

  const active = runs
    .filter((r) => r.state === 'queued' || r.state === 'running')
    .sort((a, b) => (a.state === 'running' ? 0 : 1) - (b.state === 'running' ? 0 : 1))

  if (active.length === 0) return null

  const items: ProgressItem[] = active.map((run) => {
    const classes = classesOf(run)
    const state = STATE_META[run.state] ?? STATE_META.queued
    const progress = progressOf(run)
    const pct = run.state === 'running'
      ? clampPercent(progress.percent)
      : clampPercent(progress.percent) ?? 0
    return {
      key: String(run.id),
      name: `模型训练 #${run.id}${classes.length ? `（${classes.join('、')}）` : ''}`,
      title: classes.length ? `覆盖类别：${classes.join('、')}` : `模型训练 #${run.id}`,
      stateLabel: state.label,
      stateClass: state.stateClass,
      percent: pct,
      warn: run.state === 'failed',
      meta: metaText(run, pct),
    }
  })

  return <ProgressPanel title="模型训练" items={items} />
}
