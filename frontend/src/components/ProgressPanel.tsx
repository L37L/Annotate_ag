import type { ReactNode } from 'react'

export interface ProgressItem {
  key: string
  name: string
  title?: string
  /** 展示在右上角的状态文字（等待中/进行中/训练中/失败…） */
  stateLabel: string
  /** 对应 .task-state.s-${stateClass} 的样式类 */
  stateClass: string
  /** 0~100；null 表示无法估算，用不定进度动画 */
  percent: number | null
  warn?: boolean
  meta: ReactNode
  actions?: ReactNode
}

export interface ProgressPanelProps {
  title: string
  items: ProgressItem[]
  maxRows?: number
}

/**
 * 标注任务与模型训练共用的进度面板。
 * 行结构、进度条、状态标签和操作区完全复用任务面板的样式（.task-panel / .task-row）。
 */
export default function ProgressPanel({
  title,
  items,
  maxRows = 4,
}: ProgressPanelProps) {
  if (items.length === 0) return null
  return (
    <div className="task-panel">
      <div className="panel-title">{title}</div>
      {items.slice(0, maxRows).map((item) => (
        <div key={item.key} className="task-row">
          <div className="task-head">
            <span className="task-name" title={item.title ?? item.name}>
              {item.name}
            </span>
            <span className={`task-state s-${item.stateClass}`}>
              {item.stateLabel}
            </span>
          </div>
          <div className="progress-bar">
            <div
              className={
                `progress-fill${item.warn ? ' warn' : ''}` +
                `${item.percent == null ? ' indeterminate' : ''}`
              }
              style={item.percent == null ? undefined : { width: `${item.percent}%` }}
            />
          </div>
          <div className="task-meta small muted">{item.meta}</div>
          {item.actions && <div className="task-actions">{item.actions}</div>}
        </div>
      ))}
    </div>
  )
}
