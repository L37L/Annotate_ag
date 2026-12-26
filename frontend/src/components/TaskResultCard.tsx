import { useEffect, useState } from 'react'

import { api } from '../api/client'
import type {
  Task,
  TaskResultStats,
  TaskSummary,
  TaskVideoResultStats,
} from '../api/types'

const TASK_STATE_TEXT: Record<Task['state'], string> = {
  pending: '等待中',
  running: '进行中',
  done: '已完成',
  partial: '部分失败',
  failed: '失败',
  cancelled: '已取消',
}

function CollapseButton({
  collapsed,
  onToggle,
}: {
  collapsed: boolean
  onToggle: () => void
}) {
  return (
    <button type="button" className="card-toggle" onClick={onToggle}>
      {collapsed ? '展开' : '收起'}
    </button>
  )
}

/**
 * 任务结果卡片（小批量 / 全量共用）。
 *
 * 任务跑完后除了「完成了」，用户最需要的是：检出情况、可疑图片在哪、
 * 以及接下来能做什么。这里把三者放在一起，按钮直接给 Agent 发预设消息，
 * 不需要用户再想怎么措辞。标题按任务类型显示，避免全量任务被叫成「小批量」。
 */
export default function TaskResultCard({
  mediaType,
  task,
  summary,
  busy,
  collapsed,
  onToggle,
  onDismiss,
  onOpenImage,
  onOpenBatch,
  onOpenExport,
  onOpenReview,
  onSatisfied,
  onRetryKeep,
  onRetryDiscard,
  onFeedback,
  onRefresh,
  onAnalyzeFailure,
  onRetryTask,
  mode = 'agent',
}: {
  mediaType?: 'image' | 'video'
  task: Task
  summary: TaskSummary | null
  busy: boolean
  collapsed: boolean
  onToggle: () => void
  onDismiss: () => void
  onOpenImage: (imageId: number) => void
  onOpenBatch: () => void
  onOpenExport: () => void
  onOpenReview?: (comparisonId?: string) => void
  /** 以下 Agent 专属动作在人工模式下不传/不显示 */
  onSatisfied?: (isBatch: boolean) => void
  onRetryKeep?: () => void
  onRetryDiscard?: () => void
  onFeedback?: () => void
  onRefresh: () => void
  onAnalyzeFailure?: () => void
  onRetryTask?: () => void
  /** agent=Agent 对话任务（默认）；manual=无 LLM 时人工参数页创建的任务 */
  mode?: 'agent' | 'manual'
}) {
  const manual = mode === 'manual'
  const [retryAsk, setRetryAsk] = useState(false)
  const progress = task.progress ?? {
    total: task.total,
    done: task.done,
    failed: task.failed,
    running: 0,
  }
  const finished = progress.done + progress.failed
  const pct = progress.total ? Math.round((finished / progress.total) * 100) : 0
  const terminal = ['done', 'partial', 'failed', 'cancelled'].includes(task.state)
  const results = summary?.results
  const failedAll = task.state === 'failed'
    || Boolean(summary?.all_failed)
    || (
      task.state === 'partial'
      && progress.total > 0
      && progress.done === 0
      && progress.failed > 0
    )
  const cancelled = task.state === 'cancelled'
  const partialFailed = task.state === 'partial' && !failedAll && progress.failed > 0
  const failureReasons = summary?.failure_reasons ?? {}
  const fallbackJobErrors: NonNullable<TaskSummary['job_errors']> = (task.jobs ?? [])
    .filter((j) => j.state === 'failed' && j.error)
    .map((j) => ({
      job_id: j.id,
      video_id: j.video_id,
      stage: j.stage,
      error: String(j.error),
    }))
  const jobErrors: NonNullable<TaskSummary['job_errors']> = summary?.job_errors?.length
    ? summary.job_errors
    : fallbackJobErrors
  const failureMessage = summary?.error || task.error || ''
  const comparison = summary?.comparison
  const isComparison = Boolean(
    comparison || task.comparison_id || task.name.startsWith('对比：'),
  )
  const isVideo = Boolean(
    mediaType === 'video' ||
      summary?.task_kind === 'video' ||
      summary?.media_type === 'video' ||
      task.media_type === 'video',
  )
  const videoResults: TaskVideoResultStats | null =
    results && 'task_kind' in results && results.task_kind === 'video'
      ? results
      : null
  const imageResults: TaskResultStats | null =
    results && !videoResults ? (results as TaskResultStats) : null

  // 任务类型：完成时以 summary 为准（后端按「实际张数 < 项目总图数」判断）；
  // 运行中优先看后端生成的任务名（新建任务会写「全量/小批量」），
  // 老任务再退回到 spec 里有没有写 limit。不要再把全量任务叫「小批量」。
  const spec = task.spec_json as { images?: { limit?: number | null } } | undefined
  const nameSaysBatch = task.name.includes('小批量')
  const nameSaysFull = task.name.includes('全量')
  const isBatch = summary
    ? summary.task_kind === 'batch'
    : nameSaysBatch
      ? true
      : nameSaysFull
        ? false
        : Boolean(spec?.images?.limit)

  // 收起卡片 / 换任务时，把「换方案」的二选一子框也收掉
  useEffect(() => {
    setRetryAsk(false)
  }, [task.id, collapsed])

  return (
    <div className="task-result-card">
      <div className="pending-head">
        <span>
          {isComparison ? '对比任务' : isVideo ? '视频标注任务' : isBatch ? '小批量任务' : '标注任务'}：
          {TASK_STATE_TEXT[task.state]}
          <span className="muted small">
            {' '}
            · {finished}/{progress.total}（{pct}%）
          </span>
        </span>
        <span className="card-head-actions">
          <CollapseButton collapsed={collapsed} onToggle={onToggle} />
          <button
            type="button"
            className="card-toggle"
            title={manual ? '关闭结果卡片，返回人工参数表单' : '关闭结果卡片；需要时可在 Agent 面板重新打开'}
            onClick={onDismiss}
          >
            关闭
          </button>
        </span>
      </div>

      {!collapsed && (
        <>
      {!terminal && (
        <div className="progress-bar">
          <div className="progress-fill" style={{ width: `${pct}%` }} />
        </div>
      )}

      {terminal && (failedAll || cancelled) ? (
        <div className="task-failure-box">
          <div className="err small">
            {cancelled
              ? '任务已取消，未产生完整结果。'
              : '任务失败：没有任何作业成功完成，当前没有可用的新标注结果。'}
          </div>
          {failureMessage && (
            <div className="muted small">任务错误：{failureMessage}</div>
          )}
          {Object.keys(failureReasons).length > 0 && (
            <div className="small task-failure-reasons">
              <div className="muted small">失败原因统计：</div>
              <ul>
                {Object.entries(failureReasons).map(([reason, n]) => (
                  <li key={reason}>
                    <span className="err-inline">{reason}</span>
                    {n > 1 ? ` × ${n}` : ''}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {jobErrors.length > 0 && (
            <div className="small task-failure-reasons">
              <div className="muted small">失败作业样例：</div>
              <ul>
                {jobErrors.slice(0, 3).map((je, i) => (
                  <li key={`${je.job_id ?? 'job'}-${i}`}>
                    {je.video_id
                      ? `视频 #${je.video_id}`
                      : je.image_id
                        ? `图片 #${je.image_id}`
                        : `作业 #${je.job_id ?? i + 1}`}
                    {je.stage ? ` · ${je.stage}` : ''}：{je.error}
                  </li>
                ))}
              </ul>
            </div>
          )}
          <p className="muted small">
            {manual
              ? '请检查图片/视频、显存、worker 日志与任务参数后重试失败任务；也可以返回参数表单调整参数后重新创建任务。'
              : '可让 Agent 结合上述错误信息分析最可能的根因并给出排查/重试建议；或检查视频/图片、显存、worker 日志与导入参数后重试失败任务。'}
          </p>
          <div className="result-actions">
            {!manual && onAnalyzeFailure && (
              <button
                type="button"
                className="btn-primary"
                disabled={busy}
                onClick={onAnalyzeFailure}
              >
                让 Agent 分析失败原因
              </button>
            )}
            {!cancelled && onRetryTask && (
              <button
                type="button"
                className={manual ? 'btn-primary' : 'btn-ghost'}
                disabled={busy}
                onClick={onRetryTask}
              >
                重试失败任务
              </button>
            )}
            <button type="button" className="btn-ghost" disabled={busy} onClick={onRefresh}>
              刷新
            </button>
          </div>
        </div>
      ) : terminal && !results ? (
        <div className="muted small">
          任务已结束，正在读取结果统计…
          <button type="button" className="btn-ghost tiny" onClick={onRefresh}>
            刷新
          </button>
        </div>
      ) : terminal && results ? (
        <>
          {partialFailed && (
            <div className="warn-box small task-partial-warning">
              <div>
                <strong>部分失败：</strong>
                {progress.failed}/{progress.total} 个作业失败，以下结果仅来自成功作业。
              </div>
              {Object.keys(failureReasons).length > 0 && (
                <div>
                  失败原因：
                  {Object.entries(failureReasons)
                    .map(([reason, n]) => `${reason}${n > 1 ? ` × ${n}` : ''}`)
                    .join('；')}
                </div>
              )}
              {(summary?.error || task.error) && (
                <div>错误摘要：{summary?.error || task.error}</div>
              )}
              <div>
                {manual
                  ? '请检查失败原因并重试失败作业后再导出完整结果。'
                  : '可让 Agent 分析失败原因，或先重试失败作业后再导出完整结果。'}
              </div>
            </div>
          )}
          {isComparison && comparison ? (
            <>
              <div className="task-result-stats">
                <span>新增 <strong>{comparison.stats.by_type.added ?? 0}</strong></span>
                <span>缺失 <strong>{comparison.stats.by_type.missing ?? 0}</strong></span>
                <span>修改 <strong>{comparison.stats.by_type.modified ?? 0}</strong></span>
                <span>
                  类别变化 <strong>{comparison.stats.by_type.class_changed ?? 0}</strong>
                </span>
                <span>待处理 <strong>{comparison.pending}</strong></span>
                {progress.failed > 0 && (
                  <span className="err-inline">失败 {progress.failed}</span>
                )}
              </div>
              <div className="muted small">
                推理结果只写候选，没有覆盖原标注。请到「复核队列」逐实例选择
                采用新 / 保留原 / 两者都留。
              </div>
            </>
          ) : isVideo && videoResults ? (
            <>
              <div className="task-result-stats">
                <span>
                  视频 <strong>{videoResults.videos}</strong>
                </span>
                <span>
                  轨道 <strong>{videoResults.tracks}</strong>
                </span>
                <span>
                  帧级标注 <strong>{videoResults.frames}</strong>
                </span>
                <span>
                  已确认 <strong>{videoResults.verified_tracks}</strong>
                </span>
                <span>
                  待复核 <strong>{videoResults.review_pending}</strong>
                </span>
                {progress.failed > 0 && (
                  <span className="err-inline">失败 {progress.failed}</span>
                )}
              </div>
              {videoResults.sample.length > 0 && (
                <div className="video-task-sample">
                  <div className="muted small">轨道样例（可到工作台左侧轨道面板复核/清理）</div>
                  <ul className="small">
                    {videoResults.sample.map((t) => (
                      <li key={t.track_id}>
                        #{t.track_id} · {t.class_name} · {t.source} · 帧{' '}
                        {t.start_frame}–{t.end_frame}（{t.frame_count} 帧）· 分数{' '}
                        {Number(t.score ?? 0).toFixed(3)}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </>
          ) : imageResults ? (
            <>
              <div className="task-result-stats">
                <span>
                  检出 <strong>{imageResults.detections}</strong>
                </span>
                <span>
                  有检出 <strong>{imageResults.images_with_detections}</strong> 张
                </span>
                <span>
                  零检出 <strong>{imageResults.images_empty}</strong> 张
                </span>
                <span>
                  待复核 <strong>{imageResults.review_pending}</strong>
                </span>
                {progress.failed > 0 && (
                  <span className="err-inline">失败 {progress.failed}</span>
                )}
              </div>

              {imageResults.sample.length > 0 && (
                <div className="result-thumbs">
                  {imageResults.sample.map((s) => (
                    <button
                      type="button"
                      key={s.image_id}
                      title={`${s.rel_path} · ${s.written} 个检出`}
                      onClick={() => onOpenImage(s.image_id)}
                    >
                      <img src={api.thumbnailUrl(s.image_id)} alt={s.rel_path} loading="lazy" />
                      <span>{s.written}</span>
                    </button>
                  ))}
                </div>
              )}
            </>
          ) : (
            <div className="muted small">任务已结束，但结果统计不可用（可能任务未产生轨道）。</div>
          )}

          <div className="result-actions">
            {isComparison ? (
              <button
                type="button"
                className="btn-primary"
                disabled={busy}
                onClick={() => onOpenReview?.(comparison?.id)}
              >
                去复核队列处理差异
              </button>
            ) : isBatch && !manual && onSatisfied ? (
              <button
                type="button"
                className="btn-primary"
                disabled={busy}
                onClick={() => onSatisfied(true)}
              >
                满意，继续全量
              </button>
            ) : (
              <button type="button" className="btn-primary" disabled={busy} onClick={onOpenExport}>
                {partialFailed ? '导出已成功的结果' : manual && isBatch ? '导出当前结果' : '去导出数据集'}
              </button>
            )}
            {partialFailed && !manual && onAnalyzeFailure && (
              <button
                type="button"
                className="btn-ghost"
                disabled={busy}
                onClick={onAnalyzeFailure}
              >
                让 Agent 分析失败原因
              </button>
            )}
            {partialFailed && onRetryTask && (
              <button
                type="button"
                className="btn-ghost"
                disabled={busy}
                onClick={onRetryTask}
              >
                重试失败任务
              </button>
            )}
            {!isComparison && !isVideo && (
              <>
                {!manual && (
                  <>
                    <button
                      type="button"
                      className="btn-ghost"
                      disabled={busy}
                      onClick={() => setRetryAsk(true)}
                    >
                      换个方案重试
                    </button>
                    <button type="button" className="btn-ghost" disabled={busy} onClick={() => onFeedback?.()}>
                      手动改完了，请对比
                    </button>
                  </>
                )}
                <button type="button" className="btn-ghost" disabled={busy} onClick={onOpenBatch}>
                  {isBatch ? '在左侧查看本批图片' : '在左侧查看本任务图片'}
                </button>
              </>
            )}
            {!isComparison && isVideo && (
              <>
                <button type="button" className="btn-ghost" disabled={busy} onClick={onOpenBatch}>
                  在工作台查看轨道
                </button>
                {!manual && (
                  <button type="button" className="btn-ghost" disabled={busy} onClick={() => onFeedback?.()}>
                    让 Agent 检查/清理轨道
                  </button>
                )}
              </>
            )}
          </div>
          {/* 复核队列是最后检查手段，不在小批量结果卡片里引导；
              用户需要时从顶栏进入。 */}

          {!manual && retryAsk && !isVideo && (
            <div className="retry-choice">
              <div className="small">
                换方案前，这批自动标注要保留吗？人工修改过的标注不会被丢弃。
              </div>
              <div className="retry-choice-actions">
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={busy}
                  onClick={() => {
                    setRetryAsk(false)
                    onRetryKeep?.()
                  }}
                >
                  保留本批标注
                </button>
                <button
                  type="button"
                  className="btn-ghost danger"
                  disabled={busy}
                  onClick={() => {
                    setRetryAsk(false)
                    onRetryDiscard?.()
                  }}
                >
                  丢弃本批自动标注
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={busy}
                  onClick={() => setRetryAsk(false)}
                >
                  取消
                </button>
              </div>
            </div>
          )}

          {results && Object.keys(results.source_counts).length > 0 && (
            <div className="muted small">
              当前标注来源：
              {Object.entries(results.source_counts)
                .map(([source, n]) => `${source} ${n}`)
                .join(' · ')}
            </div>
          )}
        </>
      ) : null}
        </>
      )}
    </div>
  )
}
