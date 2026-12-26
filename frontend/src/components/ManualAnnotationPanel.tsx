import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type { ClassLabel, Project, Task, TaskSummary } from '../api/types'
import TaskResultCard from './TaskResultCard'

/** 与 Agent 计划卡片保持一致的任务默认值。 */
const DEFAULT_NMS_IOU = 0.6
const DEFAULT_NMS_CONTAINMENT = 0.85
const DEFAULT_NMS_SEAM = 0.15
const DEFAULT_CONFIDENCE = 0.35

const VIDEO_PROPAGATION_LABEL: Record<string, string> = {
  auto: '自动（从提示帧向两边传播）',
  both: '双向传播',
  forward: '仅向后传播',
  backward: '仅向前传播',
}

interface ClassRow {
  name: string
  prompt: string
  synonyms: string
  negatives: string
  /** '' = 继承任务级默认置信度 */
  confidence: number | ''
}

function emptyClassRow(): ClassRow {
  return { name: '', prompt: '', synonyms: '', negatives: '', confidence: '' }
}

function rowsFromClasses(classes: ClassLabel[] | undefined): ClassRow[] {
  const rows = (classes ?? []).map((c): ClassRow => ({
    name: c.name ?? '',
    prompt: c.name_en || c.name || '',
    synonyms: Array.isArray(c.synonyms_json) ? c.synonyms_json.join(', ') : '',
    negatives: '',
    confidence: '',
  }))
  return rows.length > 0 ? rows : [emptyClassRow()]
}

function splitTerms(value: string): string[] {
  return value
    .split(/[,，;；]/)
    .map((s) => s.trim())
    .filter(Boolean)
}

function numInRange(v: number | '', lo: number, hi: number): boolean {
  return v === '' || (Number.isFinite(v) && v >= lo && v <= hi)
}

function fileBaseName(path: string | undefined | null): string {
  const raw = String(path || '')
  const parts = raw.split(/[\\/]/)
  return parts[parts.length - 1] || raw || '—'
}

function makeIdempotencyKey(projectId: string): string {
  return `manual-${projectId}-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

export interface ManualAnnotationPanelProps {
  projectId: string
  mediaType?: 'image' | 'video'
  /** 视频工作台当前播放的分析帧，用作提示帧默认值 */
  initialFrame?: number
  /** Agent 服务恢复后由外层传入，仅在面板顶部提示，不强制切换 */
  agentRecovered?: boolean
  onExit: () => void
  onSwitchToAgent?: () => void
  onTaskCreated?: (taskId: string) => void
  onDataChanged?: () => void
}

/**
 * 无 LLM/VLM 时的人工交互标注面板。
 *
 * 复用现有计划卡片的字段集合与 CSS 视觉语言，填写参数后直接调用
 * POST /api/projects/{id}/tasks 创建普通 SAM3 任务；不创建 Agent 会话，
 * 不依赖任何 LLM/VLM 工具。任务进度与结果卡片同样复用无 Agent 动作的表单。
 */
export default function ManualAnnotationPanel({
  projectId,
  mediaType,
  initialFrame,
  agentRecovered = false,
  onExit,
  onSwitchToAgent,
  onTaskCreated,
  onDataChanged,
}: ManualAnnotationPanelProps) {
  const nav = useNavigate()
  const [project, setProject] = useState<Project | null>(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState('')

  const [view, setView] = useState<'form' | 'task'>('form')
  const [classRows, setClassRows] = useState<ClassRow[]>([emptyClassRow()])

  // 图片任务参数
  const [confidence, setConfidence] = useState(DEFAULT_CONFIDENCE)
  const [limit, setLimit] = useState<number | ''>('')
  const [tiling, setTiling] = useState(false)
  const [precision, setPrecision] = useState<'fast' | 'standard' | 'precise'>('standard')
  const [nmsIoU, setNmsIoU] = useState(DEFAULT_NMS_IOU)
  const [nmsContainment, setNmsContainment] = useState(DEFAULT_NMS_CONTAINMENT)
  const [nmsSeam, setNmsSeam] = useState(DEFAULT_NMS_SEAM)

  // 视频任务参数
  const [videoConfidence, setVideoConfidence] = useState(DEFAULT_CONFIDENCE)
  const [promptFrame, setPromptFrame] = useState(0)
  const [minTrackFrames, setMinTrackFrames] = useState(3)
  const [direction, setDirection] = useState('auto')
  const [replaceAuto, setReplaceAuto] = useState(true)

  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState('')

  const [taskId, setTaskId] = useState<string | null>(null)
  const [taskInfo, setTaskInfo] = useState<Task | null>(null)
  const [taskSummary, setTaskSummary] = useState<TaskSummary | null>(null)
  const [taskCollapsed, setTaskCollapsed] = useState(false)
  const [taskRetrying, setTaskRetrying] = useState(false)
  const [taskError, setTaskError] = useState('')
  const [taskPollNonce, setTaskPollNonce] = useState(0)

  const idempotencyKeyRef = useRef<string | null>(null)
  const initialFrameRef = useRef(initialFrame)
  const onTaskCreatedRef = useRef(onTaskCreated)
  const onDataChangedRef = useRef(onDataChanged)

  useEffect(() => {
    initialFrameRef.current = initialFrame
  }, [initialFrame])

  useEffect(() => {
    onTaskCreatedRef.current = onTaskCreated
    onDataChangedRef.current = onDataChanged
  }, [onTaskCreated, onDataChanged])

  const isVideo = mediaType === 'video' || project?.media_type === 'video'
  const imageCount = Number(project?.coverage?.total ?? 0)
  const video = project?.video ?? null
  const frameCount = Number(video?.analysis_frame_count || 0)
  const limitNum = limit === '' ? null : Number(limit)
  const limitValid = limitNum == null || (Number.isInteger(limitNum) && limitNum >= 1)
  const plannedCount = limitNum != null && Number.isFinite(limitNum)
    ? Math.min(imageCount, Math.max(0, limitNum))
    : imageCount

  const applyProjectDefaults = useCallback((p: Project) => {
    setClassRows(rowsFromClasses(p.classes))
    setConfidence(DEFAULT_CONFIDENCE)
    setLimit('')
    setTiling(false)
    setPrecision('standard')
    setNmsIoU(DEFAULT_NMS_IOU)
    setNmsContainment(DEFAULT_NMS_CONTAINMENT)
    setNmsSeam(DEFAULT_NMS_SEAM)

    setVideoConfidence(DEFAULT_CONFIDENCE)
    const nFrames = Number(p.video?.analysis_frame_count || 0)
    const maxFrame = Math.max(0, nFrames - 1)
    const wantedFrame = Number.isFinite(Number(initialFrameRef.current))
      ? Math.trunc(Number(initialFrameRef.current))
      : 0
    setPromptFrame(Math.min(Math.max(0, wantedFrame), maxFrame))
    setMinTrackFrames(3)
    setDirection('auto')
    setReplaceAuto(true)
    setSubmitError('')
    idempotencyKeyRef.current = null
  }, [])

  const loadProject = useCallback(async (resetForm: boolean) => {
    setLoading(true)
    setLoadError('')
    try {
      const { project: p } = await api.getProject(projectId)
      setProject(p)
      if (resetForm) applyProjectDefaults(p)
    } catch (e) {
      setLoadError(errorText(e))
    } finally {
      setLoading(false)
    }
  }, [applyProjectDefaults, projectId])

  useEffect(() => {
    void loadProject(true)
  }, [loadProject])

  // ---- 任务轮询：与 AgentPanel 的任务卡保持相同的 2 秒节奏 ----
  useEffect(() => {
    if (!taskId) return
    let cancelled = false
    let timer: number | null = null
    let refreshed = false

    const tick = async () => {
      try {
        const { task } = await api.getTask(taskId)
        if (cancelled) return
        setTaskInfo(task)
        setTaskError('')
        if (['done', 'partial', 'failed', 'cancelled'].includes(task.state)) {
          try {
            const { summary } = await api.taskSummary(taskId)
            if (!cancelled) setTaskSummary(summary)
          } catch {
            /* 统计失败不影响任务状态展示 */
          }
          if (!cancelled && !refreshed) {
            refreshed = true
            onDataChangedRef.current?.()
          }
          return
        }
      } catch (e) {
        if (!cancelled) setTaskError(errorText(e))
      }
      if (!cancelled) timer = window.setTimeout(() => void tick(), 2000)
    }

    void tick()
    return () => {
      cancelled = true
      if (timer != null) window.clearTimeout(timer)
    }
  }, [taskId, taskPollNonce])

  const refreshTask = useCallback(async () => {
    if (!taskId) return
    setTaskError('')
    try {
      const { task } = await api.getTask(taskId)
      setTaskInfo(task)
      if (['done', 'partial', 'failed', 'cancelled'].includes(task.state)) {
        try {
          const { summary } = await api.taskSummary(taskId)
          setTaskSummary(summary)
        } catch {
          /* 统计失败不影响状态 */
        }
      }
    } catch (e) {
      setTaskError(errorText(e))
    }
  }, [taskId])

  const retryFailedTask = async () => {
    if (!taskInfo || taskRetrying) return
    setTaskRetrying(true)
    setTaskError('')
    try {
      await api.retryTask(taskInfo.id)
      setTaskSummary(null)
      setTaskInfo((prev) => (prev ? { ...prev, state: 'pending', error: '' } : prev))
      setTaskPollNonce((n) => n + 1)
      onDataChangedRef.current?.()
    } catch (e) {
      setTaskError(errorText(e))
    } finally {
      setTaskRetrying(false)
    }
  }

  // ---- 表单校验 ----
  const classRowsValid = classRows.length > 0 && classRows.every((r) =>
    !!r.name.trim()
    && !!r.prompt.trim()
    && numInRange(r.confidence, 0.01, 1),
  )
  const imageParamsValid = Number.isFinite(confidence)
    && confidence >= 0.01 && confidence <= 1
    && Number.isFinite(nmsIoU) && nmsIoU >= 0 && nmsIoU <= 1
    && Number.isFinite(nmsContainment) && nmsContainment >= 0 && nmsContainment <= 1
    && Number.isFinite(nmsSeam) && nmsSeam >= 0 && nmsSeam <= 1
  const imageValid = classRowsValid && imageParamsValid && limitValid && imageCount > 0

  const frameValid = Number.isInteger(promptFrame)
    && promptFrame >= 0
    && frameCount > 0
    && promptFrame < frameCount
  const trackFramesValid = Number.isInteger(minTrackFrames) && minTrackFrames >= 1
  const videoParamsValid = Number.isFinite(videoConfidence)
    && videoConfidence >= 0.01 && videoConfidence <= 1
  const videoValid = classRowsValid && videoParamsValid && frameValid
    && trackFramesValid && Boolean(video) && frameCount > 0

  // 表单指纹变化后重新生成幂等键，避免旧请求的 key 误复用到新参数上。
  const formFingerprint = useMemo(() => JSON.stringify({
    projectId, isVideo, classRows, confidence, limit, tiling, precision,
    nmsIoU, nmsContainment, nmsSeam,
    videoConfidence, promptFrame, minTrackFrames, direction, replaceAuto,
  }), [
    projectId, isVideo, classRows, confidence, limit, tiling, precision,
    nmsIoU, nmsContainment, nmsSeam,
    videoConfidence, promptFrame, minTrackFrames, direction, replaceAuto,
  ])

  useEffect(() => {
    idempotencyKeyRef.current = null
  }, [formFingerprint])

  const buildClassSpecs = () => classRows.map((row) => {
    const cls: Record<string, unknown> = {
      name: row.name.trim(),
      name_en: row.prompt.trim(),
      synonyms_en: splitTerms(row.synonyms),
      negative_en: splitTerms(row.negatives),
    }
    if (row.confidence !== '') cls.confidence = Number(row.confidence)
    return cls
  })

  const buildImageSpec = () => {
    const images: Record<string, unknown> = { source: '' }
    if (limitNum != null && Number.isFinite(limitNum) && limitNum > 0) {
      images.limit = Math.trunc(limitNum)
    }
    return {
      intent: 'annotate',
      project_id: projectId,
      images,
      classes: buildClassSpecs(),
      method: {
        type: 'text_prompt',
        prompt: classRows[0]?.prompt.trim() ?? '',
        confidence,
        nms_iou: nmsIoU,
        nms_containment: nmsContainment,
        nms_seam_containment: nmsSeam,
        tiling: { enabled: tiling },
        precision,
        smooth_level: 'medium',
        max_polygon_points: 200,
      },
      granularity: 'mask+polygon',
      verification: {
        enabled: true,
        level: 'basic',
        vlm: false,
        zero_detection_retry: true,
      },
    } as Record<string, unknown>
  }

  const buildVideoSpec = () => ({
    intent: 'annotate',
    project_id: projectId,
    video_ids: video ? [video.id] : [],
    classes: buildClassSpecs(),
    method: {
      prompt: classRows[0]?.prompt.trim() ?? '',
      prompt_frame: promptFrame,
      confidence: videoConfidence,
      min_track_frames: minTrackFrames,
      propagation_direction: direction,
      replace_auto: replaceAuto,
    },
  } as Record<string, unknown>)

  const submit = async () => {
    if (!project || submitting) return
    if (isVideo ? !videoValid : !imageValid) return
    setSubmitting(true)
    setSubmitError('')
    try {
      const spec = isVideo ? buildVideoSpec() : buildImageSpec()
      if (!idempotencyKeyRef.current) {
        idempotencyKeyRef.current = makeIdempotencyKey(projectId)
      }
      const { task } = await api.createTask(projectId, { spec }, idempotencyKeyRef.current)
      idempotencyKeyRef.current = null
      setTaskId(task.id)
      setTaskInfo(task)
      setTaskSummary(null)
      setTaskCollapsed(false)
      setTaskError('')
      setView('task')
      onTaskCreatedRef.current?.(task.id)
    } catch (e) {
      setSubmitError(errorText(e))
    } finally {
      setSubmitting(false)
    }
  }

  const updateRow = (index: number, patch: Partial<ClassRow>) => {
    setClassRows((rows) => rows.map((row, i) => (i === index ? { ...row, ...patch } : row)))
  }
  const addRow = () => setClassRows((rows) => [...rows, emptyClassRow()])
  const removeRow = (index: number) => {
    setClassRows((rows) => (rows.length > 1 ? rows.filter((_, i) => i !== index) : rows))
  }

  const resetForm = () => {
    if (!project) return
    applyProjectDefaults(project)
  }

  const taskTerminal = Boolean(taskInfo && ['done', 'partial', 'failed', 'cancelled'].includes(taskInfo.state))

  const header = (
    <div className="manual-panel-head">
      <div className="manual-panel-title">
        <strong>人工交互标注</strong>
        <span className="muted small">无需 LLM/VLM · 使用 SAM3 直接执行</span>
      </div>
      <div className="manual-panel-head-actions">
        {agentRecovered && onSwitchToAgent && (
          <button type="button" className="btn-primary tiny" onClick={onSwitchToAgent}>
            切回 Agent
          </button>
        )}
        <button type="button" className="btn-ghost tiny" onClick={onExit}>
          返回
        </button>
      </div>
    </div>
  )

  const recoveredNotice = agentRecovered ? (
    <div className="notice manual-agent-recovered small">
      Agent 模型服务已恢复，当前人工参数不会丢失；可点击「切回 Agent」回到对话。
    </div>
  ) : null

  if (view === 'task' && taskId && taskInfo) {
    return (
      <div className="agent-panel manual-panel">
        {header}
        {recoveredNotice}
        <div className="manual-panel-body">
          {taskError && <div className="err small">{taskError}</div>}
          <TaskResultCard
            mediaType={isVideo ? 'video' : 'image'}
            task={taskInfo}
            summary={taskSummary}
            busy={submitting || taskRetrying}
            collapsed={taskCollapsed}
            onToggle={() => setTaskCollapsed((v) => !v)}
            onDismiss={() => setView('form')}
            onOpenImage={(id) => nav(`/p/${projectId}/review?image=${id}`)}
            onOpenBatch={() => nav(
              isVideo ? `/p/${projectId}` : `/p/${projectId}?task=${taskInfo.id}`,
            )}
            onOpenExport={() => nav(`/p/${projectId}/export`)}
            onRefresh={() => void refreshTask()}
            onRetryTask={() => void retryFailedTask()}
            mode="manual"
          />
          <div className="plan-actions manual-panel-actions">
            <button
              type="button"
              className="btn-ghost"
              disabled={!taskTerminal || submitting}
              onClick={() => setView('form')}
            >
              调整参数再建一个任务
            </button>
            {!taskTerminal && (
              <span className="muted small">任务运行中，可在上方查看进度，也可在右侧任务面板取消。</span>
            )}
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="agent-panel manual-panel">
      {header}
      {recoveredNotice}
      {loading && !project ? (
        <div className="manual-panel-body">
          <div className="empty-hint small">正在读取项目信息…</div>
        </div>
      ) : !project ? (
        <div className="manual-panel-body">
          <div className="err small">读取项目信息失败：{loadError || '未知错误'}</div>
          <div className="plan-actions">
            <button type="button" className="btn-ghost" onClick={() => void loadProject(true)}>
              重试
            </button>
            <button type="button" className="btn-ghost" onClick={onExit}>
              返回
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="manual-panel-body">
            {loadError && <div className="warn small">刷新项目信息失败：{loadError}</div>}
            {submitError && <div className="err small">{submitError}</div>}
            {isVideo ? (
              <div className="plan-fields">
                <div className="plan-classes">
                  {classRows.map((row, index) => (
                    <div className="plan-class-row" key={index}>
                      <label>
                        类别名
                        <input
                          value={row.name}
                          onChange={(e) => updateRow(index, { name: e.target.value })}
                        />
                      </label>
                      <label>
                        英文提示词
                        <input
                          value={row.prompt}
                          onChange={(e) => updateRow(index, { prompt: e.target.value })}
                        />
                      </label>
                      <label>
                        置信度（留空继承 {videoConfidence.toFixed(2)}）
                        <input
                          type="number"
                          min={0.01}
                          max={1}
                          step={0.01}
                          value={row.confidence}
                          placeholder={videoConfidence.toFixed(2)}
                          onChange={(e) => updateRow(index, {
                            confidence: e.target.value === '' ? '' : Number(e.target.value),
                          })}
                        />
                      </label>
                      <button
                        type="button"
                        className="link-btn"
                        disabled={classRows.length <= 1}
                        onClick={() => removeRow(index)}
                      >
                        删除
                      </button>
                      <div className="plan-class-extra">
                        <label>
                          同义词（逗号分隔）
                          <input
                            value={row.synonyms}
                            placeholder="boat, vessel"
                            onChange={(e) => updateRow(index, { synonyms: e.target.value })}
                          />
                        </label>
                        <label>
                          负向词（只影响 CLIP 复核分）
                          <input
                            value={row.negatives}
                            placeholder="road, sidewalk"
                            onChange={(e) => updateRow(index, { negatives: e.target.value })}
                          />
                        </label>
                      </div>
                    </div>
                  ))}
                  <div>
                    <button type="button" className="link-btn" onClick={addRow}>
                      + 添加类别
                    </button>
                  </div>
                </div>

                <label>
                  {classRows.length > 1
                    ? '默认置信度（未单独设置的类别）'
                    : '置信度阈值'}{' '}
                  <span className="muted">{videoConfidence.toFixed(2)}</span>
                  <input
                    type="range"
                    min={0.05}
                    max={0.95}
                    step={0.01}
                    value={videoConfidence}
                    onChange={(e) => setVideoConfidence(Number(e.target.value))}
                  />
                </label>
                <label>
                  提示帧（规范分析帧下标，0–{frameCount > 0 ? frameCount - 1 : '?'}）
                  <input
                    type="number"
                    min={0}
                    max={frameCount > 0 ? frameCount - 1 : undefined}
                    step={1}
                    value={promptFrame}
                    onChange={(e) => setPromptFrame(Number(e.target.value))}
                  />
                </label>
                <label>
                  最小轨道帧数（短于该值的自动轨道会被丢弃）
                  <input
                    type="number"
                    min={1}
                    step={1}
                    value={minTrackFrames}
                    onChange={(e) => setMinTrackFrames(Number(e.target.value))}
                  />
                </label>
                <label>
                  传播方向
                  <select value={direction} onChange={(e) => setDirection(e.target.value)}>
                    {Object.entries(VIDEO_PROPAGATION_LABEL).map(([value, label]) => (
                      <option key={value} value={value}>{label}</option>
                    ))}
                  </select>
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={replaceAuto}
                    onChange={(e) => setReplaceAuto(e.target.checked)}
                  />
                  替换已有自动轨道（人工确认/修改/新增的轨道保留）
                </label>
              </div>
            ) : (
              <div className="plan-fields">
                <div className="plan-classes">
                  {classRows.map((row, index) => (
                    <div className="plan-class-row" key={index}>
                      <label>
                        类别名
                        <input
                          value={row.name}
                          onChange={(e) => updateRow(index, { name: e.target.value })}
                        />
                      </label>
                      <label>
                        英文提示词
                        <input
                          value={row.prompt}
                          onChange={(e) => updateRow(index, { prompt: e.target.value })}
                        />
                      </label>
                      <label>
                        置信度（留空继承 {confidence.toFixed(2)}）
                        <input
                          type="number"
                          min={0.01}
                          max={1}
                          step={0.01}
                          value={row.confidence}
                          placeholder={confidence.toFixed(2)}
                          onChange={(e) => updateRow(index, {
                            confidence: e.target.value === '' ? '' : Number(e.target.value),
                          })}
                        />
                      </label>
                      <button
                        type="button"
                        className="link-btn"
                        disabled={classRows.length <= 1}
                        onClick={() => removeRow(index)}
                      >
                        删除
                      </button>
                      <div className="plan-class-extra">
                        <label>
                          同义词（逗号分隔）
                          <input
                            value={row.synonyms}
                            placeholder="boat, vessel"
                            onChange={(e) => updateRow(index, { synonyms: e.target.value })}
                          />
                        </label>
                        <label>
                          负向词（只影响 CLIP 复核分）
                          <input
                            value={row.negatives}
                            placeholder="road, sidewalk"
                            onChange={(e) => updateRow(index, { negatives: e.target.value })}
                          />
                        </label>
                      </div>
                    </div>
                  ))}
                  <div>
                    <button type="button" className="link-btn" onClick={addRow}>
                      + 添加类别
                    </button>
                  </div>
                </div>

                <label>
                  {classRows.length > 1
                    ? '默认置信度（未单独设置的类别）'
                    : '置信度阈值'}{' '}
                  <span className="muted">{confidence.toFixed(2)}</span>
                  <input
                    type="range"
                    min={0.05}
                    max={0.95}
                    step={0.01}
                    value={confidence}
                    onChange={(e) => setConfidence(Number(e.target.value))}
                  />
                </label>
                <label>
                  处理张数上限 <span className="muted">（留空=全部）</span>
                  <input
                    type="number"
                    min={1}
                    value={limit}
                    placeholder={`全部 ${imageCount}`}
                    onChange={(e) => setLimit(e.target.value === '' ? '' : Number(e.target.value))}
                  />
                </label>
                <details className="plan-advanced">
                  <summary>高级 NMS（任务级默认，一般不用改）</summary>
                  <label>
                    NMS IoU
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.01}
                      value={nmsIoU}
                      onChange={(e) => setNmsIoU(Number(e.target.value))}
                    />
                  </label>
                  <label>
                    包含度抑制
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.01}
                      value={nmsContainment}
                      onChange={(e) => setNmsContainment(Number(e.target.value))}
                    />
                  </label>
                  <label>
                    跨块合并（仅分块）
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.01}
                      value={nmsSeam}
                      onChange={(e) => setNmsSeam(Number(e.target.value))}
                    />
                  </label>
                </details>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={tiling}
                    onChange={(e) => setTiling(e.target.checked)}
                  />
                  分块放大（小目标建议开）
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={precision === 'precise'}
                    onChange={(e) => setPrecision(e.target.checked ? 'precise' : 'standard')}
                  />
                  精确边缘（逐个检出裁剪放大，明显更慢）
                </label>
              </div>
            )}

            {isVideo ? (
              <div className="plan-meta">
                <div>
                  视频：<strong>{fileBaseName(video?.rel_path)}</strong>
                  {video && (
                    <> · 时长 <strong>{Number(video.duration || 0).toFixed(2)}s</strong></>
                  )}
                  {video && (
                    <> · 分析帧率 <strong>{Number(video.analysis_fps || 0).toFixed(2)}</strong> fps</>
                  )}
                </div>
                <div>
                  规范分析帧：<strong>{frameCount || '—'}</strong> 帧，提示帧{' '}
                  <strong>{promptFrame}</strong>
                </div>
                <div className="muted small">
                  人工模式不包含抽样探测/拼图预览，确认后由 SAM3 视频 worker 对全部规范分析帧做跨帧跟踪；
                  分析帧率与分辨率在导入时固定。
                </div>
                {!video && <div className="warn small">项目里还没有视频，请先导入视频。</div>}
                {video && frameCount <= 0 && (
                  <div className="warn small">视频没有可用的规范分析帧，无法创建标注任务。</div>
                )}
                {!frameValid && frameCount > 0 && (
                  <div className="warn small">
                    提示帧必须是 0 到 {Math.max(0, frameCount - 1)} 之间的整数。
                  </div>
                )}
                {!trackFramesValid && (
                  <div className="warn small">最小轨道帧数必须是大于等于 1 的整数。</div>
                )}
                {!classRowsValid && (
                  <div className="warn small">每个类别都需要填写类别名和英文提示词，置信度需在 0.01–1。</div>
                )}
              </div>
            ) : (
              <div className="plan-meta">
                <div>
                  项目：<strong>{project.name}</strong> · 已索引图片{' '}
                  <strong>{imageCount}</strong> 张
                </div>
                <div>
                  将处理 <strong>{plannedCount}</strong> 张
                  {limitNum != null && Number.isFinite(limitNum) && limitNum > imageCount && (
                    <span className="muted small">（上限超过项目图片数，按全部处理）</span>
                  )}
                </div>
                <div className="muted small">
                  人工模式不做抽样探测，使用当前参数直接标注；建议先用处理张数上限小批量试跑，
                  确认效果后再处理全部图片。修改类别名/新增类别会按类别名归并到项目类别。
                </div>
                {imageCount <= 0 && (
                  <div className="warn small">项目里还没有图片，请先添加图片后再创建任务。</div>
                )}
                {!limitValid && (
                  <div className="warn small">处理张数上限必须是大于 0 的整数，或留空表示全部。</div>
                )}
                {!classRowsValid && (
                  <div className="warn small">每个类别都需要填写类别名和英文提示词，置信度需在 0.01–1。</div>
                )}
                {!imageParamsValid && (
                  <div className="warn small">任务级参数超出范围：置信度需在 0.01–1，NMS 阈值需在 0–1。</div>
                )}
              </div>
            )}
          </div>

          <div className="manual-panel-footer">
            <div className="plan-actions">
              <button
                type="button"
                className="btn-primary"
                disabled={submitting || (isVideo ? !videoValid : !imageValid)}
                onClick={() => void submit()}
              >
                {submitting ? '正在创建任务…' : isVideo ? '开始视频标注' : '开始标注'}
              </button>
              <button
                type="button"
                className="btn-ghost"
                disabled={submitting}
                onClick={resetForm}
              >
                重置参数
              </button>
              <button
                type="button"
                className="btn-ghost"
                disabled={loading || submitting}
                onClick={() => void loadProject(false)}
              >
                刷新项目信息
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
