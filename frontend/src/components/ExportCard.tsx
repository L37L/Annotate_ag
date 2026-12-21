import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { api, errorText } from '../api/client'
import type {
  AgentPending,
  ExportPreview,
  ExportSpecPayload,
  VideoExportPreview,
  VideoExportSpecPayload,
} from '../api/types'

type ExportClassRow = { id: number; name: string; name_en?: string }
import {
  DEFAULT_EXPORT_SPEC,
  EXPORT_FORMAT_LABEL,
  EXPORT_FORMATS,
} from '../utils/exportSpec'
import { DEFAULT_VIDEO_EXPORT_SPEC } from './VideoExportPanel'

export interface ExportCardProps {
  projectId: string
  pending: AgentPending
  busy: boolean
  collapsed: boolean
  onToggle: () => void
  mediaType?: 'image' | 'video'
  onConfirm: (body: {
    approved?: boolean
    spec?: Record<string, unknown>
    answer?: string
  }) => void
}

function normalizeSpec(raw: unknown): ExportSpecPayload {
  const base: ExportSpecPayload = {
    ...DEFAULT_EXPORT_SPEC,
    ratios: [...DEFAULT_EXPORT_SPEC.ratios] as [number, number, number],
  }
  if (!raw || typeof raw !== 'object') return base
  const r = raw as Record<string, unknown>
  const ratioRaw = Array.isArray(r.ratios) ? r.ratios : []
  const ratios: [number, number, number] = [0, 1, 2].map((i) => {
    const n = Number(ratioRaw[i])
    return Number.isFinite(n) ? n : base.ratios[i]
  }) as [number, number, number]
  const format =
    typeof r.format === 'string' && r.format in EXPORT_FORMAT_LABEL
      ? r.format
      : base.format
  const imageMode =
    r.image_mode === 'copy' || r.image_mode === 'none' || r.image_mode === 'symlink'
      ? r.image_mode
      : base.image_mode
  const seed = Number(r.seed)
  return {
    format,
    split_mode: r.split_mode === 'ratios' ? 'ratios' : 'none',
    ratios,
    seed: Number.isFinite(seed) ? seed : base.seed,
    stratified: typeof r.stratified === 'boolean' ? r.stratified : base.stratified,
    image_mode: imageMode,
    only_verified:
      typeof r.only_verified === 'boolean' ? r.only_verified : base.only_verified,
    include_empty:
      typeof r.include_empty === 'boolean' ? r.include_empty : base.include_empty,
  }
}

function initialClassNames(pending: AgentPending): Record<string, string> {
  const out: Record<string, string> = {}
  const spec = pending.spec as { class_names?: unknown } | undefined
  const raw = spec?.class_names
  if (raw && typeof raw === 'object') {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (v != null) out[String(k)] = String(v)
    }
  }
  for (const c of pending.class_labels ?? pending.export_preview?.classes ?? []) {
    if (out[String(c.id)] == null) out[String(c.id)] = c.name
  }
  return out
}

/**
 * Agent 导出确认卡片。
 *
 * 与导出页复用同一套 ExportSpec 和 `/export/preview`：卡片上可编辑参数，
 * 变化后防抖刷新预览；只有点击「确认并导出」才会由 AgentLoop 执行写盘。
 */
function ImageExportCard({
  projectId,
  pending,
  busy,
  collapsed,
  onToggle,
  onConfirm,
}: ExportCardProps) {
  const initialSpec = useRef<ExportSpecPayload>(
    normalizeSpec((pending.spec as { export?: unknown } | undefined)?.export),
  )
  const [spec, setSpec] = useState<ExportSpecPayload>(initialSpec.current)
  const [outName, setOutName] = useState(() => {
    const s = pending.spec as { output_name?: unknown } | undefined
    return String(
      s?.output_name ??
        pending.output_name ??
        pending.export_preview?.output_name ??
        '',
    )
  })
  const [classNames, setClassNames] = useState<Record<string, string>>(() =>
    initialClassNames(pending),
  )
  const [classes] = useState<ExportClassRow[]>(
    () => pending.class_labels ?? pending.export_preview?.classes ?? [],
  )
  const [preview, setPreview] = useState<ExportPreview | null>(
    (pending.export_preview as ExportPreview | null | undefined) ?? null,
  )
  const [previewError, setPreviewError] = useState('')
  const [previewLoading, setPreviewLoading] = useState(false)
  const [showOther, setShowOther] = useState(false)
  const [other, setOther] = useState('')
  const seqRef = useRef(0)

  const classNamesPayload = useMemo(() => {
    const out: Record<number, string> = {}
    for (const [rawId, name] of Object.entries(classNames)) {
      const id = Number(rawId)
      if (Number.isFinite(id)) out[id] = name
    }
    return out
  }, [classNames])

  // 选项变化后防抖调用现有预览接口；序号保证旧响应不会覆盖新选项的结果。
  useEffect(() => {
    const seq = ++seqRef.current
    setPreviewLoading(true)
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const p = await api.previewExport(projectId, {
            export: spec,
            output_name: outName,
            class_names: classNamesPayload,
          })
          if (seq !== seqRef.current) return
          setPreview(p)
          setPreviewError('')
        } catch (e) {
          if (seq !== seqRef.current) return
          setPreviewError(errorText(e))
        } finally {
          if (seq === seqRef.current) setPreviewLoading(false)
        }
      })()
    }, 250)
    return () => window.clearTimeout(timer)
  }, [projectId, spec, outName, classNamesPayload])

  useEffect(() => () => {
    seqRef.current += 1
  }, [])

  const set = <K extends keyof ExportSpecPayload>(k: K, v: ExportSpecPayload[K]) =>
    setSpec((s) => ({ ...s, [k]: v }))

  const buildSpec = useCallback(
    () => ({
      export: spec,
      output_name: outName,
      class_names: classNames,
    }),
    [spec, outName, classNames],
  )

  const splitEntries = preview ? Object.entries(preview.split_counts) : []
  const imageCount = preview?.counts.images ?? 0
  const annotationCount = preview?.counts.annotations ?? 0
  const canConfirm =
    !busy &&
    !previewLoading &&
    !previewError &&
    Boolean(preview) &&
    imageCount > 0

  return (
    <div className="pending-card export-card">
      <div className="pending-head">
        <span>
          导出计划
          {preview && (
            <span className="muted small">
              {' '}
              · {imageCount} 张图 / {annotationCount} 条标注 · 可修改并实时预览
            </span>
          )}
        </span>
        <div className="card-head-actions">
          <button type="button" className="card-toggle" onClick={onToggle}>
            {collapsed ? '展开' : '收起'}
          </button>
        </div>
      </div>

      {!collapsed && (
        <>
          {classes.length > 0 && (
            <details className="export-card-section" open>
              <summary>标签名称（只影响本次导出标签名）</summary>
              <div className="export-class-names">
                {classes.map((c) => (
                  <label key={c.id} className="export-class-name-row">
                    <span
                      className="muted small ellipsis"
                      title={`项目标签：${c.name}${c.name_en ? `（${c.name_en}）` : ''}`}
                    >
                      项目标签：{c.name}
                      {c.name_en ? `（${c.name_en}）` : ''}
                    </span>
                    <input
                      value={classNames[String(c.id)] ?? c.name}
                      aria-label={`导出标签名 ${c.name}`}
                      placeholder={c.name}
                      disabled={busy}
                      onChange={(e) =>
                        setClassNames((prev) => ({
                          ...prev,
                          [String(c.id)]: e.target.value,
                        }))
                      }
                    />
                  </label>
                ))}
              </div>
            </details>
          )}

          <div className="export-card-grid">
            <label className="export-card-field">
              <span>导出格式 / 方法</span>
              <select
                value={spec.format}
                disabled={busy}
                onChange={(e) => set('format', e.target.value)}
              >
                {EXPORT_FORMATS.map((f) => (
                  <option key={f} value={f}>
                    {EXPORT_FORMAT_LABEL[f]}
                  </option>
                ))}
              </select>
            </label>

            <label className="export-card-field">
              <span>划分方式</span>
              <select
                value={spec.split_mode === 'ratios' ? 'ratios' : 'none'}
                disabled={busy}
                onChange={(e) =>
                  set('split_mode', e.target.value === 'ratios' ? 'ratios' : 'none')
                }
              >
                <option value="none">单文件夹（不划分）</option>
                <option value="ratios">按比例划分 train / val / test</option>
              </select>
            </label>

            {spec.split_mode === 'ratios' && (
              <>
                <div className="export-card-field">
                  <span>train / val / test 比例</span>
                  <div className="export-card-ratios">
                    {(['train', 'val', 'test'] as const).map((label, i) => (
                      <label key={label}>
                        <span className="muted small">{label}</span>
                        <input
                          type="number"
                          step={0.05}
                          min={0}
                          max={1}
                          value={spec.ratios[i]}
                          disabled={busy}
                          onChange={(e) => {
                            const next = [...spec.ratios] as [
                              number,
                              number,
                              number,
                            ]
                            next[i] = Number(e.target.value)
                            set('ratios', next)
                          }}
                        />
                      </label>
                    ))}
                  </div>
                </div>
                <div className="export-card-field export-card-inline">
                  <label>
                    <span className="muted small">随机种子</span>
                    <input
                      type="number"
                      value={spec.seed}
                      disabled={busy}
                      onChange={(e) => set('seed', Number(e.target.value))}
                    />
                  </label>
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={spec.stratified}
                      disabled={busy}
                      onChange={(e) => set('stratified', e.target.checked)}
                    />
                    按类别分层
                  </label>
                </div>
              </>
            )}

            <label className="export-card-field">
              <span>图片写入方式</span>
              <select
                value={spec.image_mode}
                disabled={busy}
                onChange={(e) =>
                  set(
                    'image_mode',
                    e.target.value === 'copy'
                      ? 'copy'
                      : e.target.value === 'none'
                        ? 'none'
                        : 'symlink',
                  )
                }
              >
                <option value="symlink">软链接（省空间）</option>
                <option value="copy">复制</option>
                <option value="none">只出标签</option>
              </select>
            </label>

            <div className="export-card-field export-card-checks">
              <label className="check">
                <input
                  type="checkbox"
                  checked={spec.only_verified}
                  disabled={busy}
                  onChange={(e) => set('only_verified', e.target.checked)}
                />
                只导出人工确认过的标注
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  checked={spec.include_empty}
                  disabled={busy}
                  onChange={(e) => set('include_empty', e.target.checked)}
                />
                包含无标注的图片
              </label>
            </div>

            <label className="export-card-field">
              <span>导出位置（data/exports 下的目录名）</span>
              <input
                value={outName}
                placeholder="留空使用「项目名_格式」"
                disabled={busy}
                onChange={(e) => setOutName(e.target.value)}
              />
            </label>
          </div>

          <div className="export-card-preview">
            {previewError && <div className="err small">{previewError}</div>}
            {!preview ? (
              <div className="muted small">正在计算预览…</div>
            ) : (
              <>
                <div className="preview-counts export-card-counts">
                  <div>
                    <strong>{imageCount}</strong>
                    <span className="muted small">张图片</span>
                  </div>
                  <div>
                    <strong>{annotationCount}</strong>
                    <span className="muted small">条标注</span>
                  </div>
                </div>

                {splitEntries.length > 1 && (
                  <div className="split-table">
                    <div className="split-head">
                      <span>split</span>
                      <span>图片数</span>
                      <span>标注数</span>
                    </div>
                    {splitEntries.map(([s, n]) => {
                      const anns = Object.values(
                        preview.class_distribution[s] ?? {},
                      ).reduce((a, b) => a + b, 0)
                      return (
                        <div key={s} className="split-row">
                          <span>{s}</span>
                          <span>{n}</span>
                          <span className={anns === 0 ? 'err-inline' : ''}>
                            {anns}
                          </span>
                        </div>
                      )
                    })}
                  </div>
                )}

                {preview.warnings.length > 0 && (
                  <div className="warn-box">
                    {preview.warnings.map((w, i) => (
                      <div key={i}>⚠️ {w}</div>
                    ))}
                  </div>
                )}

                {imageCount <= 0 && (
                  <div className="warn small">
                    当前选项下没有可导出的图片，请调整选项后再确认。
                  </div>
                )}

                {preview.out_dir && (
                  <div className="muted small export-card-outdir">
                    输出目录：<code>{preview.out_dir}</code>
                  </div>
                )}

                <details className="tree-box">
                  <summary>产物结构</summary>
                  <pre>{preview.tree.join('\n')}</pre>
                </details>

                {previewLoading && (
                  <div className="muted small">正在更新预览…</div>
                )}
              </>
            )}
          </div>

          <div className="option-row">
            <button
              type="button"
              className="btn-primary"
              disabled={!canConfirm}
              onClick={() => onConfirm({ approved: true, spec: buildSpec() })}
            >
              {busy ? '导出中…' : previewLoading ? '预览更新中…' : '确认并导出'}
            </button>
            <button
              type="button"
              className="btn-ghost"
              disabled={busy}
              onClick={() => onConfirm({ approved: false })}
            >
              取消
            </button>
            <button
              type="button"
              className="btn-ghost option-other"
              disabled={busy}
              onClick={() => setShowOther((v) => !v)}
            >
              {showOther ? '收起其他意见' : '其他（自己填写）'}
            </button>
          </div>

          {showOther && (
            <div className="free-answer">
              <textarea
                rows={2}
                value={other}
                disabled={busy}
                placeholder="不导出，先告诉 Agent 要改什么…"
                onChange={(e) => setOther(e.target.value)}
              />
              <button
                type="button"
                disabled={busy || !other.trim()}
                onClick={() => {
                  const text = other.trim()
                  if (!text) return
                  setOther('')
                  setShowOther(false)
                  onConfirm({
                    approved: false,
                    spec: buildSpec(),
                    answer: text,
                  })
                }}
              >
                提交意见
              </button>
            </div>
          )}

          <p className="muted small export-card-note">
            确认前不会写入任何文件；确认后会清空并重写同名输出目录。
          </p>
        </>
      )}
    </div>
  )
}

function normalizeVideoSpec(raw: unknown): VideoExportSpecPayload {
  const base: VideoExportSpecPayload = { ...DEFAULT_VIDEO_EXPORT_SPEC }
  if (!raw || typeof raw !== 'object') return base
  const r = raw as Record<string, unknown>
  const kind =
    r.kind === 'coco-video' || r.kind === 'frame-dataset' || r.kind === 'overlay-mp4'
      ? r.kind
      : base.kind
  const format =
    typeof r.format === 'string' && r.format in EXPORT_FORMAT_LABEL
      ? (r.format as VideoExportSpecPayload['format'])
      : base.format
  const videoMode =
    r.video_mode === 'copy' || r.video_mode === 'none' || r.video_mode === 'symlink'
      ? r.video_mode
      : base.video_mode
  const frameSize =
    r.frame_size === 'original' || r.frame_size === 'analysis' || r.frame_size === 'max_side'
      ? r.frame_size
      : base.frame_size
  const seg =
    r.segmentation_format === 'polygon' ? 'polygon' : 'rle'
  const imageFormat = r.image_format === 'png' ? 'png' : 'jpg'
  const frameEndRaw = r.frame_end
  const frameEnd =
    frameEndRaw == null || frameEndRaw === '' ? null : Math.max(0, Number(frameEndRaw) || 0)
  const num = (key: keyof VideoExportSpecPayload, fallback: number) => {
    const n = Number(r[key as string])
    return Number.isFinite(n) ? n : fallback
  }
  const bool = (key: keyof VideoExportSpecPayload, fallback: boolean) =>
    typeof r[key as string] === 'boolean' ? Boolean(r[key as string]) : fallback
  return {
    kind,
    format,
    only_verified: bool('only_verified', base.only_verified),
    include_empty: bool('include_empty', base.include_empty),
    frame_stride: Math.max(1, num('frame_stride', base.frame_stride)),
    frame_start: Math.max(0, num('frame_start', base.frame_start)),
    frame_end: frameEnd,
    only_annotated_frames: bool('only_annotated_frames', base.only_annotated_frames),
    video_mode: videoMode,
    segmentation_format: seg,
    frame_size: frameSize,
    frame_max_side: Math.max(0, num('frame_max_side', base.frame_max_side)),
    image_format: imageFormat,
    overlay_fps: Math.max(0, num('overlay_fps', base.overlay_fps)),
    burn_score: bool('burn_score', base.burn_score),
    materialize_frames: bool('materialize_frames', base.materialize_frames),
  }
}

const VIDEO_KIND_LABEL: Record<VideoExportSpecPayload['kind'], string> = {
  'coco-video': 'COCO-Video JSON',
  'frame-dataset': '帧图像数据集',
  'overlay-mp4': '叠加预览 MP4',
}

function isVideoExportPending(pending: AgentPending, mediaType?: 'image' | 'video'): boolean {
  if (mediaType === 'video') return true
  if (pending.media_type === 'video' || pending.export_kind) return true
  const raw = pending.spec as { export?: unknown } | undefined
  const exp = raw?.export
  return Boolean(exp && typeof exp === 'object' && 'kind' in (exp as Record<string, unknown>))
}

function VideoExportCard({
  projectId,
  pending,
  busy,
  collapsed,
  onToggle,
  onConfirm,
}: ExportCardProps) {
  const initialSpec = useRef<VideoExportSpecPayload>(
    normalizeVideoSpec((pending.spec as { export?: unknown } | undefined)?.export),
  )
  const [spec, setSpec] = useState<VideoExportSpecPayload>(initialSpec.current)
  const [outName, setOutName] = useState(() => {
    const s = pending.spec as { output_name?: unknown } | undefined
    return String(
      s?.output_name ?? pending.output_name ?? pending.export_preview?.output_name ?? '',
    )
  })
  const [classNames, setClassNames] = useState<Record<string, string>>(() =>
    initialClassNames(pending),
  )
  const [classes] = useState<ExportClassRow[]>(
    () => pending.class_labels ?? pending.export_preview?.classes ?? [],
  )
  const initialPreview =
    pending.export_preview && 'media_type' in pending.export_preview &&
    pending.export_preview.media_type === 'video'
      ? (pending.export_preview as VideoExportPreview)
      : null
  const [preview, setPreview] = useState<VideoExportPreview | null>(initialPreview)
  const [previewError, setPreviewError] = useState('')
  const [previewLoading, setPreviewLoading] = useState(false)
  const [showOther, setShowOther] = useState(false)
  const [other, setOther] = useState('')
  const seqRef = useRef(0)

  const classNamesPayload = useMemo(() => {
    const out: Record<number, string> = {}
    for (const [rawId, name] of Object.entries(classNames)) {
      const id = Number(rawId)
      if (Number.isFinite(id)) out[id] = name
    }
    return out
  }, [classNames])
  const videoIds = useMemo(() => {
    const s = pending.spec as { video_ids?: unknown } | undefined
    return Array.isArray(s?.video_ids)
      ? s!.video_ids.map(Number).filter((v) => Number.isFinite(v))
      : undefined
  }, [pending.spec])

  useEffect(() => {
    const seq = ++seqRef.current
    setPreviewLoading(true)
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const p = await api.previewVideoExport(projectId, {
            export: spec,
            output_name: outName,
            video_ids: videoIds,
            class_names: classNamesPayload,
          })
          if (seq !== seqRef.current) return
          setPreview(p)
          setPreviewError('')
        } catch (e) {
          if (seq !== seqRef.current) return
          setPreviewError(errorText(e))
        } finally {
          if (seq === seqRef.current) setPreviewLoading(false)
        }
      })()
    }, 250)
    return () => window.clearTimeout(timer)
  }, [projectId, spec, outName, classNamesPayload, videoIds])

  useEffect(() => () => {
    seqRef.current += 1
  }, [])

  const set = <K extends keyof VideoExportSpecPayload>(
    k: K,
    v: VideoExportSpecPayload[K],
  ) => setSpec((s) => ({ ...s, [k]: v }))

  const buildSpec = useCallback(
    () => ({
      export: spec,
      output_name: outName,
      class_names: classNames,
      ...(videoIds ? { video_ids: videoIds } : {}),
    }),
    [spec, outName, classNames, videoIds],
  )
  const counts = preview?.counts
  const canConfirm =
    !busy && !previewLoading && !previewError && Boolean(preview) &&
    Number(counts?.videos ?? 0) > 0 && Number(counts?.frames ?? 0) > 0
  const kind = spec.kind
  const frameModeOptions: VideoExportSpecPayload['video_mode'][] =
    kind === 'frame-dataset' ? ['copy', 'none'] : ['symlink', 'copy', 'none']
  const frameModeValue =
    kind === 'frame-dataset' && spec.video_mode === 'symlink' ? 'copy' : spec.video_mode

  return (
    <div className="pending-card export-card">
      <div className="pending-head">
        <span>
          视频导出计划
          {preview && (
            <span className="muted small">
              {' '}
              · {counts?.videos ?? 0} 个视频 / {counts?.frames ?? 0} 帧 / {counts?.tracks ?? 0} 条轨道 · 可修改并实时预览
            </span>
          )}
        </span>
        <div className="card-head-actions">
          <button type="button" className="card-toggle" onClick={onToggle}>
            {collapsed ? '展开' : '收起'}
          </button>
        </div>
      </div>
      {!collapsed && (
        <>
          {classes.length > 0 && (
            <details className="export-card-section" open>
              <summary>标签名称（只影响本次导出标签名）</summary>
              <div className="export-class-names">
                {classes.map((c) => (
                  <label key={c.id} className="export-class-name-row">
                    <span className="muted small ellipsis" title={`项目标签：${c.name}`}>
                      项目标签：{c.name}
                      {c.name_en ? `（${c.name_en}）` : ''}
                    </span>
                    <input
                      value={classNames[String(c.id)] ?? c.name}
                      aria-label={`导出标签名 ${c.name}`}
                      placeholder={c.name}
                      disabled={busy}
                      onChange={(e) => setClassNames((prev) => ({
                        ...prev, [String(c.id)]: e.target.value,
                      }))}
                    />
                  </label>
                ))}
              </div>
            </details>
          )}

          <div className="export-card-grid">
            <label className="export-card-field">
              <span>导出产物</span>
              <select
                value={kind}
                disabled={busy}
                onChange={(e) => {
                  const next = e.target.value as VideoExportSpecPayload['kind']
                  set('kind', next)
                  if (next === 'frame-dataset' && spec.video_mode === 'symlink') {
                    set('video_mode', 'copy')
                  }
                }}
              >
                {(Object.keys(VIDEO_KIND_LABEL) as VideoExportSpecPayload['kind'][]).map((k) => (
                  <option key={k} value={k}>{VIDEO_KIND_LABEL[k]}</option>
                ))}
              </select>
            </label>

            {kind === 'frame-dataset' && (
              <label className="export-card-field">
                <span>帧数据集标签格式</span>
                <select
                  value={spec.format}
                  disabled={busy}
                  onChange={(e) => set('format', e.target.value as VideoExportSpecPayload['format'])}
                >
                  {EXPORT_FORMATS.map((f) => (
                    <option key={f} value={f}>{EXPORT_FORMAT_LABEL[f]}</option>
                  ))}
                </select>
              </label>
            )}

            <label className="export-card-field">
              <span>起始帧</span>
              <input
                type="number" min={0} value={spec.frame_start} disabled={busy}
                onChange={(e) => set('frame_start', Math.max(0, Number(e.target.value) || 0))}
              />
            </label>
            <label className="export-card-field">
              <span>结束帧（留空到结尾）</span>
              <input
                type="number" min={0} value={spec.frame_end ?? ''} placeholder="全部"
                disabled={busy}
                onChange={(e) => {
                  const raw = e.target.value.trim()
                  set('frame_end', raw === '' ? null : Math.max(0, Number(raw)))
                }}
              />
            </label>
            <label className="export-card-field">
              <span>帧步长</span>
              <input
                type="number" min={1} value={spec.frame_stride} disabled={busy}
                onChange={(e) => set('frame_stride', Math.max(1, Number(e.target.value) || 1))}
              />
            </label>
            {kind === 'overlay-mp4' && (
              <label className="export-card-field">
                <span>叠加视频帧率（0=分析帧率）</span>
                <input
                  type="number" min={0} max={240} value={spec.overlay_fps} disabled={busy}
                  onChange={(e) => set('overlay_fps', Math.max(0, Number(e.target.value) || 0))}
                />
              </label>
            )}
            <label className="export-card-field">
              <span>帧分辨率</span>
              <select
                value={spec.frame_size} disabled={busy}
                onChange={(e) => set('frame_size', e.target.value as VideoExportSpecPayload['frame_size'])}
              >
                <option value="original">原始尺寸</option>
                <option value="analysis">分析尺寸</option>
                <option value="max_side">自定义长边</option>
              </select>
            </label>
            {spec.frame_size === 'max_side' && (
              <label className="export-card-field">
                <span>长边像素</span>
                <input
                  type="number" min={0} step={64} value={spec.frame_max_side} disabled={busy}
                  onChange={(e) => set('frame_max_side', Math.max(0, Number(e.target.value) || 0))}
                />
              </label>
            )}
            {kind === 'frame-dataset' && (
              <label className="export-card-field">
                <span>帧图片格式</span>
                <select
                  value={spec.image_format} disabled={busy}
                  onChange={(e) => set('image_format', e.target.value === 'png' ? 'png' : 'jpg')}
                >
                  <option value="jpg">JPG</option>
                  <option value="png">PNG</option>
                </select>
              </label>
            )}
            {kind === 'coco-video' && (
              <>
                <label className="export-card-field">
                  <span>分割格式</span>
                  <select
                    value={spec.segmentation_format} disabled={busy}
                    onChange={(e) => set('segmentation_format', e.target.value === 'polygon' ? 'polygon' : 'rle')}
                  >
                    <option value="rle">COCO RLE（mask）</option>
                    <option value="polygon">多边形（轻量）</option>
                  </select>
                </label>
                <label className="check">
                  <input
                    type="checkbox" checked={spec.materialize_frames} disabled={busy}
                    onChange={(e) => set('materialize_frames', e.target.checked)}
                  />
                  同时落盘导出帧图像
                </label>
              </>
            )}
            {kind === 'overlay-mp4' && (
              <label className="check">
                <input
                  type="checkbox" checked={spec.burn_score} disabled={busy}
                  onChange={(e) => set('burn_score', e.target.checked)}
                />
                叠加标签显示置信度分数
              </label>
            )}
            {kind !== 'overlay-mp4' && (
              <label className="export-card-field">
                <span>{kind === 'frame-dataset' ? '帧图像/视频处理' : '视频文件处理'}</span>
                <select
                  value={frameModeValue} disabled={busy}
                  onChange={(e) => set('video_mode', e.target.value as VideoExportSpecPayload['video_mode'])}
                >
                  {frameModeOptions.map((v) => (
                    <option key={v} value={v}>
                      {v === 'symlink' ? '软链接视频' : v === 'copy' ? (kind === 'frame-dataset' ? '输出帧图像文件' : '复制视频') : (kind === 'frame-dataset' ? '只出标签（不抽帧）' : '不包含视频')}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <div className="export-card-field export-card-checks">
              <label className="check">
                <input
                  type="checkbox" checked={spec.only_verified} disabled={busy}
                  onChange={(e) => set('only_verified', e.target.checked)}
                />
                只导出人工确认/修改/新增的轨道
              </label>
              <label className="check">
                <input
                  type="checkbox" checked={spec.include_empty} disabled={busy}
                  onChange={(e) => set('include_empty', e.target.checked)}
                />
                包含无标注帧作为背景负样本
              </label>
              {kind !== 'overlay-mp4' && (
                <label className="check">
                  <input
                    type="checkbox" checked={spec.only_annotated_frames} disabled={busy}
                    onChange={(e) => set('only_annotated_frames', e.target.checked)}
                  />
                  只导出有轨道的帧
                </label>
              )}
            </div>
            <label className="export-card-field">
              <span>导出位置（data/exports 下的目录名）</span>
              <input
                value={outName} placeholder="留空自动命名" disabled={busy}
                onChange={(e) => setOutName(e.target.value)}
              />
            </label>
          </div>

          <div className="export-card-preview">
            {previewError && <div className="err small">{previewError}</div>}
            {!preview ? (
              <div className="muted small">正在计算预览…</div>
            ) : (
              <>
                <div className="preview-counts export-card-counts">
                  <div><strong>{counts?.videos ?? 0}</strong><span className="muted small">个视频</span></div>
                  <div><strong>{counts?.frames ?? 0}</strong><span className="muted small">帧</span></div>
                  <div><strong>{counts?.tracks ?? 0}</strong><span className="muted small">条轨道</span></div>
                  <div><strong>{counts?.annotations ?? 0}</strong><span className="muted small">帧级标注</span></div>
                </div>
                {preview.warnings.length > 0 && (
                  <div className="warn-box">
                    {preview.warnings.map((w, i) => <div key={i}>⚠️ {w}</div>)}
                  </div>
                )}
                {Number(counts?.frames ?? 0) <= 0 && (
                  <div className="warn small">当前选项下没有可导出的帧/轨道，请调整选项后再确认。</div>
                )}
                {preview.out_dir && (
                  <div className="muted small export-card-outdir">
                    输出目录：<code>{preview.out_dir}</code>
                  </div>
                )}
                <details className="tree-box">
                  <summary>产物结构</summary>
                  <pre>{preview.tree.join('\n')}</pre>
                </details>
                {previewLoading && <div className="muted small">正在更新预览…</div>}
              </>
            )}
          </div>

          <div className="option-row">
            <button
              type="button" className="btn-primary" disabled={!canConfirm}
              onClick={() => onConfirm({ approved: true, spec: buildSpec() })}
            >
              {busy ? '导出中…' : previewLoading ? '预览更新中…' : '确认并导出'}
            </button>
            <button
              type="button" className="btn-ghost" disabled={busy}
              onClick={() => onConfirm({ approved: false })}
            >
              取消
            </button>
            <button
              type="button" className="btn-ghost option-other" disabled={busy}
              onClick={() => setShowOther((v) => !v)}
            >
              {showOther ? '收起其他意见' : '其他（自己填写）'}
            </button>
          </div>
          {showOther && (
            <div className="free-answer">
              <textarea
                rows={2} value={other} disabled={busy}
                placeholder="不导出，先告诉 Agent 要改什么…"
                onChange={(e) => setOther(e.target.value)}
              />
              <button
                type="button" disabled={busy || !other.trim()}
                onClick={() => {
                  const text = other.trim()
                  if (!text) return
                  setOther('')
                  setShowOther(false)
                  onConfirm({ approved: false, spec: buildSpec(), answer: text })
                }}
              >
                提交意见
              </button>
            </div>
          )}
          <p className="muted small export-card-note">
            一视频一项目，固定不划分 train/val/test。确认前不会写入任何文件；确认后会清空并重写同名输出目录。
          </p>
        </>
      )}
    </div>
  )
}

export default function ExportCard(props: ExportCardProps) {
  return isVideoExportPending(props.pending, props.mediaType)
    ? <VideoExportCard {...props} />
    : <ImageExportCard {...props} />
}
