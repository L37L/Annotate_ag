import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type {
  ClassLabel,
  ExportHistoryItem,
  Project,
  VideoExportPreview,
  VideoExportResult,
  VideoExportSpecPayload,
} from '../api/types'
import { formatBytes, formatTime } from '../utils/format'
import { EXPORT_FORMAT_LABEL } from '../utils/exportSpec'

export const DEFAULT_VIDEO_EXPORT_SPEC: VideoExportSpecPayload = {
  kind: 'coco-video',
  format: 'yolo-detect',
  only_verified: false,
  include_empty: true,
  frame_stride: 1,
  frame_start: 0,
  frame_end: null,
  only_annotated_frames: true,
  video_mode: 'symlink',
  segmentation_format: 'rle',
  frame_size: 'original',
  frame_max_side: 1280,
  image_format: 'jpg',
  overlay_fps: 0,
  burn_score: false,
  materialize_frames: true,
}

const KIND_LABEL: Record<VideoExportSpecPayload['kind'], string> = {
  'coco-video': 'COCO-Video JSON',
  'frame-dataset': '帧图像数据集',
  'overlay-mp4': '叠加预览 MP4',
}

const KIND_HINT: Record<VideoExportSpecPayload['kind'], string> = {
  'coco-video': 'YouTube-VIS 风格 JSON：videos / images / annotations（bbox + RLE/polygon 分割），可直接用于视频实例分割训练。',
  'frame-dataset': '按帧抽取出图片并复用现有图片导出器（YOLO 检测/分割、COCO、VOC、LabelMe）；单视频项目全部导出、不做 train/val/test 划分。',
  'overlay-mp4': '把轨道框/mask/类别叠加到视频上输出 H.264 MP4，只用于人工检查标注结果，不作为训练标注格式。',
}

export interface VideoExportPanelProps {
  projectId: string
  project: Project
  classes: ClassLabel[]
}

export default function VideoExportPanel({ projectId, project, classes }: VideoExportPanelProps) {
  const [classNames, setClassNames] = useState<Record<number, string>>({})
  const [spec, setSpec] = useState<VideoExportSpecPayload>({ ...DEFAULT_VIDEO_EXPORT_SPEC })
  const [outName, setOutName] = useState('')
  const [preview, setPreview] = useState<VideoExportPreview | null>(null)
  const [result, setResult] = useState<VideoExportResult | null>(null)
  const [existing, setExisting] = useState<ExportHistoryItem[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const resultRef = useRef<HTMLDivElement | null>(null)
  const exportKeyRef = useRef<string | null>(null)

  useEffect(() => {
    if (result) resultRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [result])

  useEffect(() => {
    exportKeyRef.current = null
  }, [spec, outName, classNames])

  const loadHistory = useCallback(async () => {
    try {
      const e = await api.listExports(projectId, 50)
      setExisting(e.exports)
    } catch {
      /* 历史记录拿不到不影响导出 */
    }
  }, [projectId])

  useEffect(() => {
    void loadHistory()
  }, [loadHistory])

  const refreshPreview = useCallback(async (signal: AbortSignal) => {
    try {
      const p = await api.previewVideoExport(
        projectId,
        {
          export: spec,
          output_name: outName.trim() || undefined,
          class_names: classNames,
        },
        signal,
      )
      if (signal.aborted) return
      setPreview(p)
      setError('')
    } catch (e) {
      if (signal.aborted) return
      setError(errorText(e))
      setPreview(null)
    }
  }, [projectId, spec, classNames, outName])

  useEffect(() => {
    const controller = new AbortController()
    const t = window.setTimeout(() => void refreshPreview(controller.signal), 200)
    return () => {
      window.clearTimeout(t)
      controller.abort()
    }
  }, [refreshPreview])

  const set = <K extends keyof VideoExportSpecPayload>(
    k: K,
    v: VideoExportSpecPayload[K],
  ) => setSpec((s) => ({ ...s, [k]: v }))

  const runExport = async () => {
    setBusy(true)
    setError('')
    setNotice('')
    setResult(null)
    try {
      const key = exportKeyRef.current ?? (
        globalThis.crypto?.randomUUID?.() ??
        `video-export-${Date.now()}-${Math.random().toString(16).slice(2)}`
      )
      exportKeyRef.current = key
      const r = await api.runVideoExport(
        projectId,
        {
          export: spec,
          output_name: outName.trim() || undefined,
          class_names: classNames,
        },
        key,
      )
      exportKeyRef.current = null
      setResult(r)
      setNotice(`导出完成：${r.out_dir}`)
      await loadHistory()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const kind = spec.kind
  const showFrameSelection = true

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <Link to={`/p/${projectId}`} className="muted">
            ← 返回视频工作台
          </Link>
          <h1>导出视频数据集</h1>
          <p className="muted small">{project.name} · 视频项目</p>
        </div>
      </header>

      {error && <div className="err">{error}</div>}
      {notice && (
        <div className="notice export-done-notice" role="status" aria-live="polite">
          <span>{notice}</span>
          <button type="button" className="btn-ghost tiny" onClick={() => setNotice('')}>
            知道了
          </button>
        </div>
      )}

      <div className="export-layout">
        <section className="export-options">
          {classes.length > 0 && (
            <div className="field">
              <label>导出类别名</label>
              <p className="muted small">
                只改本次导出的 categories / classes.txt 名称，不改项目里的类别。
              </p>
              <div className="export-class-names">
                {classes.map((c) => (
                  <label key={c.id} className="export-class-name-row">
                    <span className="muted small ellipsis" title={c.name}>
                      项目：{c.name}
                    </span>
                    <input
                      value={classNames[c.id] ?? c.name}
                      aria-label={`导出类别名 ${c.name}`}
                      onChange={(e) =>
                        setClassNames((prev) => ({ ...prev, [c.id]: e.target.value }))
                      }
                    />
                  </label>
                ))}
              </div>
            </div>
          )}

          <div className="field">
            <label>导出产物</label>
            <div className="option-list">
              {(Object.keys(KIND_LABEL) as VideoExportSpecPayload['kind'][]).map((k) => (
                <label key={k} className={`option${kind === k ? ' active' : ''}`}>
                  <input
                    type="radio"
                    name="video-kind"
                    checked={kind === k}
                    onChange={() => set('kind', k)}
                  />
                  <span>
                    {KIND_LABEL[k]}
                    <span className="muted small video-kind-hint">{KIND_HINT[k]}</span>
                  </span>
                </label>
              ))}
            </div>
          </div>

          {kind === 'frame-dataset' && (
            <div className="field">
              <label>帧数据集标签格式</label>
              <div className="option-list">
                {Object.keys(EXPORT_FORMAT_LABEL).map((f) => (
                  <label key={f} className={`option${spec.format === f ? ' active' : ''}`}>
                    <input
                      type="radio"
                      name="video-frame-format"
                      checked={spec.format === f}
                      onChange={() => set('format', f as VideoExportSpecPayload['format'])}
                    />
                    <span>{EXPORT_FORMAT_LABEL[f]}</span>
                  </label>
                ))}
              </div>
            </div>
          )}

          <div className="field">
            <p className="muted small">
              每个视频项目只包含一个视频，导出固定为单份数据、不做 train/val/test 划分。
            </p>
          </div>

          {showFrameSelection && (
            <div className="field">
              <label>帧选择（规范分析帧索引）</label>
              <div className="field row-2">
                <label>
                  起始帧
                  <input
                    type="number"
                    min={0}
                    value={spec.frame_start}
                    onChange={(e) => set('frame_start', Math.max(0, Number(e.target.value) || 0))}
                  />
                </label>
                <label>
                  结束帧（留空到结尾）
                  <input
                    type="number"
                    min={0}
                    value={spec.frame_end ?? ''}
                    placeholder="全部"
                    onChange={(e) => {
                      const raw = e.target.value.trim()
                      set('frame_end', raw === '' ? null : Math.max(0, Number(raw)))
                    }}
                  />
                </label>
              </div>
              <div className="field row-2">
                <label>
                  帧步长
                  <input
                    type="number"
                    min={1}
                    value={spec.frame_stride}
                    onChange={(e) => set('frame_stride', Math.max(1, Number(e.target.value) || 1))}
                  />
                </label>
                {kind === 'overlay-mp4' && (
                  <label>
                    预览视频帧率（0=按分析帧率）
                    <input
                      type="number"
                      min={0}
                      max={240}
                      step={1}
                      value={spec.overlay_fps}
                      onChange={(e) =>
                        set('overlay_fps', Math.max(0, Number(e.target.value) || 0))
                      }
                    />
                  </label>
                )}
              </div>
              {kind !== 'overlay-mp4' && (
                <label className="check">
                  <input
                    type="checkbox"
                    checked={spec.only_annotated_frames}
                    onChange={(e) => set('only_annotated_frames', e.target.checked)}
                  />
                  只导出有轨道的帧
                </label>
              )}
              {kind === 'overlay-mp4' && (
                <p className="muted small">叠加视频始终按选中的时间范围输出全部帧。</p>
              )}
            </div>
          )}

          <div className="field">
            <label>导出帧分辨率</label>
            <div className="option-list inline">
              {(
                [
                  ['original', '原始尺寸'],
                  ['analysis', '分析尺寸'],
                  ['max_side', '自定义长边'],
                ] as const
              ).map(([v, label]) => (
                <label key={v} className={`option${spec.frame_size === v ? ' active' : ''}`}>
                  <input
                    type="radio"
                    name="video-frame-size"
                    checked={spec.frame_size === v}
                    onChange={() => set('frame_size', v)}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
            {spec.frame_size === 'max_side' && (
              <input
                type="number"
                min={0}
                step={64}
                value={spec.frame_max_side}
                onChange={(e) => set('frame_max_side', Math.max(0, Number(e.target.value) || 0))}
                placeholder="长边像素，如 1280"
              />
            )}
          </div>

          {kind === 'coco-video' && (
            <>
              <div className="field">
                <label>分割格式</label>
                <div className="option-list inline">
                  {(
                    [
                      ['rle', 'COCO RLE（mask，更精确）'],
                      ['polygon', '多边形（轻量）'],
                    ] as const
                  ).map(([v, label]) => (
                    <label key={v} className={`option${spec.segmentation_format === v ? ' active' : ''}`}>
                      <input
                        type="radio"
                        name="video-segm"
                        checked={spec.segmentation_format === v}
                        onChange={() => set('segmentation_format', v)}
                      />
                      <span>{label}</span>
                    </label>
                  ))}
                </div>
              </div>
              <label className="check">
                <input
                  type="checkbox"
                  checked={spec.materialize_frames}
                  onChange={(e) => set('materialize_frames', e.target.checked)}
                />
                同时落盘导出帧图像到 frames/（否则 JSON 只含帧元数据）
              </label>
            </>
          )}

          {kind === 'frame-dataset' && (
            <div className="field">
              <label>帧图像格式</label>
              <div className="option-list inline">
                {(['jpg', 'png'] as const).map((f) => (
                  <label key={f} className={`option${spec.image_format === f ? ' active' : ''}`}>
                    <input
                      type="radio"
                      name="frame-image-format"
                      checked={spec.image_format === f}
                      onChange={() => set('image_format', f)}
                    />
                    <span>{f.toUpperCase()}</span>
                  </label>
                ))}
              </div>
            </div>
          )}

          {kind === 'overlay-mp4' && (
            <div className="field">
              <label className="check">
                <input
                  type="checkbox"
                  checked={spec.burn_score}
                  onChange={(e) => set('burn_score', e.target.checked)}
                />
                在叠加标签上显示置信度分数
              </label>
            </div>
          )}

          {kind !== 'overlay-mp4' && (
            <div className="field">
              <label>视频文件 / 帧图像处理</label>
              <div className="option-list inline">
                {kind === 'coco-video' ? (
                  (
                    [
                      ['symlink', '软链接视频'],
                      ['copy', '复制视频'],
                      ['none', '不包含视频'],
                    ] as const
                  ).map(([v, label]) => (
                    <label key={v} className={`option${spec.video_mode === v ? ' active' : ''}`}>
                      <input
                        type="radio"
                        name="video-mode"
                        checked={spec.video_mode === v}
                        onChange={() => set('video_mode', v)}
                      />
                      <span>{label}</span>
                    </label>
                  ))
                ) : (
                  (
                    [
                      ['copy', '输出帧图像文件'],
                      ['none', '只出标签（不抽帧）'],
                    ] as const
                  ).map(([v, label]) => (
                    <label key={v} className={`option${spec.video_mode === v ? ' active' : ''}`}>
                      <input
                        type="radio"
                        name="video-mode"
                        checked={spec.video_mode === v || (v === 'copy' && spec.video_mode === 'symlink')}
                        onChange={() => set('video_mode', v)}
                      />
                      <span>{label}</span>
                    </label>
                  ))
                )}
              </div>
            </div>
          )}

          <div className="field">
            <label className="check">
              <input
                type="checkbox"
                checked={spec.only_verified}
                onChange={(e) => set('only_verified', e.target.checked)}
              />
              只导出人工确认/修改/新增的轨道（跳过自动轨道）
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={spec.include_empty}
                onChange={(e) => set('include_empty', e.target.checked)}
              />
              包含无标注视频 / 空帧作为背景负样本
            </label>
          </div>

          <div className="field">
            <label>输出目录名（留空自动命名）</label>
            <input
              value={outName}
              onChange={(e) => setOutName(e.target.value)}
              placeholder={`${project.name}_${kind}`}
            />
          </div>

          <button
            type="button"
            className="btn-primary wide"
            disabled={busy}
            onClick={() => void runExport()}
          >
            {busy ? '导出中…' : '开始导出'}
          </button>
        </section>

        <section className="export-preview">
          <h2>预览</h2>
          {!preview ? (
            <div className="empty-hint small">
              {error ? '预览计算失败' : '正在计算…'}
            </div>
          ) : (
            <>
              <div className="preview-counts">
                <div>
                  <strong>{preview.counts.videos}</strong>
                  <span className="muted small">个视频</span>
                </div>
                <div>
                  <strong>{preview.counts.frames}</strong>
                  <span className="muted small">帧</span>
                </div>
                <div>
                  <strong>{preview.counts.tracks}</strong>
                  <span className="muted small">条轨道</span>
                </div>
                <div>
                  <strong>{preview.counts.annotations}</strong>
                  <span className="muted small">帧级标注</span>
                </div>
              </div>

              {Object.keys(preview.class_distribution).length > 0 && (
                <div className="video-export-dist">
                  <h3>类别分布</h3>
                  {Object.entries(preview.class_distribution).map(([s, dist]) => (
                    <div key={s} className="muted small">
                      <strong>{s === 'all' ? '全部' : s}</strong>：
                      {Object.entries(dist).map(([name, n]) => `${name} ${n}`).join('，')}
                    </div>
                  ))}
                </div>
              )}

              {preview.warnings.length > 0 && (
                <div className="warn-box">
                  {preview.warnings.map((w, i) => (
                    <div key={i}>⚠️ {w}</div>
                  ))}
                </div>
              )}

              {preview.out_dir && (
                <div className="muted small">
                  输出目录：<code>{preview.out_dir}</code>
                </div>
              )}

              <details className="tree-box" open>
                <summary>产物结构</summary>
                <pre>{preview.tree.join('\n')}</pre>
              </details>
            </>
          )}

          {result && (
            <div className="result-box" ref={resultRef} role="status" aria-live="polite">
              <h3>导出完成（{KIND_LABEL[result.kind as VideoExportSpecPayload['kind']] ?? result.kind}）</h3>
              <div>
                输出目录：<code>{result.out_dir}</code>
              </div>
              <div className="muted small">
                视频 {result.counts.videos} · 帧 {result.counts.frames} · 轨道{' '}
                {result.counts.tracks ?? 0} · 标注 {result.counts.annotations ?? 0}
              </div>
              {result.warnings.length > 0 && (
                <div>
                  {result.warnings.map((w, i) => (
                    <div key={i} className="warn small">⚠️ {w}</div>
                  ))}
                </div>
              )}
              <details>
                <summary>产物文件（前 {result.sample_files.length} 个）</summary>
                <pre>{result.sample_files.join('\n')}</pre>
              </details>
            </div>
          )}

          {existing.length > 0 && (
            <div className="exports-history">
              <h3>本项目导出历史</h3>
              {existing.map((e) => (
                <div key={e.name} className="history-row">
                  <span className="ellipsis" title={e.path}>
                    {e.name}
                    {(e.export_kind || e.media_type === 'video') && (
                      <span className="muted small">
                        {' '}
                        · {e.export_kind || (e.media_type === 'video' ? '视频' : '图片')}
                      </span>
                    )}
                  </span>
                  <span className="muted small">{formatBytes(e.size_bytes)}</span>
                  <span className="muted small">{formatTime(e.modified)}</span>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
