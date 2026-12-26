import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type {
  ClassLabel,
  ExportPreview,
  ExportResult,
  ExportSpecPayload,
  Project,
} from '../api/types'
import { formatBytes, formatTime } from '../utils/format'
import { DEFAULT_EXPORT_SPEC, EXPORT_FORMAT_LABEL } from '../utils/exportSpec'
import VideoExportPanel from '../components/VideoExportPanel'

function ImageExportPage() {
  const { projectId = '' } = useParams()
  const [project, setProject] = useState<Project | null>(null)
  const [classes, setClasses] = useState<ClassLabel[]>([])
  // 导出名覆盖：只影响本次产物，不改项目里的类别名
  const [classNames, setClassNames] = useState<Record<number, string>>({})
  const [spec, setSpec] = useState<ExportSpecPayload>({ ...DEFAULT_EXPORT_SPEC })
  const [preview, setPreview] = useState<ExportPreview | null>(null)
  const [result, setResult] = useState<ExportResult | null>(null)
  const [outName, setOutName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [qualityNote, setQualityNote] = useState('')
  const [existing, setExisting] = useState<{ name: string; size_bytes: number; modified: number }[]>([])
  const resultRef = useRef<HTMLDivElement | null>(null)
  // 同一次导出提交的幂等键：失败后原样重试时复用；改过选项就作废。
  const exportKeyRef = useRef<string | null>(null)

  useEffect(() => {
    if (result) resultRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [result])

  useEffect(() => {
    exportKeyRef.current = null
  }, [spec, outName, classNames])

  useEffect(() => {
    void (async () => {
      try {
        const data = await api.getProject(projectId)
        setProject(data.project)
        setClasses(data.project.classes ?? [])
        setOutName(`${data.project.name}_${spec.format}`)
        try {
          const cls = await api.listClasses(projectId)
          setClasses(cls.classes)
        } catch {
          /* 项目详情里通常已经带 classes；拿不到不影响导出 */
        }
      } catch (e) {
        setError(errorText(e))
      }
      try {
        const e = await api.listExports()
        setExisting(e.exports)
      } catch {
        /* 导出记录拿不到不影响主流程 */
      }
    })()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId])

  // 选项一变就重新预览——这是这个页面的意义所在：
  // 用户能在勾选的同时看到划分后每个 split 有多少图、类别分布是否均衡，
  // 而不是导完了才发现 val 里一个目标都没有。
  const refreshPreview = useCallback(async (signal: AbortSignal) => {
    try {
      const p = await api.previewExport(
        projectId,
        {
          export: spec,
          output_name: outName,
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

  const runExport = async () => {
    setBusy(true)
    setError('')
    setNotice('')
    setQualityNote('')
    setResult(null)
    try {
      // 导出前自动做一次重复标注检查；检查失败不阻断导出。
      try {
        const q = await api.analyzeAnnotations(projectId, { limit_images: 500 })
        if (q.duplicate_groups > 0) {
          const ok = window.confirm(
            `导出前检查发现 ${q.duplicate_groups} 组重复标注，` +
              `约 ${q.removable} 条可以清理。\n\n` +
              '建议先在「检查重复标注」里预览并处理，再导出。仍然继续导出吗？',
          )
          if (!ok) return
        }
        const hasIssues =
          q.duplicate_groups > 0 ||
          q.quality.border_touching > 0 ||
          q.quality.tiny > 0 ||
          q.quality.low_confidence > 0
        if (hasIssues) {
          setQualityNote(
            q.duplicate_groups > 0
              ? `导出前检查：${q.duplicate_groups} 组重复标注，` +
                  `约 ${q.removable} 条可以清理。${q.recommendation}`
              : `导出前检查：${q.recommendation}`,
          )
        }
      } catch {
        /* 质量检查是可选提醒，失败不阻断导出 */
      }
      // 服务端导出会清空并重写目标目录；带幂等键是为了让“超时后重试”
      // 直接拿回第一次的结果，避免两个请求同时清理/写入同一目录。
      const key = exportKeyRef.current ?? (
        globalThis.crypto?.randomUUID?.() ??
        `export-${Date.now()}-${Math.random().toString(16).slice(2)}`
      )
      exportKeyRef.current = key
      const r = await api.runExport(
        projectId,
        { export: spec, output_name: outName, class_names: classNames },
        key,
      )
      exportKeyRef.current = null
      setResult(r)
      setNotice(`导出完成：${r.out_dir}`)
      try {
        const e = await api.listExports()
        setExisting(e.exports)
      } catch {
        /* 导出已完成；历史列表刷新失败不影响结果展示 */
      }
    } catch (e) {
      // 保留 exportKeyRef：用户原样重试时服务端能识别同一次导出
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const set = <K extends keyof ExportSpecPayload>(k: K, v: ExportSpecPayload[K]) =>
    setSpec((s) => ({ ...s, [k]: v }))

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <Link to={`/p/${projectId}`} className="muted">
            ← 返回工作台
          </Link>
          <h1>导出数据集</h1>
          <p className="muted small">{project?.name}</p>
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
      {qualityNote && <div className="warn-box">{qualityNote}</div>}

      <div className="export-layout">
        <section className="export-options">
          {classes.length > 0 && (
            <div className="field">
              <label>导出类别名</label>
              <p className="muted small">
                只改本次导出的 classes.txt / categories 名称，不改项目里的类别。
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
            <label>导出格式</label>
            <div className="option-list">
              {Object.keys(EXPORT_FORMAT_LABEL).map((f) => (
                <label key={f} className={`option${spec.format === f ? ' active' : ''}`}>
                  <input
                    type="radio"
                    name="fmt"
                    checked={spec.format === f}
                    onChange={() => set('format', f)}
                  />
                  <span>{EXPORT_FORMAT_LABEL[f]}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="field">
            <label>数据集划分</label>
            <div className="option-list">
              <label className={`option${spec.split_mode === 'none' ? ' active' : ''}`}>
                <input
                  type="radio"
                  name="split"
                  checked={spec.split_mode === 'none'}
                  onChange={() => set('split_mode', 'none')}
                />
                <span>单文件夹（不划分）</span>
              </label>
              <label className={`option${spec.split_mode === 'ratios' ? ' active' : ''}`}>
                <input
                  type="radio"
                  name="split"
                  checked={spec.split_mode === 'ratios'}
                  onChange={() => set('split_mode', 'ratios')}
                />
                <span>按比例划分 train / val / test</span>
              </label>
            </div>
          </div>

          {spec.split_mode === 'ratios' && (
            <>
              <div className="field row-3">
                <label>
                  train
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={1}
                    value={spec.ratios[0]}
                    onChange={(e) =>
                      set('ratios', [Number(e.target.value), spec.ratios[1], spec.ratios[2]])
                    }
                  />
                </label>
                <label>
                  val
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={1}
                    value={spec.ratios[1]}
                    onChange={(e) =>
                      set('ratios', [spec.ratios[0], Number(e.target.value), spec.ratios[2]])
                    }
                  />
                </label>
                <label>
                  test
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={1}
                    value={spec.ratios[2]}
                    onChange={(e) =>
                      set('ratios', [spec.ratios[0], spec.ratios[1], Number(e.target.value)])
                    }
                  />
                </label>
              </div>
              <div className="field row-2">
                <label>
                  随机种子
                  <input
                    type="number"
                    value={spec.seed}
                    onChange={(e) => set('seed', Number(e.target.value))}
                  />
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={spec.stratified}
                    onChange={(e) => set('stratified', e.target.checked)}
                  />
                  按类别分层（保证稀有类别在各 split 都出现）
                </label>
              </div>
            </>
          )}

          <div className="field">
            <label>图片处理</label>
            <div className="option-list inline">
              {(
                [
                  ['symlink', '软链接（省空间）'],
                  ['copy', '复制'],
                  ['none', '只出标签'],
                ] as const
              ).map(([v, label]) => (
                <label key={v} className={`option${spec.image_mode === v ? ' active' : ''}`}>
                  <input
                    type="radio"
                    name="imgmode"
                    checked={spec.image_mode === v}
                    onChange={() => set('image_mode', v)}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="field">
            <label className="check">
              <input
                type="checkbox"
                checked={spec.only_verified}
                onChange={(e) => set('only_verified', e.target.checked)}
              />
              只导出人工确认过的标注（训练集质量更高）
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={spec.include_empty}
                onChange={(e) => set('include_empty', e.target.checked)}
              />
              包含无标注的图片（作为背景负样本）
            </label>
          </div>

          <div className="field">
            <label>输出目录名</label>
            <input value={outName} onChange={(e) => setOutName(e.target.value)} />
          </div>

          <button type="button" className="btn-primary wide" disabled={busy} onClick={() => void runExport()}>
            {busy ? '导出中…' : '开始导出'}
          </button>
        </section>

        <section className="export-preview">
          <h2>预览</h2>
          {!preview ? (
            <div className="empty-hint small">正在计算…</div>
          ) : (
            <>
              <div className="preview-counts">
                <div>
                  <strong>{preview.counts.images ?? 0}</strong>
                  <span className="muted small">张图片</span>
                </div>
                <div>
                  <strong>{preview.counts.annotations ?? 0}</strong>
                  <span className="muted small">条标注</span>
                </div>
              </div>

              {Object.keys(preview.split_counts).length > 1 && (
                <div className="split-table">
                  <div className="split-head">
                    <span>split</span>
                    <span>图片数</span>
                    <span>标注数</span>
                  </div>
                  {Object.entries(preview.split_counts).map(([s, n]) => {
                    const anns = Object.values(preview.class_distribution[s] ?? {}).reduce(
                      (a, b) => a + b,
                      0,
                    )
                    return (
                      <div key={s} className="split-row">
                        <span>{s}</span>
                        <span>{n}</span>
                        <span className={anns === 0 ? 'err-inline' : ''}>{anns}</span>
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

              <details className="tree-box">
                <summary>产物结构</summary>
                <pre>{preview.tree.join('\n')}</pre>
              </details>
            </>
          )}

          {result && (
            <div className="result-box" ref={resultRef} role="status" aria-live="polite">
              <h3>导出完成</h3>
              <div>
                输出目录：<code>{result.out_dir}</code>
              </div>
              {result.counts_by_split && (
                <div className="muted small">
                  实际写入：
                  {Object.entries(result.counts_by_split)
                    .map(([k, v]) => `${k}=${v}`)
                    .join('，')}
                </div>
              )}
              {result.warnings.map((w, i) => (
                <div key={i} className="warn small">
                  ⚠️ {w}
                </div>
              ))}
              <details>
                <summary>产物文件（前 {result.sample_files.length} 个）</summary>
                <pre>{result.sample_files.join('\n')}</pre>
              </details>
            </div>
          )}

          {existing.length > 0 && (
            <div className="exports-history">
              <h3>历史导出</h3>
              {existing.map((e) => (
                <div key={e.name} className="history-row">
                  <span className="ellipsis">{e.name}</span>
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

/** 导出页入口：按项目媒体类型分流到图片导出或视频导出。 */
export default function ExportPage() {
  const { projectId = '' } = useParams()
  const [project, setProject] = useState<Project | null>(null)
  const [classes, setClasses] = useState<ClassLabel[]>([])
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    void (async () => {
      try {
        const data = await api.getProject(projectId)
        if (cancelled) return
        setProject(data.project)
        setClasses(data.project.classes ?? [])
        try {
          const cls = await api.listClasses(projectId)
          if (!cancelled) setClasses(cls.classes)
        } catch {
          /* 项目详情里通常已经带 classes */
        }
      } catch (e) {
        if (!cancelled) setError(errorText(e))
      }
    })()
    return () => {
      cancelled = true
    }
  }, [projectId])

  if (error) {
    return (
      <div className="page">
        <div className="err">{error}</div>
      </div>
    )
  }
  if (!project) {
    return (
      <div className="page">
        <div className="empty-hint">加载中…</div>
      </div>
    )
  }
  if (project.media_type === 'video') {
    return <VideoExportPanel projectId={projectId} project={project} classes={classes} />
  }
  return <ImageExportPage />
}
