import { useCallback, useEffect, useState } from 'react'

import { api, errorText } from '../api/client'
import type { ClassLabel, ImportBatch, ImportPreview } from '../api/types'

interface FolderEntry {
  name: string
  path: string
  has_subdirs: boolean
}

interface FileEntry {
  name: string
  path: string
}

function parentDir(path: string): string | undefined {
  const clean = path.replace(/\/+$/, '')
  const idx = clean.lastIndexOf('/')
  return idx > 0 ? clean.slice(0, idx) : undefined
}

type MapState = {
  mode: 'existing' | 'new' | 'skip'
  classId: number | null
  name: string
  nameEn: string
}

export interface ImportDialogProps {
  projectId: string
  classes: ClassLabel[]
  initialPath?: string
  onClose: () => void
  onImported: (batch: ImportBatch) => void
}

/**
 * 导入数据集已有标签。
 *
 * 预览只解析、不写库；确认后由后端 staging → 激活。
 * 类别映射必须显式确认，避免把源类别悄悄导到错误类别。
 */
export default function ImportDialog({
  projectId,
  classes,
  initialPath = '',
  onClose,
  onImported,
}: ImportDialogProps) {
  const [path, setPath] = useState(initialPath)
  const [format, setFormat] = useState('auto')
  const [preview, setPreview] = useState<ImportPreview | null>(null)
  const [mapping, setMapping] = useState<Record<string, MapState>>({})
  const [replaceExisting, setReplaceExisting] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [classesPath, setClassesPath] = useState('')
  const [browsePath, setBrowsePath] = useState<string | undefined>(undefined)
  const [entries, setEntries] = useState<FolderEntry[]>([])
  const [files, setFiles] = useState<FileEntry[]>([])
  const [parent, setParent] = useState<string | null>(null)
  const [classBrowserOpen, setClassBrowserOpen] = useState(false)
  const [classPath, setClassPath] = useState<string | undefined>(undefined)
  const [classDirs, setClassDirs] = useState<FolderEntry[]>([])
  const [classFiles, setClassFiles] = useState<FileEntry[]>([])
  const [classParent, setClassParent] = useState<string | null>(null)

  const browse = useCallback(async (p?: string) => {
    try {
      const data = await api.browse(p, true)
      setEntries(data.dirs)
      setFiles(data.files ?? [])
      setParent(data.parent)
      setBrowsePath(data.path)
      if (!path) setPath(data.path)
    } catch (e) {
      setError(errorText(e))
    }
  }, [path])

  const browseClassFiles = useCallback(async (p?: string) => {
    try {
      const data = await api.browse(p, true)
      setClassDirs(data.dirs)
      setClassFiles(data.files ?? [])
      setClassParent(data.parent)
      setClassPath(data.path)
      setClassBrowserOpen(true)
    } catch (e) {
      setError(errorText(e))
    }
  }, [])

  useEffect(() => {
    void browse(initialPath || undefined)
    // 只在打开时定位一次
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const doPreview = async () => {
    if (!path.trim()) {
      setError('请填写服务器上的标签文件或数据集目录')
      return
    }
    setBusy(true)
    setError('')
    try {
      const data = await api.previewImport(projectId, {
        path: path.trim(),
        format,
        classes_path: classesPath.trim() || undefined,
      })
      setPreview(data)
      const next: Record<string, MapState> = {}
      for (const row of data.classes) {
        const suggested = row.suggested_class_id
        next[row.key] = suggested != null
          ? { mode: 'existing', classId: suggested, name: row.name, nameEn: '' }
          : { mode: 'new', classId: null, name: row.name, nameEn: row.name }
      }
      setMapping(next)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const doImport = async () => {
    if (!preview) return
    const classMap: Record<string, unknown> = {}
    for (const row of preview.classes) {
      const m = mapping[row.key]
      if (!m || m.mode === 'skip') {
        classMap[row.key] = { skip: true }
      } else if (m.mode === 'existing' && m.classId != null) {
        classMap[row.key] = { class_id: m.classId }
      } else if (m.mode === 'new' && m.name.trim()) {
        classMap[row.key] = {
          new: { name: m.name.trim(), name_en: m.nameEn.trim() || m.name.trim() },
        }
      } else {
        classMap[row.key] = { skip: true }
      }
    }
    if (!Object.values(classMap).some((v) => !(v as { skip?: boolean }).skip)) {
      setError('至少保留一个类别')
      return
    }
    setBusy(true)
    setError('')
    try {
      const res = await api.runImport(projectId, {
        path: path.trim(),
        format,
        classes_path: classesPath.trim() || undefined,
        class_map: classMap,
        replace_existing: replaceExisting,
      })
      onImported(res.import)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const setMap = (key: string, patch: Partial<MapState>) => {
    setMapping((prev) => ({ ...prev, [key]: { ...prev[key], ...patch } }))
  }

  return (
    <div className="modal-backdrop" onClick={busy ? undefined : onClose}>
      <div className="modal import-modal" onClick={(e) => e.stopPropagation()}>
        <h2>导入已有标签</h2>
        <p className="muted small">
          支持 COCO JSON、YOLO detect / segment。导入后标签是正式标注，可编辑、可导出；
          需要与新推理对比时再建“对比任务”。
        </p>

        <label className="field">
          标签文件 / 数据集目录（服务器路径）
          <input
            value={path}
            onChange={(e) => { setPath(e.target.value); setPreview(null) }}
            placeholder="/data/dataset/instances.json 或 /data/dataset"
          />
        </label>

        <div className="row-2">
          <label className="field">
            格式
            <select value={format} onChange={(e) => { setFormat(e.target.value); setPreview(null) }}>
              <option value="auto">自动识别</option>
              <option value="coco">COCO JSON</option>
              <option value="yolo">YOLO（detect/segment 自动按行判断）</option>
            </select>
          </label>
          <div className="field">
            目录浏览
            <div className="browser-mini">
              <div className="browser-head">
                <button type="button" disabled={!parent} onClick={() => parent && void browse(parent)}>
                  ↑ 上级
                </button>
                <span className="muted small ellipsis">{browsePath}</span>
              </div>
              <div className="browser-list mini">
                {entries.map((d) => (
                  <button
                    type="button"
                    key={d.path}
                    className="browser-row"
                    onClick={() => { void browse(d.path); setPath(d.path); setPreview(null) }}
                  >
                    📁 {d.name}
                  </button>
                ))}
                {files
                  .filter((f) => f.name.toLowerCase().endsWith('.json'))
                  .map((f) => (
                    <button
                      type="button"
                      key={f.path}
                      className="browser-row"
                      onClick={() => { setPath(f.path); setPreview(null) }}
                    >
                      📄 {f.name}
                    </button>
                  ))}
                {entries.length === 0 &&
                  files.filter((f) => f.name.toLowerCase().endsWith('.json')).length === 0 && (
                    <div className="empty-hint small">没有子目录或标签文件</div>
                  )}
              </div>
            </div>
          </div>
        </div>

        <label className="field">
          类别文件（YOLO 可选）
          <div className="row-2 tight">
            <input
              value={classesPath}
              onChange={(e) => { setClassesPath(e.target.value); setPreview(null) }}
              placeholder="/data/dataset/classes.txt 或 data.yaml"
            />
            <button
              type="button"
              className="btn-ghost"
              onClick={() => void browseClassFiles(parentDir(path))}
            >
              浏览类别文件
            </button>
          </div>
        </label>
        <div className="muted small">
          YOLO 目录里没有 classes.txt / data.yaml 时可不填：类别先用 class_&lt;id&gt;
          占位，在下方映射表改成项目类别即可。支持每行一个名称，或 <code>0: ship</code> 这种带 id 的写法。
        </div>

        {classBrowserOpen && (
          <div className="browser-mini">
            <div className="browser-head">
              <button
                type="button"
                disabled={!classParent}
                onClick={() => classParent && void browseClassFiles(classParent)}
              >
                ↑ 上级
              </button>
              <span className="muted small ellipsis">{classPath}</span>
              <button type="button" className="btn-ghost tiny" onClick={() => setClassBrowserOpen(false)}>
                关闭
              </button>
            </div>
            <div className="browser-list mini">
              {classDirs.map((d) => (
                <button
                  type="button"
                  key={d.path}
                  className="browser-row"
                  onClick={() => void browseClassFiles(d.path)}
                >
                  📁 {d.name}
                </button>
              ))}
              {classFiles.map((f) => (
                <button
                  type="button"
                  key={f.path}
                  className="browser-row"
                  onClick={() => {
                    setClassesPath(f.path)
                    setClassBrowserOpen(false)
                    setPreview(null)
                  }}
                >
                  📄 {f.name}
                </button>
              ))}
              {classDirs.length === 0 && classFiles.length === 0 && (
                <div className="empty-hint small">没有子目录或类别文件</div>
              )}
            </div>
          </div>
        )}

        <div className="modal-actions">
          <button type="button" className="btn-ghost" disabled={busy} onClick={() => void doPreview()}>
            {busy && !preview ? '解析中…' : '预览'}
          </button>
        </div>

        {error && <div className="err small">{error}</div>}

        {preview && (
          <div className="import-preview">
            <div className="chips">
              <span className="chip">格式 {preview.format}</span>
              <span className="chip">匹配图片 {preview.images_matched}</span>
              <span className="chip">有标注 {preview.images_with_annotations}</span>
              <span className="chip">负样本 {preview.images_without_annotations}</span>
              <span className="chip">标注 {preview.annotations}</span>
            </div>
            {Object.keys(preview.splits).length > 1 && (
              <div className="muted small">
                划分：{Object.entries(preview.splits).map(([k, v]) => `${k}=${v}`).join(' · ')}
              </div>
            )}
            {Object.keys(preview.skipped).length > 0 && (
              <div className="muted small">
                跳过：{Object.entries(preview.skipped).map(([k, v]) => `${k}=${v}`).join(' · ')}
              </div>
            )}
            {preview.warnings.map((w) => (
              <div key={w} className="warn small">{w}</div>
            ))}
            {preview.existing_import && (
              <div className="warn small">
                项目已有导入批次“{preview.existing_import.name}”
                （{preview.existing_import.annotation_count} 条 / {preview.existing_import.image_count} 张）。
                重新导入会替换未编辑的旧标签；已人工编辑的标注会保留。
                <label className="inline-check">
                  <input
                    type="checkbox"
                    checked={replaceExisting}
                    onChange={(e) => setReplaceExisting(e.target.checked)}
                  />
                  替换旧批次
                </label>
              </div>
            )}

            <table className="import-table">
              <thead>
                <tr>
                  <th>源类别</th>
                  <th>数量</th>
                  <th>导入为</th>
                  <th>项目类别 / 新名称</th>
                </tr>
              </thead>
              <tbody>
                {preview.classes.map((row) => {
                  const m = mapping[row.key] ?? {
                    mode: 'skip' as const, classId: null, name: row.name, nameEn: row.name,
                  }
                  return (
                    <tr key={row.key}>
                      <td>
                        <div>{row.name}</div>
                        <div className="muted small">{row.key}</div>
                      </td>
                      <td>{row.count}</td>
                      <td>
                        <select
                          value={m.mode}
                          onChange={(e) => setMap(row.key, { mode: e.target.value as MapState['mode'] })}
                        >
                          <option value="existing">映射到现有</option>
                          <option value="new">新建类别</option>
                          <option value="skip">跳过</option>
                        </select>
                      </td>
                      <td>
                        {m.mode === 'existing' && (
                          <select
                            value={m.classId ?? ''}
                            onChange={(e) => setMap(row.key, { classId: Number(e.target.value) })}
                          >
                            <option value="">选择类别…</option>
                            {classes.map((c) => (
                              <option key={c.id} value={c.id}>{c.name}</option>
                            ))}
                          </select>
                        )}
                        {m.mode === 'new' && (
                          <div className="row-2 tight">
                            <input
                              value={m.name}
                              onChange={(e) => setMap(row.key, { name: e.target.value })}
                              placeholder="显示名"
                            />
                            <input
                              value={m.nameEn}
                              onChange={(e) => setMap(row.key, { nameEn: e.target.value })}
                              placeholder="英文提示词"
                            />
                          </div>
                        )}
                        {m.mode === 'skip' && <span className="muted small">不导入</span>}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>

            <div className="modal-actions">
              <button type="button" className="btn-ghost" disabled={busy} onClick={onClose}>
                取消
              </button>
              <button type="button" className="btn-primary" disabled={busy} onClick={() => void doImport()}>
                {busy ? '导入中（写入 staging 并激活）…' : '确认导入'}
              </button>
            </div>
          </div>
        )}

        {!preview && (
          <div className="modal-actions">
            <button type="button" className="btn-ghost" onClick={onClose}>取消</button>
          </div>
        )}
      </div>
    </div>
  )
}
