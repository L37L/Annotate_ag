import { useCallback, useEffect, useMemo, useState } from 'react'

import { api, errorText } from '../api/client'
import type { ClassLabel, ImportClassRow, ImportPreview } from '../api/types'

interface FolderEntry {
  name: string
  path: string
  has_subdirs: boolean
}

interface FileEntry {
  name: string
  path: string
}

type MapMode = 'existing' | 'new' | 'skip'

type MapState = {
  mode: MapMode
  classId: number | null
  name: string
  nameEn: string
  /** class.txt 与标注 ID 对不上时，用户为这个源 ID 确认的名称 */
  sourceName: string
  /** 用户手动改过：重新预览时保留，不被建议覆盖 */
  touched: boolean
}

const PLACEHOLDER_CLASS = /^(class|category|label|cls)[_\-\s]?\d+$/i
const JUNK_CLASS_NAMES = new Set(['unused', 'unknown', 'none', '未使用', '忽略'])

function parentDir(path: string): string | undefined {
  const clean = path.replace(/\/+$/, '')
  const idx = clean.lastIndexOf('/')
  return idx > 0 ? clean.slice(0, idx) : undefined
}

function basename(path: string): string {
  const clean = path.replace(/\/+$/, '')
  return clean.slice(clean.lastIndexOf('/') + 1) || clean
}

function normName(value: string): string {
  return value.trim().toLowerCase().replace(/[\s_\-/]+/g, ' ')
}

function nameVariants(value: string): Set<string> {
  const n = normName(value)
  const out = new Set<string>()
  if (!n) return out
  out.add(n)
  if (n.length > 3 && n.endsWith('s') && !n.endsWith('ss')) out.add(n.slice(0, -1))
  return out
}

function classNameAliases(c: ClassLabel): string[] {
  return [c.name, c.name_en, ...(c.synonyms_json ?? [])].filter(Boolean)
}

function matchesClassName(c: ClassLabel, name: string): boolean {
  const targets = nameVariants(name)
  if (targets.size === 0) return false
  return classNameAliases(c).some((alias) => {
    for (const v of nameVariants(alias)) {
      if (targets.has(v)) return true
    }
    return false
  })
}

function isJunkClass(c: ClassLabel): boolean {
  const name = c.name.trim()
  return (
    PLACEHOLDER_CLASS.test(name) ||
    JUNK_CLASS_NAMES.has(name.toLowerCase())
  )
}

function isPlaceholderName(name: string): boolean {
  return !name.trim() || PLACEHOLDER_CLASS.test(name.trim())
}

function formatName(fmt: string): string {
  if (fmt === 'coco') return 'COCO'
  if (fmt === 'yolo-segment') return 'YOLO 分割'
  if (fmt === 'yolo-detect') return 'YOLO 检测框'
  return fmt
}

function classesFileLabel(preview: ImportPreview): string {
  const file = preview.classes_file
  if (!file) return '仅图片目录（没有标注文件）'
  if (preview.format === 'coco') return '类别来自 COCO categories'
  if (!file.path) return '没有找到类别文件'
  if (file.mode === 'explicit') return '类别文件写明了 ID，已精确对应'
  if (file.mode === 'plain') return '类别文件按 0 起行号对应 ID'
  if (file.mode === 'plain_1based') return '类别文件按 1 起行号对应 ID'
  if (file.mode === 'plain_untrusted') return '类别文件与标注 ID 对不上，需要确认'
  return '类别文件不可用'
}

/** 建议目标类别的名称若正好在 class.txt 候选里，就顺手把源名称也确认上。 */
function candidateForTarget(
  row: ImportClassRow,
  targetId: number | null,
  classes: ClassLabel[],
): string {
  if (targetId == null) return ''
  const target = classes.find((c) => c.id === targetId)
  if (!target) return ''
  return row.candidates.find((name) => matchesClassName(target, name)) ?? ''
}

function buildMapping(
  preview: ImportPreview,
  classes: ClassLabel[],
): Record<string, MapState> {
  const out: Record<string, MapState> = {}
  for (const row of preview.classes) {
    let sourceName = row.name_trusted ? row.name : ''
    // 上次导入时用户为这个源 ID 填过的名称，直接带出来，避免重复输入。
    if (!sourceName) sourceName = row.history?.source_name ?? ''
    if (row.suggested_class_id != null) {
      if (!sourceName) {
        sourceName = candidateForTarget(row, row.suggested_class_id, classes)
      }
      out[row.key] = {
        mode: 'existing',
        classId: row.suggested_class_id,
        name: '',
        nameEn: '',
        sourceName,
        touched: false,
      }
    } else if (row.suggested_name) {
      if (!sourceName) {
        const match = row.candidates.find(
          (name) => normName(name) === normName(row.suggested_name),
        )
        sourceName = match ?? row.suggested_name
      }
      out[row.key] = {
        mode: 'new',
        classId: null,
        name: row.suggested_name,
        nameEn: row.suggested_name,
        sourceName,
        touched: false,
      }
    } else {
      out[row.key] = {
        mode: 'skip',
        classId: null,
        name: '',
        nameEn: '',
        sourceName,
        touched: false,
      }
    }
  }
  return out
}

export interface ImportDialogProps {
  projectId: string
  classes: ClassLabel[]
  initialPath?: string
  onClose: () => void
  onImported: (result: unknown) => void
}

/**
 * 导入数据集已有标签。
 *
 * 设计重点：源类别 ID 的语义必须由人确认，不能按 class.txt 行号硬猜。
 * - 标准 YOLO 类别文件（行号=ID）直接带出名称并按 名称/name_en/同义词 匹配项目类别；
 * - 名称和 ID 对不上时只展示候选名称，要求用户选择，绝不生成 class_<id>；
 * - 本项目以前导入过的同一源 ID 会作为建议带出（可看到票数和冲突）。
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

  const [sourceOpen, setSourceOpen] = useState(true)
  const [browsePath, setBrowsePath] = useState<string | undefined>(undefined)
  const [entries, setEntries] = useState<FolderEntry[]>([])
  const [files, setFiles] = useState<FileEntry[]>([])
  const [parent, setParent] = useState<string | null>(null)
  const [browseOpen, setBrowseOpen] = useState(false)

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
    } catch (e) {
      setError(errorText(e))
    }
  }, [])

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
    void browse(initialPath ? parentDir(initialPath) : undefined)
    // 只在打开时定位一次
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  /** 项目类别下拉：真实类别在前，class_9/unused 这类占位类别排到最后。 */
  const orderedClasses = useMemo(() => {
    return [...classes].sort((a, b) => {
      const ja = isJunkClass(a) ? 1 : 0
      const jb = isJunkClass(b) ? 1 : 0
      if (ja !== jb) return ja - jb
      return a.id - b.id
    })
  }, [classes])

  const doPreview = async () => {
    if (!path.trim()) {
      setError('请填写服务器上的标签文件或数据集目录')
      return
    }
    setBusy(true)
    setError('')
    try {
      const data = await api.previewDatasetImport(projectId, {
        path: path.trim(),
        format,
        classes_path: classesPath.trim() || undefined,
      })
      setPreview(data)
      setMapping((prev) => {
        const next = buildMapping(data, classes)
        // 同一路径重新预览（例如补了类别文件）时，保留用户已经改过的行。
        for (const key of Object.keys(next)) {
          if (prev[key]?.touched) next[key] = prev[key]
        }
        return next
      })
      setSourceOpen(false)
      setBrowseOpen(false)
      setClassBrowserOpen(false)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const doImport = async () => {
    if (!preview) return
    const hasLabels = preview.mode !== 'images_only' && (preview.classes?.length ?? 0) > 0
    const classMap: Record<string, unknown> = {}
    const sourceNames: Record<string, string> = {}
    let blocked = 0
    if (hasLabels) {
      for (const row of preview.classes) {
        const m = mapping[row.key]
        if (!m || m.mode === 'skip') {
          classMap[row.key] = { skip: true }
          continue
        }
        const sourceName = m.sourceName.trim()
        if (sourceName) sourceNames[row.key] = sourceName
        if (m.mode === 'existing' && m.classId != null) {
          classMap[row.key] = { class_id: m.classId }
        } else if (m.mode === 'new' && m.name.trim()) {
          classMap[row.key] = {
            new: {
              name: m.name.trim(),
              name_en: m.nameEn.trim() || m.name.trim(),
            },
          }
        } else {
          blocked += 1
        }
      }
    }
    if (blocked > 0) {
      setError(`还有 ${blocked} 个源类别没有选定目标类别，或新建类别还没填名称`)
      return
    }
    if (hasLabels && !Object.values(classMap).some((v) => !(v as { skip?: boolean }).skip)) {
      setError('至少保留一个类别')
      return
    }
    setBusy(true)
    setError('')
    try {
      const res = await api.runDatasetImport(projectId, {
        path: path.trim(),
        format,
        classes_path: classesPath.trim() || undefined,
        class_map: hasLabels ? classMap : {},
        source_names: hasLabels ? sourceNames : {},
        replace_existing: replaceExisting,
      })
      onImported(res)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const setMap = (key: string, patch: Partial<MapState>) => {
    setMapping((prev) => ({
      ...prev,
      [key]: { ...prev[key], ...patch, touched: true },
    }))
  }

  /** 用户为源 ID 选名称：能匹配上项目类别就自动对齐，匹配不上才预填新建。 */
  const setSourceName = (row: ImportClassRow, value: string) => {
    setMapping((prev) => {
      const m = prev[row.key]
      const next: MapState = { ...m, sourceName: value, touched: true }
      const match = orderedClasses.find(
        (c) => !isJunkClass(c) && matchesClassName(c, value),
      )
      if (match) {
        next.mode = 'existing'
        next.classId = match.id
      } else if (value.trim() && (m.mode === 'skip' || m.mode === 'new')) {
        next.mode = 'new'
        const keepTyped = m.mode === 'new' && m.name.trim() && m.name !== m.sourceName
        if (!keepTyped) {
          next.name = value.trim()
          next.nameEn = value.trim()
        }
      }
      return { ...prev, [row.key]: next }
    })
  }

  const applySuggestions = () => {
    if (!preview) return
    setMapping(buildMapping(preview, classes))
    setError('')
  }

  const skipUnresolved = () => {
    if (!preview) return
    setMapping((prev) => {
      const next = { ...prev }
      for (const row of preview.classes) {
        const m = next[row.key]
        if (m && m.mode === 'new' && !m.name.trim()) {
          next[row.key] = { ...m, mode: 'skip', classId: null, touched: true }
        }
      }
      return next
    })
  }

  const stats = useMemo(() => {
    let existing = 0
    let creating = 0
    let skipped = 0
    let missing = 0
    for (const row of preview?.classes ?? []) {
      const m = mapping[row.key]
      if (!m || m.mode === 'skip') {
        skipped += 1
        continue
      }
      if (m.mode === 'existing') {
        existing += 1
        if (m.classId == null) missing += 1
      } else {
        creating += 1
        if (!m.name.trim()) missing += 1
      }
    }
    return { existing, creating, skipped, missing }
  }, [preview, mapping])

  const classesFile = preview?.classes_file
  const isYolo = preview != null && preview.format !== 'coco'
  const untrusted = isYolo && classesFile?.mode === 'plain_untrusted'
  const noClassFile = isYolo && classesFile?.mode === 'none'
  const trustNote = preview ? classesFileLabel(preview) : ''
  const fileNoteWarn = untrusted || noClassFile
  const hasLabels = preview != null && preview.mode !== 'images_only' && (preview.classes?.length ?? 0) > 0
  const ds = preview?.dataset

  return (
    <div className="modal-backdrop" onClick={busy ? undefined : onClose}>
      <div className="modal import-modal" onClick={(e) => e.stopPropagation()}>
        <div className="import-head">
          <div>
            <h2>导入数据</h2>
            <p className="muted small">
              选择数据集目录、COCO/YOLO 标注文件或纯图片目录：新的图片会先加入项目，
              标注文件随后导入；已有图片只导入标签。预览确认后一次完成。
            </p>
          </div>
          <button type="button" className="btn-ghost tiny" disabled={busy} onClick={onClose}>
            关闭
          </button>
        </div>

        {preview && !sourceOpen ? (
          <div className="import-source-summary">
            <span className="ellipsis grow" title={preview.path}>{preview.path}</span>
            <span className="chip">{formatName(preview.format)}</span>
            {preview.format !== 'coco' && (
              <span className={`chip ${untrusted ? 'warn' : ''}`} title={classesFile?.path}>
                {basename(classesFile?.path || '') || '无类别文件'}
              </span>
            )}
            <button type="button" className="btn-ghost tiny" disabled={busy} onClick={() => setSourceOpen(true)}>
              修改数据源
            </button>
          </div>
        ) : (
          <div className="import-source">
            <label className="field">
              图片目录 / 数据集 / 标签文件（服务器路径）
              <div className="row-input">
                <input
                  value={path}
                  onChange={(e) => { setPath(e.target.value); setPreview(null) }}
                  placeholder="/data/dataset/instances.json 或 /data/dataset/label_image"
                />
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    const next = !browseOpen
                    setBrowseOpen(next)
                    if (next) void browse(parentDir(path) || undefined)
                  }}
                >
                  {browseOpen ? '收起' : '浏览…'}
                </button>
              </div>
            </label>

            {browseOpen && (
              <div className="browser-mini">
                <div className="browser-head">
                  <button type="button" disabled={!parent} onClick={() => parent && void browse(parent)}>
                    ↑ 上级
                  </button>
                  <span className="muted small ellipsis">{browsePath}</span>
                </div>
                <div className="browser-list mini">
                  {entries.map((d) => (
                    <div key={d.path} className="import-browser-row">
                      <button
                        type="button"
                        className="browser-row grow"
                        onClick={() => { void browse(d.path); setPath(d.path); setPreview(null) }}
                      >
                        📁 {d.name}
                      </button>
                      <button
                        type="button"
                        className="btn-ghost tiny"
                        onClick={() => { setPath(d.path); setPreview(null) }}
                      >
                        选此目录
                      </button>
                    </div>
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
                      <div className="empty-hint small">没有子目录或 COCO JSON</div>
                    )}
                </div>
              </div>
            )}

            <div className="row-2">
              <label className="field">
                格式
                <select value={format} onChange={(e) => { setFormat(e.target.value); setPreview(null) }}>
                  <option value="auto">自动识别</option>
                  <option value="coco">COCO JSON</option>
                  <option value="yolo">YOLO（detect/segment 自动判断）</option>
                </select>
              </label>
              <label className="field">
                类别文件（YOLO 可选，留空自动查找）
                <div className="row-input">
                  <input
                    value={classesPath}
                    onChange={(e) => { setClassesPath(e.target.value); setPreview(null) }}
                    placeholder="classes.txt / class.txt / data.yaml"
                  />
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => void browseClassFiles(parentDir(path))}
                  >
                    浏览…
                  </button>
                </div>
              </label>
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
                    收起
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
                  {classFiles
                    .filter((f) => /\.(txt|ya?ml|json|names)$/i.test(f.name))
                    .map((f) => (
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
                  {classDirs.length === 0 &&
                    classFiles.filter((f) => /\.(txt|ya?ml|json|names)$/i.test(f.name)).length === 0 && (
                      <div className="empty-hint small">没有子目录或类别文件</div>
                    )}
                </div>
              </div>
            )}

            <div className="modal-actions">
              <button type="button" className="btn-primary" disabled={busy} onClick={() => void doPreview()}>
                {busy ? '解析中…' : '预览解析结果'}
              </button>
            </div>
          </div>
        )}

        {error && <div className="err small">{error}</div>}

        {preview && (
          <div className="import-preview">
            <div className="chips">
              {preview.mode === 'images_only' ? (
                <>
                  <span className="chip">仅图片（无标注文件）</span>
                  <span className="chip">将新增 {ds?.new_images ?? 0} 张</span>
                  <span className="chip">已有 {ds?.existing_images ?? 0} 张</span>
                </>
              ) : (
                <>
                  <span className="chip">格式 {formatName(preview.format)}</span>
                  <span className={`chip ${ds?.new_images ? 'ok' : ''}`}>新增图片 {ds?.new_images ?? 0}</span>
                  <span className="chip">已有图片 {ds?.existing_images ?? preview.images_matched}</span>
                  <span className="chip">有标注 {preview.images_with_annotations}</span>
                  <span className="chip">负样本 {preview.images_without_annotations}</span>
                  <span className="chip">标注 {preview.annotations}</span>
                  <span className={`chip ${preview.mapping_suggestions.unresolved ? 'warn' : 'ok'}`}>
                    {preview.classes.length} 个源类别
                  </span>
                </>
              )}
            </div>
            {preview.mode === 'images_only' && (
              <div className="muted small">
                只添加图片，不导入标签。{ds?.new_images ? `确认后将在项目根/额外来源中登记 ${ds.new_images} 张新图。` : '项目里已有这些图片。'}
              </div>
            )}
            {ds?.note && preview.mode === 'images_only' && (
              <div className="muted small">识别说明：{ds.note}</div>
            )}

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

            {hasLabels && (
              <>
            <div className={`import-file-note ${fileNoteWarn ? 'warn' : ''}`}>
              <div>
                <strong>{trustNote}</strong>
                {classesFile?.path && <span className="muted small"> · {classesFile.path}</span>}
              </div>
              {classesFile?.note && <div className="small">{classesFile.note}</div>}
              {untrusted && (
                <div className="small">
                  {classesFile?.name_count ?? 0} 个名称已作为候选放在下面；请逐个确认源 ID 对应哪个名称。
                  也可以换一个带 ID 的类别文件（例如 <code>1: boat</code>）。
                  确认一次后，下次导入同一数据集会自动沿用本次映射。
                </div>
              )}
              {noClassFile && (
                <div className="small">
                  下面只显示源 ID；请在「源类别」里填写名称，或在目标下拉里直接选择对应的项目类别。
                </div>
              )}
            </div>

            {preview.warnings
              .filter((w) => {
                const note = classesFile?.note ?? ''
                // 类别文件说明已经在上面单独展示，避免同一条提示出现两次。
                return !note || !w.includes(note)
              })
              .map((w) => (
                <div key={w} className="warn small">{w}</div>
              ))}

            {preview.existing_import && (
              <div className="import-existing">
                项目已有导入批次「{preview.existing_import.name}」
                （{preview.existing_import.annotation_count} 条 / {preview.existing_import.image_count} 张）。
                重新导入会替换未编辑的旧标签，人工改过的标注会保留。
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

              </>
            )}
            {hasLabels && (
              <>
            <div className="import-align-head">
              <div>
                <strong>类别对齐</strong>
                <span className="muted small">
                  {' '}源 ID → 项目类别。目标下拉里会显示英文提示词，方便和模型推理类别核对。
                </span>
              </div>
              <div className="import-align-actions">
                <button type="button" className="btn-ghost tiny" onClick={applySuggestions}>
                  按建议填充
                </button>
                <button type="button" className="btn-ghost tiny" onClick={skipUnresolved}>
                  未确认的设为跳过
                </button>
              </div>
            </div>

            <table className="import-table import-align-table">
              <thead>
                <tr>
                  <th>源类别</th>
                  <th>标注数</th>
                  <th>目标类别</th>
                  <th>检查 / 说明</th>
                </tr>
              </thead>
              <tbody>
                {preview.classes.map((row) => {
                  const m = mapping[row.key] ?? {
                    mode: 'skip' as const,
                    classId: null,
                    name: '',
                    nameEn: '',
                    sourceName: '',
                    touched: false,
                  }
                  const target = orderedClasses.find((c) => c.id === m.classId) ?? null
                  const sourceLabel = m.sourceName.trim()
                  const targetValue =
                    m.mode === 'skip' ? '__skip__' : m.mode === 'new' ? '__new__' : String(m.classId ?? '')
                  const mismatch =
                    m.mode === 'existing' && target && sourceLabel &&
                    !matchesClassName(target, sourceLabel)
                  const newNameMissing = m.mode === 'new' && !m.name.trim()
                  const newNamePlaceholder = m.mode === 'new' && isPlaceholderName(m.name)
                  // 后端 find_or_create_class 会按 name/name_en 复用已有类别；
                  // 这里提前告诉用户，避免“以为新建了、实际合并到旧类别”。
                  const newClassMatch = m.mode === 'new'
                    ? orderedClasses.find(
                        (c) => !isJunkClass(c) && (
                          matchesClassName(c, m.name) || matchesClassName(c, m.nameEn)
                        ),
                      ) ?? null
                    : null
                  const hist = row.history
                  return (
                    <tr
                      key={row.key}
                      className={`${untrusted && !sourceLabel ? 'needs-attention' : ''}`}
                    >
                      <td>
                        <div className="import-source-id">ID {row.source_id ?? row.key}</div>
                        <div className="import-source-name">
                          <input
                            list={row.candidates.length ? `import-names-${row.key}` : undefined}
                            value={m.sourceName}
                            onChange={(e) => setSourceName(row, e.target.value)}
                            placeholder={
                              row.candidates.length
                                ? `从 ${row.candidates.length} 个候选里选择或输入`
                                : '填写源类别名'
                            }
                            title={row.candidates.length ? row.candidates.join(' / ') : undefined}
                          />
                          {row.name_trusted && (
                            <span className="import-badge">
                              {row.name_source === 'coco'
                                ? 'COCO 类别'
                                : row.name_source === 'explicit'
                                  ? '文件写明 ID'
                                  : '来自类别文件'}
                            </span>
                          )}
                          {row.candidates.length > 0 && (
                            <datalist id={`import-names-${row.key}`}>
                              {row.candidates.map((name) => (
                                <option key={name} value={name} />
                              ))}
                            </datalist>
                          )}
                        </div>
                        {hist && (hist.name || hist.source_name) && (
                          <div className={`small ${hist.conflict ? 'warn' : 'muted'}`}>
                            {hist.name
                              ? `上次导入 → ${hist.name}${
                                  hist.total > 0
                                    ? `（${hist.votes}/${hist.total}${hist.conflict ? '，有冲突' : ''}）`
                                    : ''
                                }`
                              : `上次使用的源名称：${hist.source_name}`}
                          </div>
                        )}
                      </td>
                      <td>
                        {row.count}
                        <div className="muted small">
                          {preview.annotations
                            ? `${Math.round((row.count / preview.annotations) * 100)}%`
                            : ''}
                        </div>
                      </td>
                      <td>
                        <select
                          value={targetValue}
                          onChange={(e) => {
                            const value = e.target.value
                            if (value === '__skip__') {
                              setMap(row.key, { mode: 'skip', classId: null })
                            } else if (value === '__new__') {
                              const fallback = sourceLabel || row.name || hist?.name || ''
                              setMap(row.key, {
                                mode: 'new',
                                classId: null,
                                name: m.name || fallback,
                                nameEn: m.nameEn || fallback,
                              })
                            } else {
                              setMap(row.key, { mode: 'existing', classId: Number(value) })
                            }
                          }}
                        >
                          <option value="__skip__">跳过（不导入）</option>
                          {orderedClasses.map((c) => (
                            <option key={c.id} value={c.id}>
                              {c.name}
                              {c.name_en ? ` · ${c.name_en}` : ''}
                              {isJunkClass(c) ? '（占位/未使用）' : ''}
                            </option>
                          ))}
                          <option value="__new__">＋ 新建类别…</option>
                        </select>
                        {m.mode === 'new' && (
                          <div className="import-new-class">
                            <input
                              value={m.name}
                              onChange={(e) => setMap(row.key, { name: e.target.value })}
                              placeholder="类别名（中文）"
                            />
                            <input
                              value={m.nameEn}
                              onChange={(e) => setMap(row.key, { nameEn: e.target.value })}
                              placeholder="英文提示词（模型推理用）"
                            />
                          </div>
                        )}
                      </td>
                      <td>
                        {m.mode === 'skip' && (
                          <span className="muted small">
                            不导入这个源类别的标注。
                            {untrusted && !sourceLabel && row.candidates.length > 0 &&
                              ' 还没有确认源名称，直接导入容易语义错位。'}
                          </span>
                        )}
                        {m.mode === 'existing' && (
                          <div className="small">
                            {!sourceLabel ? (
                              <span className="warn">
                                源名称未确认，无法核对语义；建议从类别文件候选里选一个。
                              </span>
                            ) : mismatch ? (
                              <span className="warn">
                                源名称「{sourceLabel}」与目标「{target?.name}」不一致，请确认不是误对齐。
                              </span>
                            ) : (
                              <span className="ok-text">已和项目类别对齐。</span>
                            )}
                            {target && isJunkClass(target) && (
                              <div className="warn">
                                目标是占位/未使用类别，建议改成真实的模型推理类别。
                              </div>
                            )}
                          </div>
                        )}
                        {m.mode === 'new' && (
                          <div className="small">
                            {newNameMissing ? (
                              <span className="warn">新建类别还没填名称，无法导入。</span>
                            ) : newNamePlaceholder ? (
                              <span className="warn">
                                不要用 class_9 这类占位名；它和模型推理类别对不上。
                              </span>
                            ) : newClassMatch ? (
                              <span className="muted">
                                项目已有「{newClassMatch.name}
                                {newClassMatch.name_en ? ` · ${newClassMatch.name_en}` : ''}」，
                                导入时会复用该类别，不会重复新建。
                              </span>
                            ) : (
                              <span className="muted">
                                将新建类别「{m.name.trim()}」，并加入模型推理类别。
                              </span>
                            )}
                          </div>
                        )}
                        {m.mode === 'existing' && row.suggested_source === 'name' &&
                          m.classId === row.suggested_class_id && (
                            <div className="muted small">按名称自动匹配</div>
                          )}
                        {m.mode === 'existing' && row.suggested_source === 'history' &&
                          m.classId === row.suggested_class_id && (
                            <div className="muted small">沿用上次导入</div>
                          )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>

            <div className="import-checkbar">
              <span className="chip">映射现有 {stats.existing}</span>
              <span className="chip">新建 {stats.creating}</span>
              <span className="chip">跳过 {stats.skipped}</span>
              {stats.missing > 0 && (
                <span className="chip warn">待确认 {stats.missing}</span>
              )}
              <span className="grow" />
              <span className="muted small">
                {stats.existing + stats.creating} 个源类别会写入标注
              </span>
            </div>

            {stats.missing > 0 && (
              <div className="warn small">
                还有 {stats.missing} 个源类别没有选定目标或填写新类别名。
                请先处理，或点「未确认的设为跳过」。
              </div>
            )}

              </>
            )}
            <div className="modal-actions">
              <button type="button" className="btn-ghost" disabled={busy} onClick={onClose}>
                取消
              </button>
              <button
                type="button"
                className="btn-primary"
                disabled={busy || (hasLabels
                  ? (stats.missing > 0 || stats.existing + stats.creating === 0)
                  : (ds?.new_images ?? 0) === 0)}
                onClick={() => void doImport()}
              >
                {busy
                  ? '导入中…'
                  : hasLabels
                    ? `确认导入${ds?.new_images ? `（新增 ${ds.new_images} 张图片 + ${stats.existing + stats.creating} 个类别）` : ` ${stats.existing + stats.creating} 个类别`}`
                    : `确认添加 ${ds?.new_images ?? 0} 张图片`}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
