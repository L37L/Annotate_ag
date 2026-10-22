import { useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type { Project } from '../api/types'
import { formatTime, colorForName } from '../utils/format'

export default function ProjectsPage() {
  const nav = useNavigate()
  const [projects, setProjects] = useState<Project[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [showNew, setShowNew] = useState(false)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const data = await api.listProjects()
      setProjects(data.projects)
      setError('')
    } catch (e) {
      setError(errorText(e))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  return (
    <div className="page">
      <header className="page-head">
        <h1>Annotate_ag</h1>
        <p className="muted">自然语言驱动的视觉标注 Agent</p>
        <button type="button" className="btn-primary" onClick={() => setShowNew(true)}>
          新建项目
        </button>
      </header>

      {error && <div className="err">{error}</div>}

      {loading ? (
        <div className="empty-hint">加载中…</div>
      ) : projects.length === 0 ? (
        <div className="empty-hint">
          还没有项目。新建一个，指向存放图片的文件夹即可开始。
        </div>
      ) : (
        <div className="project-grid">
          {projects.map((p) => {
            const counts = p.image_counts ?? {}
            const total = Object.values(counts).reduce((a, b) => a + b, 0)
            const annotated = (counts.auto ?? 0) + (counts.manual ?? 0) + (counts.verified ?? 0)
            const pct = total ? Math.round((annotated / total) * 100) : 0
            return (
              <button
                type="button"
                key={p.id}
                className="project-card"
                onClick={() => nav(`/p/${p.id}`)}
              >
                <div className="project-name">{p.name}</div>
                <div className="muted small ellipsis" title={p.root_dir}>
                  {p.root_dir || '（未设置图片目录）'}
                </div>
                <div className="progress-line">
                  <div className="progress-bar">
                    <div className="progress-fill" style={{ width: `${pct}%` }} />
                  </div>
                  <span className="small">
                    {annotated}/{total} 张已标注（{pct}%）
                  </span>
                </div>
                <div className="class-chips">
                  {(p.classes ?? []).slice(0, 6).map((c) => (
                    <span key={c.id} className="chip" style={{ borderColor: c.color }}>
                      <span className="dot" style={{ background: c.color }} />
                      {c.name}
                    </span>
                  ))}
                  {(p.classes ?? []).length === 0 && (
                    <span className="muted small">还没有类别</span>
                  )}
                </div>
                <div className="muted small">更新于 {formatTime(p.updated_at)}</div>
              </button>
            )
          })}
        </div>
      )}

      {showNew && (
        <NewProjectDialog
          onClose={() => setShowNew(false)}
          onCreated={(id) => nav(`/p/${id}`)}
        />
      )}
    </div>
  )
}

// --------------------------------------------------------------------------- //

interface FolderEntry {
  name: string
  path: string
  has_subdirs: boolean
}

function NewProjectDialog({
  onClose,
  onCreated,
}: {
  onClose: () => void
  onCreated: (projectId: string) => void
}) {
  const [name, setName] = useState('')
  const [dir, setDir] = useState('')
  const [browsePath, setBrowsePath] = useState<string | undefined>(undefined)
  const [entries, setEntries] = useState<FolderEntry[]>([])
  const [parent, setParent] = useState<string | null>(null)
  const [imageHere, setImageHere] = useState(0)
  const [roots, setRoots] = useState<string[]>([])
  const [className, setClassName] = useState('')
  const [classEn, setClassEn] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const browse = useCallback(async (path?: string) => {
    try {
      const data = await api.browse(path)
      setEntries(data.dirs)
      setParent(data.parent)
      setBrowsePath(data.path)
      setImageHere(data.image_count_here)
      setRoots(data.roots)
      if (!path) setDir(data.path)
    } catch (e) {
      setError(errorText(e))
    }
  }, [])

  useEffect(() => {
    void browse(undefined)
  }, [browse])

  const create = async () => {
    if (!name.trim()) {
      setError('请填项目名')
      return
    }
    setBusy(true)
    setError('')
    try {
      const body: Parameters<typeof api.createProject>[0] = {
        name: name.trim(),
        root_dir: dir,
      }
      if (className.trim()) {
        body.classes = [
          {
            name: className.trim(),
            name_en: classEn.trim() || undefined,
            color: colorForName(className.trim()),
          },
        ]
      }
      const r = await api.createProject(body)
      onCreated(r.project.id)
    } catch (e) {
      setError(errorText(e))
      setBusy(false)
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h2>新建项目</h2>

        <label className="field">
          项目名
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="例如：水面船只" />
        </label>

        <label className="field">
          图片目录
          <input value={dir} readOnly />
        </label>

        <div className="browser">
          <div className="browser-head">
            <button type="button" disabled={!parent} onClick={() => parent && void browse(parent)}>
              ↑ 上级
            </button>
            <span className="muted small ellipsis">{browsePath}</span>
          </div>
          <div className="browser-list">
            {entries.map((d) => (
              <button
                type="button"
                key={d.path}
                className="browser-row"
                onClick={() => void browse(d.path)}
              >
                📁 {d.name}
                {d.has_subdirs && <span className="muted small">›</span>}
              </button>
            ))}
            {entries.length === 0 && <div className="empty-hint small">没有子目录</div>}
          </div>
          <div className="browser-foot">
            当前目录有 <strong>{imageHere}</strong> 张图片
            <button type="button" className="btn-ghost" onClick={() => setDir(browsePath ?? '')}>
              选这个目录
            </button>
          </div>
          {roots.length > 0 && (
            <div className="muted small">
              允许访问的根目录：{roots.join('、')}
              <br />
              （如需其它位置，请加入 configs/default.yaml 的 paths.allowed_roots）
            </div>
          )}
        </div>

        <div className="row-2">
          <label className="field">
            首个类别名（可留空后加）
            <input value={className} onChange={(e) => setClassName(e.target.value)} placeholder="船只" />
          </label>
          <label className="field">
            英文提示词
            <input value={classEn} onChange={(e) => setClassEn(e.target.value)} placeholder="ship" />
          </label>
        </div>

        {error && <div className="err small">{error}</div>}

        <div className="modal-actions">
          <button type="button" className="btn-ghost" onClick={onClose}>
            取消
          </button>
          <button type="button" className="btn-primary" disabled={busy} onClick={() => void create()}>
            {busy ? '创建中（会索引目录，可能较慢）…' : '创建'}
          </button>
        </div>
      </div>
    </div>
  )
}
