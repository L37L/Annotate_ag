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
  const [notice, setNotice] = useState('')
  const [showNew, setShowNew] = useState(false)
  const [busyId, setBusyId] = useState('')
  const [globalAuto, setGlobalAuto] = useState<boolean | null>(null)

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
    void api.getGlobalAutoRoute().then((r) => setGlobalAuto(r.enabled)).catch(() => {})
  }, [load])

  const toggleGlobalAuto = async () => {
    const next = !globalAuto
    if (!window.confirm(next
      ? '开启全局自动路由：有新证据的项目会自动切换模型并校准阈值。确定开启？'
      : '关闭全局自动路由：后续不再自动切换/回滚，当前已绑定模型保持不变。确定关闭？')) return
    try {
      const r = await api.setGlobalAutoRoute(next)
      setGlobalAuto(r.enabled)
      setNotice(r.enabled ? '全局自动路由已开启' : '全局自动路由已关闭（当前模型保持不变）')
    } catch (e) { setError(errorText(e)) }
  }

  /** 项目管理动作：重命名 / 重新索引 / 删除。 */
  const runAction = async (projectId: string, fn: () => Promise<string>) => {
    setBusyId(projectId)
    setError('')
    setNotice('')
    try {
      const msg = await fn()
      setNotice(msg)
      await load()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusyId('')
    }
  }

  const renameProject = (p: Project) => {
    const name = window.prompt('新的项目名', p.name)
    if (!name || !name.trim() || name.trim() === p.name) return
    void runAction(p.id, async () => {
      await api.patchProject(p.id, { name: name.trim() })
      return `项目已重命名为「${name.trim()}」`
    })
  }

  const reindexProject = (p: Project) => {
    void runAction(p.id, async () => {
      const r = await api.indexProject(p.id, {})
      return `重新索引完成：当前共 ${r.total} 张图片`
    })
  }

  const deleteProject = (p: Project) => {
    if (
      !window.confirm(
        `删除项目「${p.name}」？\n\n` +
          '该项目的图片记录、标注、任务和 mask 文件都会删除，且无法恢复。\n' +
          '（原始图片文件不会被删除。）',
      )
    ) {
      return
    }
    // 先本地移除卡片，避免「后端已删、界面还挂着」的观感；
    // 删除失败再把它放回去。
    const snapshot = projects
    setProjects((list) => list.filter((x) => x.id !== p.id))
    void runAction(p.id, async () => {
      try {
        await api.deleteProject(p.id)
      } catch (e) {
        setProjects(snapshot)
        throw e
      }
      return `项目「${p.name}」已删除`
    })
  }

  return (
    <div className="page">
      <header className="page-head">
        <h1>Annotate_ag</h1>
        <p className="muted">自然语言驱动的视觉标注 Agent</p>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          {globalAuto !== null && (
            <button type="button" className="btn-ghost" onClick={() => void toggleGlobalAuto()}>
              全局自动路由：{globalAuto ? '开启' : '关闭'}
            </button>
          )}
          <button type="button" className="btn-primary" onClick={() => setShowNew(true)}>
            新建项目
          </button>
        </div>
      </header>

      {error && <div className="err">{error}</div>}
      {notice && <div className="notice">{notice}</div>}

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
            const total = p.coverage?.total
              ?? Object.values(counts).reduce((a, b) => a + b, 0)
            // 已处理 = 不是 unlabeled（empty/imported 都是跑过或导入过的状态）；
            // 有标注从 annotation 表统计，不能用 status 加总代替。
            const processed = p.coverage?.processed
              ?? Math.max(0, total - (counts.unlabeled ?? 0))
            const annotated = p.coverage?.annotated
              ?? (counts.auto ?? 0) + (counts.manual ?? 0) + (counts.verified ?? 0)
                + (counts.imported ?? 0)
            const pct = total ? Math.round((processed / total) * 100) : 0
            const busy = busyId === p.id
            return (
              <div
                key={p.id}
                className="project-card"
                role="button"
                tabIndex={0}
                onClick={() => nav(`/p/${p.id}`)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    nav(`/p/${p.id}`)
                  }
                }}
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
                    {processed}/{total} 张已处理（{pct}%）
                    {annotated > 0 && ` · 有标注 ${annotated} 张`}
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

                <div
                  className="project-card-actions"
                  onClick={(e) => e.stopPropagation()}
                  onKeyDown={(e) => e.stopPropagation()}
                >
                  <button
                    type="button"
                    className="btn-ghost tiny"
                    disabled={busy}
                    onClick={() => nav(`/p/${p.id}`)}
                  >
                    打开
                  </button>
                  <button
                    type="button"
                    className="btn-ghost tiny"
                    disabled={busy}
                    onClick={() => renameProject(p)}
                  >
                    重命名
                  </button>
                  <button
                    type="button"
                    className="btn-ghost tiny"
                    disabled={busy || !p.root_dir}
                    title={p.root_dir ? '重新扫描目录，发现新增图片' : '项目没有设置图片目录'}
                    onClick={() => reindexProject(p)}
                  >
                    {busy ? '处理中…' : '重新索引'}
                  </button>
                  <button
                    type="button"
                    className="btn-ghost tiny danger"
                    disabled={busy}
                    onClick={() => deleteProject(p)}
                  >
                    删除
                  </button>
                </div>
              </div>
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
      // 点进哪个目录，就选中哪个目录。之前只有“选这个目录”按钮才更新，
      // 用户很容易看着子目录的图片数、实际却在索引整个白名单根目录。
      setDir(data.path)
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
    if (!dir.trim()) {
      setError('请选择图片目录')
      return
    }
    if (roots.includes(dir)) {
      const ok = window.confirm(
        `当前选择的是白名单根目录：\n${dir}\n\n` +
          '系统会递归扫描它下面的所有子目录，可能包含几十万张图片，耗时很长。\n' +
          '建议先进入具体的数据集目录，再点“创建”。\n\n仍要继续吗？',
      )
      if (!ok) return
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
            <span className="muted small">（点文件夹即选中）</span>
          </div>
          {dir && roots.includes(dir) && (
            <div className="warn-box small">
              当前选的是白名单根目录，会递归索引其下所有子目录。建议进入具体数据集目录。
            </div>
          )}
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
            {busy
              ? imageHere > 0
                ? `正在索引 ${imageHere} 张图片…`
                : '正在扫描目录…'
              : '创建'}
          </button>
        </div>
      </div>
    </div>
  )
}
