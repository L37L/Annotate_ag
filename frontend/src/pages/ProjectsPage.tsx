import { useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { api, errorText } from '../api/client'
import type { Project, VideoImportOptions } from '../api/types'
import { DEFAULT_VIDEO_IMPORT_OPTIONS } from '../api/types'
import FolderPickerDialog from '../components/FolderPickerDialog'
import VideoOptionsFields from '../components/VideoOptionsFields'
import { formatBytes, formatTime, colorForName } from '../utils/format'

function fmtDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return '0:00'
  const m = Math.floor(sec / 60)
  const s = sec - m * 60
  return `${m}:${s.toFixed(1).padStart(4, '0')}`
}

export default function ProjectsPage() {
  const nav = useNavigate()
  const [projects, setProjects] = useState<Project[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [showNew, setShowNew] = useState(false)
  const [busyId, setBusyId] = useState('')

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
    const isVideo = p.media_type === 'video'
    if (
      !window.confirm(
        `删除项目「${p.name}」？\n\n` +
          (isVideo
            ? '该项目的视频记录、轨道、标注、任务和派生缓存都会删除，且无法恢复。\n'
            : '该项目的图片记录、标注、任务和 mask 文件都会删除，且无法恢复。\n') +
          '（原始文件不会被删除。）',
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
          还没有项目。新建一个图片或视频项目，指向存放数据的文件夹即可开始。
        </div>
      ) : (
        <div className="project-grid">
          {projects.map((p) => {
            const isVideo = p.media_type === 'video'
            const video = p.video ?? null
            const videoName = video ? (video.rel_path.split('/').pop() || video.rel_path) : ''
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
                <div className="project-name">
                  {p.name}
                  {isVideo && <span className="media-badge">视频</span>}
                </div>
                {isVideo && video ? (
                  <div className="project-video-summary">
                    <div className="project-video-thumb">
                      <img
                        src={api.videoThumbUrl(video.id, video.updated_at)}
                        alt=""
                        loading="lazy"
                        onError={(e) => {
                          ;(e.currentTarget as HTMLImageElement).style.visibility = 'hidden'
                        }}
                      />
                      <span className="project-video-duration">{fmtDuration(video.duration)}</span>
                    </div>
                    <div className="project-video-meta">
                      <div className="ellipsis" title={video.abs_path || video.rel_path}>{videoName}</div>
                      <div className="muted small ellipsis">
                        {video.width}×{video.height} · {video.analysis_frame_count} 帧 @{' '}
                        {Number(video.analysis_fps).toFixed(1)}fps
                      </div>
                      <div className="project-video-meta-row">
                        {video.proxy_state === 'pending' && (
                          <span className="muted small">代理生成中…</span>
                        )}
                        {video.proxy_state === 'failed' && (
                          <span className="warn small" title={video.proxy_error}>代理失败</span>
                        )}
                        {video.proxy_state === 'ready' && (
                          <span className="muted small">代理可播放</span>
                        )}
                        {video.track_counts && video.track_counts.total > 0 && (
                          <span className="muted small">{video.track_counts.total} 轨道</span>
                        )}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="muted small ellipsis" title={p.root_dir}>
                    {isVideo ? '（项目没有视频）' : (p.root_dir || '（未设置图片目录）')}
                  </div>
                )}
                <div className="progress-line">
                  <div className="progress-bar">
                    <div className="progress-fill" style={{ width: `${pct}%` }} />
                  </div>
                  <span className="small">
                    {processed}/{total} {isVideo ? '个视频' : '张'}已处理（{pct}%）
                    {annotated > 0 && ` · 有标注 ${annotated} ${isVideo ? '个视频' : '张'}`}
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
                  {!isVideo && (
                    <button
                      type="button"
                      className="btn-ghost tiny"
                      disabled={busy || !p.root_dir}
                      title={p.root_dir ? '重新扫描目录，发现新增图片' : '项目没有设置图片目录'}
                      onClick={() => reindexProject(p)}
                    >
                      {busy ? '处理中…' : '重新索引'}
                    </button>
                  )}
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

interface VideoFileEntry {
  name: string
  path: string
  size_bytes?: number
}

function NewProjectDialog({
  onClose,
  onCreated,
}: {
  onClose: () => void
  onCreated: (projectId: string) => void
}) {
  const [mediaType, setMediaType] = useState<'image' | 'video'>('image')
  const [name, setName] = useState('')
  const [dir, setDir] = useState('')
  const [pickerOpen, setPickerOpen] = useState(false)
  const [files, setFiles] = useState<VideoFileEntry[]>([])
  const [imageHere, setImageHere] = useState(0)
  const [videoHere, setVideoHere] = useState(0)
  const [roots, setRoots] = useState<string[]>([])
  const [selectedFile, setSelectedFile] = useState('')
  const [videoOptions, setVideoOptions] = useState<VideoImportOptions>({
    ...DEFAULT_VIDEO_IMPORT_OPTIONS,
  })
  const [className, setClassName] = useState('')
  const [classEn, setClassEn] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const isVideo = mediaType === 'video'

  /** 选定文件夹后刷新当前目录的计数/视频文件列表（来源统一是文件夹选择器）。 */
  const loadFolder = useCallback(async (
    path: string,
    media: 'image' | 'video',
    preferredFile?: string,
  ) => {
    try {
      const data = await api.browse(path, media === 'video', media)
      const nextFiles = data.files ?? []
      setDir(data.path)
      setFiles(nextFiles)
      setImageHere(data.image_count_here)
      setVideoHere(data.video_count_here ?? 0)
      setRoots(data.roots)
      const keep = (
        media === 'video' && preferredFile
        && nextFiles.some((f) => f.path === preferredFile)
      ) ? preferredFile : ''
      setSelectedFile(
        keep || (media === 'video' && nextFiles.length === 1 ? nextFiles[0].path : ''),
      )
      setError('')
    } catch (e) {
      setError(errorText(e))
    }
  }, [])

  const switchMedia = (next: 'image' | 'video') => {
    if (next === mediaType) return
    setMediaType(next)
    setSelectedFile('')
    setFiles([])
    setError('')
    if (dir) void loadFolder(dir, next)
  }

  const create = async () => {
    if (!name.trim()) {
      setError('请填项目名')
      return
    }
    if (!dir.trim()) {
      setError(isVideo ? '请选择视频文件夹' : '请选择图片文件夹')
      return
    }
    if (!isVideo && roots.includes(dir)) {
      const ok = window.confirm(
        `当前选择的是白名单根目录：\n${dir}\n\n` +
          '系统会递归扫描它下面的所有子目录，可能包含几十万张图片，耗时很长。\n' +
          '建议先进入具体的数据集文件夹，再点“创建”。\n\n仍要继续吗？',
      )
      if (!ok) return
    }
    if (isVideo && !selectedFile) {
      setError('视频项目一视频一项目，请选择一个视频文件')
      return
    }
    setBusy(true)
    setError('')
    try {
      const body: Parameters<typeof api.createProject>[0] = {
        name: name.trim(),
        root_dir: dir,
      }
      if (isVideo) {
        body.media_type = 'video'
        body.video_options = videoOptions
        body.paths = [selectedFile]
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

  const countHere = isVideo ? videoHere : imageHere

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className={`modal${isVideo ? ' video-new-project-modal' : ''}`} onClick={(e) => e.stopPropagation()}>
        <h2>新建项目</h2>

        <div className="field">
          <label>数据类型</label>
          <div className="option-list inline media-toggle">
            <label className={`option${!isVideo ? ' active' : ''}`}>
              <input
                type="radio"
                name="media_type"
                checked={!isVideo}
                onChange={() => switchMedia('image')}
              />
              <span>图片项目</span>
            </label>
            <label className={`option${isVideo ? ' active' : ''}`}>
              <input
                type="radio"
                name="media_type"
                checked={isVideo}
                onChange={() => switchMedia('video')}
              />
              <span>视频项目（SAM3 视频跟踪）</span>
            </label>
          </div>
          <span className="muted small">
            {isVideo
              ? '一视频一项目：每个视频独立卡片、独立工作台，通过 Agent 对话探测、跟踪、复核和导出。'
              : '图片项目沿用图片网格、画布和图片数据集导出。'}
          </span>
        </div>

        <label className="field">
          项目名
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder={isVideo ? '例如：水面船只视频跟踪' : '例如：水面船只'} />
        </label>

        <div className="field">
          <label>{isVideo ? '视频文件夹' : '图片文件夹'}</label>
          <div className="folder-pick-row">
            <div
              className={`folder-pick-value${dir ? '' : ' placeholder'}`}
              title={dir || undefined}
            >
              {dir || '尚未选择文件夹'}
            </div>
            <button
              type="button"
              className="btn-ghost"
              disabled={busy}
              onClick={() => setPickerOpen(true)}
            >
              {dir ? '更换文件夹…' : '选择文件夹…'}
            </button>
          </div>
          <span className="muted small folder-pick-hint">
            {dir
              ? `当前文件夹有 ${countHere} ${isVideo ? '个视频' : '张图片'}`
              : '从服务器允许访问的文件夹中选择，不需要手动输入路径'}
          </span>
          {dir && roots.includes(dir) && (
            <div className="warn-box small">
              当前选的是白名单根目录，会递归索引其下所有子目录。建议进入具体数据集文件夹。
            </div>
          )}
        </div>

        {isVideo && files.length > 0 && (
          <div className="video-file-picker folder-video-files">
            <div className="video-file-picker-head">
              <span className="muted small">选择要导入的视频文件（{files.length} 个可选）</span>
            </div>
            <div className="video-file-list">
              {files.map((f) => (
                <label key={f.path} className={`video-file-row${selectedFile === f.path ? ' selected' : ''}`}>
                  <input
                    type="radio"
                    name="video-single-file"
                    checked={selectedFile === f.path}
                    onChange={() => setSelectedFile(f.path)}
                  />
                  <span className="ellipsis" title={f.path}>{f.name}</span>
                  <span className="muted small">
                    {f.size_bytes ? formatBytes(f.size_bytes) : ''}
                  </span>
                </label>
              ))}
            </div>
            <p className="muted small">
              {selectedFile
                ? `将创建视频项目：${files.find((f) => f.path === selectedFile)?.name || selectedFile}`
                : '一视频一项目：请选择一个视频文件；文件夹里的其他视频可分别新建项目'}
            </p>
          </div>
        )}

        {isVideo && (
          <div className="video-import-options">
            <h3>视频导入参数</h3>
            <VideoOptionsFields
              value={videoOptions}
              onChange={(patch) => setVideoOptions((prev) => ({ ...prev, ...patch }))}
              videoPath={selectedFile || undefined}
            />
          </div>
        )}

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
              ? isVideo
                ? '正在导入视频…'
                : countHere > 0
                  ? `正在索引 ${countHere} 张图片…`
                  : '正在扫描目录…'
              : '创建'}
          </button>
        </div>

        {pickerOpen && (
          <FolderPickerDialog
            title={isVideo ? '选择视频文件夹' : '选择图片文件夹'}
            media={mediaType}
            initialPath={dir || undefined}
            onClose={() => setPickerOpen(false)}
            onSelect={(info) => {
              setPickerOpen(false)
              void loadFolder(info.path, mediaType, info.file_path)
            }}
          />
        )}
      </div>
    </div>
  )
}
