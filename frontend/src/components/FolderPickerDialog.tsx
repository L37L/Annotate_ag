import { useCallback, useEffect, useState } from 'react'
import { createPortal } from 'react-dom'

import { api, errorText } from '../api/client'
import { formatBytes } from '../utils/format'

interface FolderEntry {
  name: string
  path: string
  has_subdirs: boolean
}

interface VideoFileEntry {
  name: string
  path: string
  size_bytes?: number
}

export interface FolderPickInfo {
  path: string
  parent: string | null
  image_count_here: number
  video_count_here: number
  roots: string[]
  /** 在视频文件夹弹窗中直接选中的视频文件；未选文件时为空 */
  file_path?: string
}

export interface FolderPickerDialogProps {
  title?: string
  media?: 'image' | 'video'
  initialPath?: string
  onClose: () => void
  onSelect: (info: FolderPickInfo) => void
}

/**
 * 服务器端文件夹选择器：只能在白名单根目录内浏览，进入目标文件夹后点「选择此文件夹」。
 * 通过 portal 挂到 body，避免被外层弹窗的滚动/层级裁剪。
 */
export default function FolderPickerDialog({
  title,
  media = 'image',
  initialPath,
  onClose,
  onSelect,
}: FolderPickerDialogProps) {
  const [browsePath, setBrowsePath] = useState('')
  const [parent, setParent] = useState<string | null>(null)
  const [entries, setEntries] = useState<FolderEntry[]>([])
  const [files, setFiles] = useState<VideoFileEntry[]>([])
  const [selectedVideo, setSelectedVideo] = useState('')
  const [imageHere, setImageHere] = useState(0)
  const [videoHere, setVideoHere] = useState(0)
  const [roots, setRoots] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const browse = useCallback(async (path?: string) => {
    setLoading(true)
    setError('')
    try {
      const data = await api.browse(path, media === 'video', media)
      const nextFiles = data.files ?? []
      setBrowsePath(data.path)
      setParent(data.parent)
      setEntries(data.dirs)
      setFiles(nextFiles)
      setSelectedVideo(media === 'video' && nextFiles.length === 1 ? nextFiles[0].path : '')
      setImageHere(data.image_count_here)
      setVideoHere(data.video_count_here ?? 0)
      setRoots(data.roots)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setLoading(false)
    }
  }, [media])

  useEffect(() => {
    void browse(initialPath || undefined)
  }, [browse, initialPath])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const countHere = media === 'video' ? videoHere : imageHere
  const isRoot = !!browsePath && roots.includes(browsePath)
  const activeRoot = roots.find((r) => browsePath === r || browsePath.startsWith(`${r.replace(/\/+$/, '')}/`))
  const hasDirectVideos = media === 'video' && files.length > 0
  const needVideoPick = hasDirectVideos && !selectedVideo
  const selectDisabled = !browsePath || loading || needVideoPick

  const select = () => {
    if (selectDisabled) return
    onSelect({
      path: browsePath,
      parent,
      image_count_here: imageHere,
      video_count_here: videoHere,
      roots,
      file_path: media === 'video' && selectedVideo ? selectedVideo : undefined,
    })
  }

  return createPortal(
    <div
      className="modal-backdrop folder-picker-backdrop"
      onClick={(e) => {
        e.stopPropagation()
        onClose()
      }}
    >
      <div
        className="modal folder-picker-modal"
        role="dialog"
        aria-modal="true"
        aria-label={title || '选择文件夹'}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="folder-picker-head">
          <div>
            <h2>{title || (media === 'video' ? '选择视频文件夹' : '选择图片文件夹')}</h2>
            <p className="muted small">
              浏览服务器上允许访问的文件夹，进入目标文件夹后点击「选择此文件夹」。
            </p>
          </div>
          <button type="button" className="btn-ghost tiny" onClick={onClose}>
            关闭
          </button>
        </div>

        <div className="browser folder-picker-browser">
          <div className="browser-head">
            <button
              type="button"
              disabled={!parent || loading}
              onClick={() => parent && void browse(parent)}
            >
              ↑ 上级
            </button>
            <span className="muted small ellipsis" title={browsePath}>
              {browsePath || '…'}
            </span>
          </div>

          {roots.length > 0 && (
            <div className="folder-roots">
              <span className="muted small">根目录</span>
              {roots.map((r) => (
                <button
                  type="button"
                  key={r}
                  className={activeRoot === r ? 'active' : ''}
                  title={r}
                  disabled={loading}
                  onClick={() => void browse(r)}
                >
                  {r}
                </button>
              ))}
            </div>
          )}

          <div className="browser-list folder-picker-list">
            {loading ? (
              <div className="empty-hint small">加载中…</div>
            ) : entries.length === 0 ? (
              <div className="empty-hint small">当前文件夹没有子文件夹，可直接选择此文件夹</div>
            ) : (
              entries.map((d) => (
                <button
                  type="button"
                  key={d.path}
                  className="browser-row"
                  onClick={() => void browse(d.path)}
                >
                  <span className="ellipsis">📁 {d.name}</span>
                  {d.has_subdirs && <span className="muted small">›</span>}
                </button>
              ))
            )}
          </div>

          <div className="browser-foot">
            <span>
              当前文件夹有 <strong>{countHere}</strong> {media === 'video' ? '个视频' : '张图片'}
            </span>
            <span className="muted small">点文件夹进入</span>
          </div>
        </div>

        {hasDirectVideos && (
          <div className="video-file-picker folder-picker-videos">
            <div className="video-file-picker-head">
              <span className="muted small">
                选择要导入的视频文件（{files.length} 个可选）
              </span>
              {files.length > 1 && !selectedVideo && (
                <span className="warn small">请选择一个视频</span>
              )}
            </div>
            <div className="video-file-list">
              {files.map((f) => (
                <label
                  key={f.path}
                  className={`video-file-row${selectedVideo === f.path ? ' selected' : ''}`}
                >
                  <input
                    type="radio"
                    name="folder-video-single-file"
                    checked={selectedVideo === f.path}
                    onChange={() => setSelectedVideo(f.path)}
                  />
                  <span className="ellipsis" title={f.path}>{f.name}</span>
                  <span className="muted small">
                    {f.size_bytes ? formatBytes(f.size_bytes) : ''}
                  </span>
                </label>
              ))}
            </div>
          </div>
        )}

        {isRoot && (
          <div className="warn-box small">
            当前是白名单根目录，会递归索引其下所有子目录。建议进入具体数据集文件夹后再选择。
          </div>
        )}
        {media === 'video' && !hasDirectVideos && (
          <div className="muted small">
            当前文件夹没有直接的视频文件；可进入子文件夹选择，或选择此文件夹让系统递归查找唯一视频。
          </div>
        )}
        {error && <div className="err small">{error}</div>}

        <div className="modal-actions">
          <button type="button" className="btn-ghost" onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="btn-primary"
            disabled={selectDisabled}
            onClick={select}
            title={needVideoPick ? '请先在上方选择一个视频文件' : undefined}
          >
            {hasDirectVideos ? '选择所选视频' : '选择此文件夹'}
          </button>
        </div>
      </div>
    </div>,
    document.body,
  )
}
