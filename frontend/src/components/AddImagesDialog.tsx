import { useCallback, useEffect, useState } from 'react'

import { api, errorText } from '../api/client'

interface FolderEntry {
  name: string
  path: string
  has_subdirs: boolean
}

export interface AddImagesResult {
  indexed: number
  added?: number
  total: number
  counts: Record<string, number>
  source_alias?: string | null
}

export interface AddImagesDialogProps {
  projectId: string
  /** 项目根目录：作为默认扫描目标，也用于提示「扫描根目录可发现新放入的图」 */
  projectRoot?: string
  onClose: () => void
  onAdded: (result: AddImagesResult) => void
}

function parentDir(path: string): string | undefined {
  const clean = path.replace(/\/+$/, '')
  const idx = clean.lastIndexOf('/')
  return idx > 0 ? clean.slice(0, idx) : undefined
}

/**
 * 「添加图片」对话框。
 *
 * 项目只认一个 root_dir，但实际使用中经常要往已有项目里补一批新图。
 * 这里允许选择白名单内的任意目录：root 内的目录按项目根重建相对路径，
 * root 外的目录作为额外来源（rel_path 带别名前缀），都不复制原文件。
 */
export default function AddImagesDialog({
  projectId,
  projectRoot = '',
  onClose,
  onAdded,
}: AddImagesDialogProps) {
  const [path, setPath] = useState(projectRoot)
  const [recursive, setRecursive] = useState(true)
  const [browseOpen, setBrowseOpen] = useState(true)
  const [browsePath, setBrowsePath] = useState<string | undefined>(undefined)
  const [parent, setParent] = useState<string | null>(null)
  const [entries, setEntries] = useState<FolderEntry[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const browse = useCallback(async (p?: string) => {
    try {
      const data = await api.browse(p)
      setBrowsePath(data.path)
      setParent(data.parent)
      setEntries(data.dirs)
    } catch (err) {
      setError(errorText(err))
    }
  }, [])

  useEffect(() => {
    void browse(parentDir(projectRoot) || undefined)
  }, [browse, projectRoot])

  const submit = async () => {
    const target = path.trim()
    if (!target) {
      setError('请填写服务器上的图片目录')
      return
    }
    setBusy(true)
    setError('')
    try {
      const result = await api.indexProject(projectId, {
        path: target,
        recursive,
      })
      onAdded(result)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="modal-backdrop" onClick={busy ? undefined : onClose}>
      <div className="modal import-modal" onClick={(e) => e.stopPropagation()}>
        <div className="import-head">
          <div>
            <h2>添加图片</h2>
            <p className="muted small">
              把另一个目录里的图片加入当前项目，不需要重建项目。
            </p>
          </div>
          <button type="button" className="btn-ghost tiny" onClick={onClose} disabled={busy}>
            关闭
          </button>
        </div>

        <div className="import-source">
          <label className="field">
            图片目录（服务器路径）
            <div className="row-input">
              <input
                value={path}
                onChange={(e) => setPath(e.target.value)}
                placeholder="/media/.../dataset/new_batch"
                disabled={busy}
              />
              <button
                type="button"
                className="btn-ghost"
                onClick={() => {
                  const next = !browseOpen
                  setBrowseOpen(next)
                  if (next) void browse(parentDir(path) || undefined)
                }}
                disabled={busy}
              >
                {browseOpen ? '收起' : '浏览…'}
              </button>
            </div>
          </label>

          {browseOpen && (
            <div className="browser-mini">
              <div className="browser-head">
                <button
                  type="button"
                  disabled={!parent || busy}
                  onClick={() => parent && void browse(parent)}
                >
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
                      disabled={busy}
                      onClick={() => {
                        void browse(d.path)
                        setPath(d.path)
                      }}
                    >
                      📁 {d.name}
                    </button>
                    <button
                      type="button"
                      className="btn-ghost tiny"
                      disabled={busy}
                      onClick={() => setPath(d.path)}
                    >
                      选此目录
                    </button>
                  </div>
                ))}
                {entries.length === 0 && (
                  <div className="empty-hint small">没有子目录</div>
                )}
              </div>
            </div>
          )}

          <label className="check">
            <input
              type="checkbox"
              checked={recursive}
              onChange={(e) => setRecursive(e.target.checked)}
              disabled={busy}
            />
            递归扫描子目录
          </label>

          <p className="muted small">
            不会复制原图。项目根目录内的图片按相对路径入库；根目录外的目录会作为
            额外来源加入，重复扫描同一目录不会产生重复图片。扫描项目根目录本身
            可以发现在外面新放入的图。
          </p>

          {error && <div className="err">{error}</div>}
        </div>

        <div className="modal-actions">
          <button type="button" className="btn-ghost" onClick={onClose} disabled={busy}>
            取消
          </button>
          <button type="button" className="btn-primary" onClick={() => void submit()} disabled={busy}>
            {busy ? '扫描中…' : '扫描并添加'}
          </button>
        </div>
      </div>
    </div>
  )
}
