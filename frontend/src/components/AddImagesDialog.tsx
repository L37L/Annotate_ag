import { useCallback, useEffect, useState } from 'react'

import { api, errorText } from '../api/client'
import FolderPickerDialog from './FolderPickerDialog'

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

/**
 * 「添加图片」对话框。
 *
 * 项目只认一个 root_dir，但实际使用中经常要往已有项目里补一批新图。
 * 这里通过文件夹选择器选白名单内的任意目录：root 内的目录按项目根重建相对路径，
 * root 外的目录作为额外来源（rel_path 带别名前缀），都不复制原文件。
 */
export default function AddImagesDialog({
  projectId,
  projectRoot = '',
  onClose,
  onAdded,
}: AddImagesDialogProps) {
  const [path, setPath] = useState(projectRoot)
  const [pickerOpen, setPickerOpen] = useState(false)
  const [imageHere, setImageHere] = useState(0)
  const [roots, setRoots] = useState<string[]>([])
  const [recursive, setRecursive] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const loadFolder = useCallback(async (target: string) => {
    try {
      const data = await api.browse(target)
      setPath(data.path)
      setImageHere(data.image_count_here)
      setRoots(data.roots)
      setError('')
    } catch (err) {
      setError(errorText(err))
    }
  }, [])

  useEffect(() => {
    if (projectRoot) void loadFolder(projectRoot)
  }, [loadFolder, projectRoot])

  const submit = async () => {
    const target = path.trim()
    if (!target) {
      setError('请选择图片文件夹')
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
              把另一个文件夹里的图片加入当前项目，不需要重建项目。
            </p>
          </div>
          <button type="button" className="btn-ghost tiny" onClick={onClose} disabled={busy}>
            关闭
          </button>
        </div>

        <div className="import-source">
          <div className="field">
            <label>图片文件夹</label>
            <div className="folder-pick-row">
              <div
                className={`folder-pick-value${path ? '' : ' placeholder'}`}
                title={path || undefined}
              >
                {path || '尚未选择文件夹'}
              </div>
              <button
                type="button"
                className="btn-ghost"
                disabled={busy}
                onClick={() => setPickerOpen(true)}
              >
                {path ? '更换文件夹…' : '选择文件夹…'}
              </button>
            </div>
            <span className="muted small folder-pick-hint">
              {path
                ? `当前文件夹有 ${imageHere} 张图片`
                : '从服务器允许访问的文件夹中选择，不需要手动输入路径'}
            </span>
          </div>

          {path && roots.includes(path) && (
            <div className="warn-box small">
              当前选的是白名单根目录，会递归索引其下所有子目录。建议进入具体数据集文件夹。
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
            不会复制原图。项目根目录内的图片按相对路径入库；根目录外的文件夹会作为
            额外来源加入，重复扫描同一文件夹不会产生重复图片。扫描项目根目录本身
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

        {pickerOpen && (
          <FolderPickerDialog
            title="选择图片文件夹"
            media="image"
            initialPath={path || projectRoot || undefined}
            onClose={() => setPickerOpen(false)}
            onSelect={(info) => {
              setPickerOpen(false)
              void loadFolder(info.path)
            }}
          />
        )}
      </div>
    </div>
  )
}
