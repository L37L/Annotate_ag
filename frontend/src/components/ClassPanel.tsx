import { useState } from 'react'

import { api, errorText } from '../api/client'
import type { ClassLabel } from '../api/types'
import { useEditor } from '../store/editorStore'
import { colorForName } from '../utils/format'

export interface ClassPanelProps {
  projectId: string
  classes: ClassLabel[]
  onClassesChanged: () => void
}

/**
 * 类别管理面板。
 *
 * 工具、撤销/重做、保存已经移到画布上方的 EditorToolbar；
 * 这里只保留类别本身：每类计数、切换当前类别、批量改类别、新增类别。
 */
export default function ClassPanel({
  projectId,
  classes,
  onClassesChanged,
}: ClassPanelProps) {
  const activeClassId = useEditor((s) => s.activeClassId)
  const setActiveClass = useEditor((s) => s.setActiveClass)
  const annotations = useEditor((s) => s.annotations)
  const selected = useEditor((s) => s.selected)
  const setAllClasses = useEditor((s) => s.setAllClasses)

  const [newName, setNewName] = useState('')
  const [newEn, setNewEn] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')

  const counts = new Map<number, number>()
  annotations.forEach((a) => counts.set(a.classId, (counts.get(a.classId) ?? 0) + 1))

  const addClass = async () => {
    const name = newName.trim()
    if (!name) return
    setBusy(true)
    setErr('')
    try {
      await api.addClass(projectId, {
        name,
        name_en: newEn.trim() || undefined,
        color: colorForName(name),
      })
      setNewName('')
      setNewEn('')
      onClassesChanged()
    } catch (e) {
      setErr(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="panel class-panel">
      <div className="panel-section grow">
        <div className="panel-title">
          类别
          <span className="muted small">新标注使用选中的类别</span>
        </div>
        <div className="class-list">
          {classes.length === 0 && <div className="empty-hint small">还没有类别，先在下方添加</div>}
          {classes.map((c) => (
            <button
              type="button"
              key={c.id}
              className={`class-row${activeClassId === c.id ? ' active' : ''}`}
              onClick={() => setActiveClass(c.id)}
            >
              <span className="swatch" style={{ background: c.color }} />
              <span className="class-name">{c.name}</span>
              {c.name_en && <span className="muted small">{c.name_en}</span>}
              <span className="count">{counts.get(c.id) ?? 0}</span>
            </button>
          ))}
        </div>

        {selected.length > 0 && (
          <button
            type="button"
            className="btn-ghost"
            onClick={() => activeClassId != null && setAllClasses(activeClassId)}
            disabled={activeClassId == null}
          >
            把选中的 {selected.length} 个改为「
            {classes.find((c) => c.id === activeClassId)?.name ?? '?'}」
          </button>
        )}

        <div className="add-class">
          <input
            placeholder="类别名（可为中文）"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void addClass()}
          />
          <input
            placeholder="英文提示词（可选）"
            value={newEn}
            onChange={(e) => setNewEn(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void addClass()}
          />
          <button type="button" onClick={() => void addClass()} disabled={busy || !newName.trim()}>
            添加
          </button>
        </div>
        {err && <div className="err small">{err}</div>}
      </div>
    </div>
  )
}
