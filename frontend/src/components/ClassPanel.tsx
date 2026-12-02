import { useState } from 'react'

import { api, errorText } from '../api/client'
import type { ClassLabel } from '../api/types'
import { useEditor } from '../store/editorStore'
import { colorForName } from '../utils/format'

export interface ClassPanelProps {
  projectId: string
  classes: ClassLabel[]
  onClassesChanged: () => void
  /** 保存成功后通知宿主（复核页用它在队列里移除当前项） */
  onSaved?: () => void
}

export default function ClassPanel({
  projectId,
  classes,
  onClassesChanged,
  onSaved,
}: ClassPanelProps) {
  const tool = useEditor((s) => s.tool)
  const setTool = useEditor((s) => s.setTool)
  const activeClassId = useEditor((s) => s.activeClassId)
  const setActiveClass = useEditor((s) => s.setActiveClass)
  const annotations = useEditor((s) => s.annotations)
  const selected = useEditor((s) => s.selected)
  const setAllClasses = useEditor((s) => s.setAllClasses)
  const dirty = useEditor((s) => s.dirty)
  const saving = useEditor((s) => s.saving)
  const storeError = useEditor((s) => s.error)
  const reload = useEditor((s) => s.reload)
  const undo = useEditor((s) => s.undo)
  const redo = useEditor((s) => s.redo)
  const save = useEditor((s) => s.save)
  const canUndo = useEditor((s) => s.past.length > 0)
  const canRedo = useEditor((s) => s.future.length > 0)

  const [newName, setNewName] = useState('')
  const [newEn, setNewEn] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')

  const counts = new Map<number, number>()
  annotations.forEach((a) => counts.set(a.classId, (counts.get(a.classId) ?? 0) + 1))

  const handleSave = async () => {
    const ok = await save()
    if (ok) onSaved?.()
  }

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
      <div className="panel-section">
        <div className="panel-title">工具</div>
        <div className="tool-row">
          {(
            [
              ['select', '选择/编辑', 'V'],
              ['box', '画框', 'B'],
              ['polygon', '画多边形', 'G'],
            ] as const
          ).map(([t, label, key]) => (
            <button
              type="button"
              key={t}
              className={`tool-btn${tool === t ? ' active' : ''}`}
              onClick={() => setTool(t)}
            >
              {label}
              <kbd>{key}</kbd>
            </button>
          ))}
        </div>
        <div className="panel-title" style={{ marginTop: 2 }}>
          AI 辅助
          <span className="muted">（SAM 点/框提示）</span>
        </div>
        <div className="tool-row">
          {(
            [
              ['point', '点提示', 'S'],
              ['prompt_box', '框提示', '⇧B'],
            ] as const
          ).map(([t, label, key]) => (
            <button
              type="button"
              key={t}
              className={`tool-btn${tool === t ? ' active' : ''}`}
              onClick={() => setTool(t)}
              title={
                t === 'point'
                  ? '点击目标添加正样本点，Shift+点击添加负样本点；细小/细长目标建议改用框提示'
                  : '拖出一个框，用 SAM 按框提示分割（小框会自动外扩一点上下文）'
              }
            >
              {label}
              <kbd>{key}</kbd>
            </button>
          ))}
        </div>
      </div>

      <div className="panel-section grow">
        <div className="panel-title">
          类别
          <span className="muted">（新画的框用选中的类别）</span>
        </div>
        <div className="class-list">
          {classes.length === 0 && <div className="empty-hint small">还没有类别</div>}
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

      <div className="panel-section sticky-bottom">
        <div className="tool-row">
          <button type="button" className="btn-ghost" onClick={undo} disabled={!canUndo}>
            撤销
          </button>
          <button type="button" className="btn-ghost" onClick={redo} disabled={!canRedo}>
            重做
          </button>
          <button
            type="button"
            className={`btn-primary${dirty ? ' pulse' : ''}`}
            onClick={() => void handleSave()}
            disabled={saving || !dirty}
          >
            {saving ? '保存中…' : dirty ? '保存 (Ctrl+S)' : '已保存'}
          </button>
          <button
            type="button"
            className="btn-ghost"
            title="丢弃本地修改，重新读取服务端标注（保存冲突时用）"
            onClick={() => {
              if (dirty && !window.confirm('重新加载会丢弃本图未保存的修改，继续？')) {
                return
              }
              void reload()
            }}
          >
            重新加载
          </button>
        </div>
        {storeError && <div className="err small">{storeError}</div>}
      </div>
    </div>
  )
}
