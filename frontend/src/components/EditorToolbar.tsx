import { useEditor, type ToolMode } from '../store/editorStore'

const TOOLS: { mode: ToolMode; label: string; key: string; title: string }[] = [
  { mode: 'select', label: '选择', key: 'V', title: '选择/移动标注（V）' },
  { mode: 'box', label: '画框', key: 'B', title: '拖动画矩形框（B）' },
  { mode: 'polygon', label: '多边形', key: 'G', title: '点击加点，双击/Enter 闭合（G）' },
  { mode: 'point', label: '点提示', key: 'S', title: 'SAM 点提示：左键正样本，Shift+左键负样本（S）' },
  { mode: 'prompt_box', label: '框提示', key: '⇧B', title: 'SAM 框提示：拖出目标框后自动分割（Shift+B）' },
]

export interface EditorToolbarProps {
  /** 保存成功后通知宿主（复核页用它把当前复核项从队列移除） */
  onSaved?: () => void
}

/**
 * 画布上方的常驻编辑工具栏。
 *
 * 复核页的核心操作都在这里：切工具、选类别、撤销/重做、保存。
 * 右栏只负责类别管理和标注清单，这样即使切到“复核”分页，
 * 也不会失去画布工具和类别选择。
 */
export default function EditorToolbar({ onSaved }: EditorToolbarProps) {
  const tool = useEditor((s) => s.tool)
  const setTool = useEditor((s) => s.setTool)
  const classes = useEditor((s) => s.classes)
  const activeClassId = useEditor((s) => s.activeClassId)
  const setActiveClass = useEditor((s) => s.setActiveClass)
  const undo = useEditor((s) => s.undo)
  const redo = useEditor((s) => s.redo)
  const canUndo = useEditor((s) => s.past.length > 0)
  const canRedo = useEditor((s) => s.future.length > 0)
  const dirty = useEditor((s) => s.dirty)
  const saving = useEditor((s) => s.saving)
  const save = useEditor((s) => s.save)
  const refineEnabled = useEditor((s) => s.refineEnabled)

  const activeClass = classes.find((c) => c.id === activeClassId)
  const tools = refineEnabled
    ? TOOLS
    : TOOLS.filter((t) => t.mode !== 'point' && t.mode !== 'prompt_box')

  const handleSave = async () => {
    const ok = await save()
    if (ok) onSaved?.()
  }

  return (
    <div className="editor-toolbar">
      <div className="editor-tools" role="group" aria-label="标注工具">
        {tools.map((t) => (
          <button
            type="button"
            key={t.mode}
            className={`tool-pill${tool === t.mode ? ' active' : ''}`}
            onClick={() => setTool(t.mode)}
            title={t.title}
            aria-pressed={tool === t.mode}
          >
            {t.label}
            <kbd>{t.key}</kbd>
          </button>
        ))}
      </div>

      <span className="toolbar-sep" />

      <label className="class-picker" title="新画的标注使用这个类别">
        <span
          className="dot"
          style={{ background: activeClass?.color ?? 'var(--text-dim)' }}
        />
        <select
          value={activeClassId ?? ''}
          onChange={(e) => setActiveClass(Number(e.target.value) || null)}
          disabled={classes.length === 0}
        >
          {classes.length === 0 && <option value="">还没有类别</option>}
          {classes.map((c) => (
            <option key={c.id} value={c.id}>{c.name}</option>
          ))}
        </select>
      </label>

      <span className="toolbar-spacer" />

      {dirty && <span className="save-state dirty" title="有未保存的修改">未保存</span>}

      <button
        type="button"
        className="toolbar-btn"
        onClick={undo}
        disabled={!canUndo}
        title="撤销（Ctrl+Z）"
      >
        撤销
      </button>
      <button
        type="button"
        className="toolbar-btn"
        onClick={redo}
        disabled={!canRedo}
        title="重做（Ctrl+Shift+Z）"
      >
        重做
      </button>
      <button
        type="button"
        className={`${dirty ? 'btn-primary' : 'btn-ghost'} toolbar-save${dirty ? ' is-dirty' : ''}`}
        onClick={() => void handleSave()}
        disabled={saving || !dirty}
        title="保存（Ctrl+S）"
      >
        {saving ? '保存中…' : '保存'}
      </button>
    </div>
  )
}
