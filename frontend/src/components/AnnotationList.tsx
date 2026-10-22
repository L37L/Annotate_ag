import type { ClassLabel } from '../api/types'
import { useEditor } from '../store/editorStore'

export interface AnnotationListProps {
  classes: ClassLabel[]
}

const SOURCE_LABEL: Record<string, { text: string; title: string }> = {
  auto: { text: '自动', title: '模型自动标注，尚未人工确认' },
  manual: { text: '手工', title: '人工绘制' },
  edited: { text: '已改', title: '模型标过、人工修改过' },
  verified: { text: '已确认', title: '人工确认无误' },
}

export default function AnnotationList({ classes }: AnnotationListProps) {
  const annotations = useEditor((s) => s.annotations)
  const selected = useEditor((s) => s.selected)
  const select = useEditor((s) => s.select)
  const deleteSelected = useEditor((s) => s.deleteSelected)
  const clearAll = useEditor((s) => s.clearAll)

  const nameOf = (id: number) => classes.find((c) => c.id === id)?.name ?? `#${id}`
  const colorOf = (id: number) => classes.find((c) => c.id === id)?.color ?? '#888'

  if (annotations.length === 0) {
    return (
      <div className="panel">
        <div className="panel-section">
          <div className="panel-title">本图标注</div>
          <div className="empty-hint small">这张图还没有标注。用画框工具或让 Agent 标注。</div>
        </div>
      </div>
    )
  }

  return (
    <div className="panel">
      <div className="panel-section grow">
        <div className="panel-title">
          本图标注 <span className="muted">{annotations.length} 个</span>
        </div>
        <div className="ann-list">
          {annotations.map((a) => {
            const active = selected.includes(a.uid)
            const src = SOURCE_LABEL[a.source] ?? { text: a.source, title: '' }
            const w = a.bbox[2] - a.bbox[0]
            const h = a.bbox[3] - a.bbox[1]
            return (
              <button
                type="button"
                key={a.uid}
                className={`ann-row${active ? ' active' : ''}`}
                onClick={(e) => select([a.uid], e.shiftKey || e.ctrlKey || e.metaKey)}
              >
                <span className="swatch" style={{ background: colorOf(a.classId) }} />
                <span className="ann-main">
                  <span className="ann-name">{nameOf(a.classId)}</span>
                  <span className="muted small">
                    {w.toFixed(0)}×{h.toFixed(0)}
                    {a.polygon.length >= 3 ? ` · ${a.polygon.length} 点` : ''}
                  </span>
                </span>
                <span className="ann-meta">
                  <span className="score" title="模型置信度">
                    {(a.score * 100).toFixed(0)}%
                  </span>
                  <span className={`src src-${a.source}`} title={src.title}>
                    {src.text}
                  </span>
                </span>
              </button>
            )
          })}
        </div>
      </div>

      <div className="panel-section sticky-bottom">
        <div className="tool-row">
          <button
            type="button"
            className="btn-ghost danger"
            onClick={deleteSelected}
            disabled={selected.length === 0}
          >
            删除选中 ({selected.length})
          </button>
          <button type="button" className="btn-ghost danger" onClick={clearAll}>
            清空本图
          </button>
        </div>
      </div>
    </div>
  )
}
