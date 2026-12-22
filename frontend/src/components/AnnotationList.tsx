import { useState } from 'react'

import { api, errorText } from '../api/client'
import type { ClassLabel, RefineDetection } from '../api/types'
import { useEditor } from '../store/editorStore'

export interface AnnotationListProps {
  classes: ClassLabel[]
}

const SOURCE_LABEL: Record<string, { text: string; title: string }> = {
  auto: { text: '自动', title: '模型自动标注，尚未人工确认' },
  manual: { text: '手工', title: '人工绘制' },
  edited: { text: '已改', title: '模型标过、人工修改过' },
  verified: { text: '已确认', title: '人工确认无误' },
  imported: { text: '导入', title: '来自数据集已有标签' },
}

export default function AnnotationList({ classes }: AnnotationListProps) {
  const annotations = useEditor((s) => s.annotations)
  const selected = useEditor((s) => s.selected)
  const select = useEditor((s) => s.select)
  const deleteSelected = useEditor((s) => s.deleteSelected)
  const clearAll = useEditor((s) => s.clearAll)
  const imageId = useEditor((s) => s.imageId)
  const refineEnabled = useEditor((s) => s.refineEnabled)
  const mediaKind = useEditor((s) => s.mediaKind)
  const updateAnnotation = useEditor((s) => s.updateAnnotation)
  const isVideoFrame = mediaKind === 'video_frame'
  const targetLabel = isVideoFrame ? '本帧标注' : '本图标注'

  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState('')

  const nameOf = (id: number) => classes.find((c) => c.id === id)?.name ?? `#${id}`
  const colorOf = (id: number) => classes.find((c) => c.id === id)?.color ?? '#888'

  /** 用当前框作为正样本提示，让 SAM 重新分割这条标注（改善边缘）。 */
  const refineSelected = async () => {
    if (!refineEnabled || imageId == null || selected.length !== 1 || busy) return
    const target = annotations.find((a) => a.uid === selected[0])
    if (!target) return
    setBusy(true)
    setNote('')
    try {
      const res = await api.refineImage(imageId, {
        boxes: [[target.bbox[0], target.bbox[1], target.bbox[2], target.bbox[3], true]],
        confidence: 0.3,
        precise: true,
      })
      if (res.detections.length === 0) {
        setNote('没有分割出结果，可改用画布上的点提示')
        return
      }
      const [tx1, ty1, tx2, ty2] = target.bbox
      const targetArea = Math.max(1, (tx2 - tx1) * (ty2 - ty1))
      const score = (d: RefineDetection) => {
        const [x1, y1, x2, y2] = d.bbox
        const inter = Math.max(0, Math.min(tx2, x2) - Math.max(tx1, x1)) *
          Math.max(0, Math.min(ty2, y2) - Math.max(ty1, y1))
        const candArea = Math.max(1, (x2 - x1) * (y2 - y1))
        return inter / targetArea + 0.3 * (inter / candArea)
      }
      const best = res.detections.reduce((a, b) => (score(b) > score(a) ? b : a))
      updateAnnotation(target.uid, {
        bbox: best.bbox,
        polygon: best.polygon,
        maskIndex: best.mask_index,
        score: best.score,
        source: 'edited',
      })
      setNote('已替换为 AI 精修结果，按 Ctrl+S 保存')
    } catch (e) {
      setNote(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  if (annotations.length === 0) {
    return (
      <div className="panel">
        <div className="panel-section">
          <div className="panel-title">{targetLabel}</div>
          <div className="empty-hint small">
            {isVideoFrame
              ? '这一帧还没有标注。用画框或多边形工具添加，保存后生成单帧人工轨道。'
              : '这张图还没有标注。用画框工具或让 Agent 标注。'}
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="panel annotation-panel">
      <div className="panel-section grow">
        <div className="panel-title">
          {targetLabel} <span className="muted">{annotations.length} 个</span>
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
                  <span className="score" title={a.source === 'imported' && !a.score ? '源数据集无置信度' : '模型置信度'}>
                    {a.source === 'imported' && !a.score ? '—' : `${(a.score * 100).toFixed(0)}%`}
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
          {refineEnabled && selected.length === 1 && (
            <button
              type="button"
              className="btn-ghost"
              onClick={() => void refineSelected()}
              disabled={busy}
              title="用当前框作为 SAM 提示重新分割，改善边缘；结果标记为已改"
            >
              {busy ? 'AI 精修中…' : 'AI 精修选中'}
            </button>
          )}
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
        {note && <div className="muted small">{note}</div>}
      </div>
    </div>
  )
}
