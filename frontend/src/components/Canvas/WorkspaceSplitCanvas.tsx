import { useMemo } from 'react'

import { api } from '../../api/client'
import type { ClassLabel, EditAnnotation } from '../../api/types'
import { useEditor } from '../../store/editorStore'
import AnnotationCanvas from './AnnotationCanvas'
import LegendName from './LegendName'
import SplitCanvas, { type SplitPane, type SplitShape } from './SplitCanvas'

function classColor(classes: ClassLabel[], classId: number): string {
  return classes.find((c) => c.id === classId)?.color ?? '#888888'
}

/** 工作台只读预览：模型标注与导入标注都存在时，自动切成上下对照。 */
export default function WorkspaceSplitCanvas({
  onRenameClass,
}: {
  onRenameClass?: (classId: number, name: string) => void
} = {}) {
  const image = useEditor((s) => s.image)
  const annotations = useEditor((s) => s.annotations)
  const masks = useEditor((s) => s.masks)
  const classes = useEditor((s) => s.classes)

  const split = useMemo(() => {
    // 导入标注被人工改过后 source 会变成 edited，但 import_id 会保留；
    // 按 import_id 分组，避免编辑一条导入标注就把它挪到模型那一栏。
    const isImported = (a: (typeof annotations)[number]) =>
      a.importId != null || a.source === 'imported'
    const model = annotations.filter((a) => !isImported(a))
    const imported = annotations.filter(isImported)
    return { model, imported, enabled: model.length > 0 && imported.length > 0 }
  }, [annotations])

  const panes = useMemo<[SplitPane, SplitPane]>(() => {
    const build = (rows: EditAnnotation[], dashed: boolean): SplitShape[] =>
      rows.map((a) => ({
        key: a.uid,
        color: classColor(classes, a.classId),
        bbox: a.bbox,
        polygon: a.polygon,
        maskIndex: a.maskIndex,
        dashed,
      }))
    return [
      {
        key: 'model',
        title: `模型标注 · ${split.model.length}`,
        masks,
        shapes: build(split.model, false),
        maskAlpha: 0.38,
        maskOpacity: 0.55,
      },
      {
        key: 'imported',
        title: `导入标注 · ${split.imported.length}`,
        masks,
        shapes: build(split.imported, true),
        maskAlpha: 0.38,
        maskOpacity: 0.55,
      },
    ]
  }, [classes, masks, split])

  const legend = useMemo(() => {
    const counts = new Map<number, number>()
    for (const a of annotations) counts.set(a.classId, (counts.get(a.classId) ?? 0) + 1)
    const known = new Set(classes.map((c) => c.id))
    const items = classes
      .filter((c) => counts.has(c.id))
      .map((c) => ({ id: c.id, name: c.name, color: c.color, count: counts.get(c.id) ?? 0 }))
    // 类别被删除后仍可能有历史标注，别让它们从说明里消失
    for (const [id, count] of counts) {
      if (!known.has(id)) {
        items.push({ id, name: `类别 ${id}`, color: classColor(classes, id), count })
      }
    }
    return items
  }, [annotations, classes])

  // 只有导入标签、没有模型标注时没有对照意义，保持原来的整图只读预览。
  if (!image || !split.enabled) {
    return (
      <AnnotationCanvas
        readOnly
        showLegend
        onRenameClass={onRenameClass}
      />
    )
  }

  return (
    <SplitCanvas
      imageUrl={api.imageFileUrl(image.id)}
      thumbUrl={api.thumbnailUrl(image.id)}
      width={image.width}
      height={image.height}
      panes={panes}
      hint="Ctrl+滚轮缩放 · 滚轮平移 · 上下视角同步"
      overlay={
        legend.length > 0 ? (
          <div className="canvas-legend" aria-label="当前图片标注颜色说明">
            <div className="canvas-legend-head">
              标注颜色
              <span>{legend.length} 类</span>
            </div>
            <ul>
              {legend.map((item) => (
                <li key={item.id}>
                  <span className="canvas-legend-swatch" style={{ background: item.color }} />
                  <LegendName
                    classId={item.id}
                    name={item.name}
                    onRename={onRenameClass}
                  />
                  <span className="canvas-legend-count">{item.count}</span>
                </li>
              ))}
            </ul>
          </div>
        ) : undefined
      }
    />
  )
}
