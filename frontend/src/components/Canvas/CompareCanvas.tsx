import { useMemo } from 'react'

import type { ComparisonItemView, Rle } from '../../api/types'
import SplitCanvas, { type SplitPane, type SplitShape } from './SplitCanvas'

export interface CompareCanvasProps {
  imageUrl: string
  /** 缩略图先垫底，切图时不会先黑屏再出图 */
  thumbUrl?: string
  width: number
  height: number
  items: ComparisonItemView[]
  selectedId: number | null
  showBaseline: boolean
  showCandidate: boolean
  /** 当前图的 baseline / 候选 mask；缺失时只画 polygon/bbox */
  baselineMasks?: Rle[]
  candidateMasks?: Rle[]
  stale?: boolean
}

type Side = 'baseline' | 'candidate'

/**
 * 导入标签 vs 新推理的只读对比画布。
 *
 * 上下两张图共用同一套缩放/平移：上是**模型标注（新推理）**，下是
 * **导入标注（原标签）**。两栏都用类别颜色（`obj.color`），同一个类别在
 * 两张图里颜色一致，方便上下对照；虚线只用来区分「导入」这一侧。
 */
export default function CompareCanvas({
  imageUrl,
  thumbUrl,
  width,
  height,
  items,
  selectedId,
  showBaseline,
  showCandidate,
  baselineMasks = [],
  candidateMasks = [],
  stale,
}: CompareCanvasProps) {
  const panes = useMemo<[SplitPane, SplitPane]>(() => {
    const build = (side: Side) => {
      const shapes: SplitShape[] = []
      for (const item of items) {
        const obj = side === 'baseline' ? item.baseline : item.candidate
        if (!obj) continue
        const selected = selectedId === item.item_id
        shapes.push({
          key: `${side}-${item.item_id}`,
          color: obj.color,
          bbox: obj.bbox as [number, number, number, number],
          polygon: obj.polygon,
          maskIndex: obj.mask_index,
          selected,
          dashed: side === 'baseline',
          opacity:
            item.state === 'pending' || item.state === 'adopting' || item.state === 'unchanged'
              ? 1
              : 0.45,
          label: selected ? `${obj.class_name} · IoU ${item.iou.toFixed(2)}` : undefined,
        })
      }
      return shapes
    }

    return [
      {
        key: 'candidate',
        title: '模型标注（新推理）',
        masks: candidateMasks,
        shapes: build('candidate'),
        hidden: !showCandidate,
      },
      {
        key: 'baseline',
        title: '导入标注（原）',
        masks: baselineMasks,
        shapes: build('baseline'),
        hidden: !showBaseline,
      },
    ]
  }, [items, selectedId, showBaseline, showCandidate, baselineMasks, candidateMasks])

  return (
    <SplitCanvas
      imageUrl={imageUrl}
      thumbUrl={thumbUrl}
      width={width}
      height={height}
      panes={panes}
      hint="Ctrl+滚轮缩放 · 滚轮平移 · 上下视角同步"
      warning={stale ? '原标注在对比后被修改/删除，快照可能与当前不同' : undefined}
    />
  )
}
