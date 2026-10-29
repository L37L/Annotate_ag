import type Konva from 'konva'
import { Circle, Group, Label, Line, Tag, Text } from 'react-konva'
import { useRef } from 'react'

import type { EditAnnotation } from '../../api/types'
import { polygonArea } from '../../utils/rle'

const VERTEX_RADIUS = 5

export interface PolygonShapeProps {
  annotation: EditAnnotation
  color: string
  selected: boolean
  scale: number
  /** 正在绘制中的多边形（点还没闭合）——画成虚线并显示每个点 */
  drawing?: boolean
  onChange: (polygon: number[][]) => void
  /** 一次连续操作开始（拖顶点），调用方在此记录快照 */
  onBegin: () => void
  onSelect: (additive: boolean) => void
  onCommit: () => void
}

export default function PolygonShape({
  annotation,
  color,
  selected,
  scale,
  drawing = false,
  onChange,
  onBegin,
  onSelect,
  onCommit,
}: PolygonShapeProps) {
  const poly = annotation.polygon
  const dragIndex = useRef<number | null>(null)
  const dragOrigin = useRef<number[][] | null>(null)

  if (poly.length === 0) return null

  // Line 的 points 是扁平数组 [x1,y1,x2,y2,...]
  const flat = poly.flat()

  const onVertexDown = (e: Konva.KonvaEventObject<MouseEvent>, index: number) => {
    e.cancelBubble = true
    dragIndex.current = index
    dragOrigin.current = poly.map((p) => [...p])
    onBegin()
    onSelect(false)
  }

  const onVertexMove = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const idx = dragIndex.current
    const origin = dragOrigin.current
    if (idx == null || !origin) return
    e.cancelBubble = true
    const stage = e.target.getStage()
    const pointer = stage?.getPointerPosition()
    if (!pointer) return
    const x = (pointer.x - (stage?.x() ?? 0)) / scale
    const y = (pointer.y - (stage?.y() ?? 0)) / scale
    const next = origin.map((p) => [...p])
    next[idx] = [x, y]
    onChange(next)
  }

  const onVertexUp = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (dragIndex.current == null) return
    e.cancelBubble = true
    dragIndex.current = null
    dragOrigin.current = null
    onCommit()
  }

  /** 双击顶点把它删掉；剩不到 3 个点时调用方会丢弃整个多边形。 */
  const onVertexDblClick = (e: Konva.KonvaEventObject<MouseEvent>, index: number) => {
    e.cancelBubble = true
    const next = poly.filter((_, i) => i !== index)
    onChange(next)
    onCommit()
  }

  const area = polygonArea(poly)

  return (
    <Group>
      <Line
        points={flat}
        closed={!drawing}
        stroke={color}
        strokeWidth={(selected ? 3 : 2) / scale}
        dash={drawing ? [10 / scale, 6 / scale] : undefined}
        fill={selected && !drawing ? `${color}33` : undefined}
        onClick={(e) => {
          if (drawing) return
          e.cancelBubble = true
          onSelect(e.evt.shiftKey || e.evt.ctrlKey || e.evt.metaKey)
        }}
        onTap={(e) => {
          if (drawing) return
          e.cancelBubble = true
          onSelect(false)
        }}
        hitStrokeWidth={Math.max(10, 12 / scale)}
        perfectDrawEnabled={false}
      />

      {/* 正在绘制时每个点都显示出来，让人看清下一步会连到哪 */}
      {(drawing || selected) &&
        poly.map((p, i) => (
          <Circle
            key={i}
            x={p[0]}
            y={p[1]}
            radius={VERTEX_RADIUS / scale}
            fill={drawing ? color : '#ffffff'}
            stroke={color}
            strokeWidth={1.5 / scale}
            draggable={false}
            onMouseDown={(e) => !drawing && onVertexDown(e, i)}
            onMouseMove={onVertexMove}
            onMouseUp={onVertexUp}
            onDblClick={(e) => !drawing && onVertexDblClick(e, i)}
            onMouseEnter={(e) => {
              const stage = e.target.getStage()
              if (stage && !drawing) stage.container().style.cursor = 'move'
            }}
            onMouseLeave={(e) => {
              const stage = e.target.getStage()
              if (stage) stage.container().style.cursor = 'default'
            }}
          />
        ))}

      {selected && poly.length >= 3 && (
        // ⚠️ Tag 是 Konva 的 Shape，不是容器，不能把 Text 作为子节点。
        // 必须用 Label（Group）包住 Tag 和 Text，否则点击多边形时
        // react-konva 会执行 tag.add(text) -> "parentInstance.add is not a function"。
        <Label
          x={poly.reduce((m, p) => Math.min(m, p[0]), Infinity)}
          y={poly.reduce((m, p) => Math.min(m, p[1]), Infinity) - 20 / scale}
          listening={false}
        >
          <Tag fill={color} cornerRadius={3 / scale} />
          <Text
            text={`${poly.length} 点 · 面积 ${area.toFixed(0)}px²`}
            fontSize={12 / scale}
            padding={4 / scale}
            fill="#0b0b0e"
          />
        </Label>
      )}
    </Group>
  )
}
