import type Konva from 'konva'
import { Circle, Group, Label, Line, Tag, Text } from 'react-konva'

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
  /** 是否允许整体拖动（选择工具下由画布统一接管） */
  draggable?: boolean
  /** 按下多边形本体，由画布统一接管移动 */
  onStartMove: (e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) => void
  /** 按下一个顶点，由画布统一接管拖动 */
  onStartVertex: (
    e: Konva.KonvaEventObject<MouseEvent | TouchEvent>,
    index: number,
  ) => void
  /** 双击顶点删除；剩不到 3 个点时由画布决定丢弃 */
  onDeleteVertex: (
    e: Konva.KonvaEventObject<Event>,
    index: number,
  ) => void
  onSelect: (additive: boolean) => void
}

export default function PolygonShape({
  annotation,
  color,
  selected,
  scale,
  drawing = false,
  draggable = false,
  onStartMove,
  onStartVertex,
  onDeleteVertex,
  onSelect,
}: PolygonShapeProps) {
  const poly = annotation.polygon

  if (poly.length === 0) return null

  // Line 的 points 是扁平数组 [x1,y1,x2,y2,...]
  const flat = poly.flat()
  const area = polygonArea(poly)

  return (
    <Group>
      <Line
        points={flat}
        closed={!drawing}
        stroke={color}
        strokeWidth={(selected ? 3 : 2) / scale}
        dash={drawing ? [10 / scale, 6 / scale] : undefined}
        // 透明填充让多边形内部也能被点中；不选中时几乎不可见
        fill={selected && !drawing ? `${color}33` : 'rgba(0,0,0,0.001)'}
        onMouseDown={(e) => {
          if (drawing || e.evt.button !== 0) return
          e.cancelBubble = true
          const additive = e.evt.shiftKey || e.evt.ctrlKey || e.evt.metaKey
          if (additive) {
            onSelect(true)
            return
          }
          if (draggable && selected) {
            onStartMove(e)
            return
          }
          onSelect(false)
        }}
        onTouchStart={(e) => {
          if (drawing) return
          e.cancelBubble = true
          if (draggable && selected) {
            onStartMove(e)
            return
          }
          onSelect(false)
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
            onMouseDown={(e) => !drawing && onStartVertex(e, i)}
            onTouchStart={(e) => !drawing && onStartVertex(e, i)}
            onDblClick={(e) => !drawing && onDeleteVertex(e, i)}
            onDblTap={(e) => !drawing && onDeleteVertex(e, i)}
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
            fill="#0f172a"
          />
        </Label>
      )}
    </Group>
  )
}
