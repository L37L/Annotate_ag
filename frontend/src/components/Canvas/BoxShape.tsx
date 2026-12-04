import type Konva from 'konva'
import { Group, Label, Rect, Tag, Text } from 'react-konva'

import type { EditAnnotation } from '../../api/types'

/** 8 个缩放手柄的位置（相对框的归一化坐标）。 */
const HANDLES: { name: string; x: number; y: number; cursor: string }[] = [
  { name: 'nw', x: 0, y: 0, cursor: 'nwse-resize' },
  { name: 'n', x: 0.5, y: 0, cursor: 'ns-resize' },
  { name: 'ne', x: 1, y: 0, cursor: 'nesw-resize' },
  { name: 'e', x: 1, y: 0.5, cursor: 'ew-resize' },
  { name: 'se', x: 1, y: 1, cursor: 'nwse-resize' },
  { name: 's', x: 0.5, y: 1, cursor: 'ns-resize' },
  { name: 'sw', x: 0, y: 1, cursor: 'nesw-resize' },
  { name: 'w', x: 0, y: 0.5, cursor: 'ew-resize' },
]

/** 手柄的屏幕尺寸——除以缩放让它在任何缩放下看起来一样大。 */
const HANDLE_SIZE = 8

export interface BoxShapeProps {
  annotation: EditAnnotation
  color: string
  selected: boolean
  scale: number
  draggable: boolean
  /** 按下框体，由画布统一接管拖动（不要在形状内部改坐标） */
  onStartMove: (e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) => void
  /** 按下缩放手柄，由画布统一接管拖动 */
  onStartResize: (
    e: Konva.KonvaEventObject<MouseEvent | TouchEvent>,
    handle: string,
  ) => void
  onSelect: (additive: boolean) => void
}

export default function BoxShape({
  annotation,
  color,
  selected,
  scale,
  draggable,
  onStartMove,
  onStartResize,
  onSelect,
}: BoxShapeProps) {
  const [x1, y1, x2, y2] = annotation.bbox
  const w = x2 - x1
  const h = y2 - y1

  const handleWheelGuard = (e: Konva.KonvaEventObject<MouseEvent>) => {
    // 在框上滚轮仍应缩放画布，不要被形状吃掉
    e.cancelBubble = false
  }

  const hw = HANDLE_SIZE / scale

  return (
    <Group>
      <Rect
        x={x1}
        y={y1}
        width={w}
        height={h}
        stroke={color}
        strokeWidth={(selected ? 3 : 2) / scale}
        dash={annotation.source === 'auto' ? [8 / scale, 5 / scale] : undefined}
        // 透明填充让框内部也能点中拖动；视觉上仍然只有边框
        fill="rgba(0,0,0,0.001)"
        onWheel={handleWheelGuard}
        onMouseDown={(e) => {
          // 只处理左键；中键让事件冒泡到画布做平移
          if (e.evt.button !== 0) return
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
          e.cancelBubble = true
          if (draggable && selected) {
            onStartMove(e)
            return
          }
          onSelect(false)
        }}
        onTap={(e) => {
          e.cancelBubble = true
          onSelect(false)
        }}
        // 命中区域：细边框很难点中，加宽命中范围
        hitStrokeWidth={Math.max(10, 12 / scale)}
        perfectDrawEnabled={false}
      />

      {selected && (
        <>
          {HANDLES.map((hdl) => {
            const hx = x1 + w * hdl.x
            const hy = y1 + h * hdl.y
            return (
              <Rect
                key={hdl.name}
                x={hx - hw / 2}
                y={hy - hw / 2}
                width={hw}
                height={hw}
                fill="#ffffff"
                stroke={color}
                strokeWidth={1.5 / scale}
                onMouseEnter={(e) => {
                  const stage = e.target.getStage()
                  if (stage) stage.container().style.cursor = hdl.cursor
                }}
                onMouseLeave={(e) => {
                  const stage = e.target.getStage()
                  if (stage) stage.container().style.cursor = 'default'
                }}
                onMouseDown={(e) => onStartResize(e, hdl.name)}
                onTouchStart={(e) => onStartResize(e, hdl.name)}
              />
            )
          })}
        </>
      )}

      {selected && (
        <Label x={x1} y={y1} listening={false}>
          <Tag
            fill={color}
            cornerRadius={3 / scale}
            pointerDirection="down"
            pointerWidth={6 / scale}
            pointerHeight={5 / scale}
          />
          <Text
            text={`${w.toFixed(0)}×${h.toFixed(0)}  ${(annotation.score * 100).toFixed(0)}%`}
            fontSize={12 / scale}
            padding={4 / scale}
            fill="#0f172a"
          />
        </Label>
      )}
    </Group>
  )
}
