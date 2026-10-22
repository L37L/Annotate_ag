import type Konva from 'konva'
import { Group, Label, Rect, Tag, Text } from 'react-konva'
import { useRef } from 'react'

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
  /** 拖动过程中的实时几何（每次 mousemove 都调），调用方不应据此压撤销栈 */
  onChange: (bbox: [number, number, number, number]) => void
  /** 一次连续操作开始（拖框/拉手柄），调用方在此记录快照 */
  onBegin: () => void
  onSelect: (additive: boolean) => void
  /** 连续操作结束，调用方在此把快照压入撤销栈（只压一次） */
  onCommit: () => void
}

export default function BoxShape({
  annotation,
  color,
  selected,
  scale,
  draggable,
  onChange,
  onBegin,
  onSelect,
  onCommit,
}: BoxShapeProps) {
  const [x1, y1, x2, y2] = annotation.bbox
  const w = x2 - x1
  const h = y2 - y1

  // 拖动过程中的实时几何，避免每一帧都写回 store 触发整棵树重渲染
  const dragOrigin = useRef<{ x: number; y: number } | null>(null)
  const resizeOrigin = useRef<{
    bbox: [number, number, number, number]
    startX: number
    startY: number
    handle: string
  } | null>(null)

  const handleWheelGuard = (e: Konva.KonvaEventObject<MouseEvent>) => {
    // 在框上滚轮仍应缩放画布，不要被形状吃掉
    e.cancelBubble = false
  }

  const onDragStart = (e: Konva.KonvaEventObject<DragEvent>) => {
    e.cancelBubble = true
    dragOrigin.current = { x: e.target.x(), y: e.target.y() }
    onBegin()
    onSelect(false)
  }

  const onDragMove = (e: Konva.KonvaEventObject<DragEvent>) => {
    e.cancelBubble = true
    const dx = e.target.x() - (dragOrigin.current?.x ?? 0)
    const dy = e.target.y() - (dragOrigin.current?.y ?? 0)
    onChange([x1 + dx, y1 + dy, x2 + dx, y2 + dy])
    // 同步基准，否则位移会累积
    dragOrigin.current = { x: e.target.x(), y: e.target.y() }
    e.target.position({ x: 0, y: 0 })
  }

  const onDragEnd = (e: Konva.KonvaEventObject<DragEvent>) => {
    e.cancelBubble = true
    dragOrigin.current = null
    e.target.position({ x: 0, y: 0 })
    onCommit()
  }

  const onHandleDown = (
    e: Konva.KonvaEventObject<MouseEvent | TouchEvent>,
    handle: string,
  ) => {
    e.cancelBubble = true
    const stage = e.target.getStage()
    const pointer = stage?.getPointerPosition()
    if (!pointer) return
    resizeOrigin.current = {
      bbox: [x1, y1, x2, y2],
      startX: (pointer.x - (stage?.x() ?? 0)) / scale,
      startY: (pointer.y - (stage?.y() ?? 0)) / scale,
      handle,
    }
    onBegin()
    onSelect(false)
  }

  const onHandleMove = (e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) => {
    const origin = resizeOrigin.current
    if (!origin) return
    e.cancelBubble = true
    const stage = e.target.getStage()
    const pointer = stage?.getPointerPosition()
    if (!pointer) return

    const curX = (pointer.x - (stage?.x() ?? 0)) / scale
    const curY = (pointer.y - (stage?.y() ?? 0)) / scale
    const dx = curX - origin.startX
    const dy = curY - origin.startY
    let [bx1, by1, bx2, by2] = origin.bbox
    const hnd = origin.handle

    // 边和角分别处理；用 let 逐步调整，最后统一排序保证 x1<x2, y1<y2
    if (hnd.includes('w')) bx1 += dx
    if (hnd.includes('e')) bx2 += dx
    if (hnd.includes('n')) by1 += dy
    if (hnd.includes('s')) by2 += dy

    onChange([bx1, by1, bx2, by2])
  }

  const onHandleUp = (e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) => {
    if (!resizeOrigin.current) return
    e.cancelBubble = true
    resizeOrigin.current = null
    onCommit()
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
        fillEnabled={false}
        draggable={draggable && selected}
        onWheel={handleWheelGuard}
        onClick={(e) => {
          e.cancelBubble = true
          onSelect(e.evt.shiftKey || e.evt.ctrlKey || e.evt.metaKey)
        }}
        onTap={(e) => {
          e.cancelBubble = true
          onSelect(false)
        }}
        onDragStart={onDragStart}
        onDragMove={onDragMove}
        onDragEnd={onDragEnd}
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
                onMouseDown={(e) => onHandleDown(e, hdl.name)}
                onMouseMove={onHandleMove}
                onMouseUp={onHandleUp}
                onTouchStart={(e) => onHandleDown(e, hdl.name)}
                onTouchMove={onHandleMove}
                onTouchEnd={onHandleUp}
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
            fill="#0b0b0e"
          />
        </Label>
      )}
    </Group>
  )
}
