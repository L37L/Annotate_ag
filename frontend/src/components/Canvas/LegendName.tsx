import { useEffect, useRef, useState } from 'react'

/**
 * 图例里的类别名：双击就地改名，Enter/失焦提交，Esc 取消。
 *
 * 改名是项目级操作（后端 PATCH /classes/{id}），这里只负责编辑态；
 * 提交失败时由上层回滚并提示，不改本地草稿。
 */
export default function LegendName({
  classId,
  name,
  onRename,
}: {
  classId: number
  name: string
  onRename?: (classId: number, name: string) => void
}) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(name)
  const inputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => setDraft(name), [name])
  useEffect(() => {
    if (editing) {
      inputRef.current?.focus()
      inputRef.current?.select()
    }
  }, [editing])

  if (!onRename) {
    return <span className="canvas-legend-name" title={name}>{name}</span>
  }

  if (editing) {
    const commit = () => {
      const next = draft.trim()
      setEditing(false)
      if (!next || next === name) {
        setDraft(name)
        return
      }
      onRename(classId, next)
    }
    return (
      <input
        ref={inputRef}
        className="canvas-legend-input"
        value={draft}
        aria-label={`修改类别名 ${name}`}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault()
            commit()
          } else if (e.key === 'Escape') {
            e.preventDefault()
            setDraft(name)
            setEditing(false)
          }
        }}
      />
    )
  }

  return (
    <span
      className="canvas-legend-name canvas-legend-name-editable"
      title={`${name}（双击改名）`}
      onDoubleClick={(e) => {
        e.stopPropagation()
        setEditing(true)
      }}
    >
      {name}
    </span>
  )
}
