import { useEffect, useState } from 'react'

/**
 * 在中央图片区就地查看探测拼图。
 *
 * 以前 ProbeSheet 用 `<a target="_blank">`，在远程操作/内嵌浏览器里会跳出
 * 应用、甚至把确认卡片顶掉。这里改成应用内覆盖层，和看原图是同一个位置。
 */
export default function SheetViewer({
  url,
  onClose,
}: {
  url: string
  onClose: () => void
}) {
  const [actualSize, setActualSize] = useState(false)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="sheet-viewer">
      <div className="sheet-viewer-head">
        <span>探测拼图</span>
        <div className="sheet-viewer-actions">
          <button type="button" className="btn-ghost tiny" onClick={() => setActualSize((v) => !v)}>
            {actualSize ? '适应窗口' : '原始大小'}
          </button>
          <button type="button" className="btn-ghost tiny" onClick={onClose}>
            关闭 (Esc)
          </button>
        </div>
      </div>
      <div className={`sheet-viewer-body${actualSize ? ' actual' : ''}`}>
        <img src={url} alt="探测拼图" />
      </div>
    </div>
  )
}
