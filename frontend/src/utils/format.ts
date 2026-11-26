export function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let v = n
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  return `${v.toFixed(v < 10 && i > 0 ? 1 : 0)} ${units[i]}`
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—'
  if (seconds < 60) return `${seconds.toFixed(0)} 秒`
  const m = Math.floor(seconds / 60)
  if (m < 60) return `${m} 分 ${Math.round(seconds % 60)} 秒`
  const h = Math.floor(m / 60)
  return `${h} 小时 ${m % 60} 分`
}

export function formatTime(ts: number | null | undefined): string {
  if (!ts) return '—'
  return new Date(ts * 1000).toLocaleString('zh-CN', { hour12: false })
}

/** 按类别名给一个稳定的颜色（同名永远同色，便于在网格里辨认）。 */
const PALETTE = [
  '#22d3ee', '#f97316', '#a78bfa', '#4ade80', '#f472b6',
  '#facc15', '#38bdf8', '#fb7185', '#34d399', '#c084fc',
]

export function colorForName(name: string): string {
  let h = 0
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0
  return PALETTE[h % PALETTE.length]
}

/** 状态徽标的中文名与颜色。 */
export const STATUS_META: Record<string, { label: string; color: string }> = {
  unlabeled: { label: '未标注', color: '#6b7280' },
  auto: { label: '自动', color: '#38bdf8' },
  manual: { label: '已改', color: '#a78bfa' },
  verified: { label: '已确认', color: '#4ade80' },
  needs_review: { label: '待复核', color: '#fbbf24' },
  empty: { label: '无检出', color: '#52525b' },
  imported: { label: '导入', color: '#22d3ee' },
}

export function statusMeta(status: string): { label: string; color: string } {
  return STATUS_META[status] ?? { label: status, color: '#6b7280' }
}

let uidCounter = 0
export function nextUid(prefix = 'a'): string {
  uidCounter += 1
  return `${prefix}${uidCounter}`
}
