import { useEffect, useState } from 'react'

import { api } from '../api/client'
import type { TrainingHint } from '../api/types'

/** 轮询项目是否达到可微调条件（工作台模型栏与复核页共用）。 */
export function useTrainingHint(projectId: string, intervalMs = 6000): TrainingHint | null {
  const [hint, setHint] = useState<TrainingHint | null>(null)

  useEffect(() => {
    let cancelled = false
    const load = async () => {
      try {
        const h = await api.getTrainingHint(projectId)
        if (!cancelled) setHint(h)
      } catch {
        /* 模型记忆关闭或项目刚删除时忽略提示 */
      }
    }
    void load()
    const timer = window.setInterval(() => void load(), intervalMs)
    const onFocus = () => void load()
    window.addEventListener('focus', onFocus)
    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener('focus', onFocus)
    }
  }, [projectId, intervalMs])

  return hint
}
