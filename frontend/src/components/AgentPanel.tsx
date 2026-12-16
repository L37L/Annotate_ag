import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { ApiError, api, errorText } from '../api/client'
import type {
  AgentMessage,
  AgentPending,
  AgentReply,
  AgentSession,
  AgentHealth,
  PlanProbeSummary,
  ProbeStats,
  Task,
  TaskSummary,
} from '../api/types'
import { formatTime } from '../utils/format'
import ExportCard from './ExportCard'

export interface AgentPanelProps {
  projectId: string
  /** 任务创建后通知外层刷新任务列表 */
  onTaskCreated?: (taskId: string) => void
  /** 在中央图片区打开拼图（不跳新页面） */
  onOpenSheet?: (url: string) => void
  /** 丢弃/重跑等操作后让工作台刷新图片与标注 */
  onDataChanged?: () => void
}

interface RestoredSession {
  session: AgentSession
  messages: AgentMessage[]
  pending: AgentPending | null
}

/**
 * 按项目缓存“恢复哪个会话”。
 *
 * 之前每次挂载面板都无条件 `createSession`，于是：
 *   - 切到复核页再切回来，对话全没了（新建了一个空会话）；
 *   - React StrictMode 开发模式下 effect 跑两次，还会多建一条空记录。
 * 现在先列出现有会话，复用最近一个真正说过话的；Promise 缓存同时挡住
 * StrictMode 的双重初始化。
 */
const restoreCache = new Map<string, Promise<RestoredSession>>()

/**
 * 已经答过的 pending（按 tool_call_id）。
 *
 * 服务端在确认请求处理期间可能仍返回旧 pending（慢请求）或历史 pending
 * 没清干净，前端就会出现「明明点了选项，卡片又回来了」。把答过的 id 记下来，
 * 只有**新的** tool_call_id 才允许弹出新卡片。
 * 存在 sessionStorage：切页签/短暂刷新后仍然有效。
 */
function answeredKey(sessionId: string): string {
  return `annotate.agent.answered.${sessionId}`
}

function loadAnswered(sessionId: string): Set<string> {
  try {
    const raw = window.sessionStorage.getItem(answeredKey(sessionId))
    const list = raw ? (JSON.parse(raw) as unknown) : []
    return new Set(Array.isArray(list) ? list.map(String) : [])
  } catch {
    return new Set()
  }
}

function saveAnswered(sessionId: string, ids: Set<string>): void {
  try {
    window.sessionStorage.setItem(answeredKey(sessionId), JSON.stringify([...ids]))
  } catch {
    /* 隐私模式忽略 */
  }
}

const DISMISSED_TASKS_KEY = 'annotate.agent.dismissedTasks'

function loadDismissedTasks(): Set<string> {
  try {
    const raw = window.localStorage.getItem(DISMISSED_TASKS_KEY)
    const list = raw ? (JSON.parse(raw) as unknown) : []
    return new Set(Array.isArray(list) ? list.map(String) : [])
  } catch {
    return new Set()
  }
}

function saveDismissedTasks(ids: Set<string>): void {
  try {
    window.localStorage.setItem(DISMISSED_TASKS_KEY, JSON.stringify([...ids]))
  } catch {
    /* 隐私模式忽略 */
  }
}

function restoreSession(projectId: string): Promise<RestoredSession> {
  const cached = restoreCache.get(projectId)
  if (cached) return cached

  const task = (async (): Promise<RestoredSession> => {
    const { sessions } = await api.listSessions(projectId)
    // 跳过以前 bug 留下的空会话（message_count === 0）
    const target = sessions.find((s) => (s.message_count ?? 0) > 0)
    if (target) {
      const data = await api.getSession(target.id)
      return {
        session: data.session,
        messages: data.messages,
        // 只有会话确实处于等待确认状态时才恢复卡片，避免陈旧 pending 残留
        pending:
          data.session.state === 'awaiting_confirm'
            ? ((data.pending as AgentPending | null) ?? null)
            : null,
      }
    }
    const { session } = await api.createSession(projectId)
    return { session, messages: [], pending: null }
  })()

  restoreCache.set(projectId, task)
  // 失败不要缓存，否则重试会一直拿到同一个 rejected promise
  task.catch(() => restoreCache.delete(projectId))
  return task
}

/**
 * Agent 对话面板。
 *
 * 这里体现方案里最关键的一条分工：**模型看不到图**。
 * 所以：
 *   - 探测的**统计数字**回灌给模型，它据此判断提示词/阈值是否需要调整；
 *   - 同一批抽样的**拼图**展示在人面前（下面的确认卡片），由人做最终判断。
 * 两者互补，缺一不可——只给模型数字会漏掉「框错了但分数很高」这类错误，
 * 只给人图则模型无法自动调参。
 */
export default function AgentPanel({
  projectId,
  onTaskCreated,
  onOpenSheet,
  onDataChanged,
}: AgentPanelProps) {
  const nav = useNavigate()
  const [session, setSession] = useState<AgentSession | null>(null)
  const [messages, setMessages] = useState<AgentMessage[]>([])
  const [pending, setPending] = useState<AgentPending | null>(null)
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [error, setError] = useState('')
  const [available, setAvailable] = useState<boolean | null>(null)
  const [healthNote, setHealthNote] = useState('')
  const [elapsed, setElapsed] = useState(0)
  // 当前会话关联的任务：用于在小批量任务完成后展示结果与下一步选项
  const [taskId, setTaskId] = useState<string | null>(null)
  const [taskInfo, setTaskInfo] = useState<Task | null>(null)
  const [taskSummary, setTaskSummary] = useState<TaskSummary | null>(null)
  // 选项卡片可以收起；新的 pending / 新任务出现时自动展开
  const [pendingCollapsed, setPendingCollapsed] = useState(false)
  const [taskCollapsed, setTaskCollapsed] = useState(false)
  // 用户主动关闭过的任务结果卡；持久化，避免每次打开项目都重新弹出旧任务
  const [taskDismissed, setTaskDismissed] = useState(false)
  // 导出结果/历史卡片来自落库 tool 消息，刷新会话后仍可恢复；关闭只影响当前会话视图
  const [dismissedExportCardKey, setDismissedExportCardKey] = useState<string | null>(null)
  // SSE 流式草稿：模型增量文本按平滑节奏逐字显示，完成后与落库消息原子切换
  const [streamText, setStreamText] = useState('')
  const [streamStep, setStreamStep] = useState('')
  const streamTargetRef = useRef('')
  const streamShownRef = useRef(0)
  const streamRafRef = useRef<number | null>(null)
  const streamStartedRef = useRef(0)
  const streamLastTsRef = useRef(0)
  const streamBudgetRef = useRef(0)
  const streamWaitersRef = useRef<Array<() => void>>([])
  const streamRoundRef = useRef(0)
  const streamActiveRef = useRef(false)

  const listRef = useRef<HTMLDivElement | null>(null)
  const stickToBottomRef = useRef(true)
  const answeredRef = useRef<Set<string>>(new Set())
  const answeredSessionRef = useRef<string>('')
  // Workspace 传的是内联函数，直接放进 effect 依赖会每帧重启轮询；
  // 用 ref 保存最新回调，任务结束时只调一次。
  const onDataChangedRef = useRef(onDataChanged)
  const [health, setHealth] = useState<AgentHealth | null>(null)
  useEffect(() => {
    onDataChangedRef.current = onDataChanged
  }, [onDataChanged])

  const exportCard = useMemo(() => extractExportCard(messages), [messages])
  const showExportCard =
    Boolean(exportCard) &&
    exportCard?.key !== dismissedExportCardKey &&
    !(pending && !busy)

  const isAnswered = useCallback(
    (p: AgentPending | null | undefined): boolean =>
      Boolean(p?.tool_call_id && answeredRef.current.has(p.tool_call_id)),
    [],
  )

  /** 只展示「没答过」的 pending；已答过的一律不弹。 */
  const applyPending = useCallback(
    (p: AgentPending | null | undefined) => {
      setPending(p && !isAnswered(p) ? p : null)
    },
    [isAnswered],
  )

  const markAnswered = useCallback((p: AgentPending | null | undefined) => {
    const sid = answeredSessionRef.current
    if (!p?.tool_call_id || !sid) return
    answeredRef.current.add(p.tool_call_id)
    saveAnswered(sid, answeredRef.current)
  }, [])

  const unmarkAnswered = useCallback((p: AgentPending | null | undefined) => {
    const sid = answeredSessionRef.current
    if (!p?.tool_call_id || !sid) return
    answeredRef.current.delete(p.tool_call_id)
    saveAnswered(sid, answeredRef.current)
  }, [])

  // ---- 初始化：健康检查 + 恢复（或新建）会话 ----
  useEffect(() => {
    let cancelled = false
    void (async () => {
      try {
        const h = await api.agentHealth()
        if (cancelled) return
        setHealth(h)
        setAvailable(h.available)
        setHealthNote(h.available ? '' : (h.error ?? '模型服务不可用'))
        // 不可用时不要建会话，否则每挂载一次就多一条空记录
        if (!h.available) return
        // 不在挂载时预热 SAM3/VLM：纯文本问答不应占显存，
        // 只有真正调用 probe/视觉工具时才按需加载。
      } catch (e) {
        if (!cancelled) {
          setAvailable(false)
          setHealthNote(errorText(e))
        }
        return
      }
      try {
        const restored = await restoreSession(projectId)
        if (cancelled) return
        answeredSessionRef.current = restored.session.id
        answeredRef.current = loadAnswered(restored.session.id)
        setSession(restored.session)
        setMessages(restored.messages)
        applyPending(restored.pending)
        setTaskId(restored.session.task_id ?? null)
      } catch (e) {
        if (!cancelled) setError(errorText(e))
      }
    })()
    return () => {
      cancelled = true
    }
  }, [applyPending, projectId])

  // ---- 处理中计时：让“正在处理”看起来是活的，而不是卡死 ----
  useEffect(() => {
    if (!busy) {
      setElapsed(0)
      return
    }
    const startedAt = Date.now()
    setElapsed(0)
    const timer = window.setInterval(
      () => setElapsed(Math.floor((Date.now() - startedAt) / 1000)),
      1000,
    )
    return () => window.clearInterval(timer)
  }, [busy])

  // 一轮 Agent 可能跑几分钟。工具结果是一步步落库的，处理期间定时回读，
  // 让「正在执行 probe_prompt」这类进度可见，而不是一个静止的计时器。
  useEffect(() => {
    if (!busy || !session) return
    let cancelled = false
    const tick = async () => {
      // SSE 期间由事件驱动刷新；只有流断开/回退路径才用轮询兜底
      if (streamActiveRef.current) return
      try {
        const data = await api.getSession(session.id)
        if (!cancelled) {
          setMessages((prev) => {
            const last = data.messages[data.messages.length - 1]
            const prevLast = prev[prev.length - 1]
            if (prev.length === data.messages.length && last?.id === prevLast?.id) {
              return prev
            }
            return data.messages
          })
        }
      } catch {
        /* 处理中的瞬时读取失败忽略，下一次再试 */
      }
    }
    const timer = window.setInterval(() => void tick(), 2000)
    void tick()
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [busy, session])

  useEffect(() => {
    setPendingCollapsed(false)
  }, [pending?.tool_call_id])

  useEffect(() => {
    setTaskCollapsed(false)
    setTaskDismissed(taskId ? loadDismissedTasks().has(taskId) : false)
  }, [taskId])

  // ---- 小批量任务轮询：完成后取结果统计 ----
  useEffect(() => {
    if (!taskId) {
      setTaskInfo(null)
      setTaskSummary(null)
      return
    }
    let cancelled = false
    let timer: number | null = null
    // 只有本次面板里真正观察到「运行 → 结束」才触发工作台刷新；
    // 恢复一个几天前的已完成任务时不该无端重载当前图片。
    let sawRunning = false

    const tick = async () => {
      try {
        const { task } = await api.getTask(taskId)
        if (cancelled) return
        setTaskInfo(task)
        if (['pending', 'running'].includes(task.state)) sawRunning = true
        if (['done', 'partial', 'failed', 'cancelled'].includes(task.state)) {
          try {
            const { summary } = await api.taskSummary(taskId)
            if (!cancelled) setTaskSummary(summary)
          } catch {
            /* 统计失败不影响任务状态展示 */
          }
          if (!cancelled && sawRunning) {
            // 任务刚结束时刷新当前图和网格状态（工作台会在 dirty 时跳过回读）
            onDataChangedRef.current?.()
          }
          return
        }
      } catch {
        /* 轮询期间的瞬时错误忽略，下一轮再试 */
      }
      if (!cancelled) timer = window.setTimeout(() => void tick(), 2000)
    }

    void tick()
    return () => {
      cancelled = true
      if (timer != null) window.clearTimeout(timer)
    }
  }, [taskId])

  const applySessionData = useCallback((
    data: Awaited<ReturnType<typeof api.getSession>>,
  ) => {
    setMessages(data.messages)
    applyPending(
      data.session.state === 'awaiting_confirm'
        ? ((data.pending as AgentPending | null) ?? null)
        : null,
    )
    setSession(data.session)
    if (data.session.task_id) setTaskId(data.session.task_id)
  }, [applyPending])

  const refresh = useCallback(async () => {
    if (!session) return null
    const data = await api.getSession(session.id)
    applySessionData(data)
    return data
  }, [applySessionData, session])

  const resolveStreamWaiters = useCallback(() => {
    const waiters = streamWaitersRef.current
    streamWaitersRef.current = []
    for (const fn of waiters) fn()
  }, [])

  const resetStream = useCallback(() => {
    streamRoundRef.current += 1
    streamTargetRef.current = ''
    streamShownRef.current = 0
    streamStartedRef.current = 0
    streamLastTsRef.current = 0
    streamBudgetRef.current = 0
    if (streamRafRef.current != null) {
      window.cancelAnimationFrame(streamRafRef.current)
      streamRafRef.current = null
    }
    resolveStreamWaiters()
    setStreamText('')
  }, [resolveStreamWaiters])

  /** 等待当前草稿按节奏全部显示（或超时），用于和落库消息做无闪烁切换。 */
  const waitStreamRevealed = useCallback((timeoutMs = 6000) => {
    return new Promise<void>((resolve) => {
      if (streamShownRef.current >= streamTargetRef.current.length) {
        resolve()
        return
      }
      let settled = false
      let timer: number | undefined
      const done = () => {
        if (settled) return
        settled = true
        if (timer !== undefined) window.clearTimeout(timer)
        resolve()
      }
      timer = window.setTimeout(done, timeoutMs)
      streamWaitersRef.current.push(done)
    })
  }, [])

  /**
   * 逐字推进草稿。短回答也能看到平滑出现（最短约 0.3~0.9s），
   * 模型输出很急/积压很多时加速追平，避免变成整段突然弹出。
   * 用字符预算（累加 dt × 速率，保留小数）而不是整帧取整，
   * 慢速时不会卡顿、快速变换时也不会一帧跳一大段。
   */
  const pumpStream = useCallback(() => {
    streamRafRef.current = null
    const target = streamTargetRef.current
    const total = target.length
    let shown = streamShownRef.current
    if (shown >= total) {
      resolveStreamWaiters()
      return
    }
    const now = performance.now()
    if (!streamStartedRef.current) streamStartedRef.current = now
    if (!streamLastTsRef.current) streamLastTsRef.current = now
    const dt = Math.max(8, Math.min(80, now - streamLastTsRef.current))
    streamLastTsRef.current = now
    const remaining = total - shown
    const minMs = Math.min(1600, Math.max(420, total * 14 + 300))
    const elapsed = now - streamStartedRef.current

    // 字符/毫秒：积压越多越快；前段按回答长度保证最短展示时间
    let rate = remaining > 160 ? 0.36 : remaining > 48 ? 0.16 : 0.07
    if (elapsed < minMs) {
      rate = Math.min(rate, Math.min(0.36, total / minMs))
    }
    streamBudgetRef.current += dt * rate
    const take = Math.floor(streamBudgetRef.current)
    if (take > 0) {
      streamBudgetRef.current -= take
      shown = Math.min(total, shown + take)
      streamShownRef.current = shown
      setStreamText(target.slice(0, shown))
    }
    if (shown >= total) {
      resolveStreamWaiters()
      return
    }
    streamRafRef.current = window.requestAnimationFrame(pumpStream)
  }, [resolveStreamWaiters])

  const appendStreamDelta = useCallback((text: string) => {
    streamTargetRef.current += text
    if (streamRafRef.current != null) return
    streamLastTsRef.current = performance.now()
    streamRafRef.current = window.requestAnimationFrame(pumpStream)
  }, [pumpStream])

  useEffect(() => () => {
    if (streamRafRef.current != null) {
      window.cancelAnimationFrame(streamRafRef.current)
      streamRafRef.current = null
    }
    resolveStreamWaiters()
  }, [resolveStreamWaiters])

  /** 工具调用轮结束后：先让草稿显示完，再用落库消息替换（避免文字骤消）。 */
  const syncAfterReveal = useCallback((round: number) => {
    const sid = session?.id
    if (!sid) return
    void (async () => {
      try {
        await waitStreamRevealed(6000)
        if (round !== streamRoundRef.current) return
        const data = await api.getSession(sid)
        if (round !== streamRoundRef.current) return
        applySessionData(data)
        if (round === streamRoundRef.current) resetStream()
      } catch {
        /* 草稿刷新失败由最终 refresh / 轮询兜底 */
      }
    })()
  }, [applySessionData, resetStream, session?.id, waitStreamRevealed])

  const handleStreamEvent = useCallback((event: string, data: unknown) => {
    const obj = (data && typeof data === 'object' ? data : {}) as Record<string, unknown>
    if (event === 'assistant_start') {
      resetStream()
      setStreamStep('模型正在生成…')
      return
    }
    if (event === 'delta') {
      const text = typeof obj.text === 'string' ? obj.text : ''
      if (text) appendStreamDelta(text)
      return
    }
    if (event === 'assistant_done') {
      const names = Array.isArray(obj.tool_calls)
        ? obj.tool_calls.map((v) => String(v)).filter(Boolean)
        : []
      setStreamStep(names.length ? `调用工具 ${names.join('、')}` : '')
      // 最终回答由 send/confirm 在 SSE 结束后统一收尾；
      // 带工具调用的中间回复先等草稿放完再刷新出工具轨迹。
      if (names.length > 0) syncAfterReveal(streamRoundRef.current)
      return
    }
    if (event === 'tool_start') {
      const tool = typeof obj.tool === 'string' ? obj.tool : '工具'
      // 不要在这里 resetStream：上一段文字可能还在逐字显示，清掉会显得突兀
      setStreamStep(`正在执行 ${tool}`)
      return
    }
    if (event === 'tool_result') {
      const tool = typeof obj.tool === 'string' ? obj.tool : ''
      setStreamStep(tool ? `已完成 ${tool}` : '工具已返回结果')
      syncAfterReveal(streamRoundRef.current)
      return
    }
    if (event === 'done') {
      const r = data as AgentReply
      setStreamStep('')
      applyPending(r?.paused ? (r.pending ?? null) : null)
      if (r?.error) setError(r.error)
      if (r?.session?.task_id) setTaskId(r.session.task_id)
      return
    }
    if (event === 'error') {
      const msg = typeof obj.error === 'string' ? obj.error : 'Agent 执行失败'
      resetStream()
      setStreamStep('')
      setError(msg)
      void refresh().catch(() => undefined)
    }
  }, [appendStreamDelta, applyPending, refresh, resetStream, syncAfterReveal])

  useEffect(() => {
    const el = listRef.current
    // 用户往上翻看历史时，不要被每 2 秒的进度轮询强行拽回底部。
    if (el && stickToBottomRef.current) el.scrollTop = el.scrollHeight
  }, [messages, pending, streamText])

  const onChatScroll = () => {
    const el = listRef.current
    if (!el) return
    stickToBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
  }

  const send = async (textArg?: string) => {
    const text = (textArg ?? input).trim()
    if (!text || !session || busy) return
    const previousPending = pending
    // 用户用文字回复时，旧选项卡就作废了；立刻收起，直到 Agent 给出新的问题
    markAnswered(previousPending)
    setPending(null)
    setBusy(true)
    setStopping(false)
    setError('')
    streamActiveRef.current = true
    resetStream()
    setStreamStep('')
    if (textArg === undefined) setInput('')
    // 乐观显示用户消息，不等服务端返回（一轮工具调用可能跑几十秒）
    stickToBottomRef.current = true
    setMessages((prev) => [
      ...prev,
      {
        id: -Date.now(),
        session_id: session.id,
        role: 'user',
        content: text,
        tool_calls_json: [],
        name: '',
        created_at: Date.now() / 1000,
      },
    ])
    try {
      await api.streamMessage(session.id, text, handleStreamEvent)
      // 等草稿逐字显示完，再一次性切到落库消息，避免“最后一帧突然消失”
      await waitStreamRevealed(6000)
      const data = await api.getSession(session.id)
      applySessionData(data)
    } catch (e) {
      // 请求没送达时旧选项仍然有效，放回来方便重试
      unmarkAnswered(previousPending)
      setPending(previousPending)
      setError(errorText(e))
    } finally {
      streamActiveRef.current = false
      resetStream()
      setStreamStep('')
      setBusy(false)
      setStopping(false)
    }
  }

  const stopAgent = async () => {
    if (!session || stopping) return
    setStopping(true)
    try {
      await api.cancelAgentSession(session.id)
    } catch (e) {
      setStopping(false)
      setError(errorText(e))
    }
  }

  const confirm = async (body: { approved?: boolean; spec?: Record<string, unknown>; answer?: string }) => {
    if (!session || busy) return
    const previous = pending
    // 立刻收起卡片：任务创建/回答已经提交，继续占着面板会挡住任务进度。
    // 同时记住这个 tool_call_id，之后服务端再返回同一个旧 pending 也不会弹出。
    markAnswered(previous)
    setPending(null)
    setBusy(true)
    setStopping(false)
    setError('')
    streamActiveRef.current = true
    resetStream()
    setStreamStep('')
    try {
      // tool_call_id 对同一张卡片稳定：超时重试时带上它，服务端能识别
      // 「这件事已经做过」并直接返回第一次的结果，而不是再建一个任务。
      await api.streamConfirm(
        session.id,
        {
          ...body,
          idempotency_key: previous?.tool_call_id || undefined,
        },
        handleStreamEvent,
      )
      await waitStreamRevealed(6000)
      const data = await api.getSession(session.id)
      applySessionData(data)
      const tid = (data?.session as AgentSession | undefined)?.task_id
      if (tid) {
        setTaskId(tid)
        onTaskCreated?.(tid)
      }
    } catch (e) {
      setError(errorText(e))
      if (e instanceof ApiError) {
        // 409/404 说明服务端已经不在等待这个 pending：以服务端状态为准
        try {
          await refresh()
        } catch {
          setPending(null)
        }
      } else {
        // 网络错误：请求可能根本没到服务端，旧卡片仍可重试
        unmarkAnswered(previous)
        setPending(previous)
      }
    } finally {
      streamActiveRef.current = false
      resetStream()
      setStreamStep('')
      setBusy(false)
      setStopping(false)
    }
  }

  const refreshTaskSummary = useCallback(async () => {
    if (!taskId) return
    try {
      const { summary } = await api.taskSummary(taskId)
      setTaskSummary(summary)
    } catch {
      /* 忽略 */
    }
  }, [taskId])

  /** 换方案时明确丢弃本批自动标注（保留人工修改），再让 Agent 重新规划。 */
  const retryDiscard = async () => {
    setTaskCollapsed(true)
    if (!taskId || busy) return
    setBusy(true)
    setError('')
    try {
      await api.discardTaskResults(taskId)
      await refreshTaskSummary()
      onDataChanged?.()
    } catch (e) {
      setError(errorText(e))
      setBusy(false)
      return
    }
    setBusy(false)
    await send('这批结果不满意，已丢弃本批自动标注。请换一个方案重新探测，再给我方案。')
  }

  const dismissTask = () => {
    if (!taskInfo) return
    const ids = loadDismissedTasks()
    ids.add(taskInfo.id)
    saveDismissedTasks(ids)
    setTaskDismissed(true)
  }

  const showTask = () => {
    if (!taskInfo) return
    const ids = loadDismissedTasks()
    ids.delete(taskInfo.id)
    saveDismissedTasks(ids)
    setTaskDismissed(false)
  }

  // 工具消息不再按长度丢弃：探测统计里带着拼图 URL，正是用户要看的
  const visible = useMemo(() => messages.filter((m) => m.role !== 'system'), [messages])

  // 处理中显示当前步骤：最新一条 assistant 的工具调用或刚返回的工具结果。
  const lastStep = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const m = messages[i]
      if (m.role === 'assistant' && m.tool_calls_json?.length) {
        const names = (m.tool_calls_json as { function?: { name?: string } }[])
          .map((tc) => tc.function?.name)
          .filter(Boolean)
        if (names.length) return `正在执行 ${names.join('、')}`
      }
      if (m.role === 'tool') return m.name ? `已完成 ${m.name}` : '工具已返回结果'
      if (m.role === 'user') break
    }
    return ''
  }, [messages])

  // 只有真正走「看图/探测」的工具才可能触发 SAM3/VLM 冷加载。
  // 纯文本问答慢是 LLM 本身在生成，不该误报成「SAM3 加载」。
  const activeStep = streamStep || lastStep
  const coldStartStep = useMemo(
    () => /probe_prompt|compare_tiling|vlm_review_task|inspect_image|verify_annotation|name_crop|score_crop/.test(activeStep),
    [activeStep],
  )

  const isLocal = health?.auth_required === false
  const offlineHint =
    healthNote ||
    health?.error ||
    (isLocal
      ? `本地模型服务不可达（${health?.base_url || '未配置地址'}）。` +
        '请确认 vLLM/SGLang 已启动，且 LOCAL_LLM_BASE_URL 指向 .../v1。'
      : '未配置模型 API key。可在 .env 填写 DEEPSEEK_API_KEY，' +
        '或设置 LLM_PROVIDER=local_llm 指向本地服务。')
  // 配置齐全但服务没起：仍允许发消息（可能马上启动），但要提前提醒，
  // 否则用户只会看到一轮「调用失败」。
  const reachableWarning =
    health && health.available && health.reachable === false
      ? `模型服务暂时不可达（${health.base_url || '未配置地址'}）：` +
        `${health.reachable_error || '连接失败'}。启动服务后刷新页面即可。`
      : ''
  const healthLabel = health
    ? [health.provider, health.model].filter(Boolean).join(' · ')
    : ''

  if (available === false) {
    return (
      <div className="agent-panel">
        <div className="agent-offline">
          <strong>Agent 不可用</strong>
          <p>{offlineHint}</p>
          <p className="muted small">
            纯人工标注流程不受影响。
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="agent-panel">
      <div className="panel-title">
        Agent
        {healthLabel && <span className="muted small">{healthLabel}</span>}
      </div>

      {reachableWarning && <div className="warn small pad">{reachableWarning}</div>}

      <div className="chat-list" ref={listRef} onScroll={onChatScroll}>
        {visible.length === 0 && (
          <div className="chat-hint">
            <p>可以直接说：</p>
            <ul>
              <li>「把 /path/imgs 里的船只标出来」</li>
              <li>「用这张示例图的标注，把其余图片标出同类物体」</li>
              <li>「先看看这个文件夹里有什么」</li>
            </ul>
          </div>
        )}
        {visible.map((m) => (
          <ChatBubble key={m.id} message={m} onOpenSheet={onOpenSheet} />
        ))}
        {busy && streamText && (
          <div className="chat-bubble assistant streaming">
            <div className="chat-stream-text">
              {cleanSheetUrls(streamText)}
              <span className="chat-stream-cursor">▍</span>
            </div>
          </div>
        )}
        {busy && (
          <div className="chat-busy">
            <div className="chat-busy-head">
              <span>
                Agent 正在处理…
                {elapsed > 0 && <span className="muted"> {elapsed}s</span>}
                {activeStep && <span className="chat-busy-step"> · {activeStep}</span>}
              </span>
              <button
                type="button"
                className="btn-ghost tiny"
                disabled={stopping}
                onClick={() => void stopAgent()}
                title="停止当前流式生成或工具步骤（当前步骤结束后生效）"
              >
                {stopping ? '正在停止…' : '停止'}
              </button>
            </div>
            {elapsed >= 15 && (
              <div className="muted small">
                {coldStartStep
                  ? '首次探测/视觉工具要加载 SAM3 或 VLM，冷启动通常 1~2 分钟；加载后会复用。处理期间可以继续看图库或复核页。'
                  : '模型正在生成回复。本地模型处理长上下文时通常需要几十秒，不是 SAM3 在加载。'}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 操作卡片放在独立滚动区：对话再长也不能把待确认卡片压扁。
          处理中时不显示选项卡，避免旧卡片在请求返回前继续占着面板。 */}
      {((pending && !busy) ||
        (taskInfo && !taskDismissed) ||
        showExportCard) && (
        <div className="agent-cards">
          {pending && !busy && (
            <PendingCard
              projectId={projectId}
              pending={pending}
              busy={busy}
              collapsed={pendingCollapsed}
              onToggle={() => setPendingCollapsed((v) => !v)}
              onConfirm={confirm}
              onOpenSheet={onOpenSheet}
            />
          )}

          {showExportCard && exportCard && (
            exportCard.kind === 'history' ? (
              <ExportHistoryCard
                data={exportCard.data}
                onDismiss={() => setDismissedExportCardKey(exportCard.key)}
                onOpenExport={() => nav(`/p/${projectId}/export`)}
              />
            ) : (
              <ExportResultCard
                data={exportCard.data}
                onDismiss={() => setDismissedExportCardKey(exportCard.key)}
                onOpenExport={() => nav(`/p/${projectId}/export`)}
              />
            )
          )}

          {taskInfo && !taskDismissed && (
            <TaskResultCard
              task={taskInfo}
              summary={taskSummary}
              busy={busy}
              collapsed={taskCollapsed}
              onToggle={() => setTaskCollapsed((v) => !v)}
              onDismiss={dismissTask}
              onOpenImage={(id) => {
                setTaskCollapsed(true)
                nav(`/p/${projectId}/review?image=${id}`)
              }}
              onOpenBatch={() => {
                setTaskCollapsed(true)
                nav(`/p/${projectId}?task=${taskInfo.id}`)
              }}
              onOpenExport={() => {
                setTaskCollapsed(true)
                nav(`/p/${projectId}/export`)
              }}
              onOpenReview={(comparisonId?: string) => {
                setTaskCollapsed(true)
                nav(`/p/${projectId}/review${comparisonId ? `?comparison=${comparisonId}` : ''}`)
              }}
              onSatisfied={(isBatch: boolean) => {
                setTaskCollapsed(true)
                void send(
                  isBatch
                    ? '这批小批量结果我看过了，满意。请继续处理全部图片。'
                    : '这批标注结果我看过了，满意。',
                )
              }}
              onRetryKeep={() => {
                setTaskCollapsed(true)
                void send('这批结果不满意。请换一个方案重新探测，保留本批已有标注。')
              }}
              onRetryDiscard={() => void retryDiscard()}
              onFeedback={() => {
                setTaskCollapsed(true)
                void send(
                  '我已手动调整了部分标注。请对比当前结果与自动结果，' +
                    '并检查有没有重复标注或边缘问题，给出优化建议。',
                )
              }}
              onRefresh={() => void refreshTaskSummary()}
            />
          )}
        </div>
      )}

      {taskInfo && taskDismissed && (
        <button type="button" className="task-card-restore" onClick={showTask}>
          上次任务：{TASK_STATE_TEXT[taskInfo.state]} · 查看结果
        </button>
      )}

      {error && <div className="err small pad">{error}</div>}

      <div className="chat-input">
        <textarea
          rows={2}
          placeholder="描述你的标注需求…（Enter 发送，Shift+Enter 换行）"
          value={input}
          disabled={busy || !session}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              void send()
            }
          }}
        />
        <button type="button" className="btn-primary" onClick={() => void send()} disabled={busy || !input.trim()}>
          发送
        </button>
      </div>
    </div>
  )
}

// --------------------------------------------------------------------------- //

/** 不在聊天文本里直接显示拼图路径，统一改成“见下方拼图”。 */
function cleanSheetUrls(text: string): string {
  return text.replace(/`?\/api\/sheets\/[^\s`，。；：、)]+`?/g, '（拼图见下方）')
}

/** 把文本里的 URL / 拼图路径变成可点击链接。 */
function renderWithLinks(text: string) {
  // 中文标点也要作为 URL 的结束符，否则「/api/sheets/x.jpg，框住的是…」
  // 会把逗号一起吞进链接里
  const parts = text.split(/(https?:\/\/[^\s)，。；：、]+|\/api\/[^\s)，。；：、]+)/g)
  return parts.map((part, i) =>
    /^(https?:\/\/|\/api\/)/.test(part) ? (
      <a key={i} href={part} target="_blank" rel="noreferrer">
        {part}
      </a>
    ) : (
      <span key={i}>{part}</span>
    ),
  )
}

/** Agent 回答按 Markdown 渲染：标题、列表、表格、加粗、段落间距。 */
function AgentMarkdown({ text }: { text: string }) {
  return (
    <div className="chat-md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noreferrer">
              {children}
            </a>
          ),
          table: ({ children }) => (
            <div className="chat-md-table-wrap">
              <table>{children}</table>
            </div>
          ),
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  )
}

function toolCallNames(message: AgentMessage): string[] {
  return ((message.tool_calls_json ?? []) as { function?: { name?: string } }[])
    .map((tc) => tc.function?.name)
    .filter((name): name is string => Boolean(name))
}

interface ChatSheetEntry {
  url: string
  title: string
  stats?: ProbeStats | null
}

/**
 * 从工具结果里找出所有该给人看的拼图。
 *
 * 不同工具把 `contact_sheet_url` 放在不同层级：
 *   - probe_prompt：顶层；
 *   - compare_tiling：`off` / `on` 各一张；
 *   - probe_variants：每个变体一张（这里只展示推荐的那个，避免堆 4 张图）。
 * 之前只读顶层，compare_tiling 的拼图就永远不显示。
 */
function collectChatSheets(data: Record<string, unknown> | null): ChatSheetEntry[] {
  if (!data) return []
  const seen = new Set<string>()
  const out: ChatSheetEntry[] = []
  const asObject = (value: unknown): Record<string, unknown> | null =>
    value && typeof value === 'object' ? (value as Record<string, unknown>) : null
  const asStats = (value: unknown): ProbeStats | null => {
    const obj = asObject(value)
    return obj && 'sampled' in obj ? (obj as unknown as ProbeStats) : null
  }
  const push = (url: unknown, title: string, stats?: ProbeStats | null) => {
    if (typeof url !== 'string' || !url || seen.has(url)) return
    seen.add(url)
    out.push({ url, title, stats: stats ?? null })
  }

  push(data.contact_sheet_url, '探测拼图（请确认框住的是目标物体）', asStats(data))

  const off = asObject(data.off)
  const on = asObject(data.on)
  if (off && on && off.contact_sheet_url === on.contact_sheet_url) {
    // 旧记录 bug：off/on 拼图同名，第二张覆盖了第一张。只展示一次并说明。
    push(off.contact_sheet_url, '探测拼图（旧记录：全图/分块共用同一张）', asStats(on) ?? asStats(off))
  } else {
    if (off) push(off.contact_sheet_url, '全图探测拼图', asStats(off))
    if (on) push(on.contact_sheet_url, '分块探测拼图', asStats(on))
  }

  const variants = asObject(data.variants)
  const chosen = typeof data.recommended === 'string' ? data.recommended : ''
  const chosenRow = variants && chosen ? asObject(variants[chosen]) : null
  if (chosenRow) {
    push(chosenRow.contact_sheet_url, `推荐变体「${chosen}」的探测拼图`, asStats(chosenRow))
  }

  return out
}

function ChatBubble({
  message,
  onOpenSheet,
}: {
  message: AgentMessage
  onOpenSheet?: (url: string) => void
}) {
  if (message.role === 'tool') {
    // 工具结果很长（统计数字），折叠展示；但探测拼图要露出来给人看
    let data: Record<string, unknown> | null = null
    try {
      const parsed = JSON.parse(message.content)
      if (parsed && typeof parsed === 'object') data = parsed as Record<string, unknown>
    } catch {
      /* 非 JSON 结果保持原样 */
    }
    const sheets = collectChatSheets(data)
    return (
      <div className="chat-tool-block">
        {sheets.map((item) => (
          <ProbeSheet
            key={item.url}
            url={item.url}
            stats={item.stats}
            title={item.title}
            onOpen={onOpenSheet}
          />
        ))}
        <details className="chat-tool">
          <summary>
            工具结果
            {message.name ? ` · ${message.name}` : ''}
            {typeof data?.prompt === 'string' ? ` · ${data.prompt}` : ''}
          </summary>
          <pre>{message.content.slice(0, 4000)}</pre>
        </details>
      </div>
    )
  }

  const content = (message.content ?? '').trim()
  const names = toolCallNames(message)

  // 工具调用轮次的 assistant 消息经常没有文字。它只是执行轨迹，不是回答，
  // 不该占一个「（无文字）」气泡；渲染成一行紧凑的工具调用即可。
  if (!content) {
    if (names.length === 0) return null
    return (
      <div className="chat-tool-calls">
        <span className="chat-tool-calls-label">调用工具</span>
        {names.map((name, i) => (
          <span key={`${name}-${i}`} className="chip">
            {name}
          </span>
        ))}
      </div>
    )
  }

  return (
    <div className={`chat-bubble ${message.role}`}>
      {message.role === 'assistant' ? (
        <AgentMarkdown text={cleanSheetUrls(content)} />
      ) : (
        renderWithLinks(cleanSheetUrls(content))
      )}
      {names.length > 0 && (
        <div className="chat-tools-used">
          {names.map((name, i) => (
            <span key={`${name}-${i}`} className="chip">
              {name}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}

/** 探测拼图 + 关键数字。ask_human / PlanCard / 工具结果共用。 */
function ProbeSheet({
  url,
  stats,
  title,
  onOpen,
}: {
  url: string
  stats?: ProbeStats | null
  title?: string
  onOpen?: (url: string) => void
}) {
  return (
    <div className="probe-sheet">
      <div className="stats-title">{title ?? '探测拼图'}</div>
      <button
        type="button"
        className="probe-sheet-open"
        title="在中央图片区查看"
        onClick={() => onOpen?.(url)}
      >
        <img src={url} alt="探测拼图" />
      </button>
      {stats && (
        <div className="probe-numbers small muted">
          抽样 {stats.sampled} 张 · 检出 {stats.total_detections} · 零检出{' '}
          {stats.images_with_zero_detection}
          {stats.median_of_medians_score != null &&
            ` · 分数中位数 ${stats.median_of_medians_score}`}
        </div>
      )}
      <div className="muted small">点击图片在中央区域查看</div>
    </div>
  )
}

const TASK_STATE_TEXT: Record<Task['state'], string> = {
  pending: '等待中',
  running: '进行中',
  done: '已完成',
  partial: '部分失败',
  failed: '失败',
  cancelled: '已取消',
}

interface ExportCardMessage {
  kind: 'result' | 'history'
  key: string
  data: Record<string, unknown>
}

function parseToolData(content: string): Record<string, unknown> | null {
  try {
    const v = JSON.parse(content) as unknown
    return v && typeof v === 'object' && !Array.isArray(v)
      ? (v as Record<string, unknown>)
      : null
  } catch {
    return null
  }
}

/** 从落库 tool 消息中取最新的导出结果或历史查询结果（刷新后可恢复卡片）。 */
function extractExportCard(messages: AgentMessage[]): ExportCardMessage | null {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const m = messages[i]
    if (m.role !== 'tool') continue
    const data = parseToolData(m.content)
    if (!data) continue
    if (m.name === 'export_dataset') {
      if (data.interrupted) continue
      const failed =
        data.ok === false &&
        typeof data.error === 'string' &&
        data.cancelled !== true
      if (data.exported === true || failed) {
        return { kind: 'result', key: `result-${m.id}`, data }
      }
    }
    if (m.name === 'list_exports') {
      if (data.ok === false || !Array.isArray(data.exports)) continue
      return { kind: 'history', key: `history-${m.id}`, data }
    }
  }
  return null
}

function _numberMap(raw: unknown): Record<string, number> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const out: Record<string, number> = {}
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    const n = Number(v)
    if (Number.isFinite(n)) out[k] = n
  }
  return out
}

function _historyTime(row: { exported_at?: string | null; modified?: number }): string {
  if (row.exported_at) {
    const d = new Date(row.exported_at)
    if (!Number.isNaN(d.getTime())) {
      return d.toLocaleString('zh-CN', { hour12: false })
    }
  }
  return formatTime(row.modified ?? null)
}

function ExportResultCard({
  data,
  onDismiss,
  onOpenExport,
}: {
  data: Record<string, unknown>
  onDismiss: () => void
  onOpenExport: () => void
}) {
  const failed = data.ok === false || data.exported === false
  const error = typeof data.error === 'string' ? data.error : ''
  const note = typeof data.note === 'string' ? data.note : ''
  const outDir = typeof data.out_dir === 'string' ? data.out_dir : ''
  const outputName = typeof data.output_name === 'string' ? data.output_name : ''
  const format = typeof data.format === 'string' ? data.format : ''
  const counts = _numberMap(data.counts)
  const countsBySplit = _numberMap(data.counts_by_split)
  const warnings = Array.isArray(data.warnings)
    ? data.warnings.map(String)
    : []
  const samples = Array.isArray(data.sample_files)
    ? data.sample_files.map(String)
    : []

  return (
    <div className="task-result-card export-result-card">
      <div className="pending-head">
        <span>
          {failed ? '导出失败' : '导出完成'}
          {!failed && outputName ? `：${outputName}` : ''}
        </span>
        <span className="card-head-actions">
          <button type="button" className="card-toggle" onClick={onDismiss}>
            关闭
          </button>
        </span>
      </div>
      {failed ? (
        <>
          <div className="err small">{error || note || '导出未完成'}</div>
          {note && error && <p className="muted small">{note}</p>}
        </>
      ) : (
        <div className="result-box export-card-result">
          <div>
            输出目录：<code>{outDir || '—'}</code>
          </div>
          <div className="muted small">
            格式：{format || '—'} · 实际写入：{counts.images ?? 0} 张图片 /{' '}
            {counts.annotations ?? 0} 条标注
          </div>
          {Object.keys(countsBySplit).length > 0 && (
            <div className="muted small">
              按 split：
              {Object.entries(countsBySplit)
                .map(([k, v]) => `${k}=${v}`)
                .join('，')}
            </div>
          )}
          {warnings.map((w, i) => (
            <div key={i} className="warn small">
              ⚠️ {w}
            </div>
          ))}
          {samples.length > 0 && (
            <details>
              <summary>产物文件（前 {samples.length} 个）</summary>
              <pre>{samples.join('\n')}</pre>
            </details>
          )}
        </div>
      )}
      <div className="result-actions">
        <button type="button" className="btn-ghost" onClick={onOpenExport}>
          打开导出页
        </button>
      </div>
    </div>
  )
}

function ExportHistoryCard({
  data,
  onDismiss,
  onOpenExport,
}: {
  data: Record<string, unknown>
  onDismiss: () => void
  onOpenExport: () => void
}) {
  type Row = {
    name?: string
    out_dir?: string
    path?: string
    output_name?: string
    format?: string | null
    counts?: Record<string, unknown>
    warnings?: unknown[]
    exported_at?: string | null
    modified?: number
  }
  const rows = (Array.isArray(data.exports) ? data.exports : []).filter(
    (x): x is Row => Boolean(x) && typeof x === 'object',
  )
  const note =
    typeof data.note === 'string' ? data.note : '当前项目还没有导出记录。'

  return (
    <div className="task-result-card export-history-card">
      <div className="pending-head">
        <span>
          导出历史{rows.length > 0 ? `（最近 ${rows.length} 条）` : ''}
        </span>
        <span className="card-head-actions">
          <button type="button" className="card-toggle" onClick={onDismiss}>
            关闭
          </button>
        </span>
      </div>
      {rows.length === 0 ? (
        <p className="muted small">{note}</p>
      ) : (
        <div className="export-history-list">
          {rows.map((row, i) => {
            const counts = _numberMap(row.counts)
            const warnings = Array.isArray(row.warnings) ? row.warnings : []
            return (
              <div key={`${row.name || row.out_dir || i}-${i}`} className="export-history-item">
                <div className="export-history-title">
                  <strong className="ellipsis">
                    {row.output_name || row.name || '导出'}
                  </strong>
                  <span className="muted small">
                    {row.format || '—'} · {_historyTime(row)}
                  </span>
                </div>
                <div className="muted small ellipsis" title={row.out_dir || row.path || ''}>
                  {row.out_dir || row.path || '—'}
                </div>
                <div className="muted small">
                  图片 {counts.images ?? 0} · 标注 {counts.annotations ?? 0}
                  {warnings.length > 0 ? ` · ⚠️ ${warnings.length} 条警告` : ''}
                </div>
              </div>
            )
          })}
        </div>
      )}
      <div className="result-actions">
        <button type="button" className="btn-ghost" onClick={onOpenExport}>
          打开导出页
        </button>
      </div>
    </div>
  )
}

/**
 * 任务结果卡片（小批量 / 全量共用）。
 *
 * 任务跑完后除了「完成了」，用户最需要的是：检出情况、可疑图片在哪、
 * 以及接下来能做什么。这里把三者放在一起，按钮直接给 Agent 发预设消息，
 * 不需要用户再想怎么措辞。标题按任务类型显示，避免全量任务被叫成「小批量」。
 */
function TaskResultCard({
  task,
  summary,
  busy,
  collapsed,
  onToggle,
  onDismiss,
  onOpenImage,
  onOpenBatch,
  onOpenExport,
  onOpenReview,
  onSatisfied,
  onRetryKeep,
  onRetryDiscard,
  onFeedback,
  onRefresh,
}: {
  task: Task
  summary: TaskSummary | null
  busy: boolean
  collapsed: boolean
  onToggle: () => void
  onDismiss: () => void
  onOpenImage: (imageId: number) => void
  onOpenBatch: () => void
  onOpenExport: () => void
  onOpenReview: (comparisonId?: string) => void
  onSatisfied: (isBatch: boolean) => void
  onRetryKeep: () => void
  onRetryDiscard: () => void
  onFeedback: () => void
  onRefresh: () => void
}) {
  const [retryAsk, setRetryAsk] = useState(false)
  const progress = task.progress ?? {
    total: task.total,
    done: task.done,
    failed: task.failed,
    running: 0,
  }
  const finished = progress.done + progress.failed
  const pct = progress.total ? Math.round((finished / progress.total) * 100) : 0
  const terminal = ['done', 'partial', 'failed', 'cancelled'].includes(task.state)
  const results = summary?.results
  const comparison = summary?.comparison
  const isComparison = Boolean(
    comparison || task.comparison_id || task.name.startsWith('对比：'),
  )

  // 任务类型：完成时以 summary 为准（后端按「实际张数 < 项目总图数」判断）；
  // 运行中优先看后端生成的任务名（新建任务会写「全量/小批量」），
  // 老任务再退回到 spec 里有没有写 limit。不要再把全量任务叫「小批量」。
  const spec = task.spec_json as { images?: { limit?: number | null } } | undefined
  const nameSaysBatch = task.name.includes('小批量')
  const nameSaysFull = task.name.includes('全量')
  const isBatch = summary
    ? summary.task_kind === 'batch'
    : nameSaysBatch
      ? true
      : nameSaysFull
        ? false
        : Boolean(spec?.images?.limit)

  // 收起卡片 / 换任务时，把「换方案」的二选一子框也收掉
  useEffect(() => {
    setRetryAsk(false)
  }, [task.id, collapsed])

  return (
    <div className="task-result-card">
      <div className="pending-head">
        <span>
          {isComparison ? '对比任务' : isBatch ? '小批量任务' : '标注任务'}：
          {TASK_STATE_TEXT[task.state]}
          <span className="muted small">
            {' '}
            · {finished}/{progress.total}（{pct}%）
          </span>
        </span>
        <span className="card-head-actions">
          <CollapseButton collapsed={collapsed} onToggle={onToggle} />
          <button
            type="button"
            className="card-toggle"
            title="关闭结果卡片；需要时可在 Agent 面板重新打开"
            onClick={onDismiss}
          >
            关闭
          </button>
        </span>
      </div>

      {!collapsed && (
        <>
      {!terminal && (
        <div className="progress-bar">
          <div className="progress-fill" style={{ width: `${pct}%` }} />
        </div>
      )}

      {terminal && !results && (
        <div className="muted small">
          任务已结束，正在读取结果统计…
          <button type="button" className="btn-ghost tiny" onClick={onRefresh}>
            刷新
          </button>
        </div>
      )}

      {terminal && results && (
        <>
          {isComparison && comparison ? (
            <>
              <div className="task-result-stats">
                <span>新增 <strong>{comparison.stats.by_type.added ?? 0}</strong></span>
                <span>缺失 <strong>{comparison.stats.by_type.missing ?? 0}</strong></span>
                <span>修改 <strong>{comparison.stats.by_type.modified ?? 0}</strong></span>
                <span>
                  类别变化 <strong>{comparison.stats.by_type.class_changed ?? 0}</strong>
                </span>
                <span>待处理 <strong>{comparison.pending}</strong></span>
                {progress.failed > 0 && (
                  <span className="err-inline">失败 {progress.failed}</span>
                )}
              </div>
              <div className="muted small">
                推理结果只写候选，没有覆盖原标注。请到「复核队列」逐实例选择
                采用新 / 保留原 / 两者都留。
              </div>
            </>
          ) : (
            <>
              <div className="task-result-stats">
                <span>
                  检出 <strong>{results.detections}</strong>
                </span>
                <span>
                  有检出 <strong>{results.images_with_detections}</strong> 张
                </span>
                <span>
                  零检出 <strong>{results.images_empty}</strong> 张
                </span>
                <span>
                  待复核 <strong>{results.review_pending}</strong>
                </span>
                {progress.failed > 0 && (
                  <span className="err-inline">失败 {progress.failed}</span>
                )}
              </div>

              {results.sample.length > 0 && (
                <div className="result-thumbs">
                  {results.sample.map((s) => (
                    <button
                      type="button"
                      key={s.image_id}
                      title={`${s.rel_path} · ${s.written} 个检出`}
                      onClick={() => onOpenImage(s.image_id)}
                    >
                      <img src={api.thumbnailUrl(s.image_id)} alt={s.rel_path} loading="lazy" />
                      <span>{s.written}</span>
                    </button>
                  ))}
                </div>
              )}
            </>
          )}

          <div className="result-actions">
            {isComparison ? (
              <button
                type="button"
                className="btn-primary"
                disabled={busy}
                onClick={() => onOpenReview(comparison?.id)}
              >
                去复核队列处理差异
              </button>
            ) : isBatch ? (
              <button
                type="button"
                className="btn-primary"
                disabled={busy}
                onClick={() => onSatisfied(true)}
              >
                满意，继续全量
              </button>
            ) : (
              <button type="button" className="btn-primary" disabled={busy} onClick={onOpenExport}>
                去导出数据集
              </button>
            )}
            {!isComparison && (
              <>
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={busy}
                  onClick={() => setRetryAsk(true)}
                >
                  换个方案重试
                </button>
                <button type="button" className="btn-ghost" disabled={busy} onClick={onFeedback}>
                  手动改完了，请对比
                </button>
                <button type="button" className="btn-ghost" disabled={busy} onClick={onOpenBatch}>
                  {isBatch ? '在左侧查看本批图片' : '在左侧查看本任务图片'}
                </button>
              </>
            )}
          </div>
          {/* 复核队列是最后检查手段，不在小批量结果卡片里引导；
              用户需要时从顶栏进入。 */}

          {retryAsk && (
            <div className="retry-choice">
              <div className="small">
                换方案前，这批自动标注要保留吗？人工修改过的标注不会被丢弃。
              </div>
              <div className="retry-choice-actions">
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={busy}
                  onClick={() => {
                    setRetryAsk(false)
                    onRetryKeep()
                  }}
                >
                  保留本批标注
                </button>
                <button
                  type="button"
                  className="btn-ghost danger"
                  disabled={busy}
                  onClick={() => {
                    setRetryAsk(false)
                    onRetryDiscard()
                  }}
                >
                  丢弃本批自动标注
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={busy}
                  onClick={() => setRetryAsk(false)}
                >
                  取消
                </button>
              </div>
            </div>
          )}

          {Object.keys(results.source_counts).length > 0 && (
            <div className="muted small">
              当前标注来源：
              {Object.entries(results.source_counts)
                .map(([source, n]) => `${source} ${n}`)
                .join(' · ')}
            </div>
          )}
        </>
      )}
        </>
      )}
    </div>
  )
}

// --------------------------------------------------------------------------- //

function CollapseButton({
  collapsed,
  onToggle,
}: {
  collapsed: boolean
  onToggle: () => void
}) {
  return (
    <button type="button" className="card-toggle" onClick={onToggle}>
      {collapsed ? '展开' : '收起'}
    </button>
  )
}

/**
 * 提问卡片：固定选项 + 永远可用的「其他」自由回答。
 *
 * 固定选项来自 probe 的阈值档位等，但用户经常有别的想法（改提示词、换类别、
 * 只跑某几张图）。没有自由输入时，用户只能先选一个再补一条消息。
 */
function AskHumanCard({
  pending,
  busy,
  collapsed,
  onToggle,
  onConfirm,
  onOpenSheet,
}: {
  pending: AgentPending
  busy: boolean
  collapsed: boolean
  onToggle: () => void
  onConfirm: (body: { approved?: boolean; spec?: Record<string, unknown>; answer?: string }) => void
  onOpenSheet?: (url: string) => void
}) {
  const [showOther, setShowOther] = useState(false)
  useEffect(() => setShowOther(false), [pending.tool_call_id])
  const options = pending.options ?? []
  return (
    <div className="pending-card">
      <div className="pending-head">
        <span>Agent 想确认一件事</span>
        <CollapseButton collapsed={collapsed} onToggle={onToggle} />
      </div>
      {!collapsed && (
        <>
          <p className="pending-q">{cleanSheetUrls(pending.question ?? '')}</p>
          {options.length > 0 && (
            <div className="option-row">
              {options.map((opt) => (
                <button
                  type="button"
                  key={opt}
                  className="btn-ghost"
                  disabled={busy}
                  onClick={() => onConfirm({ answer: opt })}
                >
                  {opt}
                </button>
              ))}
              <button
                type="button"
                className="btn-ghost option-other"
                disabled={busy}
                onClick={() => setShowOther((v) => !v)}
              >
                {showOther ? '收起其他回答' : '其他（自己填写）'}
              </button>
            </div>
          )}
          {(options.length === 0 || showOther) && (
            <FeedbackInput
              disabled={busy}
              placeholder={options.length ? '输入你自己的回答…' : '输入回答…'}
              submitLabel="回答"
              onSubmit={(a) => onConfirm({ answer: a })}
            />
          )}
          {pending.probe_sheet_url && (
            <ProbeSheet
              url={pending.probe_sheet_url}
              stats={pending.probe_stats}
              title="探测拼图（请核查框住的是不是目标）"
              onOpen={onOpenSheet}
            />
          )}
        </>
      )}
    </div>
  )
}

function PendingCard({
  projectId,
  pending,
  busy,
  collapsed,
  onToggle,
  onConfirm,
  onOpenSheet,
}: {
  projectId: string
  pending: AgentPending
  busy: boolean
  collapsed: boolean
  onToggle: () => void
  onConfirm: (body: { approved?: boolean; spec?: Record<string, unknown>; answer?: string }) => void
  onOpenSheet?: (url: string) => void
}) {
  if (pending.action === 'export_dataset') {
    return (
      <ExportCard
        key={pending.tool_call_id || 'export'}
        projectId={projectId}
        pending={pending}
        busy={busy}
        collapsed={collapsed}
        onToggle={onToggle}
        onConfirm={onConfirm}
      />
    )
  }

  if (pending.action === 'ask_human' || pending.awaiting_human) {
    return (
      <AskHumanCard
        pending={pending}
        busy={busy}
        collapsed={collapsed}
        onToggle={onToggle}
        onConfirm={onConfirm}
        onOpenSheet={onOpenSheet}
      />
    )
  }

  if (pending.action === 'create_task') {
    return (
      <PlanCard
        key={pending.tool_call_id || 'plan'}
        pending={pending}
        busy={busy}
        collapsed={collapsed}
        onToggle={onToggle}
        onConfirm={onConfirm}
        onOpenSheet={onOpenSheet}
      />
    )
  }

  if (pending.action === 'delete_annotations') {
    return (
      <DeleteCard
        pending={pending}
        busy={busy}
        collapsed={collapsed}
        onToggle={onToggle}
        onConfirm={onConfirm}
      />
    )
  }

  return (
    <div className="pending-card">
      <div className="pending-head">
        <span>等待确认</span>
        <CollapseButton collapsed={collapsed} onToggle={onToggle} />
      </div>
      {!collapsed && (
        <>
          <pre className="small">{JSON.stringify(pending, null, 2).slice(0, 1200)}</pre>
          <FeedbackInput
            disabled={busy}
            placeholder="不执行这个动作，直接告诉 Agent 你的想法…"
            submitLabel="回复"
            onSubmit={(a) => onConfirm({ approved: false, answer: a })}
          />
        </>
      )}
    </div>
  )
}

/**
 * 删除确认卡片。
 *
 * 视觉复查只能提供「疑似误标」的证据，删除必须有人的最终确认——
 * 实测 crop 级 VLM 会把湿岩石/倒影判成水，单凭一次判断删除会误删。
 * 这里把每一条的影响面（图片、分数、面积）摊开，并明确是软删除。
 */
function DeleteCard({
  pending,
  busy,
  collapsed,
  onToggle,
  onConfirm,
}: {
  pending: AgentPending
  busy: boolean
  collapsed: boolean
  onToggle: () => void
  onConfirm: (body: { approved?: boolean; answer?: string }) => void
}) {
  const [showOther, setShowOther] = useState(false)
  useEffect(() => setShowOther(false), [pending.tool_call_id])
  const items = pending.annotations ?? []
  const total = pending.count ?? items.length
  return (
    <div className="pending-card">
      <div className="pending-head">
        <span>Agent 想删除 {total} 条标注</span>
        <CollapseButton collapsed={collapsed} onToggle={onToggle} />
      </div>
      {!collapsed && (
        <>
          {pending.reason && <p className="pending-q">{pending.reason}</p>}
          <div className="pending-list">
            <ul className="small" style={{ margin: '6px 0', paddingLeft: 18 }}>
              {items.slice(0, 20).map((it) => (
                <li key={it.annotation_id}>
                  #{it.annotation_id} · {it.image} · {it.class_name} · 分数{' '}
                  {it.score.toFixed(3)} · 面积 {Math.round(it.area)}
                </li>
              ))}
            </ul>
          </div>
          {items.length > 20 && (
            <p className="small">另有 {items.length - 20} 条未展开。</p>
          )}
          <div className="option-row">
            <button
              type="button"
              className="btn-primary danger-primary"
              disabled={busy}
              onClick={() => onConfirm({ approved: true })}
            >
              确认删除
            </button>
            <button
              type="button"
              className="btn-ghost"
              disabled={busy}
              onClick={() => onConfirm({ approved: false })}
            >
              取消
            </button>
            <button
              type="button"
              className="btn-ghost option-other"
              disabled={busy}
              onClick={() => setShowOther((v) => !v)}
            >
              {showOther ? '收起其他意见' : '其他（自己填写）'}
            </button>
          </div>
          {showOther && (
            <FeedbackInput
              disabled={busy}
              placeholder="不删除，先告诉 Agent 要改什么…"
              submitLabel="提交意见"
              onSubmit={(a) => onConfirm({ approved: false, answer: a })}
            />
          )}
          <p className="small">
            软删除（可恢复）。请先确认这些标注确实不是目标——视觉判断可能出错。
          </p>
        </>
      )}
    </div>
  )
}

/** 确认卡片底部的自由输入：Enter 发送，Shift+Enter 换行。 */
function FeedbackInput({
  disabled,
  placeholder,
  submitLabel = '发送',
  onSubmit,
}: {
  disabled: boolean
  placeholder: string
  submitLabel?: string
  onSubmit: (value: string) => void
}) {
  const [val, setVal] = useState('')
  const submit = () => {
    const text = val.trim()
    if (!text) return
    setVal('')
    onSubmit(text)
  }
  return (
    <div className="free-answer">
      <textarea
        rows={2}
        value={val}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => setVal(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault()
            submit()
          }
        }}
      />
      <button type="button" disabled={disabled || !val.trim()} onClick={submit}>
        {submitLabel}
      </button>
    </div>
  )
}

/** 计划卡片里的一行类别（输入框用字符串保存同义词/负向词）。 */
interface PlanClassRow {
  name: string
  prompt: string
  synonyms: string
  negatives: string
  /** '' = 继承任务级默认值（method.confidence / method.nms_*） */
  confidence: number | ''
  nmsIoU: number | ''
  nmsContainment: number | ''
  nmsSeamContainment: number | ''
}

const DEFAULT_NMS_IOU = 0.6
const DEFAULT_NMS_CONTAINMENT = 0.85
const DEFAULT_NMS_SEAM = 0.15

/**
 * 计划确认卡片。
 *
 * 这是「Agent 规划 → 人工确认 → 才开跑全量」这条流程的落点。
 * 卡片上三样东西缺一不可：
 *   1. 将要执行什么（类别、提示词、阈值、张数、预计耗时）——可编辑；
 *   2. 探测得到的**统计数字**——判断提示词是否有效的量化依据；
 *   3. 探测**拼图**——人眼确认「框的到底是不是目标」。
 * 第 3 点尤其关键：文本模型看不到图，框错了它也不会知道。
 */
function PlanCard({
  pending,
  busy,
  collapsed,
  onToggle,
  onConfirm,
  onOpenSheet,
}: {
  pending: AgentPending
  busy: boolean
  collapsed: boolean
  onToggle: () => void
  onConfirm: (body: { approved?: boolean; spec?: Record<string, unknown>; answer?: string }) => void
  onOpenSheet?: (url: string) => void
}) {
  const [showOther, setShowOther] = useState(false)
  useEffect(() => setShowOther(false), [pending.tool_call_id])
  const spec = (pending.spec ?? {}) as {
    images?: { source?: string; limit?: number }
    classes?: {
      name: string
      name_en: string
      synonyms_en?: string[]
      negative_en?: string[]
      confidence?: number | null
      nms_iou?: number | null
      nms_containment?: number | null
      nms_seam_containment?: number | null
    }[]
    method?: {
      prompt?: string
      confidence?: number
      nms_iou?: number
      nms_containment?: number
      nms_seam_containment?: number
      tiling?: { enabled: boolean }
      precision?: 'fast' | 'standard' | 'precise'
    }
  }

  const [prompt, setPrompt] = useState(spec.method?.prompt ?? '')
  const [confidence, setConfidence] = useState(spec.method?.confidence ?? 0.35)
  const [limit, setLimit] = useState<number | ''>(spec.images?.limit ?? '')
  const [tiling, setTiling] = useState(spec.method?.tiling?.enabled ?? false)
  const [precision, setPrecision] = useState<'fast' | 'standard' | 'precise'>(
    spec.method?.precision ?? 'standard',
  )
  const [nmsIoU, setNmsIoU] = useState<number>(
    typeof spec.method?.nms_iou === 'number'
      ? spec.method.nms_iou
      : DEFAULT_NMS_IOU,
  )
  const [nmsContainment, setNmsContainment] = useState<number>(
    typeof spec.method?.nms_containment === 'number'
      ? spec.method.nms_containment
      : DEFAULT_NMS_CONTAINMENT,
  )
  const [nmsSeam, setNmsSeam] = useState<number>(
    typeof spec.method?.nms_seam_containment === 'number'
      ? spec.method.nms_seam_containment
      : DEFAULT_NMS_SEAM,
  )
  const [classRows, setClassRows] = useState<PlanClassRow[]>((): PlanClassRow[] => {
    const rows = (spec.classes ?? []).map((c): PlanClassRow => ({
      name: c.name ?? '',
      prompt: c.name_en || c.name || '',
      synonyms: (c.synonyms_en ?? []).join(', '),
      negatives: (c.negative_en ?? []).join(', '),
      confidence: typeof c.confidence === 'number' ? c.confidence : '',
      nmsIoU: typeof c.nms_iou === 'number' ? c.nms_iou : '',
      nmsContainment:
        typeof c.nms_containment === 'number' ? c.nms_containment : '',
      nmsSeamContainment:
        typeof c.nms_seam_containment === 'number'
          ? c.nms_seam_containment
          : '',
    }))
    return rows.length > 0 ? rows : [{
      name: '', prompt: '', synonyms: '', negatives: '',
      confidence: '', nmsIoU: '', nmsContainment: '', nmsSeamContainment: '',
    }]
  })

  const stats: ProbeStats | null = pending.probe_stats ?? null
  const comparison = pending.comparison
  const isMultiClass = !comparison && classRows.length > 1
  const probes = pending.probes ?? {}
  const probeSheets = pending.probe_sheets ?? {}
  const splitTerms = (value: string) => value
    .split(/[,，;；]/)
    .map((s) => s.trim())
    .filter(Boolean)
  const updateRow = (index: number, patch: Partial<PlanClassRow>) => {
    setClassRows((rows) => rows.map((row, i) => (
      i === index ? { ...row, ...patch } : row
    )))
  }
  const addRow = () => setClassRows((rows) => [
    ...rows, {
      name: '', prompt: '', synonyms: '', negatives: '',
      confidence: '', nmsIoU: '', nmsContainment: '', nmsSeamContainment: '',
    },
  ])
  const removeRow = (index: number) => setClassRows((rows) => (
    rows.length > 1 ? rows.filter((_, i) => i !== index) : rows
  ))
  const numInRange = (v: number | '', lo: number, hi: number) =>
    v === '' || (Number.isFinite(v) && v >= lo && v <= hi)
  const rowValid = (r: PlanClassRow) =>
    !!r.name.trim() && !!r.prompt.trim()
    && numInRange(r.confidence, 0.01, 1)
    && numInRange(r.nmsIoU, 0, 1)
    && numInRange(r.nmsContainment, 0, 1)
    && numInRange(r.nmsSeamContainment, 0, 1)
  const classesValid = !!comparison || (
    classRows.length > 0 && classRows.every(rowValid)
  )

  const buildSpec = () => {
    const classSpecs = classRows.map((row) => {
      const cls: Record<string, unknown> = {
        name: row.name.trim(),
        name_en: row.prompt.trim(),
        synonyms_en: splitTerms(row.synonyms),
        negative_en: splitTerms(row.negatives),
      }
      if (row.confidence !== '') cls.confidence = Number(row.confidence)
      if (row.nmsIoU !== '') cls.nms_iou = Number(row.nmsIoU)
      if (row.nmsContainment !== '') {
        cls.nms_containment = Number(row.nmsContainment)
      }
      if (row.nmsSeamContainment !== '') {
        cls.nms_seam_containment = Number(row.nmsSeamContainment)
      }
      return cls
    })
    const method = {
      ...(spec.method ?? {}),
      prompt: comparison ? prompt : (classRows[0]?.prompt.trim() ?? ''),
      confidence,
      precision,
      nms_iou: nmsIoU,
      nms_containment: nmsContainment,
      nms_seam_containment: nmsSeam,
      tiling: { enabled: tiling },
    }
    if (comparison) {
      // 对比任务的类别由后端按 comparison.class_ids 钉死，前端只改推理参数
      return { ...spec, method }
    }
    return {
      ...spec,
      classes: classSpecs,
      method,
      images: {
        source: spec.images?.source,
        ...(limit === '' ? {} : { limit: Number(limit) }),
      },
    }
  }

  return (
    <div className="pending-card plan-card">
      <div className="pending-head">
        <span>
          {comparison
            ? '对比计划已生成，确认后重新推理并在复核队列逐实例对比'
            : '计划已生成，确认后开始全量标注'}
        </span>
        <CollapseButton collapsed={collapsed} onToggle={onToggle} />
      </div>

      {!collapsed && (
        <>
      <div className="plan-fields">
        {comparison ? (
          <label>
            英文提示词
            <input value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          </label>
        ) : (
          <div className="plan-classes">
            {classRows.map((row, index) => {
              const key = row.prompt.trim()
              const legacyStats = classRows.length === 1 && pending.probe_stats &&
                (pending.probe_stats.prompt || '').trim() === key
                ? pending.probe_stats
                : null
              const summary: PlanProbeSummary | undefined = probes[key] ?? (
                legacyStats
                  ? {
                      ...legacyStats,
                      contact_sheet_url: pending.probe_sheet_url,
                    }
                  : undefined
              )
              const sheet = probeSheets[key] ?? (
                legacyStats ? pending.probe_sheet_url : null
              )
              const advice = pending.recommendations?.[key]
              return (
                <div className="plan-class-row" key={index}>
                  <label>
                    类别名
                    <input
                      value={row.name}
                      onChange={(e) => updateRow(index, { name: e.target.value })}
                    />
                  </label>
                  <label>
                    英文提示词
                    <input
                      value={row.prompt}
                      onChange={(e) => updateRow(index, { prompt: e.target.value })}
                    />
                  </label>
                  <label>
                    置信度（留空继承 {confidence.toFixed(2)}）
                    <input
                      type="number"
                      min={0.01}
                      max={1}
                      step={0.01}
                      value={row.confidence}
                      placeholder={confidence.toFixed(2)}
                      onChange={(e) => updateRow(index, {
                        confidence:
                          e.target.value === '' ? '' : Number(e.target.value),
                      })}
                    />
                  </label>
                  <button
                    type="button"
                    className="link-btn"
                    disabled={classRows.length <= 1}
                    onClick={() => removeRow(index)}
                  >
                    删除
                  </button>
                  <div className="plan-class-meta">
                    {summary ? (
                      <>
                        <span>
                          抽样 {summary.sampled ?? '—'} 张 · 零检出{' '}
                          {summary.zero_rate != null
                            ? `${(summary.zero_rate * 100).toFixed(0)}%`
                            : '—'}{' '}
                          · 均 {summary.mean_per_image ?? '—'} 个
                        </span>
                        {sheet && (
                          <button
                            type="button"
                            className="link-btn"
                            onClick={() => onOpenSheet?.(sheet)}
                          >
                            查看拼图
                          </button>
                        )}
                      </>
                    ) : (
                      <span className="warn">
                        该提示词没有 probe 数据，建议先让 Agent 探测
                      </span>
                    )}
                    {advice && (
                      <>
                        <span className="muted">
                          建议阈值 {advice.confidence.toFixed(2)} · 分块{' '}
                          {advice.tiling ? '开' : '关'}
                        </span>
                        <button
                          type="button"
                          className="link-btn"
                          onClick={() => updateRow(index, {
                            // 与任务级默认相同就用“继承”，避免写死相同数字
                            confidence:
                              Math.abs(advice.confidence - confidence) < 1e-9
                                ? ''
                                : advice.confidence,
                          })}
                        >
                          用建议 {advice.confidence.toFixed(2)}
                        </button>
                      </>
                    )}
                  </div>
                  <label>
                    同义词（逗号分隔）
                    <input
                      value={row.synonyms}
                      placeholder="boat, vessel"
                      onChange={(e) => updateRow(index, { synonyms: e.target.value })}
                    />
                  </label>
                  <label>
                    负向词（只影响 CLIP 复核分）
                    <input
                      value={row.negatives}
                      placeholder="road, sidewalk"
                      onChange={(e) => updateRow(index, { negatives: e.target.value })}
                    />
                  </label>
                  <details className="plan-class-advanced">
                    <summary>
                      该类 NMS 覆盖（留空继承 {nmsIoU.toFixed(2)} /{' '}
                      {nmsContainment.toFixed(2)} / {nmsSeam.toFixed(2)}）
                    </summary>
                    <label>
                      NMS IoU
                      <input
                        type="number"
                        min={0}
                        max={1}
                        step={0.01}
                        value={row.nmsIoU}
                        placeholder={nmsIoU.toFixed(2)}
                        onChange={(e) => updateRow(index, {
                          nmsIoU:
                            e.target.value === ''
                              ? ''
                              : Number(e.target.value),
                        })}
                      />
                    </label>
                    <label>
                      包含度抑制
                      <input
                        type="number"
                        min={0}
                        max={1}
                        step={0.01}
                        value={row.nmsContainment}
                        placeholder={nmsContainment.toFixed(2)}
                        onChange={(e) => updateRow(index, {
                          nmsContainment:
                            e.target.value === ''
                              ? ''
                              : Number(e.target.value),
                        })}
                      />
                    </label>
                    <label>
                      跨块合并（仅分块）
                      <input
                        type="number"
                        min={0}
                        max={1}
                        step={0.01}
                        value={row.nmsSeamContainment}
                        placeholder={nmsSeam.toFixed(2)}
                        onChange={(e) => updateRow(index, {
                          nmsSeamContainment:
                            e.target.value === ''
                              ? ''
                              : Number(e.target.value),
                        })}
                      />
                    </label>
                  </details>
                </div>
              )
            })}
            <div>
              <button type="button" className="link-btn" onClick={addRow}>
                + 添加类别
              </button>
            </div>
          </div>
        )}
        <label>
          {isMultiClass ? '默认置信度（未单独设置的类别）' : '置信度阈值'}{' '}
          <span className="muted">{confidence.toFixed(2)}</span>
          <input
            type="range"
            min={0.05}
            max={0.95}
            step={0.01}
            value={confidence}
            onChange={(e) => setConfidence(Number(e.target.value))}
          />
        </label>
        {!comparison && (
          <label>
            处理张数上限 <span className="muted">（留空=全部）</span>
            <input
              type="number"
              min={1}
              value={limit}
              placeholder={`全部 ${pending.preview?.image_count ?? ''}`}
              onChange={(e) => setLimit(e.target.value === '' ? '' : Number(e.target.value))}
            />
          </label>
        )}
        <details className="plan-advanced">
          <summary>高级 NMS（任务级默认，一般不用改）</summary>
          <label>
            NMS IoU
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={nmsIoU}
              onChange={(e) => setNmsIoU(Number(e.target.value))}
            />
          </label>
          <label>
            包含度抑制
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={nmsContainment}
              onChange={(e) => setNmsContainment(Number(e.target.value))}
            />
          </label>
          <label>
            跨块合并（仅分块）
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={nmsSeam}
              onChange={(e) => setNmsSeam(Number(e.target.value))}
            />
          </label>
        </details>
        <label className="check">
          <input type="checkbox" checked={tiling} onChange={(e) => setTiling(e.target.checked)} />
          分块放大（小目标建议开）
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={precision === 'precise'}
            onChange={(e) => setPrecision(e.target.checked ? 'precise' : 'standard')}
          />
          精确边缘（逐个检出裁剪放大，明显更慢）
        </label>
      </div>

      {(pending.warnings?.length || (pending.recommendation && !isMultiClass)) && (
        <div className="plan-advice">
          {pending.recommendation && !isMultiClass && (
            <div className="muted small">
              探测建议：阈值 <strong>{pending.recommendation.confidence.toFixed(2)}</strong>
              ，分块 <strong>{pending.recommendation.tiling ? '开' : '关'}</strong>
              {' '}
              <button
                type="button"
                className="link-btn"
                onClick={() => {
                  setConfidence(pending.recommendation!.confidence)
                  setTiling(pending.recommendation!.tiling)
                }}
              >
                按建议重置
              </button>
              <div className="muted small">{pending.recommendation.reason}</div>
            </div>
          )}
          {(pending.warnings ?? []).map((w) => (
            <div key={w} className="warn small">
              ⚠ {w}
            </div>
          ))}
        </div>
      )}

      <div className="plan-meta">
        {comparison ? (
          <>
            <div>
              导入批次：<strong>{pending.preview?.import_name ?? comparison.import_id}</strong>
            </div>
            <div>
              对比类别：<strong>{(pending.preview?.classes ?? []).join('、') || '—'}</strong>
              ，范围 {comparison.scope === 'baseline' ? '导入批次图片' : '全项目'}
            </div>
            <div>
              匹配阈值 {comparison.match_iou.toFixed(2)} · 未变化阈值{' '}
              {comparison.unchanged_iou.toFixed(2)}
            </div>
            <div>
              将重新推理 <strong>{pending.preview?.image_count ?? '?'}</strong> 张
              {pending.preview?.estimated_minutes != null && (
                <>，预计约 <strong>{pending.preview.estimated_minutes}</strong> 分钟</>
              )}
            </div>
            <div className="muted small">
              结果只写候选、不覆盖原标注；跑完后到「复核队列」逐实例选择采用新/保留原/两者都留。
            </div>
          </>
        ) : (
          <>
            <div>
              目录：<code>{spec.images?.source ?? '—'}</code>
            </div>
            <div>
              将处理 <strong>{pending.preview?.image_count ?? '?'}</strong> 张
              {pending.preview?.estimated_minutes != null && (
                <>
                  ，预计约 <strong>{pending.preview.estimated_minutes}</strong> 分钟
                </>
              )}
            </div>
          </>
        )}
      </div>

      {!isMultiClass && stats && (
        <div className="plan-stats">
          <div className="stats-title">探测结果（抽样 {stats.sampled} 张）</div>
          <ul>
            <li>
              检出总数 <strong>{stats.total_detections}</strong>，平均每图{' '}
              <strong>{stats.mean_per_image}</strong> 个
            </li>
            <li>
              零检出 <strong>{stats.images_with_zero_detection}</strong> 张
              {stats.zero_rate != null && <>（{(stats.zero_rate * 100).toFixed(0)}%）</>}
            </li>
            <li>
              分数中位数 <strong>{stats.median_of_medians_score ?? '—'}</strong>
            </li>
          </ul>
          {stats.zero_rate != null && stats.zero_rate > 0.3 && (
            <div className="warn small">
              零检出比例偏高，提示词可能不对，或目标太小（可试勾选「分块放大」）。
            </div>
          )}
        </div>
      )}

      {isMultiClass ? (
        <div className="muted small">
          多类别计划的探测拼图见每个类别下方的「查看拼图」；建议逐个确认框住的是目标物体。
        </div>
      ) : pending.probe_sheet_url ? (
        <ProbeSheet
          url={pending.probe_sheet_url}
          stats={stats}
          title="探测拼图（请确认框住的是目标物体）"
          onOpen={onOpenSheet}
        />
      ) : comparison ? (
        <div className="muted small">
          对比任务直接复用已导入标签作为 baseline；探测拼图不是必需。
        </div>
      ) : (
        <div className="warn small">
          这次没有生成探测拼图——建议先让 Agent 探测一次，人眼确认提示词是否有效再跑全量。
        </div>
      )}

      {!classesValid && (
        <div className="warn small">每个类别都需要填写类别名和英文提示词。</div>
      )}
      <div className="plan-actions">
        <button
          type="button"
          className="btn-primary"
          disabled={busy || !classesValid}
          onClick={() => onConfirm({ approved: true, spec: buildSpec() })}
        >
          {comparison ? '确认并开始对比' : '确认并开始标注'}
        </button>
        <button type="button" className="btn-ghost" disabled={busy} onClick={() => onConfirm({ approved: false })}>
          取消
        </button>
        <button
          type="button"
          className="btn-ghost option-other"
          disabled={busy}
          onClick={() => setShowOther((v) => !v)}
        >
          {showOther ? '收起其他意见' : '其他（自己填写）'}
        </button>
      </div>
      {showOther && (
        <FeedbackInput
          disabled={busy}
          placeholder="先不开始任务，告诉 Agent 要改什么（提示词、阈值、张数…）"
          submitLabel="提交意见"
          onSubmit={(a) => onConfirm({ approved: false, spec: buildSpec(), answer: a })}
        />
      )}
        </>
      )}
    </div>
  )
}
