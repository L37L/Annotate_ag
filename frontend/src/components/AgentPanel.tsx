import {
  forwardRef,
  memo,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react'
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
  TaskResultStats,
  TaskSummary,
  TaskVideoResultStats,
} from '../api/types'
import { formatTime } from '../utils/format'
import ExportCard from './ExportCard'

export interface AgentPanelProps {
  projectId: string
  /** 当前工作台媒体类型：视频项目复用同一套 Agent 面板，卡片按媒体分派 */
  mediaType?: 'image' | 'video'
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

export interface AgentStreamDraftHandle {
  reset: () => void
  append: (text: string) => void
  waitRevealed: (timeoutMs?: number) => Promise<void>
}

/**
 * 流式回复草稿独立组件：rAF 逐字推进只更新本组件的 text state，
 * 不会重渲染 AgentPanel 的历史消息/任务卡/导出卡；绘制节流到约 20fps，
 * 比原 60fps 更省 CPU，视觉上仍是平滑逐字出现。
 */
const AgentStreamDraft = forwardRef<
  AgentStreamDraftHandle,
  { onPaint?: () => void }
>(function AgentStreamDraft({ onPaint }, ref) {
  const [text, setText] = useState('')
  const targetRef = useRef('')
  const shownRef = useRef(0)
  const rafRef = useRef<number | null>(null)
  const startedRef = useRef(0)
  const lastTsRef = useRef(0)
  const budgetRef = useRef(0)
  const lastPaintRef = useRef(0)
  const waitersRef = useRef<Array<() => void>>([])
  const onPaintRef = useRef(onPaint)
  onPaintRef.current = onPaint

  const resolveWaiters = useCallback(() => {
    const waiters = waitersRef.current
    waitersRef.current = []
    for (const fn of waiters) fn()
  }, [])

  const pump = useCallback(() => {
    rafRef.current = null
    const target = targetRef.current
    const total = target.length
    let shown = shownRef.current
    if (shown >= total) {
      resolveWaiters()
      return
    }
    const now = performance.now()
    if (!startedRef.current) startedRef.current = now
    if (!lastTsRef.current) lastTsRef.current = now
    const dt = Math.max(8, Math.min(80, now - lastTsRef.current))
    lastTsRef.current = now
    const remaining = total - shown
    const minMs = Math.min(1600, Math.max(420, total * 14 + 300))
    const elapsed = now - startedRef.current

    // 字符/毫秒：积压越多越快；前段按回答长度保证最短展示时间
    let rate = remaining > 160 ? 0.36 : remaining > 48 ? 0.16 : 0.07
    if (elapsed < minMs) {
      rate = Math.min(rate, Math.min(0.36, total / minMs))
    }
    budgetRef.current += dt * rate
    const take = Math.floor(budgetRef.current)
    if (take > 0) {
      budgetRef.current -= take
      shown = Math.min(total, shown + take)
      shownRef.current = shown
    }
    const finished = shown >= total
    if (take > 0 && (finished || now - lastPaintRef.current >= 45)) {
      lastPaintRef.current = now
      setText(target.slice(0, shown))
    }
    if (finished) {
      if (take === 0) setText(target.slice(0, shown))
      resolveWaiters()
      return
    }
    rafRef.current = window.requestAnimationFrame(pump)
  }, [resolveWaiters])

  const append = useCallback((chunk: string) => {
    targetRef.current += chunk
    if (rafRef.current != null) return
    lastTsRef.current = performance.now()
    rafRef.current = window.requestAnimationFrame(pump)
  }, [pump])

  const reset = useCallback(() => {
    targetRef.current = ''
    shownRef.current = 0
    startedRef.current = 0
    lastTsRef.current = 0
    budgetRef.current = 0
    lastPaintRef.current = 0
    if (rafRef.current != null) {
      window.cancelAnimationFrame(rafRef.current)
      rafRef.current = null
    }
    resolveWaiters()
    setText('')
  }, [resolveWaiters])

  const waitRevealed = useCallback((timeoutMs = 6000) => {
    return new Promise<void>((resolve) => {
      if (shownRef.current >= targetRef.current.length) {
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
      waitersRef.current.push(done)
    })
  }, [])

  useImperativeHandle(ref, () => ({ reset, append, waitRevealed }), [
    reset, append, waitRevealed,
  ])

  useEffect(() => () => {
    if (rafRef.current != null) {
      window.cancelAnimationFrame(rafRef.current)
      rafRef.current = null
    }
    resolveWaiters()
  }, [resolveWaiters])

  // DOM 更新后再滚动到底部，避免每个 token 父组件 setState/重渲染
  useLayoutEffect(() => {
    onPaintRef.current?.()
  }, [text])

  if (!text) return null
  return (
    <div className="chat-bubble assistant streaming">
      <div className="chat-stream-text">
        {cleanSheetUrls(text)}
        <span className="chat-stream-cursor">▍</span>
      </div>
    </div>
  )
})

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
function AgentPanel({
  projectId,
  mediaType,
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
  const [modeChanging, setModeChanging] = useState(false)
  const [error, setError] = useState('')
  const [available, setAvailable] = useState<boolean | null>(null)
  const [healthNote, setHealthNote] = useState('')
  // 后端重启/模型服务恢复后自动重试初始化，避免停留在不可用或未建会话状态
  const [initNonce, setInitNonce] = useState(0)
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
  // 重试失败任务后触发任务轮询重新开始（任务进入 pending/running 后需要继续轮询）
  const [taskPollNonce, setTaskPollNonce] = useState(0)
  const [taskRetrying, setTaskRetrying] = useState(false)
  // 导出结果/历史卡片来自落库 tool 消息，刷新会话后仍可恢复；关闭只影响当前会话视图
  const [dismissedExportCardKey, setDismissedExportCardKey] = useState<string | null>(null)
  // SSE 流式草稿：逐字展示放在独立子组件内部，流式 token 只重渲染气泡本身，
  // 不重渲染整个 Agent 面板/历史消息，避免播放视频时抢主线程导致卡顿。
  const [streamStep, setStreamStep] = useState('')
  const streamDraftRef = useRef<AgentStreamDraftHandle | null>(null)
  const streamRoundRef = useRef(0)
  const streamActiveRef = useRef(false)
  const sessionMode: 'manual' | 'auto' = session?.mode === 'auto' ? 'auto' : 'manual'
  const autoActive = Boolean(
    session
    && sessionMode === 'auto'
    && ['auto_running', 'waiting_task', 'waiting_training', 'auto_resume']
      .includes(session.state),
  )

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
        setError('')
      } catch (e) {
        if (!cancelled) setError(errorText(e))
      }
    })()
    return () => {
      cancelled = true
    }
  }, [applyPending, projectId, initNonce])

  // Agent 不可用或会话还没建立时，每 4 秒自动重试（同时保留手动重试按钮）
  useEffect(() => {
    const needsRetry = available === false || (available === true && !session)
    if (!needsRetry) return
    const timer = window.setTimeout(() => setInitNonce((n) => n + 1), 4000)
    return () => window.clearTimeout(timer)
  }, [available, session, initNonce])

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
  }, [taskId, taskPollNonce])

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

  // ---- 自动模式：后台执行/等待任务期间轮询会话，自动续跑后的消息与导出卡片通过这里出现 ----
  useEffect(() => {
    const sid = session?.id
    const mode = session?.mode ?? 'manual'
    const state = session?.state
    if (!sid || mode !== 'auto') return
    if (!state || !['auto_running', 'waiting_task', 'waiting_training', 'auto_resume']
      .includes(state)) return
    let cancelled = false
    let timer: number | null = null
    const tick = async () => {
      if (!streamActiveRef.current) {
        try {
          const data = await api.getSession(sid)
          if (!cancelled) applySessionData(data)
        } catch {
          /* 瞬时读取失败忽略，下轮再试 */
        }
      }
      if (!cancelled) timer = window.setTimeout(() => void tick(), 2000)
    }
    timer = window.setTimeout(() => void tick(), 1500)
    return () => {
      cancelled = true
      if (timer != null) window.clearTimeout(timer)
    }
  }, [session?.id, session?.mode, session?.state, applySessionData])

  const resetStream = useCallback(() => {
    streamRoundRef.current += 1
    streamDraftRef.current?.reset()
  }, [])

  /** 等待当前草稿按节奏全部显示（或超时），用于和落库消息做无闪烁切换。 */
  const waitStreamRevealed = useCallback(
    (timeoutMs = 6000) =>
      streamDraftRef.current?.waitRevealed(timeoutMs) ?? Promise.resolve(),
    [],
  )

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
      if (text) streamDraftRef.current?.append(text)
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
      setStreamStep(
        obj.auto_approved
          ? `自动模式已执行 ${tool || '动作'}`
          : tool ? `已完成 ${tool}` : '工具已返回结果',
      )
      syncAfterReveal(streamRoundRef.current)
      return
    }
    if (event === 'auto_approved') {
      const receipt = typeof obj.receipt === 'string' ? obj.receipt : ''
      setStreamStep(receipt || '自动模式已自动执行内部动作')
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
  }, [applyPending, refresh, resetStream, syncAfterReveal])

  const scrollDraftToBottom = useCallback(() => {
    const el = listRef.current
    if (el && stickToBottomRef.current) el.scrollTop = el.scrollHeight
  }, [])

  useEffect(() => {
    const el = listRef.current
    // 用户往上翻看历史时，不要被每 2 秒的进度轮询强行拽回底部。
    if (el && stickToBottomRef.current) el.scrollTop = el.scrollHeight
  }, [messages, pending])

  const onChatScroll = () => {
    const el = listRef.current
    if (!el) return
    stickToBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
  }

  const send = async (textArg?: string) => {
    const text = (textArg ?? input).trim()
    if (!text || !session || busy || autoActive) return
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
      if (mediaType === 'video') onDataChangedRef.current?.()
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
      if (!busy) {
        // 等待后台任务时没有本地 SSE 的 finally 收尾：主动刷新会话状态
        setStopping(false)
        try {
          const data = await api.getSession(session.id)
          applySessionData(data)
        } catch {
          /* 下轮轮询兜底 */
        }
      }
    } catch (e) {
      setStopping(false)
      setError(errorText(e))
    }
  }

  const changeMode = async (next: 'manual' | 'auto') => {
    if (!session || busy || autoActive || modeChanging) return
    if (sessionMode === next) return
    setModeChanging(true)
    setError('')
    try {
      const res = await api.setSessionMode(session.id, next)
      setSession(res.session)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setModeChanging(false)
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
      if (
        mediaType === 'video' ||
        previous?.action === 'delete_annotations' ||
        previous?.action === 'delete_tracks'
      ) {
        onDataChangedRef.current?.()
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

  /** 重试失败作业：重排失败 job 后恢复任务轮询，失败卡片据此更新为进行中。 */
  const retryFailedTask = useCallback(async () => {
    if (!taskId || taskRetrying) return
    setTaskRetrying(true)
    setError('')
    try {
      await api.retryTask(taskId)
      const { task } = await api.getTask(taskId)
      setTaskInfo(task)
      setTaskSummary(null)
      setTaskPollNonce((n) => n + 1)
      onDataChanged?.()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setTaskRetrying(false)
    }
  }, [taskId, taskRetrying, onDataChanged])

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
  const visible = useMemo(() => messages, [messages])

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
  const autoTaskProgress = taskInfo?.progress
    ? `${taskInfo.progress.done + taskInfo.progress.failed}/${taskInfo.progress.total}`
    : taskInfo && taskInfo.total > 0
      ? `${taskInfo.done + taskInfo.failed}/${taskInfo.total}`
      : ''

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
            纯人工标注流程不受影响，服务恢复后会自动重新连接。
          </p>
          <button
            type="button"
            className="btn-ghost tiny"
            onClick={() => setInitNonce((n) => n + 1)}
          >
            重新检查
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="agent-panel">
      <div className="panel-title">
        <span>
          Agent
          {healthLabel && <span className="muted small"> {healthLabel}</span>}
        </span>
        {session && (
          <span
            className="agent-mode-switch"
            title="自动模式：系统自动执行内部动作；导出/导入等外部边界操作仍需用户确认"
          >
            <button
              type="button"
              className={sessionMode === 'manual' ? 'active' : ''}
              disabled={busy || autoActive || modeChanging}
              onClick={() => void changeMode('manual')}
            >
              手动
            </button>
            <button
              type="button"
              className={sessionMode === 'auto' ? 'active' : ''}
              disabled={busy || autoActive || modeChanging}
              onClick={() => void changeMode('auto')}
            >
              自动
            </button>
          </span>
        )}
      </div>

      {reachableWarning && <div className="warn small pad">{reachableWarning}</div>}

      <div className="chat-list" ref={listRef} onScroll={onChatScroll}>
        {visible.length === 0 && (
          <div className="chat-hint">
            <p>可以直接说：</p>
            {mediaType === 'video' ? (
              <ul>
                <li>「先看看这个视频的基本信息和当前轨道统计」</li>
                <li>「抽样探测一下船只，给我标注计划」</li>
                <li>「列出低置信度轨道并帮我确认或清理」</li>
                <li>「按当前轨道导出 COCO-Video」</li>
              </ul>
            ) : (
              <ul>
                <li>「把 /path/imgs 里的船只标出来」</li>
                <li>「用这张示例图的标注，把其余图片标出同类物体」</li>
                <li>「先看看这个文件夹里有什么」</li>
                <li>「用已确认的数据训练模型」/「切回基座模型」</li>
              </ul>
            )}
          </div>
        )}
        {visible.map((m) => (
          <ChatBubble key={m.id} message={m} onOpenSheet={onOpenSheet} />
        ))}
        <AgentStreamDraft ref={streamDraftRef} onPaint={scrollDraftToBottom} />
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
        {autoActive && !busy && (
          <div className="chat-busy chat-auto-status">
            <div className="chat-busy-head">
              <span>
                自动模式：
                {session?.state === 'waiting_task'
                  ? (autoTaskProgress
                    ? `等待任务完成（${autoTaskProgress}）`
                    : '等待后台标注任务完成…')
                  : session?.state === 'waiting_training'
                    ? '等待模型训练完成…'
                    : session?.state === 'auto_resume'
                      ? '正在恢复自动流程…'
                      : '正在自动执行…'}
              </span>
              <button
                type="button"
                className="btn-ghost tiny"
                disabled={stopping}
                onClick={() => void stopAgent()}
                title="停止后续自动执行；已启动的后台任务可在任务卡中单独取消"
              >
                {stopping ? '正在停止…' : '停止自动流程'}
              </button>
            </div>
            {session?.state === 'waiting_task' && (
              <div className="muted small">任务完成后会自动继续检查结果并生成导出确认卡片。</div>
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
              mediaType={mediaType}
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
              mediaType={mediaType}
              task={taskInfo}
              summary={taskSummary}
              busy={busy || autoActive || taskRetrying}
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
                  mediaType === 'video'
                    ? '请列出当前视频的轨道，检查是否有低置信度、过短或可能重复的轨道，并给出确认/清理建议。'
                    : '我已手动调整了部分标注。请对比当前结果与自动结果，' +
                        '并检查有没有重复标注或边缘问题，给出优化建议。',
                )
              }}
              onRefresh={() => void refreshTaskSummary()}
              onAnalyzeFailure={() => {
                setTaskCollapsed(true)
                void send(
                  `任务 ${taskInfo.id} 失败或部分失败（状态：${taskInfo.state}，`
                  + `成功 ${taskInfo.done}，失败 ${taskInfo.failed}）。请根据任务摘要分析失败原因，`
                  + '给出具体的排查、修复和重试建议；不要导出未完成或不可用的结果。',
                )
              }}
              onRetryTask={() => void retryFailedTask()}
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

      {available && !session && (
        <div className="muted small pad">
          正在初始化会话…
          <button
            type="button"
            className="btn-ghost tiny"
            onClick={() => setInitNonce((n) => n + 1)}
          >
            重试
          </button>
        </div>
      )}

      <div className="chat-input">
        <textarea
          rows={2}
          placeholder={
            autoActive
              ? '自动模式正在执行或等待后台任务…可点击上方“停止自动流程”'
              : sessionMode === 'auto'
                ? '自动模式：描述需求，系统将自主完成计划、标注并生成导出确认卡片…（Enter 发送）'
                : '描述你的标注需求…（Enter 发送，Shift+Enter 换行）'
          }
          value={input}
          disabled={busy || !session || autoActive}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              void send()
            }
          }}
        />
        <button
          type="button"
          className="btn-primary"
          onClick={() => void send()}
          disabled={busy || autoActive || !input.trim()}
        >
          发送
        </button>
      </div>
    </div>
  )
}

export default memo(AgentPanel)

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

const ChatBubble = memo(function ChatBubble({
  message,
  onOpenSheet,
}: {
  message: AgentMessage
  onOpenSheet?: (url: string) => void
}) {
  if (message.role === 'system') {
    const content = (message.content ?? '').trim()
    if (!content) return null
    const isAuto = message.name === 'auto' || message.name === 'auto_recovery'
    return (
      <div className="chat-auto-note">
        <span className="chat-auto-note-tag">{isAuto ? '自动模式' : '系统'}</span>
        <span>{content}</span>
      </div>
    )
  }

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
})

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
  // 后端重启/代理瞬时失败时图片可能加载失败：自动带新查询参数重试两次，
  // 仍失败则提供手动重试入口，避免变成永久裂图。
  const [attempt, setAttempt] = useState(0)
  const [failed, setFailed] = useState(false)
  const src = attempt > 0 ? `${url}${url.includes('?') ? '&' : '?'}r=${attempt}` : url
  return (
    <div className="probe-sheet">
      <div className="stats-title">{title ?? '探测拼图'}</div>
      <button
        type="button"
        className="probe-sheet-open"
        title="在中央图片区查看"
        disabled={failed}
        onClick={() => onOpen?.(url)}
      >
        {failed ? (
          <span className="probe-sheet-failed">拼图加载失败</span>
        ) : (
          <img
            key={attempt}
            src={src}
            alt="探测拼图"
            decoding="async"
            onError={() => {
              if (attempt < 2) setAttempt((a) => a + 1)
              else setFailed(true)
            }}
          />
        )}
      </button>
      {failed && (
        <button
          type="button"
          className="btn-ghost tiny"
          onClick={() => {
            setFailed(false)
            setAttempt((a) => a + 1)
          }}
        >
          重新加载拼图
        </button>
      )}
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
  const isVideo = data.media_type === 'video' || counts.videos != null
  const kind = typeof data.export_kind === 'string' ? data.export_kind : ''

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
            格式：{format || '—'}
            {isVideo && kind ? ` · 类型：${kind}` : ''} · 实际写入：
            {isVideo
              ? `${counts.videos ?? 0} 个视频 / ${counts.frames ?? 0} 帧 / ${counts.tracks ?? 0} 条轨道 / ${counts.annotations ?? 0} 帧级标注`
              : `${counts.images ?? 0} 张图片 / ${counts.annotations ?? 0} 条标注`}
          </div>
          {!isVideo && Object.keys(countsBySplit).length > 0 && (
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
    media_type?: 'image' | 'video'
    export_kind?: string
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
                    {row.format || '—'}
                    {row.media_type === 'video' ? ` · ${row.export_kind || 'video'}` : ''} ·{' '}
                    {_historyTime(row)}
                  </span>
                </div>
                <div className="muted small ellipsis" title={row.out_dir || row.path || ''}>
                  {row.out_dir || row.path || '—'}
                </div>
                <div className="muted small">
                  {row.media_type === 'video' || counts.videos != null
                    ? `视频 ${counts.videos ?? 0} · 帧 ${counts.frames ?? 0} · 轨道 ${counts.tracks ?? 0} · 帧级标注 ${counts.annotations ?? 0}`
                    : `图片 ${counts.images ?? 0} · 标注 ${counts.annotations ?? 0}`}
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
  mediaType,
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
  onAnalyzeFailure,
  onRetryTask,
}: {
  mediaType?: 'image' | 'video'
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
  onAnalyzeFailure: () => void
  onRetryTask: () => void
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
  const failedAll = task.state === 'failed'
    || Boolean(summary?.all_failed)
    || (
      task.state === 'partial'
      && progress.total > 0
      && progress.done === 0
      && progress.failed > 0
    )
  const cancelled = task.state === 'cancelled'
  const partialFailed = task.state === 'partial' && !failedAll && progress.failed > 0
  const failureReasons = summary?.failure_reasons ?? {}
  const fallbackJobErrors: NonNullable<TaskSummary['job_errors']> = (task.jobs ?? [])
    .filter((j) => j.state === 'failed' && j.error)
    .map((j) => ({
      job_id: j.id,
      video_id: j.video_id,
      stage: j.stage,
      error: String(j.error),
    }))
  const jobErrors: NonNullable<TaskSummary['job_errors']> = summary?.job_errors?.length
    ? summary.job_errors
    : fallbackJobErrors
  const failureMessage = summary?.error || task.error || ''
  const comparison = summary?.comparison
  const isComparison = Boolean(
    comparison || task.comparison_id || task.name.startsWith('对比：'),
  )
  const isVideo = Boolean(
    mediaType === 'video' ||
      summary?.task_kind === 'video' ||
      summary?.media_type === 'video' ||
      task.media_type === 'video',
  )
  const videoResults: TaskVideoResultStats | null =
    results && 'task_kind' in results && results.task_kind === 'video'
      ? results
      : null
  const imageResults: TaskResultStats | null =
    results && !videoResults ? (results as TaskResultStats) : null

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
          {isComparison ? '对比任务' : isVideo ? '视频标注任务' : isBatch ? '小批量任务' : '标注任务'}：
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

      {terminal && (failedAll || cancelled) ? (
        <div className="task-failure-box">
          <div className="err small">
            {cancelled
              ? '任务已取消，未产生完整结果。'
              : '任务失败：没有任何作业成功完成，当前没有可用的新标注结果。'}
          </div>
          {failureMessage && (
            <div className="muted small">任务错误：{failureMessage}</div>
          )}
          {Object.keys(failureReasons).length > 0 && (
            <div className="small task-failure-reasons">
              <div className="muted small">失败原因统计：</div>
              <ul>
                {Object.entries(failureReasons).map(([reason, n]) => (
                  <li key={reason}>
                    <span className="err-inline">{reason}</span>
                    {n > 1 ? ` × ${n}` : ''}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {jobErrors.length > 0 && (
            <div className="small task-failure-reasons">
              <div className="muted small">失败作业样例：</div>
              <ul>
                {jobErrors.slice(0, 3).map((je, i) => (
                  <li key={`${je.job_id ?? 'job'}-${i}`}>
                    {je.video_id
                      ? `视频 #${je.video_id}`
                      : je.image_id
                        ? `图片 #${je.image_id}`
                        : `作业 #${je.job_id ?? i + 1}`}
                    {je.stage ? ` · ${je.stage}` : ''}：{je.error}
                  </li>
                ))}
              </ul>
            </div>
          )}
          <p className="muted small">
            可让 Agent 结合上述错误信息分析最可能的根因并给出排查/重试建议；
            或检查视频/图片、显存、worker 日志与导入参数后重试失败任务。
          </p>
          <div className="result-actions">
            <button
              type="button"
              className="btn-primary"
              disabled={busy}
              onClick={onAnalyzeFailure}
            >
              让 Agent 分析失败原因
            </button>
            {!cancelled && (
              <button
                type="button"
                className="btn-ghost"
                disabled={busy}
                onClick={onRetryTask}
              >
                重试失败任务
              </button>
            )}
            <button type="button" className="btn-ghost" disabled={busy} onClick={onRefresh}>
              刷新
            </button>
          </div>
        </div>
      ) : terminal && !results ? (
        <div className="muted small">
          任务已结束，正在读取结果统计…
          <button type="button" className="btn-ghost tiny" onClick={onRefresh}>
            刷新
          </button>
        </div>
      ) : terminal && results ? (
        <>
          {partialFailed && (
            <div className="warn-box small task-partial-warning">
              <div>
                <strong>部分失败：</strong>
                {progress.failed}/{progress.total} 个作业失败，以下结果仅来自成功作业。
              </div>
              {Object.keys(failureReasons).length > 0 && (
                <div>
                  失败原因：
                  {Object.entries(failureReasons)
                    .map(([reason, n]) => `${reason}${n > 1 ? ` × ${n}` : ''}`)
                    .join('；')}
                </div>
              )}
              {(summary?.error || task.error) && (
                <div>错误摘要：{summary?.error || task.error}</div>
              )}
              <div>可让 Agent 分析失败原因，或先重试失败作业后再导出完整结果。</div>
            </div>
          )}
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
          ) : isVideo && videoResults ? (
            <>
              <div className="task-result-stats">
                <span>
                  视频 <strong>{videoResults.videos}</strong>
                </span>
                <span>
                  轨道 <strong>{videoResults.tracks}</strong>
                </span>
                <span>
                  帧级标注 <strong>{videoResults.frames}</strong>
                </span>
                <span>
                  已确认 <strong>{videoResults.verified_tracks}</strong>
                </span>
                <span>
                  待复核 <strong>{videoResults.review_pending}</strong>
                </span>
                {progress.failed > 0 && (
                  <span className="err-inline">失败 {progress.failed}</span>
                )}
              </div>
              {videoResults.sample.length > 0 && (
                <div className="video-task-sample">
                  <div className="muted small">轨道样例（可到工作台左侧轨道面板复核/清理）</div>
                  <ul className="small">
                    {videoResults.sample.map((t) => (
                      <li key={t.track_id}>
                        #{t.track_id} · {t.class_name} · {t.source} · 帧{' '}
                        {t.start_frame}–{t.end_frame}（{t.frame_count} 帧）· 分数{' '}
                        {Number(t.score ?? 0).toFixed(3)}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </>
          ) : imageResults ? (
            <>
              <div className="task-result-stats">
                <span>
                  检出 <strong>{imageResults.detections}</strong>
                </span>
                <span>
                  有检出 <strong>{imageResults.images_with_detections}</strong> 张
                </span>
                <span>
                  零检出 <strong>{imageResults.images_empty}</strong> 张
                </span>
                <span>
                  待复核 <strong>{imageResults.review_pending}</strong>
                </span>
                {progress.failed > 0 && (
                  <span className="err-inline">失败 {progress.failed}</span>
                )}
              </div>

              {imageResults.sample.length > 0 && (
                <div className="result-thumbs">
                  {imageResults.sample.map((s) => (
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
          ) : (
            <div className="muted small">任务已结束，但结果统计不可用（可能任务未产生轨道）。</div>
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
                {partialFailed ? '导出已成功的结果' : '去导出数据集'}
              </button>
            )}
            {partialFailed && (
              <button
                type="button"
                className="btn-ghost"
                disabled={busy}
                onClick={onAnalyzeFailure}
              >
                让 Agent 分析失败原因
              </button>
            )}
            {!isComparison && !isVideo && (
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
            {!isComparison && isVideo && (
              <>
                <button type="button" className="btn-ghost" disabled={busy} onClick={onOpenBatch}>
                  在工作台查看轨道
                </button>
                <button type="button" className="btn-ghost" disabled={busy} onClick={onFeedback}>
                  让 Agent 检查/清理轨道
                </button>
              </>
            )}
          </div>
          {/* 复核队列是最后检查手段，不在小批量结果卡片里引导；
              用户需要时从顶栏进入。 */}

          {retryAsk && !isVideo && (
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

          {results && Object.keys(results.source_counts).length > 0 && (
            <div className="muted small">
              当前标注来源：
              {Object.entries(results.source_counts)
                .map(([source, n]) => `${source} ${n}`)
                .join(' · ')}
            </div>
          )}
        </>
      ) : null}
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
  mediaType,
  pending,
  busy,
  collapsed,
  onToggle,
  onConfirm,
  onOpenSheet,
}: {
  projectId: string
  mediaType?: 'image' | 'video'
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
        mediaType={mediaType}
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
    if (mediaType === 'video' || pending.media_type === 'video') {
      return (
        <VideoPlanCard
          key={pending.tool_call_id || 'video-plan'}
          pending={pending}
          busy={busy}
          collapsed={collapsed}
          onToggle={onToggle}
          onConfirm={onConfirm}
          onOpenSheet={onOpenSheet}
        />
      )
    }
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

  if (pending.action === 'delete_annotations' || pending.action === 'delete_tracks') {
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

  if (
    pending.action === 'start_training' ||
    pending.action === 'select_model' ||
    pending.action === 'rollback_model' ||
    pending.action === 'set_model_automation'
  ) {
    return (
      <ModelActionCard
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
  const isTracks = pending.action === 'delete_tracks'
  const items = pending.annotations ?? []
  const trackItems = pending.tracks ?? []
  const total = pending.count ?? (isTracks ? trackItems.length : items.length)
  return (
    <div className="pending-card">
      <div className="pending-head">
        <span>
          Agent 想删除 {total} 条{isTracks ? '轨道' : '标注'}
        </span>
        <CollapseButton collapsed={collapsed} onToggle={onToggle} />
      </div>
      {!collapsed && (
        <>
          {pending.reason && <p className="pending-q">{pending.reason}</p>}
          <div className="pending-list">
            <ul className="small" style={{ margin: '6px 0', paddingLeft: 18 }}>
              {isTracks
                ? trackItems.slice(0, 20).map((it) => (
                    <li key={it.track_id}>
                      #{it.track_id} · {it.class_name} · {it.source} · 分数{' '}
                      {Number(it.score ?? 0).toFixed(3)} · 帧 {it.start_frame}–{it.end_frame}（
                      {it.frame_count} 帧）{it.verified ? ' · 已确认' : ''}
                    </li>
                  ))
                : items.slice(0, 20).map((it) => (
                    <li key={it.annotation_id}>
                      #{it.annotation_id} · {it.image} · {it.class_name} · 分数{' '}
                      {it.score.toFixed(3)} · 面积 {Math.round(it.area)}
                    </li>
                  ))}
            </ul>
          </div>
          {((isTracks ? trackItems.length : items.length) > 20) && (
            <p className="small">
              另有 {(isTracks ? trackItems.length : items.length) - 20} 条未展开。
            </p>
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
            {isTracks
              ? '软删除轨道（可在对话中让 Agent 恢复）。删除后该轨道的全部帧标注会从工作台隐藏。'
              : '软删除（可恢复）。请先确认这些标注确实不是目标——视觉判断可能出错。'}
          </p>
        </>
      )}
    </div>
  )
}

/**
 * 模型操作确认卡片：训练 / 选择模型 / 回滚基座 / 自动化开关。
 * 前端不提供手动模型按钮，所有变更都由 Agent 发起并在这里等用户确认。
 */
function ModelActionCard({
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
  const action = pending.action
  const title = action === 'start_training'
    ? 'Agent 想提交模型微调训练'
    : action === 'select_model'
      ? 'Agent 想切换标注模型'
      : action === 'rollback_model'
        ? 'Agent 想回滚到基座模型'
        : 'Agent 想调整模型自动化设置'
  const confirmLabel = action === 'start_training'
    ? '确认提交训练'
    : action === 'select_model'
      ? '确认切换模型'
      : action === 'rollback_model'
        ? '确认回滚基座'
        : '确认修改设置'
  const training = pending.training ?? {}
  const counts = training.counts ?? {}
  const trainingUnit = training.confirmed_unit || (training.media_type === 'video' ? '帧' : '张')
  const confirmedCount = training.confirmed_frames ?? training.confirmed_images ?? 0
  const classes = (pending.classes ?? []).filter((c) => c !== '*')
  const automationChanges = pending.automation?.changes ?? []
  const hasGlobalChange = automationChanges.some((c) => c.scope === 'global')
  const currentText = pending.current
    ? `${pending.current.label || pending.current.model_id || '未绑定'}${
        pending.current.source_label ? `（${pending.current.source_label}）` : ''
      }`
    : '—'
  return (
    <div className="pending-card">
      <div className="pending-head">
        <span>{title}</span>
        <CollapseButton collapsed={collapsed} onToggle={onToggle} />
      </div>
      {!collapsed && (
        <>
          {action === 'start_training' && (
            <div className="plan-meta">
              <div>
                {training.media_type === 'video' ? '已确认帧' : '已确认图片'}：
                <strong>{confirmedCount}</strong> {trainingUnit}
                （手动训练门槛 {training.min_manual_images ?? '—'}，
                自动门槛 {training.min_images ?? '—'}{trainingUnit}）
              </div>
              {training.media_type === 'video' && (
                <div>
                  已确认轨道：<strong>{training.confirmed_tracks ?? 0}</strong> 条
                  {training.max_video_frames
                    ? `（最多抽样 ${training.max_video_frames} 帧训练）`
                    : ''}
                </div>
              )}
              <div>
                覆盖类别：<strong>{(training.covered_classes ?? []).join('、') || '—'}</strong>
              </div>
              <div>
                训练/验证/gate：
                <strong>{counts.train ?? 0}/{counts.val ?? 0}/{counts.gate ?? 0}</strong>{' '}
                {trainingUnit}
              </div>
              <div>
                数据指纹：<code>{training.data_fingerprint || '—'}</code>
              </div>
              <div className="muted small">
                将训练一个覆盖以上全部类别的项目模型；完成后按类别闸门评估，
                通过类别在自动绑定开启时自动绑定，未通过/样本不足的类别保持原绑定。
                训练不会自动重跑已有标注。
              </div>
              {(training.warnings ?? []).map((w) => (
                <div key={w} className="warn small">⚠ {w}</div>
              ))}
            </div>
          )}
          {action === 'select_model' && (
            <div className="plan-meta">
              <div>
                目标模型：<strong>{pending.model?.label || pending.model_id}</strong>
                {pending.model?.model_id && (
                  <span className="muted">（{pending.model.model_id}）</span>
                )}
              </div>
              {pending.model?.description && (
                <div>{pending.model.description}</div>
              )}
              <div>
                将绑定类别：<strong>{classes.join('、') || '全部类别'}</strong>
                {pending.model?.kind !== 'base' && (
                  <span className="muted">（模型未覆盖的类别保持原绑定）</span>
                )}
              </div>
              <div>当前模型：{currentText}</div>
              {pending.model?.kind !== 'base' && (
                <div className="muted small">
                  按类别 gate 评估；共享模型需已在目标项目通过闸门。
                </div>
              )}
            </div>
          )}
          {action === 'rollback_model' && (
            <div className="plan-meta">
              <div>当前模型：{currentText}</div>
              <div>
                回滚目标：<strong>{pending.target?.label || 'SAM3 基座模型'}</strong>
              </div>
              <div>
                影响类别：<strong>{classes.join('、') || '全部类别'}</strong>
              </div>
              <div className="muted small">
                回滚后所有类别的后续任务都使用基座模型，历史训练产物保留，可重新选择或训练。
              </div>
            </div>
          )}
          {action === 'set_model_automation' && (
            <div className="plan-meta">
              {automationChanges.map((c) => (
                <div key={`${c.scope}:${c.key}`}>
                  {c.label}：<strong>{c.from ? '开启' : '关闭'}</strong> →{' '}
                  <strong>{c.to ? '开启' : '关闭'}</strong>
                </div>
              ))}
              {hasGlobalChange && (
                <div className="warn small">
                  ⚠ 全局开关会影响所有项目的自动绑定/训练行为。
                </div>
              )}
            </div>
          )}
          {pending.reason && (
            <p className="pending-q">原因：{pending.reason}</p>
          )}
          <p className="small muted" style={{ margin: 0 }}>
            操作只会在你确认后执行；也可以直接打字告诉 Agent 你的想法。
          </p>
          <div className="option-row">
            <button
              type="button"
              className="btn-primary"
              disabled={busy}
              onClick={() => onConfirm({ approved: true })}
            >
              {confirmLabel}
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
              placeholder="不执行这个操作，直接告诉 Agent 你的想法…"
              submitLabel="提交意见"
              onSubmit={(a) => onConfirm({ approved: false, answer: a })}
            />
          )}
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
    images?: {
      source?: string
      limit?: number
      offset?: number
      tail?: boolean
      image_ids?: number[]
      glob?: string
    }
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
    const imageBase: Record<string, unknown> = { ...(spec.images ?? {}) }
    delete imageBase.limit
    return {
      ...spec,
      classes: classSpecs,
      method,
      images: {
        ...imageBase,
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
            {Array.isArray(spec.images?.image_ids) && spec.images.image_ids.length > 0 && (
              <div className="muted small">
                指定图片：<strong>{spec.images.image_ids.length}</strong> 张
              </div>
            )}
            {spec.images?.tail && (
              <div className="muted small">
                选取方式：从末尾往前
                {(spec.images.offset ?? 0) > 0 ? `跳过 ${spec.images.offset} 张，` : ''}
                取 {typeof spec.images.limit === 'number' ? `${spec.images.limit} 张` : '剩余全部'}
              </div>
            )}
            {!spec.images?.tail && (spec.images?.offset ?? 0) > 0 && (
              <div className="muted small">
                选取方式：跳过前 {spec.images?.offset} 张，取{' '}
                {typeof spec.images?.limit === 'number' ? `${spec.images.limit} 张` : '剩余全部'}
              </div>
            )}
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

/** 视频计划卡片里的一行类别（与图片 PlanCard 共享界面语言，字段按 VideoTaskSpec 收敛）。 */
interface VideoPlanClassRow {
  name: string
  prompt: string
  synonyms: string
  negatives: string
  /** '' = 继承任务级默认置信度 */
  confidence: number | ''
}

const VIDEO_PROPAGATION_LABEL: Record<string, string> = {
  auto: '自动（从提示帧向两边传播）',
  both: '双向传播',
  forward: '仅向后传播',
  backward: '仅向前传播',
}

/**
 * 视频标注计划确认卡片。
 *
 * 复用图片计划卡的交互结构（类别可编辑 / 探测统计 / 抽样分析帧拼图 / 警告），
 * 但不提供图片专属的分块、精确边缘、NMS、处理张数；改为视频的提示帧、
 * 最小轨道帧数、传播方向与替换自动轨道开关。
 */
function VideoPlanCard({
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
    project_id?: string
    intent?: string
    video_ids?: number[]
    classes?: {
      name?: string
      name_en?: string
      synonyms_en?: string[]
      negative_en?: string[]
      confidence?: number | null
    }[]
    method?: {
      prompt?: string
      prompt_frame?: number
      confidence?: number
      min_track_frames?: number
      propagation_direction?: string
      replace_auto?: boolean
    }
  }
  const preview = (pending.preview ?? {}) as {
    media_type?: string
    video_id?: number
    video_name?: string
    duration?: number
    analysis_fps?: number
    analysis_frame_count?: number
    prompt_frame?: number
    class_count?: number
  }
  const frameCount = Number(preview.analysis_frame_count || 0)
  const [promptFrame, setPromptFrame] = useState<number>(
    Number.isFinite(Number(spec.method?.prompt_frame))
      ? Math.max(0, Math.trunc(Number(spec.method?.prompt_frame)))
      : 0,
  )
  const [confidence, setConfidence] = useState<number>(
    typeof spec.method?.confidence === 'number' ? spec.method.confidence : 0.35,
  )
  const [minTrackFrames, setMinTrackFrames] = useState<number>(
    typeof spec.method?.min_track_frames === 'number' ? spec.method.min_track_frames : 3,
  )
  const [direction, setDirection] = useState<string>(
    typeof spec.method?.propagation_direction === 'string'
      ? spec.method.propagation_direction
      : 'auto',
  )
  const [replaceAuto, setReplaceAuto] = useState<boolean>(
    typeof spec.method?.replace_auto === 'boolean' ? spec.method.replace_auto : true,
  )
  const [classRows, setClassRows] = useState<VideoPlanClassRow[]>(() => {
    const rows = (spec.classes ?? []).map((c): VideoPlanClassRow => ({
      name: c.name ?? '',
      prompt: c.name_en ?? '',
      synonyms: (c.synonyms_en ?? []).join(', '),
      negatives: (c.negative_en ?? []).join(', '),
      confidence: typeof c.confidence === 'number' ? c.confidence : '',
    }))
    return rows.length > 0
      ? rows
      : [{ name: '', prompt: '', synonyms: '', negatives: '', confidence: '' }]
  })
  const probes = (pending.probes ?? {}) as Record<string, PlanProbeSummary>
  const probeSheets = pending.probe_sheets ?? {}
  const legacyProbe = (pending.probe ?? null) as Record<string, unknown> | null
  const isMultiClass = classRows.length > 1
  const splitTerms = (value: string) => value
    .split(/[,，;；]/)
    .map((s) => s.trim())
    .filter(Boolean)
  const updateRow = (index: number, patch: Partial<VideoPlanClassRow>) => {
    setClassRows((rows) => rows.map((row, i) => (i === index ? { ...row, ...patch } : row)))
  }
  const addRow = () => setClassRows((rows) => [
    ...rows,
    { name: '', prompt: '', synonyms: '', negatives: '', confidence: '' },
  ])
  const removeRow = (index: number) => setClassRows((rows) => (
    rows.length > 1 ? rows.filter((_, i) => i !== index) : rows
  ))
  const numInRange = (v: number | '', lo: number, hi: number) =>
    v === '' || (Number.isFinite(v) && v >= lo && v <= hi)
  const frameValid = Number.isFinite(promptFrame) && Number.isInteger(promptFrame) &&
    promptFrame >= 0 && (frameCount <= 0 || promptFrame < frameCount)
  const trackFramesValid = Number.isFinite(minTrackFrames) && Number.isInteger(minTrackFrames) &&
    minTrackFrames >= 1
  const rowsValid = classRows.length > 0 && classRows.every((r) =>
    !!r.name.trim() && !!r.prompt.trim() && numInRange(r.confidence, 0.01, 1),
  )
  const classesValid = rowsValid && frameValid && trackFramesValid

  const summaryFor = (row: VideoPlanClassRow): PlanProbeSummary | undefined => {
    const key = row.prompt.trim()
    const found = probes[key]
    if (found) return found
    if (classRows.length === 1 && legacyProbe) {
      return {
        prompt: key,
        media_type: 'video',
        sampled: (legacyProbe.sampled as number | null) ?? null,
        total_detections: (legacyProbe.total_detections as number | null) ?? null,
        images_with_zero_detection:
          (legacyProbe.images_with_zero_detection as number | null) ?? null,
        zero_rate: (legacyProbe.zero_rate as number | null) ?? null,
        mean_per_image: (legacyProbe.mean_per_image as number | null) ?? null,
        mean_per_frame: (legacyProbe.mean_per_frame as number | null) ?? null,
        contact_sheet_url: pending.probe_sheet_url ?? null,
      }
    }
    return undefined
  }
  const sheetFor = (row: VideoPlanClassRow): string | null => {
    const key = row.prompt.trim()
    return probeSheets[key] ??
      (classRows.length === 1 ? (pending.probe_sheet_url ?? null) : null)
  }
  const adviceFor = (row: VideoPlanClassRow) => {
    const key = row.prompt.trim()
    return pending.recommendations?.[key] ??
      (!isMultiClass ? pending.recommendation ?? undefined : undefined)
  }

  const buildSpec = () => {
    const classSpecs = classRows.map((row) => {
      const cls: Record<string, unknown> = {
        name: row.name.trim(),
        name_en: row.prompt.trim(),
        synonyms_en: splitTerms(row.synonyms),
        negative_en: splitTerms(row.negatives),
      }
      if (row.confidence !== '') cls.confidence = Number(row.confidence)
      return cls
    })
    const method = {
      ...(spec.method ?? {}),
      prompt: classRows[0]?.prompt.trim() ?? '',
      prompt_frame: Number(promptFrame),
      confidence,
      min_track_frames: Number(minTrackFrames),
      propagation_direction: direction,
      replace_auto: replaceAuto,
    }
    const videoIds = spec.video_ids?.length
      ? spec.video_ids
      : preview.video_id != null
        ? [Number(preview.video_id)]
        : undefined
    return {
      ...spec,
      ...(videoIds ? { video_ids: videoIds } : {}),
      classes: classSpecs,
      method,
    }
  }

  return (
    <div className="pending-card plan-card video-plan-card">
      <div className="pending-head">
        <span>视频标注计划已生成，确认后开始 SAM3 视频跟踪</span>
        <CollapseButton collapsed={collapsed} onToggle={onToggle} />
      </div>

      {!collapsed && (
        <>
          <div className="plan-fields">
            <div className="plan-classes">
              {classRows.map((row, index) => {
                const summary = summaryFor(row)
                const sheet = sheetFor(row)
                const advice = adviceFor(row)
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
                          confidence: e.target.value === '' ? '' : Number(e.target.value),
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
                            抽样 {summary.sampled ?? '—'} 个分析帧 · 零检出{' '}
                            {summary.zero_rate != null
                              ? `${(summary.zero_rate * 100).toFixed(0)}%`
                              : '—'}{' '}
                            · 均 {summary.mean_per_frame ?? summary.mean_per_image ?? '—'} 个/帧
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
                          该提示词没有视频抽样探测数据，建议先让 Agent 探测
                        </span>
                      )}
                      {advice && (
                        <>
                          <span className="muted">建议阈值 {advice.confidence.toFixed(2)}</span>
                          <button
                            type="button"
                            className="link-btn"
                            onClick={() => updateRow(index, {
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
                  </div>
                )
              })}
              <div>
                <button type="button" className="link-btn" onClick={addRow}>
                  + 添加类别
                </button>
              </div>
            </div>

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
            <label>
              提示帧（规范分析帧下标，0–{frameCount > 0 ? frameCount - 1 : '?'}）
              <input
                type="number"
                min={0}
                max={frameCount > 0 ? frameCount - 1 : undefined}
                step={1}
                value={promptFrame}
                onChange={(e) => setPromptFrame(Number(e.target.value))}
              />
            </label>
            <label>
              最小轨道帧数（短于该值的自动轨道会被丢弃）
              <input
                type="number"
                min={1}
                step={1}
                value={minTrackFrames}
                onChange={(e) => setMinTrackFrames(Number(e.target.value))}
              />
            </label>
            <label>
              传播方向
              <select value={direction} onChange={(e) => setDirection(e.target.value)}>
                {Object.entries(VIDEO_PROPAGATION_LABEL).map(([value, label]) => (
                  <option key={value} value={value}>{label}</option>
                ))}
              </select>
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={replaceAuto}
                onChange={(e) => setReplaceAuto(e.target.checked)}
              />
              替换已有自动轨道（人工确认/修改/新增的轨道保留）
            </label>
          </div>

          {(pending.warnings?.length || pending.recommendation) && (
            <div className="plan-advice">
              {pending.recommendation && !isMultiClass && (
                <div className="muted small">
                  探测建议：阈值{' '}
                  <strong>{pending.recommendation.confidence.toFixed(2)}</strong>
                  {pending.recommendation.reason && (
                    <div className="muted small">{pending.recommendation.reason}</div>
                  )}
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => setConfidence(pending.recommendation!.confidence)}
                  >
                    按建议重置阈值
                  </button>
                </div>
              )}
              {(pending.warnings ?? []).map((w) => (
                <div key={w} className="warn small">⚠ {w}</div>
              ))}
            </div>
          )}

          <div className="plan-meta">
            <div>
              视频：<strong>{preview.video_name || '—'}</strong>
              {preview.duration != null && (
                <> · 时长 <strong>{Number(preview.duration).toFixed(2)}s</strong></>
              )}
              {preview.analysis_fps != null && (
                <> · 分析帧率 <strong>{Number(preview.analysis_fps).toFixed(2)}</strong> fps</>
              )}
            </div>
            <div>
              规范分析帧：<strong>{frameCount || '?'}</strong> 帧，提示帧{' '}
              <strong>{promptFrame}</strong>
            </div>
            <div className="muted small">
              探测只抽取少量规范分析帧用于预览提示词效果；确认后由 SAM3 视频 worker
              对全部规范分析帧做跨帧跟踪。
            </div>
          </div>

          {!isMultiClass && classRows[0] && summaryFor(classRows[0]) && (
            <div className="plan-stats">
              {(() => {
                const s = summaryFor(classRows[0])!
                return (
                  <>
                    <div className="stats-title">
                      抽样帧探测（{s.sampled ?? '—'} 个分析帧）
                    </div>
                    <ul>
                      <li>
                        检出总数 <strong>{s.total_detections ?? 0}</strong>，平均每帧{' '}
                        <strong>{s.mean_per_frame ?? s.mean_per_image ?? '—'}</strong> 个
                      </li>
                      <li>
                        零检出 <strong>{s.images_with_zero_detection ?? 0}</strong> 帧
                        {s.zero_rate != null && <>（{(s.zero_rate * 100).toFixed(0)}%）</>}
                      </li>
                    </ul>
                    {s.zero_rate != null && s.zero_rate > 0.3 && (
                      <div className="warn small">
                        零检出比例偏高，提示词可能不对或目标在该视频中出现较晚；可调整提示词或提示帧。
                      </div>
                    )}
                  </>
                )
              })()}
            </div>
          )}

          {isMultiClass ? (
            <div className="muted small">
              多类别计划的探测拼图见每个类别下方的「查看拼图」；请逐个确认抽样帧上框住的是目标物体。
            </div>
          ) : classRows[0] && sheetFor(classRows[0]) ? (
            <div className="probe-sheet">
              <div className="stats-title">抽样帧探测拼图（请确认框住的是目标物体）</div>
              <button
                type="button"
                className="probe-sheet-open"
                title="在中央区域查看"
                onClick={() => onOpenSheet?.(sheetFor(classRows[0])!)}
              >
                <img src={sheetFor(classRows[0])!} alt="抽样帧探测拼图" />
              </button>
            </div>
          ) : (
            <div className="warn small">
              这次没有生成抽样帧拼图——建议先让 Agent 探测一次，人眼确认提示词是否有效再开始跟踪。
            </div>
          )}

          {!frameValid && (
            <div className="warn small">
              提示帧必须是 0 到 {Math.max(0, frameCount - 1)} 之间的整数。
            </div>
          )}
          {!trackFramesValid && (
            <div className="warn small">最小轨道帧数必须是大于等于 1 的整数。</div>
          )}
          {!rowsValid && (
            <div className="warn small">每个类别都需要填写类别名和英文提示词，置信度需在 0.01–1。</div>
          )}

          <div className="plan-actions">
            <button
              type="button"
              className="btn-primary"
              disabled={busy || !classesValid}
              onClick={() => onConfirm({ approved: true, spec: buildSpec() })}
            >
              确认并开始视频跟踪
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
              placeholder="先不开始任务，告诉 Agent 要改什么（提示词、提示帧、置信度、传播方向…）"
              submitLabel="提交意见"
              onSubmit={(a) => onConfirm({ approved: false, spec: buildSpec(), answer: a })}
            />
          )}
        </>
      )}
    </div>
  )
}
