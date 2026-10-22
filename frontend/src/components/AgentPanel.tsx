import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { api, errorText } from '../api/client'
import type { AgentMessage, AgentPending, AgentSession, ProbeStats } from '../api/types'

export interface AgentPanelProps {
  projectId: string
  /** 任务创建后通知外层刷新任务列表 */
  onTaskCreated?: (taskId: string) => void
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
 *   - 切到「标注」再切回来，对话全没了（新建了一个空会话）；
 *   - React StrictMode 开发模式下 effect 跑两次，还会多建一条空记录。
 * 现在先列出现有会话，复用最近一个真正说过话的；Promise 缓存同时挡住
 * StrictMode 的双重初始化。
 */
const restoreCache = new Map<string, Promise<RestoredSession>>()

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
        pending: (data.pending as AgentPending | null) ?? null,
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
export default function AgentPanel({ projectId, onTaskCreated }: AgentPanelProps) {
  const [session, setSession] = useState<AgentSession | null>(null)
  const [messages, setMessages] = useState<AgentMessage[]>([])
  const [pending, setPending] = useState<AgentPending | null>(null)
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [available, setAvailable] = useState<boolean | null>(null)
  const [healthNote, setHealthNote] = useState('')
  const [elapsed, setElapsed] = useState(0)

  const listRef = useRef<HTMLDivElement | null>(null)

  // ---- 初始化：健康检查 + 恢复（或新建）会话 ----
  useEffect(() => {
    let cancelled = false
    void (async () => {
      try {
        const h = await api.agentHealth()
        if (cancelled) return
        setAvailable(h.available)
        setHealthNote(h.available ? '' : (h.error ?? '未配置模型 API key'))
        // 不可用时不要建会话，否则每挂载一次就多一条空记录
        if (!h.available) return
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
        setSession(restored.session)
        setMessages(restored.messages)
        setPending(restored.pending)
      } catch (e) {
        if (!cancelled) setError(errorText(e))
      }
    })()
    return () => {
      cancelled = true
    }
  }, [projectId])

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

  const refresh = useCallback(async () => {
    if (!session) return
    const data = await api.getSession(session.id)
    setMessages(data.messages)
    setPending(data.pending)
    setSession(data.session)
  }, [session])

  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages, pending])

  const send = async () => {
    const text = input.trim()
    if (!text || !session || busy) return
    setBusy(true)
    setError('')
    setInput('')
    // 乐观显示用户消息，不等服务端返回（一轮工具调用可能跑几十秒）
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
      const r = await api.sendMessage(session.id, text)
      setPending(r.paused ? r.pending : null)
      if (r.error) setError(r.error)
      await refresh()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const confirm = async (body: { approved?: boolean; spec?: Record<string, unknown>; answer?: string }) => {
    if (!session || busy) return
    setBusy(true)
    setError('')
    try {
      const r = await api.confirmSession(session.id, body)
      setPending(r.paused ? r.pending : null)
      if (r.error) setError(r.error)
      await refresh()
      const tid = (r.session as AgentSession | undefined)?.task_id
      if (tid) onTaskCreated?.(tid)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const visible = useMemo(
    () => messages.filter((m) => m.role !== 'tool' || m.content.length < 400),
    [messages],
  )

  if (available === false) {
    return (
      <div className="agent-panel">
        <div className="agent-offline">
          <strong>Agent 不可用</strong>
          <p>{healthNote || '未配置模型 API key'}</p>
          <p className="muted small">
            在项目根目录的 <code>.env</code> 中填写 <code>DEEPSEEK_API_KEY</code>
            后重启 API 服务即可。
            <br />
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
        <span className="muted small">用一句话描述要标注什么</span>
      </div>

      <div className="chat-list" ref={listRef}>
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
          <ChatBubble key={m.id} message={m} />
        ))}
        {busy && (
          <div className="chat-busy">
            <div>
              Agent 正在处理…
              {elapsed > 0 && <span className="muted"> {elapsed}s</span>}
            </div>
            {elapsed >= 15 && (
              <div className="muted small">
                首次探测需要加载 SAM3 并逐张推理，通常 1~3 分钟（分块放大更久）。
                可以切到「标注」页继续工作，处理和对话都不会中断。
              </div>
            )}
          </div>
        )}
      </div>

      {pending && (
        <PendingCard pending={pending} busy={busy} onConfirm={confirm} />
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
            if (e.key === 'Enter' && !e.shiftKey) {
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

function ChatBubble({ message }: { message: AgentMessage }) {
  if (message.role === 'tool') {
    // 工具结果很长（统计数字），折叠展示；模型自己会读全文
    return (
      <details className="chat-tool">
        <summary>工具结果</summary>
        <pre>{message.content.slice(0, 4000)}</pre>
      </details>
    )
  }
  return (
    <div className={`chat-bubble ${message.role}`}>
      {message.content || <em className="muted">（无文字）</em>}
      {message.tool_calls_json && (message.tool_calls_json as unknown[]).length > 0 && (
        <div className="chat-tools-used">
          {((message.tool_calls_json as { function?: { name?: string } }[]) ?? []).map((tc, i) => (
            <span key={i} className="chip">
              {tc.function?.name ?? '工具'}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}

// --------------------------------------------------------------------------- //

function PendingCard({
  pending,
  busy,
  onConfirm,
}: {
  pending: AgentPending
  busy: boolean
  onConfirm: (body: { approved?: boolean; spec?: Record<string, unknown>; answer?: string }) => void
}) {
  if (pending.action === 'ask_human' || pending.awaiting_human) {
    return (
      <div className="pending-card">
        <div className="pending-head">Agent 想确认一件事</div>
        <p className="pending-q">{pending.question}</p>
        {pending.options && pending.options.length > 0 ? (
          <div className="option-row">
            {pending.options.map((opt) => (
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
          </div>
        ) : (
          <FreeAnswer disabled={busy} onAnswer={(a) => onConfirm({ answer: a })} />
        )}
      </div>
    )
  }

  if (pending.action === 'create_task') {
    return <PlanCard pending={pending} busy={busy} onConfirm={onConfirm} />
  }

  return (
    <div className="pending-card">
      <div className="pending-head">等待确认</div>
      <pre className="small">{JSON.stringify(pending, null, 2).slice(0, 1200)}</pre>
    </div>
  )
}

function FreeAnswer({ disabled, onAnswer }: { disabled: boolean; onAnswer: (a: string) => void }) {
  const [val, setVal] = useState('')
  return (
    <div className="free-answer">
      <input
        value={val}
        placeholder="输入回答…"
        onChange={(e) => setVal(e.target.value)}
        onKeyDown={(e) => e.key === 'Enter' && val.trim() && onAnswer(val.trim())}
      />
      <button type="button" disabled={disabled || !val.trim()} onClick={() => onAnswer(val.trim())}>
        回答
      </button>
    </div>
  )
}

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
  onConfirm,
}: {
  pending: AgentPending
  busy: boolean
  onConfirm: (body: { approved?: boolean; spec?: Record<string, unknown> }) => void
}) {
  const spec = (pending.spec ?? {}) as {
    images?: { source?: string; limit?: number }
    classes?: { name: string; name_en: string }[]
    method?: { prompt?: string; confidence?: number; tiling?: { enabled: boolean } }
  }

  const [prompt, setPrompt] = useState(spec.method?.prompt ?? '')
  const [confidence, setConfidence] = useState(spec.method?.confidence ?? 0.35)
  const [limit, setLimit] = useState<number | ''>(spec.images?.limit ?? '')
  const [className, setClassName] = useState(spec.classes?.[0]?.name ?? '')
  const [tiling, setTiling] = useState(spec.method?.tiling?.enabled ?? false)

  const stats: ProbeStats | null = pending.probe_stats ?? null

  const buildSpec = () => ({
    ...spec,
    classes: [{ name: className, name_en: prompt }],
    method: {
      ...(spec.method ?? {}),
      prompt,
      confidence,
      tiling: { enabled: tiling },
    },
    images: {
      source: spec.images?.source,
      ...(limit === '' ? {} : { limit: Number(limit) }),
    },
  })

  return (
    <div className="pending-card plan-card">
      <div className="pending-head">计划已生成，确认后开始全量标注</div>

      <div className="plan-fields">
        <label>
          类别名
          <input value={className} onChange={(e) => setClassName(e.target.value)} />
        </label>
        <label>
          英文提示词
          <input value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </label>
        <label>
          置信度阈值 <span className="muted">{confidence.toFixed(2)}</span>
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
          处理张数上限 <span className="muted">（留空=全部）</span>
          <input
            type="number"
            min={1}
            value={limit}
            placeholder={`全部 ${pending.preview?.image_count ?? ''}`}
            onChange={(e) => setLimit(e.target.value === '' ? '' : Number(e.target.value))}
          />
        </label>
        <label className="check">
          <input type="checkbox" checked={tiling} onChange={(e) => setTiling(e.target.checked)} />
          分块放大（小目标建议开）
        </label>
      </div>

      <div className="plan-meta">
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
      </div>

      {stats && (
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

      {pending.probe_sheet_url ? (
        <div className="plan-sheet">
          <div className="stats-title">探测拼图（请确认框住的是目标物体）</div>
          <a href={pending.probe_sheet_url} target="_blank" rel="noreferrer">
            <img src={pending.probe_sheet_url} alt="探测拼图" />
          </a>
          <div className="muted small">点开可看大图</div>
        </div>
      ) : (
        <div className="warn small">
          这次没有生成探测拼图——建议先让 Agent 探测一次，人眼确认提示词是否有效再跑全量。
        </div>
      )}

      <div className="plan-actions">
        <button
          type="button"
          className="btn-primary"
          disabled={busy}
          onClick={() => onConfirm({ approved: true, spec: buildSpec() })}
        >
          确认并开始标注
        </button>
        <button type="button" className="btn-ghost" disabled={busy} onClick={() => onConfirm({ approved: false })}>
          取消
        </button>
      </div>
    </div>
  )
}
