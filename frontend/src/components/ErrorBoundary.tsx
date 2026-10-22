import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
  /** 出错区域的名字，显示在兜底界面上，便于定位 */
  label?: string
}

interface State {
  error: Error | null
}

/**
 * 区域级错误兜底。
 *
 * 之前任何一处渲染异常（例如画布里的 Konva 形状）都会让整个 React 树卸载，
 * 页面变成白屏，控制台才有堆栈。现在把画布和 Agent 面板各自包一层：
 * 出错时只坏掉这一块，并把错误信息显示出来，其余功能继续可用。
 */
export default class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`[ErrorBoundary] ${this.props.label ?? ''}`, error, info.componentStack)
  }

  private reset = () => this.setState({ error: null })

  render() {
    const { error } = this.state
    if (error) {
      return (
        <div className="panel">
          <div className="panel-section">
            <div className="panel-title">{this.props.label ?? '界面'}出错了</div>
            <pre className="err small">{error.message || String(error)}</pre>
            <button type="button" className="btn-ghost" onClick={this.reset}>
              重试
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}
