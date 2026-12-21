import type { VideoImportOptions } from '../api/types'

const FPS_CHOICES = [2, 5, 10, 15, 30]
const MAX_SIDE_CHOICES = [0, 640, 960, 1280, 1920]

export interface VideoOptionsFieldsProps {
  value: Partial<VideoImportOptions>
  onChange: (patch: Partial<VideoImportOptions>) => void
  showRecursive?: boolean
  disabled?: boolean
}

/**
 * 视频导入参数表单：决定每个视频的规范分析帧网格（所有任务共用）。
 * 新建视频项目对话框使用的导入参数表单。
 */
export default function VideoOptionsFields({
  value,
  onChange,
  showRecursive = true,
  disabled = false,
}: VideoOptionsFieldsProps) {
  const fps = value.analysis_fps ?? 'source'
  const maxSide = value.max_side ?? 1280
  const proxyMode = value.proxy_mode ?? 'auto'
  const proxySide = value.proxy_max_side ?? 1280
  const fpsIsPreset = fps === 'source' || FPS_CHOICES.includes(Number(fps))
  const sideIsPreset = MAX_SIDE_CHOICES.includes(Number(maxSide))

  return (
    <div className="video-options">
      <div className="video-options-grid">
        <label className="field">
          分析帧率
          <select
            disabled={disabled}
            value={fps === 'source' ? 'source' : String(fps)}
            onChange={(e) => {
              const v = e.target.value
              if (v === 'source') {
                onChange({ analysis_fps: 'source' })
              } else if (v === '__custom__') {
                onChange({ analysis_fps: 10 })
              } else {
                onChange({ analysis_fps: Number(v) })
              }
            }}
          >
            <option value="source">原始帧率（不抽帧）</option>
            {FPS_CHOICES.map((f) => (
              <option key={f} value={f}>{f} fps</option>
            ))}
            {!fpsIsPreset && <option value={String(fps)}>{String(fps)} fps</option>}
          </select>
          <span className="muted small">
            {fps === 'source'
              ? '按源视频帧率建立分析帧网格；长视频建议降低帧率'
              : `按 ${fps} fps 采样并跨帧跟踪`}
          </span>
        </label>

        <label className="field">
          分析分辨率长边
          <select
            disabled={disabled}
            value={String(maxSide)}
            onChange={(e) => onChange({ max_side: Number(e.target.value) })}
          >
            {MAX_SIDE_CHOICES.map((s) => (
              <option key={s} value={s}>{s === 0 ? '原始尺寸' : `约 ${s}px`}</option>
            ))}
            {!sideIsPreset && <option value={String(maxSide)}>{maxSide}px</option>}
          </select>
          <span className="muted small">帧图像与分析 mask 的最大长边，0 表示原始尺寸</span>
        </label>

        <label className="field">
          起始时间（秒）
          <input
            type="number"
            min={0}
            step={0.1}
            disabled={disabled}
            value={value.start_sec ?? 0}
            onChange={(e) => onChange({ start_sec: Math.max(0, Number(e.target.value) || 0) })}
          />
        </label>
        <label className="field">
          结束时间（秒，留空到结尾）
          <input
            type="number"
            min={0}
            step={0.1}
            disabled={disabled}
            value={value.end_sec ?? ''}
            placeholder="全部"
            onChange={(e) => {
              const raw = e.target.value.trim()
              onChange({ end_sec: raw === '' ? null : Number(raw) })
            }}
          />
        </label>

        <label className="field">
          每视频最多分析帧数（0=不限）
          <input
            type="number"
            min={0}
            step={10}
            disabled={disabled}
            value={value.max_frames ?? 0}
            onChange={(e) => onChange({ max_frames: Math.max(0, Number(e.target.value) || 0) })}
          />
          <span className="muted small">防止超长视频占满磁盘/显存；超出部分截断</span>
        </label>

        <label className="field">
          浏览器代理视频
          <select
            disabled={disabled}
            value={proxyMode}
            onChange={(e) =>
              onChange({ proxy_mode: e.target.value as VideoImportOptions['proxy_mode'] })
            }
          >
            <option value="auto">自动（非浏览器编码/超大视频生成）</option>
            <option value="always">总是生成 H.264 代理</option>
            <option value="never">不生成（直接播放源视频）</option>
          </select>
          <span className="muted small">代理仅用于网页播放，不改动源视频和分析帧</span>
        </label>

        <label className="field">
          代理长边（px）
          <input
            type="number"
            min={0}
            step={64}
            disabled={disabled || proxyMode === 'never'}
            value={proxySide}
            onChange={(e) => onChange({ proxy_max_side: Math.max(0, Number(e.target.value) || 0) })}
          />
        </label>

        {showRecursive && (
          <label className="check video-options-recursive">
            <input
              type="checkbox"
              disabled={disabled}
              checked={value.recursive ?? true}
              onChange={(e) => onChange({ recursive: e.target.checked })}
            />
            递归扫描子目录
          </label>
        )}
      </div>
      <p className="muted small video-options-note">
        以上参数在导入时确定该视频的规范分析帧网格（帧率、时间范围、分辨率、最大帧数）；
        自动跟踪和交互新增都会写入同一套帧索引，之后可在项目设置里调整默认值。
      </p>
    </div>
  )
}
