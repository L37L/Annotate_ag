import { useEffect, useMemo, useState } from 'react'

import { api } from '../api/client'
import type { VideoImportOptions, VideoPlanPreview } from '../api/types'
import { formatBytes } from '../utils/format'

const FPS_CHOICES = [2, 5, 10, 15, 30]
const MAX_SIDE_CHOICES = [0, 640, 960, 1280, 1920]

export interface VideoOptionsFieldsProps {
  value: Partial<VideoImportOptions>
  onChange: (patch: Partial<VideoImportOptions>) => void
  showRecursive?: boolean
  disabled?: boolean
  /** 已选视频文件路径：提供后调用后端 /api/video-plan-preview 显示预计帧数/覆盖范围/磁盘占用/警告 */
  videoPath?: string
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
  videoPath,
}: VideoOptionsFieldsProps) {
  const fps = value.analysis_fps ?? 'source'
  const maxSide = value.max_side ?? 1280
  const proxyMode = value.proxy_mode ?? 'auto'
  const proxySide = value.proxy_max_side ?? 1280
  const startSec = value.start_sec ?? 0
  const endSec = value.end_sec ?? null
  const maxFrames = value.max_frames ?? 0
  const recursive = value.recursive ?? true
  const fpsIsPreset = fps === 'source' || FPS_CHOICES.includes(Number(fps))
  const sideIsPreset = MAX_SIDE_CHOICES.includes(Number(maxSide))

  const [preview, setPreview] = useState<VideoPlanPreview | null>(null)
  const [previewError, setPreviewError] = useState('')
  const [previewLoading, setPreviewLoading] = useState(false)

  const previewPayload = useMemo(
    () => ({
      analysis_fps: fps,
      max_side: maxSide,
      start_sec: startSec,
      end_sec: endSec,
      max_frames: maxFrames,
      proxy_mode: proxyMode,
      proxy_max_side: proxySide,
      recursive,
    }),
    [fps, maxSide, startSec, endSec, maxFrames, proxyMode, proxySide, recursive],
  )

  useEffect(() => {
    if (!videoPath) {
      setPreview(null)
      setPreviewError('')
      setPreviewLoading(false)
      return
    }
    let cancelled = false
    setPreviewLoading(true)
    const timer = window.setTimeout(() => {
      void api
        .previewVideoPlan({ path: videoPath, options: previewPayload })
        .then((res) => {
          if (cancelled) return
          setPreview(res)
          setPreviewError('')
        })
        .catch((err) => {
          if (cancelled) return
          setPreview(null)
          setPreviewError(err instanceof Error ? err.message : '无法预览分析帧网格')
        })
        .finally(() => {
          if (!cancelled) setPreviewLoading(false)
        })
    }, 250)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [videoPath, previewPayload])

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
          <span className="muted small">
            防止超长视频占满磁盘/显存；原始帧率超限时自动降低帧率覆盖完整时间段，
            显式帧率超限时截断到实际覆盖范围
          </span>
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
      {videoPath && (
        <div className={`video-options-preview${preview?.exceeds_limit ? ' danger' : ''}`}>
          {previewLoading && !preview ? (
            <span className="muted small">正在计算分析帧网格…</span>
          ) : previewError ? (
            <span className="warn small">分析网格预览失败：{previewError}</span>
          ) : preview ? (
            <>
              <div className="small video-options-preview-line">
                预计 <strong>{preview.plan.analysis_frame_count}</strong> 帧 @{' '}
                {preview.plan.analysis_fps.toFixed(2)} fps ·{' '}
                {preview.plan.analysis_width}×{preview.plan.analysis_height} · 覆盖{' '}
                {preview.plan.start_sec.toFixed(1)}–
                {Number(preview.plan.end_sec ?? preview.probe.duration).toFixed(1)}s
                （源视频 {preview.probe.duration.toFixed(1)}s ·{' '}
                {preview.probe.fps.toFixed(2)} fps · {formatBytes(preview.probe.size_bytes)}）
                · 分析帧缓存约 {formatBytes(preview.estimated_disk_bytes)}
              </div>
              {preview.plan.fps_adjusted && (
                <div className="warn small">
                  原始帧率 {preview.plan.requested_analysis_fps.toFixed(2)} fps 预计{' '}
                  {preview.plan.requested_frame_count} 帧，超过 max_frames 上限，已自动降为{' '}
                  {preview.plan.analysis_fps.toFixed(2)} fps 以覆盖完整时间段。
                </div>
              )}
              {preview.warnings.map((w, i) => (
                <div
                  key={i}
                  className={`small${preview.exceeds_limit ? ' warn' : ' muted'}`}
                >
                  {w}
                </div>
              ))}
            </>
          ) : null}
        </div>
      )}
      <p className="muted small video-options-note">
        以上参数在导入时确定该视频的规范分析帧网格（帧率、时间范围、分辨率、最大帧数）；
        自动跟踪和交互新增都会写入同一套帧索引，之后可在项目设置里调整默认值。
      </p>
    </div>
  )
}
