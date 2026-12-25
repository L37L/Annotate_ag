import { useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent } from 'react'

import type { VideoRow, VideoTrack } from '../api/types'

export interface VideoTimelineProps {
  video: VideoRow
  frameIndex: number
  tracks: VideoTrack[]
  selectedTrackId: number | null
  onSeek: (frameIndex: number) => void
  onSelectTrack: (trackId: number) => void
}

const RULER_STOPS = [0, 0.25, 0.5, 0.75, 1]

/**
 * 视频时间轴：刻度 + 按轨道起止帧画出的跨度条 + 播放头。
 * 点击刻度、空白轨道区或轨道条都按点击的 x 位置精确 seek（点轨道条同时选中该轨道）；
 * 点击左侧轨道标签跳到该轨道首帧。
 */
export default function VideoTimeline({
  video,
  frameIndex,
  tracks,
  selectedTrackId,
  onSeek,
  onSelectTrack,
}: VideoTimelineProps) {
  const total = Math.max(1, Number(video.analysis_frame_count || 1))
  const fps = Number(video.analysis_fps || video.fps || 25) || 25
  const start = Number(video.start_sec || 0)
  const sourceDuration = Number(video.duration || 0)
  const gridEnd = start + total / fps
  const gridEndRounded = Number.isFinite(gridEnd) ? gridEnd : start
  const coverageTruncated =
    sourceDuration > 0 && sourceDuration - gridEndRounded > Math.max(0.5, 0.5 / fps)
  const coveragePct =
    sourceDuration > 0 ? Math.min(100, Math.max(0, (gridEndRounded / sourceDuration) * 100)) : 100
  const clampPct = (v: number) => Math.max(0, Math.min(100, v))
  const pct = (fi: number) => `${clampPct((fi / total) * 100)}%`

  const seekFromEvent = (e: ReactMouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    onSeek(Math.max(0, Math.min(total - 1, Math.floor(ratio * total))))
  }

  const visibleTracks = useMemo(
    () => [...tracks].sort((a, b) => a.start_frame - b.start_frame || a.id - b.id),
    [tracks],
  )

  // 轨道多到出现纵向滚动条时，.video-timeline-lanes 的可视内容会比刻度尺
  // 少一个滚动条宽度（窄窗口/非全屏时占比更大，点击定位和播放头都会错位）。
  // 量出滚动条占宽并给刻度尺行加同样的右内边距，保证两者 x 轴完全一致。
  const lanesRef = useRef<HTMLDivElement | null>(null)
  const [scrollbarWidth, setScrollbarWidth] = useState(0)
  useEffect(() => {
    const el = lanesRef.current
    if (!el) return
    const measure = () => {
      const next = Math.max(0, el.offsetWidth - el.clientWidth)
      setScrollbarWidth((prev) => (prev === next ? prev : next))
    }
    measure()
    const ro =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(measure) : null
    ro?.observe(el)
    window.addEventListener('resize', measure)
    return () => {
      ro?.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [visibleTracks.length])

  return (
    <div className="video-timeline">
      <div
        className="video-timeline-ruler-row"
        style={scrollbarWidth > 0 ? { paddingRight: scrollbarWidth } : undefined}
      >
        <span className="video-timeline-label muted small">时间轴</span>
        <div className="video-timeline-ruler" onMouseDown={seekFromEvent}>
          {RULER_STOPS.map((r) => {
            const fi = Math.min(total - 1, Math.round(r * (total - 1)))
            const ts = start + fi / fps
            return (
              <span
                key={r}
                className="video-timeline-tick"
                style={{ left: `${r * 100}%` }}
              >
                <span className="tick-mark" />
                <span className="tick-text">
                  {fi} · {ts.toFixed(1)}s
                </span>
              </span>
            )
          })}
          <div className="video-playhead" style={{ left: pct(frameIndex) }} />
        </div>
      </div>
      <div className={`video-timeline-coverage small${coverageTruncated ? ' warn' : ' muted'}`}>
        分析网格 {total} 帧 @ {fps.toFixed(2)} fps · 覆盖 {start.toFixed(1)}–{gridEndRounded.toFixed(1)}s
        {coverageTruncated
          ? `（源视频 ${sourceDuration.toFixed(1)}s，仅覆盖前 ${coveragePct.toFixed(0)}%；可降低分析帧率或提高 max_frames 后重新导入）`
          : ''}
      </div>

      {visibleTracks.length === 0 ? (
        <div className="video-timeline-empty muted small">
          还没有轨道。请在右侧 Agent 对话中创建视频跟踪任务，或用交互新增在任意帧拉框/点选。
        </div>
      ) : (
        <div className="video-timeline-lanes" ref={lanesRef}>
          {visibleTracks.map((t) => {
            const selected = t.id === selectedTrackId
            const startFrame = Math.max(0, Math.min(total - 1, Number(t.start_frame) || 0))
            const endFrame = Math.max(
              startFrame,
              Math.min(total - 1, Number(t.end_frame) || startFrame),
            )
            const left = clampPct((startFrame / total) * 100)
            const rawWidth = ((endFrame - startFrame + 1) / total) * 100
            const width =
              left >= 100 ? 0 : Math.max(0.4, Math.min(100 - left, rawWidth))
            return (
              <div key={t.id} className={`video-timeline-row${selected ? ' selected' : ''}`}>
                <button
                  type="button"
                  className="video-timeline-track-label tiny"
                  title={`${t.class_name || t.class_id} #${t.id}`}
                  onClick={() => {
                    onSelectTrack(t.id)
                    onSeek(startFrame)
                  }}
                >
                  <span
                    className="dot"
                    style={{ background: t.class_color || '#22d3ee' }}
                  />
                  #{t.id}
                </button>
                <div className="video-timeline-lane" onMouseDown={seekFromEvent}>
                  <div
                    className={`video-timeline-bar${selected ? ' selected' : ''}`}
                    style={{
                      left: `${left}%`,
                      width: `${width}%`,
                      background: `${t.class_color || '#22d3ee'}55`,
                      borderColor: t.class_color || '#22d3ee',
                    }}
                    title={`${t.class_name || ''} #${t.id} · 帧 ${t.start_frame}–${t.end_frame} (${t.frame_count} 帧)`}
                    onMouseDown={() => {
                      // 只选中轨道，不截断冒泡：由父级 lane 的 seekFromEvent
                      // 按点击位置精确定位（此前直接跳到轨道首帧，长轨道像 #7
                      // 覆盖整条时间轴时点哪里都回到 0 帧，表现为定位不准）。
                      onSelectTrack(t.id)
                    }}
                  />
                  <div className="video-playhead" style={{ left: pct(frameIndex) }} />
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
