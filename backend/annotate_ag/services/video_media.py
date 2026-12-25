"""视频元数据探测、代理生成、缩略图与分析帧缓存。

视频标注仍然以原生视频轨道为中心；这里只负责把源视频解码成 SAM3 视频会话
需要的规范帧序列（JPEG 文件夹 / 元数据 manifest），以及给浏览器提供可播放的
H.264 代理。所有产物都是派生缓存，不修改用户源视频。
"""

from __future__ import annotations

import bisect
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from ..config import Config, get_config
from . import storage

logger = logging.getLogger(__name__)

# 分析帧缓存生成锁：同一条视频/网格只允许一个 ffmpeg 生成流程，避免复核页
# 多个缩略图请求同时触发整段重解码/互删缓存目录。
_ANALYSIS_LOCKS_GUARD = threading.Lock()
_ANALYSIS_LOCKS: dict[str, threading.Lock] = {}


def _analysis_cache_lock(cache_dir: Path) -> threading.Lock:
    key = str(cache_dir)
    with _ANALYSIS_LOCKS_GUARD:
        lock = _ANALYSIS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _ANALYSIS_LOCKS[key] = lock
        return lock


def _analysis_manifest_if_ready(cache_dir: Path, manifest_path: Path) -> dict[str, Any] | None:
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        declared = int(manifest.get("frame_count") or 0)
        frames = list(cache_dir.glob("*.jpg"))
        if declared > 0 and len(frames) == declared:
            return manifest
    except Exception:  # noqa: BLE001
        pass
    return None


class VideoMediaError(RuntimeError):
    """视频探测/解码/代理生成失败。"""


# --------------------------------------------------------------------------- #
# 探测
# --------------------------------------------------------------------------- #

def _frac_to_float(value: Any) -> float:
    if not value:
        return 0.0
    text = str(value)
    if "/" in text:
        a, b = text.split("/", 1)
        try:
            den = float(b)
            return float(a) / den if den else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _rotation_from_stream(stream: dict[str, Any]) -> int:
    tags = stream.get("tags") or {}
    for raw in (tags.get("rotate"), stream.get("rotate")):
        try:
            return int(round(float(raw))) % 360
        except (TypeError, ValueError):
            pass
    for item in stream.get("side_data_list") or []:
        raw = item.get("rotation") if isinstance(item, dict) else None
        if raw is not None:
            try:
                return int(round(float(raw))) % 360
            except (TypeError, ValueError):
                pass
    return 0


def _probe_ffprobe(path: Path) -> dict[str, Any] | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    cmd = [
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return None
    streams = [s for s in data.get("streams") or [] if s.get("codec_type") == "video"]
    if not streams:
        return None
    stream = streams[0]
    fmt = data.get("format") or {}
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    rotation = _rotation_from_stream(stream)
    if rotation in (90, 270) and width and height:
        width, height = height, width
    fps = _frac_to_float(stream.get("avg_frame_rate")) or _frac_to_float(stream.get("r_frame_rate"))
    if fps <= 0:
        fps = 25.0
    duration = 0.0
    for raw in (fmt.get("duration"), stream.get("duration")):
        try:
            duration = float(raw)
            if duration > 0:
                break
        except (TypeError, ValueError):
            continue
    frame_count = 0
    try:
        frame_count = int(stream.get("nb_frames") or 0)
    except (TypeError, ValueError):
        frame_count = 0
    if frame_count <= 0 and duration > 0:
        frame_count = int(round(duration * fps))
    return {
        "width": width,
        "height": height,
        "fps": round(float(fps), 6),
        "duration": round(float(duration), 6),
        "frame_count": frame_count,
        "rotation": rotation,
        "codec": str(stream.get("codec_name") or ""),
        "container": str(fmt.get("format_name") or path.suffix.lstrip(".")),
    }


def _probe_cv2(path: Path) -> dict[str, Any] | None:
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frames / fps if frames > 0 and fps > 0 else 0.0
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        return None
    return {
        "width": width, "height": height, "fps": round(fps, 6),
        "duration": round(duration, 6), "frame_count": frames,
        "rotation": 0, "codec": "", "container": path.suffix.lstrip("."),
    }


def probe_video(path: str | Path) -> dict[str, Any] | None:
    """读取视频宽高/fps/时长/帧数/旋转/编码。失败返回 None。"""
    p = Path(path)
    try:
        meta = _probe_ffprobe(p)
    except Exception as exc:  # noqa: BLE001
        logger.debug("ffprobe 异常 %s: %s", p, exc)
        meta = None
    if meta is None:
        meta = _probe_cv2(p)
    if meta is None:
        return None
    if meta["duration"] <= 0 and meta["frame_count"] > 0 and meta["fps"] > 0:
        meta["duration"] = round(meta["frame_count"] / meta["fps"], 6)
    return meta


# --------------------------------------------------------------------------- #
# 导入参数与分析帧网格
# --------------------------------------------------------------------------- #

def normalize_video_options(raw: dict[str, Any] | None) -> dict[str, Any]:
    """校验并归一化导入参数（同时接受 snake_case 字段）。"""
    raw = dict(raw or {})
    afps = raw.get("analysis_fps", "source")
    if afps in (None, "", "source", "original", 0, "0"):
        analysis_fps: Any = "source"
    else:
        try:
            analysis_fps = float(afps)
        except (TypeError, ValueError) as exc:
            raise VideoMediaError("analysis_fps 必须是 source 或正数") from exc
        if not (0.1 <= analysis_fps <= 240):
            raise VideoMediaError("analysis_fps 需在 0.1~240 之间")

    try:
        max_side = int(raw.get("max_side", 1280) or 0)
    except (TypeError, ValueError) as exc:
        raise VideoMediaError("max_side 必须是整数") from exc
    if max_side < 0 or max_side > 16384:
        raise VideoMediaError("max_side 需在 0~16384 之间（0 表示原始尺寸）")

    try:
        start_sec = max(0.0, float(raw.get("start_sec", 0.0) or 0.0))
    except (TypeError, ValueError) as exc:
        raise VideoMediaError("start_sec 必须是数字") from exc
    end_raw = raw.get("end_sec")
    if end_raw in (None, "", 0, "0"):
        end_sec = None
    else:
        try:
            end_sec = float(end_raw)
        except (TypeError, ValueError) as exc:
            raise VideoMediaError("end_sec 必须是数字或留空") from exc
        if end_sec <= 0 or end_sec <= start_sec:
            raise VideoMediaError("end_sec 必须大于 start_sec")

    try:
        max_frames = max(0, int(raw.get("max_frames", 0) or 0))
    except (TypeError, ValueError) as exc:
        raise VideoMediaError("max_frames 必须是整数") from exc

    proxy_mode = raw.get("proxy_mode")
    if proxy_mode not in (None, "auto", "always", "never"):
        raise VideoMediaError("proxy_mode 只能是 auto/always/never")
    if proxy_mode is None:
        create = raw.get("create_proxy", True)
        if create is True:
            proxy_mode = "auto"
        elif create is False:
            proxy_mode = "never"
        else:
            proxy_mode = "auto"

    try:
        proxy_max_side = int(raw.get("proxy_max_side", 1280) or 0)
    except (TypeError, ValueError) as exc:
        raise VideoMediaError("proxy_max_side 必须是整数") from exc
    if proxy_max_side < 0 or proxy_max_side > 16384:
        raise VideoMediaError("proxy_max_side 需在 0~16384 之间")

    recursive = bool(raw.get("recursive", True))
    return {
        "analysis_fps": analysis_fps,
        "max_side": max_side,
        "start_sec": round(start_sec, 3),
        "end_sec": round(end_sec, 3) if end_sec is not None else None,
        "max_frames": max_frames,
        "proxy_mode": proxy_mode,
        "proxy_max_side": proxy_max_side,
        "recursive": recursive,
    }


def _scale_dims(width: int, height: int, max_side: int) -> tuple[int, int]:
    if not width or not height:
        return 0, 0
    if max_side <= 0 or max(width, height) <= max_side:
        return int(width), int(height)
    scale = max_side / float(max(width, height))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def max_analysis_frames(cfg: Config | None = None) -> int:
    """worker 允许的单视频分析帧数上限；0 表示不限制。"""
    cfg = cfg or get_config()
    try:
        value = int(cfg.get("worker.video.max_analysis_frames", 6000) or 0)
    except (TypeError, ValueError):
        value = 6000
    return max(0, value)


def _planned_frame_count(span: float, fps: float) -> int:
    """估算 ffmpeg fps 滤镜在 span 秒内输出的帧数。

    ffmpeg 的 fps 滤镜按输出时间点四舍五入到最近帧（实测 4s@1.3fps 输出 5 帧、
    4s@15fps 输出 60 帧），非整数帧率下用 floor 会少算一帧，导致计划帧数/结束
    时间与实际解码不一致。
    """
    return max(1, int(math.floor(span * fps + 0.5)))


def compute_analysis_plan(video: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    """根据视频元数据和导入参数计算规范分析帧网格。

    当 ``max_frames`` 触发截断时保证网格元数据与实际解码帧一致：
    - ``analysis_fps='source'``：自动降低分析帧率以完整覆盖请求的时间段；
    - 显式帧率：保持帧率，把实际 ``end_sec`` 收缩到 ``start + count / fps``。
    """
    opts = normalize_video_options(options)
    duration = float(video.get("duration") or 0.0)
    source_fps = float(video.get("fps") or 0.0) or 25.0
    if duration <= 0:
        frame_count = int(video.get("frame_count") or 0)
        duration = frame_count / source_fps if frame_count else 0.0
    start = float(opts["start_sec"] or 0.0)
    requested_end = opts["end_sec"]
    end = requested_end if requested_end is not None else (duration if duration > 0 else None)
    if duration > 0 and start >= duration:
        raise VideoMediaError(f"start_sec={start} 超过视频时长 {duration:.2f}s")
    if end is not None and end > duration and duration > 0:
        end = duration
    if end is not None and end <= start:
        raise VideoMediaError("时间范围无效：end_sec 必须大于 start_sec")

    requested_fps = (
        source_fps if opts["analysis_fps"] == "source" else float(opts["analysis_fps"])
    )
    if requested_fps <= 0:
        requested_fps = source_fps
    fps = requested_fps
    span = (end - start) if end is not None else (duration if duration > 0 else 0.0)
    if span > 0:
        raw_count = _planned_frame_count(span, fps)
    else:
        raw_count = int(video.get("frame_count") or 0) or 1
    max_frames = int(opts["max_frames"])
    count = raw_count
    effective_end = end
    truncated = False
    fps_adjusted = False
    if max_frames > 0 and raw_count > max_frames:
        if opts["analysis_fps"] == "source" and span > 0:
            # “原始帧率”遇到帧数上限时优先保留完整时间段，自动按上限降低 fps。
            adjusted = max_frames / span
            # 向下截到 6 位小数，避免四舍五入后比 max_frames 多出帧。
            fps = math.floor(adjusted * 1_000_000) / 1_000_000
            if fps <= 0:
                fps = adjusted
            count = min(max_frames, _planned_frame_count(span, fps))
            fps_adjusted = True
            effective_end = end
        else:
            count = max_frames
            truncated = True
            effective_end = start + (count / fps if fps > 0 else 0.0)
            if duration > 0:
                effective_end = min(effective_end, duration)
    width, height = _scale_dims(
        int(video.get("width") or 0), int(video.get("height") or 0), int(opts["max_side"]),
    )
    return {
        "analysis_fps": round(fps, 6),
        "analysis_width": width,
        "analysis_height": height,
        "analysis_frame_count": count,
        "start_sec": round(start, 3),
        "end_sec": round(effective_end, 3) if effective_end is not None else None,
        "max_frames": max_frames,
        "requested_analysis_fps": round(requested_fps, 6),
        "requested_end_sec": round(requested_end, 3) if requested_end is not None else None,
        "requested_frame_count": raw_count,
        "coverage_sec": round(count / fps, 3) if fps > 0 else 0.0,
        "truncated": truncated,
        "fps_adjusted": fps_adjusted,
        "options": opts,
    }


def frame_timestamp(video: dict[str, Any], frame_index: int) -> float:
    fps = float(video.get("analysis_fps") or video.get("fps") or 25.0)
    start = float(video.get("start_sec") or 0.0)
    return start + float(frame_index) / fps


def orig_frame_index(video: dict[str, Any], frame_index: int) -> int:
    ts = frame_timestamp(video, frame_index)
    fps = float(video.get("fps") or 0.0)
    return int(round(ts * fps)) if fps > 0 else int(frame_index)


# --------------------------------------------------------------------------- #
# 播放时序：分析帧号 <-> 实际播放文件时间
# --------------------------------------------------------------------------- #

_PLAYBACK_TIMING_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_PLAYBACK_TIMING_LOCK = threading.Lock()
_PLAYBACK_TIMING_CACHE_LIMIT = 32


def _probe_playback_meta(path: Path) -> dict[str, Any] | None:
    """读取实际播放文件（代理或源视频）的帧率/帧数/起始时间。"""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate,nb_frames,start_time,duration",
        "-of", "json", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return None
    streams = [s for s in data.get("streams") or [] if isinstance(s, dict)]
    if not streams:
        return None
    stream = streams[0]
    r_fps = _frac_to_float(stream.get("r_frame_rate"))
    avg_fps = _frac_to_float(stream.get("avg_frame_rate"))
    fps = avg_fps or r_fps
    if fps <= 0:
        return None
    try:
        nb_frames = int(stream.get("nb_frames") or 0)
    except (TypeError, ValueError):
        nb_frames = 0
    try:
        duration = float(stream.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if nb_frames <= 0 and duration > 0:
        nb_frames = int(round(duration * fps))
    try:
        start_time = float(stream.get("start_time") or 0.0)
    except (TypeError, ValueError):
        start_time = 0.0
    return {
        "r_fps": r_fps or fps,
        "avg_fps": avg_fps or fps,
        "fps": fps,
        "frame_count": nb_frames,
        "duration": duration,
        "start_time": start_time,
    }


def _probe_frame_pts(path: Path) -> list[float]:
    """读取源视频每帧实际 PTS（按呈现时间升序），用于处理 VFR/不规则时间戳。"""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return []
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    pts: list[float] = []
    for line in (proc.stdout or "").splitlines():
        token = line.strip().split(",", 1)[0].strip()
        if not token or token.upper() == "N/A":
            continue
        try:
            pts.append(float(token))
        except ValueError:
            continue
    # -show_frames 通常按解码顺序输出；浏览器按 PTS 呈现，这里按呈现时间排序。
    pts.sort()
    return pts


def playback_frame_timing(video: dict[str, Any]) -> dict[str, Any]:
    """计算分析帧号到实际播放文件时间（浏览器 mediaTime/currentTime）的映射。

    标注帧网格的 ``analysis_fps`` 由源视频 avg_frame_rate 推导，可能与实际
    播放流（尤其是 ffmpeg 重编码的 CFR 代理）的帧率/时间戳略有差异。直接用
    ``frame_index / analysis_fps`` 做 seek 会让时间落在上一帧区间，造成画面
    比标注慢一帧。这里基于实际播放文件的帧率/帧 PTS 计算：
      - ``start_times[i]``：分析帧 i 对应播放帧的起始 PTS，用于 mediaTime -> 帧号；
      - ``seek_times[i]``：该播放帧中心时间，用于 seek，保证落在同一帧区间内。
    """
    proxy = Path(str(video.get("proxy_path") or ""))
    src = Path(str(video.get("abs_path") or ""))
    if video.get("proxy_state") == "ready" and proxy.is_file():
        path, source = proxy, "proxy"
    elif browser_playable(video) and src.is_file():
        path, source = src, "source"
    else:
        raise VideoMediaError("当前视频没有可用的播放源")
    try:
        st = path.stat()
    except OSError as exc:
        raise VideoMediaError(f"播放文件不可读：{exc}") from exc

    afps = float(video.get("analysis_fps") or video.get("fps") or 25.0) or 25.0
    start_sec = float(video.get("start_sec") or 0.0)
    n = int(video.get("analysis_frame_count") or 0)
    if n <= 0:
        n = max(1, int(video.get("frame_count") or 0) or 1)
    cache_key = (
        str(path), st.st_size, st.st_mtime_ns, source,
        round(afps, 6), round(start_sec, 6), n,
    )
    with _PLAYBACK_TIMING_LOCK:
        cached = _PLAYBACK_TIMING_CACHE.get(cache_key)
        if cached is not None:
            return cached

    meta = _probe_playback_meta(path)
    if meta is None:
        raise VideoMediaError("无法读取播放视频的帧率/时序信息")
    r_fps = float(meta["r_fps"])
    avg_fps = float(meta["avg_fps"])
    # 代理生成时固定为 CFR；源视频只有 avg≈r 时才按 CFR 处理，否则读取真实 PTS。
    is_cfr = source == "proxy" or abs(avg_fps - r_fps) < 1e-4
    starts: list[float] = []
    seeks: list[float] = []
    fps = r_fps if source == "proxy" else avg_fps

    if is_cfr:
        fps = fps if fps > 0 else 25.0
        count = int(meta["frame_count"] or 0)
        if count <= 0:
            span = max(float(meta["duration"] or 0.0), start_sec + n / afps)
            count = max(1, int(math.ceil(span * fps)))
        for i in range(n):
            ts = start_sec + i / afps
            p = int(round(ts * fps))
            p = max(0, min(count - 1, p))
            frame_start = p / fps
            starts.append(round(frame_start, 6))
            seeks.append(round(frame_start + 0.5 / fps, 6))
        frame_count = count
    else:
        pts = _probe_frame_pts(path)
        if pts:
            total = len(pts)
            fps = avg_fps if avg_fps > 0 else fps
            for i in range(n):
                ts = start_sec + i / afps
                pos = bisect.bisect_left(pts, ts)
                if pos <= 0:
                    p = 0
                elif pos >= total:
                    p = total - 1
                else:
                    p = pos if abs(pts[pos] - ts) < abs(pts[pos - 1] - ts) else pos - 1
                frame_start = pts[p]
                if p + 1 < total:
                    dur = pts[p + 1] - pts[p]
                elif p > 0:
                    dur = pts[p] - pts[p - 1]
                else:
                    dur = 1.0 / fps if fps > 0 else 1.0 / 25.0
                if dur <= 0:
                    dur = 1.0 / fps if fps > 0 else 1.0 / 25.0
                starts.append(round(frame_start, 6))
                seeks.append(round(frame_start + 0.5 * dur, 6))
            frame_count = total
        else:
            # 探测 PTS 失败时退回源视频平均帧率估时。
            fps = avg_fps if avg_fps > 0 else 25.0
            count = int(meta["frame_count"] or 0) or max(1, int(math.ceil((start_sec + n / afps) * fps)))
            for i in range(n):
                p = max(0, min(count - 1, int(round((start_sec + i / afps) * fps))))
                frame_start = p / fps
                starts.append(round(frame_start, 6))
                seeks.append(round(frame_start + 0.5 / fps, 6))
            frame_count = count

    result = {
        "source": source,
        "fps": round(fps, 6),
        "frame_count": int(frame_count),
        "analysis_frame_count": int(n),
        "start_times": starts,
        "seek_times": seeks,
    }
    with _PLAYBACK_TIMING_LOCK:
        _PLAYBACK_TIMING_CACHE[cache_key] = result
        while len(_PLAYBACK_TIMING_CACHE) > _PLAYBACK_TIMING_CACHE_LIMIT:
            first = next(iter(_PLAYBACK_TIMING_CACHE))
            if first == cache_key:
                break
            _PLAYBACK_TIMING_CACHE.pop(first, None)
    return result


def browser_playable(video: dict[str, Any]) -> bool:
    """常见桌面浏览器可直接播放的编码组合。"""
    codec = str(video.get("codec") or "").lower()
    container = str(video.get("container") or "").lower()
    in_mp4 = "mp4" in container or "mov" in container
    in_webm = "webm" in container or "matroska" in container
    if codec == "h264" and in_mp4:
        return True
    if codec in ("vp8", "vp9", "av1") and in_webm:
        return True
    if codec == "av1" and in_mp4:
        return True
    return False


PROXY_RECOMMEND_DURATION_SEC = 300.0
PROXY_RECOMMEND_SIZE_BYTES = 256 * 1024 * 1024
# 分析帧 JPEG (q=2) 体积粗估：约 0.22 字节/像素，仅用于导入时提示磁盘占用。
ANALYSIS_FRAME_BYTES_PER_PIXEL = 0.22


def proxy_recommended(
    video: dict[str, Any],
    *,
    duration_threshold: float = PROXY_RECOMMEND_DURATION_SEC,
    size_threshold: int = PROXY_RECOMMEND_SIZE_BYTES,
) -> bool:
    """是否需要/建议生成浏览器代理：不可直接播放、长视频或大文件。"""
    if not browser_playable(video):
        return True
    try:
        duration = float(video.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    try:
        size = int(video.get("size_bytes") or 0)
    except (TypeError, ValueError):
        size = 0
    return duration >= float(duration_threshold) or size >= int(size_threshold)


def proxy_recommend_reason(video: dict[str, Any]) -> str:
    """给前端展示的代理建议原因（不需要代理时为空串）。"""
    reasons: list[str] = []
    if not browser_playable(video):
        reasons.append("浏览器无法直接解码")
    try:
        duration = float(video.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    try:
        size = int(video.get("size_bytes") or 0)
    except (TypeError, ValueError):
        size = 0
    if duration >= PROXY_RECOMMEND_DURATION_SEC:
        reasons.append(f"时长较长（{duration:.0f}s）")
    if size >= PROXY_RECOMMEND_SIZE_BYTES:
        reasons.append(f"文件较大（{size / (1024 * 1024):.0f}MB）")
    return "；".join(reasons)


def decorate_playback(row: dict[str, Any]) -> dict[str, Any]:
    """统一补上浏览器可播性、当前可用源和流缓存版本（详情/项目摘要共用）。"""
    playable = browser_playable(row)
    proxy_ready = (
        row.get("proxy_state") == "ready"
        and bool(row.get("proxy_path"))
        and Path(str(row.get("proxy_path"))).is_file()
    )
    if proxy_ready:
        source = "proxy"
    elif playable:
        source = "source"
    else:
        source = ""
    row["browser_playable"] = playable
    row["playable_source"] = source
    row["proxy_recommended"] = proxy_recommended(row)
    row["proxy_recommend_reason"] = proxy_recommend_reason(row)
    row["stream_version"] = (
        f"{source or 'pending'}-{row.get('proxy_state') or 'none'}-"
        f"{row.get('updated_at') or 0}"
    )
    return row


# --------------------------------------------------------------------------- #
# 缩略图
# --------------------------------------------------------------------------- #

def ensure_thumbnail(video_id: int, abs_path: str | Path, *,
                     timestamp: float = 0.0, force: bool = False,
                     cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    dst = storage.video_thumb_path(video_id, cfg)
    if dst.exists() and dst.stat().st_size > 0 and not force:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}.jpg")
    ok = False
    try:
        import cv2
        cap = cv2.VideoCapture(str(abs_path))
        try:
            if cap.isOpened():
                if timestamp > 0:
                    cap.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
                ok, frame = cap.read()
                if ok and frame is not None:
                    if frame.shape[0] > 720 or frame.shape[1] > 1280:
                        scale = min(720 / frame.shape[0], 1280 / frame.shape[1])
                        frame = cv2.resize(
                            frame, (max(1, int(frame.shape[1] * scale)),
                                    max(1, int(frame.shape[0] * scale))),
                        )
                    cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        finally:
            cap.release()
    except Exception as exc:  # noqa: BLE001
        logger.debug("cv2 提取视频缩略图失败 %s: %s", abs_path, exc)
    if not tmp.exists() or tmp.stat().st_size == 0:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            try:
                subprocess.run(
                    [ffmpeg, "-y", "-ss", str(timestamp), "-i", str(abs_path),
                     "-frames:v", "1", "-q:v", "3", "-vf",
                     "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease",
                     str(tmp)],
                    capture_output=True, timeout=60,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
    if not tmp.exists() or tmp.stat().st_size == 0:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return dst  # 调用方展示空缩略图即可
    # 转成 WebP（若 OpenCV 支持，否则保留 JPEG 到 .webp 路径也可显示）
    try:
        from PIL import Image

        with Image.open(tmp) as im:
            im.convert("RGB").save(dst, format="WEBP", quality=82)
        tmp.unlink(missing_ok=True)
    except Exception:
        try:
            os.replace(tmp, dst)
        except OSError:
            pass
    return dst


# --------------------------------------------------------------------------- #
# 浏览器代理
# --------------------------------------------------------------------------- #

_PROXY_ACTIVE: set[int] = set()
_PROXY_LOCK = threading.Lock()


def generate_proxy(video_id: int, abs_path: str | Path, *,
                   max_side: int = 1280,
                   cfg: Config | None = None) -> Path:
    """同步生成 H.264/yuv420p/faststart 代理；返回代理路径。"""
    cfg = cfg or get_config()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise VideoMediaError("系统未安装 ffmpeg，无法生成浏览器代理")
    dst = storage.video_proxy_path(video_id, cfg)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.mp4")
    cmd = [ffmpeg, "-y", "-i", str(abs_path)]
    if max_side and max_side > 0:
        # libx264 + yuv420p 要求宽高为偶数；先等比限制长边，再向下取偶数
        vf = (
            f"scale='min({max_side},iw)':'min({max_side},ih)'"
            ":force_original_aspect_ratio=decrease,"
            "scale=trunc(iw/2)*2:trunc(ih/2)*2"
        )
        cmd += ["-vf", vf]
    # 预览代理控制码率/体积并每 2 秒一个关键帧（-g 60）：体积更小，拖动/起播
    # 不必等长 GOP 解码，远程或弱网播放也更不易卡顿。
    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-g", "60",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "128k", str(tmp),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        tmp.unlink(missing_ok=True)
        raise VideoMediaError(f"生成代理超时/失败：{exc}") from exc
    if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        tail = (proc.stderr or "")[-500:]
        raise VideoMediaError(f"ffmpeg 生成代理失败：{tail}")
    os.replace(tmp, dst)
    return dst


def schedule_proxy(project_id: str, video_id: int, abs_path: str | Path,
                   *, max_side: int = 1280, cfg: Config | None = None) -> bool:
    """后台生成代理（同一视频串行；失败记录到 video.proxy_error）。

    返回是否真正启动了新的生成线程；同一视频已有在途任务时幂等返回 False。
    """
    from . import video_store

    vid = int(video_id)
    with _PROXY_LOCK:
        if vid in _PROXY_ACTIVE:
            return False
        _PROXY_ACTIVE.add(vid)

    # 先同步落 pending，避免前端轮询/流请求仍看到旧的 failed 状态。
    try:
        video_store.update_video(vid, proxy_state="pending", proxy_error="")
    except Exception:  # noqa: BLE001
        logger.debug("写入代理 pending 状态失败 video=%s", vid, exc_info=True)

    def run() -> None:
        try:
            path = generate_proxy(vid, abs_path, max_side=max_side, cfg=cfg)
            video_store.update_video(vid, proxy_path=str(path), proxy_state="ready", proxy_error="")
        except Exception as exc:  # noqa: BLE001
            logger.warning("视频 %s 代理生成失败: %s", vid, exc)
            try:
                video_store.update_video(vid, proxy_state="failed", proxy_error=str(exc)[:500])
            except Exception:  # noqa: BLE001
                pass
        finally:
            with _PROXY_LOCK:
                _PROXY_ACTIVE.discard(vid)

    threading.Thread(target=run, name=f"video-proxy-{vid}", daemon=True).start()
    return True


def proxy_active(video_id: int) -> bool:
    with _PROXY_LOCK:
        return int(video_id) in _PROXY_ACTIVE


def resume_pending_proxies(project_id: str | None = None) -> int:
    """进程重启后重新排队仍处于 pending 的代理（在途集合已丢失）。"""
    from .. import db

    sql = (
        "SELECT v.id, v.project_id, v.abs_path, p.settings_json "
        "FROM video v JOIN project p ON p.id = v.project_id "
        "WHERE v.proxy_state = 'pending'"
    )
    params: tuple[Any, ...] = ()
    if project_id:
        sql += " AND v.project_id = ?"
        params = (project_id,)
    rows = db.query_all(sql, params)
    count = 0
    for row in rows:
        vid = int(row["id"])
        if proxy_active(vid):
            continue
        try:
            settings = json.loads(row["settings_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            settings = {}
        opts = settings.get("video_defaults") or {}
        max_side = int(opts.get("proxy_max_side") or 1280)
        if schedule_proxy(
            str(row["project_id"]), vid, row["abs_path"], max_side=max_side,
        ):
            count += 1
    return count


def backfill_recommended_proxies(project_id: str | None = None) -> int:
    """API 启动时为已有长/大/不可直放视频补齐代理（仅 auto/always 策略）。

    旧版本 ``proxy_mode=auto`` 只给浏览器不可播的视频生成代理，已导入的长视频
    （如 >5 分钟、>256MB 的 H.264 源）会一直没有代理，播放非常卡顿。启动时
    扫描这些历史记录并按项目默认策略排队生成；``never`` 策略不处理，失败记录
    不自动重试（避免每次重启重复跑坏任务，前端可手动重新生成）。
    """
    from .. import db

    sql = (
        "SELECT v.*, p.settings_json "
        "FROM video v JOIN project p ON p.id = v.project_id "
        "WHERE COALESCE(v.proxy_state, '') != 'pending'"
    )
    params: tuple[Any, ...] = ()
    if project_id:
        sql += " AND v.project_id = ?"
        params = (project_id,)
    try:
        rows = db.query_all(sql, params)
    except Exception:  # noqa: BLE001 - 旧库/测试环境可能没有 video 表
        return 0
    count = 0
    for raw_row in rows:
        row = dict(raw_row)
        vid = int(row["id"])
        if proxy_active(vid):
            continue
        state = str(row.get("proxy_state") or "")
        proxy_path = str(row.get("proxy_path") or "")
        if state == "ready" and proxy_path and Path(proxy_path).is_file():
            continue
        if state == "failed":
            continue
        try:
            settings = json.loads(row.get("settings_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            settings = {}
        opts = settings.get("video_defaults") or {}
        proxy_mode = str(opts.get("proxy_mode") or "auto")
        if proxy_mode == "never":
            continue
        src = Path(str(row.get("abs_path") or ""))
        if not src.is_file():
            continue
        need = proxy_mode == "always" or (
            proxy_mode == "auto" and proxy_recommended(row)
        )
        if not need:
            continue
        try:
            max_side = int(opts.get("proxy_max_side") or 1280)
        except (TypeError, ValueError):
            max_side = 1280
        if schedule_proxy(
            str(row["project_id"]), vid, src, max_side=max_side,
        ):
            count += 1
    return count


# --------------------------------------------------------------------------- #
# 分析帧缓存
# --------------------------------------------------------------------------- #

def analysis_profile_key(video: dict[str, Any]) -> str:
    payload = {
        "path": str(video.get("abs_path") or ""),
        "size": int(video.get("size_bytes") or 0),
        "mtime": int(float(video.get("mtime") or 0) * 1000),
        "fps": float(video.get("analysis_fps") or 0),
        "w": int(video.get("analysis_width") or 0),
        "h": int(video.get("analysis_height") or 0),
        "start": float(video.get("start_sec") or 0),
        "end": video.get("end_sec"),
        "max_frames": int(video.get("analysis_frame_count") or 0),
    }
    return hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]


def ensure_analysis_frames(project_id: str, video: dict[str, Any], *,
                           cfg: Config | None = None,
                           force: bool = False) -> tuple[Path, dict[str, Any]]:
    """确保规范分析帧目录存在，返回 (帧目录, manifest)。"""
    cfg = cfg or get_config()
    vid = int(video["id"])
    key = analysis_profile_key(video)
    cache_dir = storage.video_analysis_dir(vid, key, cfg)
    manifest_path = cache_dir / "manifest.json"
    if not force:
        cached = _analysis_manifest_if_ready(cache_dir, manifest_path)
        if cached is not None:
            return cache_dir, cached
    with _analysis_cache_lock(cache_dir):
        if not force:
            cached = _analysis_manifest_if_ready(cache_dir, manifest_path)
            if cached is not None:
                return cache_dir, cached

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise VideoMediaError("系统未安装 ffmpeg，无法解码视频帧")
        src = Path(str(video["abs_path"]))
        if not src.exists():
            raise VideoMediaError(f"源视频不存在：{src}")
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

        fps = float(video.get("analysis_fps") or video.get("fps") or 25.0)
        start = float(video.get("start_sec") or 0.0)
        end = video.get("end_sec")
        width = int(video.get("analysis_width") or 0)
        height = int(video.get("analysis_height") or 0)
        max_frames = int(video.get("analysis_frame_count") or 0)

        cmd: list[str] = [ffmpeg, "-y", "-nostdin"]
        if start > 0:
            cmd += ["-ss", f"{start:.6f}"]
        cmd += ["-i", str(src)]
        if end is not None:
            span = max(0.001, float(end) - start)
            cmd += ["-t", f"{span:.6f}"]
        vf_parts = [f"fps={fps:.6f}"]
        if width > 0 and height > 0:
            # 源视频尺寸经过旋转校正；ffmpeg autorotate 后按目标尺寸等比缩放。
            vf_parts.append(
                f"scale={width}:{height}:force_original_aspect_ratio=decrease"
            )
        cmd += ["-vf", ",".join(vf_parts), "-q:v", "2", "-start_number", "0"]
        if max_frames > 0:
            cmd += ["-frames:v", str(max_frames)]
        cmd.append(str(cache_dir / "frame_%06d.jpg"))
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise VideoMediaError(f"视频解码失败/超时：{exc}") from exc
        if proc.returncode != 0:
            tail = (proc.stderr or "")[-800:]
            raise VideoMediaError(f"ffmpeg 解码失败：{tail}")

        files = sorted(cache_dir.glob("frame_*.jpg"))
        if not files:
            raise VideoMediaError("视频解码后没有得到任何帧（检查时间范围/编码）")
        if max_frames > 0:
            files = files[:max_frames]
            for extra in sorted(cache_dir.glob("frame_*.jpg"))[max_frames:]:
                extra.unlink(missing_ok=True)
        try:
            from PIL import Image

            with Image.open(files[0]) as im:
                actual_w, actual_h = im.size
        except Exception:
            actual_w, actual_h = width, height

        frame_count = len(files)
        manifest = {
            "video_id": vid,
            "project_id": project_id,
            "profile_key": key,
            "source_path": str(src),
            "source_width": int(video.get("width") or actual_w),
            "source_height": int(video.get("height") or actual_h),
            "source_fps": float(video.get("fps") or fps),
            "analysis_fps": fps,
            "start_sec": start,
            "end_sec": float(end) if end is not None else None,
            "analysis_width": int(actual_w),
            "analysis_height": int(actual_h),
            "frame_count": frame_count,
            "frames": [
                {
                    "frame_index": i,
                    "file": files[i].name,
                    "timestamp": round(frame_timestamp(video, i), 6),
                    "orig_frame_index": orig_frame_index(video, i),
                }
                for i in range(frame_count)
            ],
        }
        storage.write_json_atomic(manifest_path, manifest)
        return cache_dir, manifest


def analysis_frame_file(project_id: str, video: dict[str, Any],
                        frame_index: int, *, cfg: Config | None = None) -> Path:
    """返回规范分析帧缓存中的单帧 JPEG 路径（缺失时确保缓存已生成）。"""
    fi = int(frame_index)
    n = int(video.get("analysis_frame_count") or 0)
    if fi < 0 or (n > 0 and fi >= n):
        raise VideoMediaError(f"frame_index 超出范围 0..{max(0, n - 1)}")
    cfg = cfg or get_config()
    cache_dir = storage.video_analysis_dir(
        int(video["id"]), analysis_profile_key(video), cfg,
    )
    manifest_path = cache_dir / "manifest.json"
    # 热路径：缓存已存在时只读 manifest + stat 目标帧，避免复核页每个缩略图
    # 请求都扫描整个分析帧目录。
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            frames = manifest.get("frames") or []
            name = ""
            if 0 <= fi < len(frames):
                name = str((frames[fi] or {}).get("file") or "")
            path = cache_dir / (name or f"frame_{fi:06d}.jpg")
            if path.is_file():
                return path
            fallback = cache_dir / f"frame_{fi:06d}.jpg"
            if fallback.is_file():
                return fallback
        except Exception:  # noqa: BLE001
            pass
    cache_dir, manifest = ensure_analysis_frames(project_id, video, cfg=cfg)
    frames = manifest.get("frames") or []
    name = ""
    if 0 <= fi < len(frames):
        name = str((frames[fi] or {}).get("file") or "")
    path = cache_dir / (name or f"frame_{fi:06d}.jpg")
    if not path.is_file():
        # 某些缓存 manifest 顺序/帧数异常时直接按命名约定兜底
        fallback = cache_dir / f"frame_{fi:06d}.jpg"
        if fallback.is_file():
            path = fallback
        else:
            raise VideoMediaError(f"分析帧 {fi} 的缓存文件不存在")
    return path


# --------------------------------------------------------------------------- #
# 单帧抽取（导出/叠加预览用）
# --------------------------------------------------------------------------- #

def extract_frame_jpeg(abs_path: str | Path, timestamp: float, out_path: str | Path,
                       width: int = 0, height: int = 0) -> bool:
    """从源视频按时间戳取一帧并保存 JPEG；返回是否成功。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2

        cap = cv2.VideoCapture(str(abs_path))
        try:
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(timestamp)) * 1000.0)
                ok, frame = cap.read()
                if ok and frame is not None:
                    if width > 0 and height > 0 and (
                        frame.shape[1] != width or frame.shape[0] != height
                    ):
                        frame = cv2.resize(frame, (int(width), int(height)))
                    return bool(cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]))
        finally:
            cap.release()
    except Exception as exc:  # noqa: BLE001
        logger.debug("cv2 抽帧失败，回退 ffmpeg: %s", exc)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [ffmpeg, "-y", "-ss", f"{max(0.0, float(timestamp)):.6f}",
           "-i", str(abs_path), "-frames:v", "1"]
    if width > 0 and height > 0:
        cmd += ["-vf", f"scale={int(width)}:{int(height)}:force_original_aspect_ratio=decrease"]
    cmd += ["-q:v", "2", str(out)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120)
        return proc.returncode == 0 and out.exists() and out.stat().st_size > 0
    except (OSError, subprocess.TimeoutExpired):
        return False
