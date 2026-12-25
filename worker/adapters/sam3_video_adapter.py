"""SAM3 原生视频适配器：文本提示检测 + 跨帧跟踪，以及点/框交互新增轨道。

底层调用 sam3-main 的 `build_sam3_video_predictor`（原生视频模型，不是逐帧
图片推理）。模型要求输入为 MP4 或 JPEG 帧目录；这里的 frames_dir 是
`video_media.ensure_analysis_frames` 生成的规范分析帧缓存。
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .base import Adapter, pick_dtype
from .sam3_adapter import (
    _disable_activation_checkpointing,
    _ensure_pkg_resources,
)

logger = logging.getLogger(__name__)


def _scale_xy(bbox: Sequence[float], aw: int, ah: int,
              sw: int, sh: int) -> list[float]:
    """分析像素 bbox -> 原图像素 bbox。"""
    sx = (sw / aw) if aw else 1.0
    sy = (sh / ah) if ah else 1.0
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return [round(x1 * sx, 2), round(y1 * sy, 2),
            round(x2 * sx, 2), round(y2 * sy, 2)]


def _frame_meta(video: dict[str, Any], frame_index: int) -> tuple[int, float]:
    fps = float(video.get("analysis_fps") or video.get("fps") or 25.0)
    start = float(video.get("start_sec") or 0.0)
    ts = start + float(frame_index) / fps if fps else 0.0
    src_fps = float(video.get("fps") or 0.0)
    orig = int(round(ts * src_fps)) if src_fps > 0 else int(frame_index)
    return orig, round(ts, 6)


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except Exception:  # noqa: BLE001
        pass
    return np.asarray(value)


class Sam3VideoAdapter(Adapter):
    name = "sam3_video"

    def __init__(
        self,
        *,
        repo_path: str | Path,
        checkpoint: str | Path,
        bpe_path: str | Path | None = None,
        device: str = "cuda:0",
        dtype: str = "auto",
        gpus_to_use: Sequence[int] | None = None,
        vram_gb: float = 12.0,
        predictor_factory: Callable[..., Any] | None = None,
        registry_root: str | Path | None = None,
        base_model_id: str = "base-sam3",
        async_loading_frames: bool = True,
        offload_video_to_cpu: bool = True,
        offload_state_to_cpu: bool = True,
        frame_cache_size: int = 8,
    ):
        super().__init__(device=device, dtype=dtype)
        self.repo_path = Path(repo_path)
        self.checkpoint = Path(checkpoint)
        self.bpe_path = Path(bpe_path) if bpe_path else None
        self.gpus_to_use = list(gpus_to_use) if gpus_to_use is not None else None
        self.vram_gb = float(vram_gb)
        # 长视频保护：默认惰性加载帧（LRU）+ CPU 卸载，避免 3600 帧一次性
        # 拷到显存（1008x1008 fp16 约 22GB）触发 OOM。
        self.async_loading_frames = bool(async_loading_frames)
        self.offload_video_to_cpu = bool(offload_video_to_cpu)
        self.offload_state_to_cpu = bool(offload_state_to_cpu)
        self.frame_cache_size = max(1, int(frame_cache_size or 8))
        self._predictor_factory = predictor_factory
        self.registry_root = Path(registry_root) if registry_root else None
        self.base_model_id = base_model_id
        self.active_model_id = base_model_id
        self._active_manifest: dict[str, Any] | None = None
        self.predictor: Any | None = None
        self._detector: Any | None = None
        self._base_state: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._active_sessions: set[str] = set()

    def vram_estimate_gb(self) -> float:
        return self.vram_gb

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        if self._loaded:
            return
        if self.dtype == "auto":
            self.dtype = pick_dtype(self.device)
        repo_str = str(self.repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        _ensure_pkg_resources()
        _disable_activation_checkpointing()
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"SAM3 权重不存在: {self.checkpoint}")

        if self._predictor_factory is None:
            from sam3.model_builder import build_sam3_video_predictor
            factory = build_sam3_video_predictor
        else:
            factory = self._predictor_factory

        bpe = str(self.bpe_path) if (self.bpe_path and self.bpe_path.exists()) else None
        gpus = self.gpus_to_use
        if gpus is None:
            if "cuda" in self.device:
                try:
                    gpus = [int(self.device.split(":")[-1])]
                except ValueError:
                    gpus = [0]
            else:
                gpus = [0]
        logger.info(
            "加载 SAM3 视频模型: ckpt=%s gpus=%s dtype=%s",
            self.checkpoint, gpus, self.dtype,
        )
        t0 = time.time()
        # sam3 的惰性帧加载器按环境变量决定 CPU 侧 LRU 容量（帧）。
        import os

        os.environ.setdefault(
            "SAM3_IMAGE_FRAME_CACHE_SIZE", str(self.frame_cache_size),
        )
        self.predictor = factory(
            gpus_to_use=gpus,
            checkpoint_path=str(self.checkpoint),
            bpe_path=bpe,
            async_loading_frames=self.async_loading_frames,
        )
        self._detector = self._find_detector(self.predictor)
        self._snapshot_base()
        self._loaded = True
        self.active_model_id = self.base_model_id
        self._active_manifest = None
        if self.registry_root is not None:
            from annotate_ag.services import model_registry as mr

            if self._detector is not None:
                base = mr.ensure_base_manifest(
                    self.registry_root, self.checkpoint, resolution=1008,
                )
                if mr.sha256_file(self.checkpoint) != base.get("sha256"):
                    raise mr.ModelRegistryError("本地基座权重与注册表 sha256 不一致")
        logger.info("SAM3 视频模型加载完成（%.1fs）", time.time() - t0)

    # ------------------------------------------------------------------ #
    # 模型记忆：视频检测器 delta 热切换（单 GPU 预测器）
    # ------------------------------------------------------------------ #

    @staticmethod
    def _find_detector(predictor: Any) -> Any | None:
        """定位视频预测器里的图像检测器模块（参数名与图片 SAM3 一致）。"""
        model = getattr(predictor, "model", None)
        candidates = []
        if model is not None:
            candidates.append(getattr(model, "detector", None))
        candidates.append(getattr(predictor, "detector", None))
        for det in candidates:
            if det is not None and callable(getattr(det, "named_parameters", None)):
                return det
        return None

    def _snapshot_base(self) -> None:
        """保存检测器非 backbone 基座参数快照（与图片适配器同一口径）。"""
        self._base_state = {}
        det = self._detector
        if det is None:
            return
        for key, param in det.named_parameters():
            if key.startswith("backbone."):
                continue
            self._base_state[key] = param.detach().cpu().clone()

    def _restore_base_params_locked(self) -> None:
        self.active_model_id = self.base_model_id
        self._active_manifest = None
        det = self._detector
        if det is None or not self._base_state:
            return
        import torch

        params = dict(det.named_parameters())
        with torch.no_grad():
            for key, tensor in self._base_state.items():
                param = params.get(key)
                if param is not None:
                    param.copy_(tensor.to(device=param.device, dtype=param.dtype))

    def switch_model(self, model_id: str | None) -> str:
        """切换到指定 delta；失败时恢复基座并抛错（由调用方决定是否回退）。"""
        from annotate_ag.services import model_registry as mr

        target = (model_id or "").strip() or self.base_model_id
        with self._lock:
            if not self._loaded:
                self.load()
            if target == self.active_model_id:
                return target
            if self.registry_root is None:
                logger.warning("未配置 registry_root，视频模型 %s 无法加载，保持基座", target)
                if self.active_model_id != self.base_model_id:
                    self._restore_base_params_locked()
                return self.active_model_id
            if target == self.base_model_id:
                self._restore_base_params_locked()
                return self.active_model_id
            world_size = int(getattr(self.predictor, "world_size", 1) or 1)
            if world_size > 1:
                raise mr.ModelRegistryError(
                    f"视频预测器使用 {world_size} 张 GPU，暂不支持 delta 热切换"
                )
            det = self._detector or self._find_detector(self.predictor)
            if det is None:
                raise mr.ModelRegistryError("视频预测器缺少 detector 模块，无法加载 delta")
            self._detector = det
            if not self._base_state:
                self._snapshot_base()
            manifest = mr.load_manifest(self.registry_root, target)
            if manifest.get("status") == "retired":
                raise mr.ModelRegistryError(f"模型已退役: {target}")
            tensors = mr.load_delta_tensors(self.registry_root, manifest)
            params = dict(det.named_parameters())
            mapped: dict[str, Any] = {}
            for key, tensor in tensors.items():
                if key.startswith("backbone."):
                    raise mr.ModelRegistryError(
                        f"视频模型 delta 不支持修改冻结 backbone: {key}"
                    )
                param_key = key if key in params else None
                if param_key is None and key.startswith("detector."):
                    cand = key[len("detector."):]
                    if cand in params:
                        param_key = cand
                if param_key is None:
                    raise mr.ModelRegistryError(f"delta key 不存在于视频模型: {key}")
                if tuple(params[param_key].shape) != tuple(tensor.shape):
                    raise mr.ModelRegistryError(
                        f"delta 形状不匹配 {key}: {tuple(tensor.shape)} vs "
                        f"{tuple(params[param_key].shape)}"
                    )
                mapped[param_key] = tensor
            import torch

            try:
                with torch.no_grad():
                    if self.active_model_id != self.base_model_id:
                        # 切到另一个 delta 前先恢复基座，避免残留参数
                        for key, tensor in self._base_state.items():
                            param = params.get(key)
                            if param is not None:
                                param.copy_(tensor.to(device=param.device,
                                                      dtype=param.dtype))
                    for key, tensor in mapped.items():
                        param = params[key]
                        param.copy_(tensor.to(device=param.device, dtype=param.dtype))
            except Exception as exc:  # noqa: BLE001
                logger.exception("视频 delta 应用失败，恢复基座: %s", target)
                try:
                    self._restore_base_params_locked()
                except Exception:  # noqa: BLE001
                    logger.exception("恢复视频基座参数失败")
                raise mr.ModelRegistryError(f"delta 应用失败: {exc}") from exc
            self.active_model_id = target
            self._active_manifest = manifest
            logger.info("SAM3 视频模型切换: %s", target)
            return target

    def unload(self) -> None:
        with self._lock:
            if self.predictor is not None:
                for sid in list(self._active_sessions):
                    try:
                        self.predictor.handle_request({
                            "type": "close_session", "session_id": sid,
                        })
                    except Exception:  # noqa: BLE001
                        pass
                self._active_sessions.clear()
                try:
                    shutdown = getattr(self.predictor, "shutdown", None)
                    if callable(shutdown):
                        shutdown()
                except Exception:  # noqa: BLE001
                    pass
                self.predictor = None
            self._loaded = False
            self._detector = None
            self._base_state = {}
            self._active_manifest = None
            self.active_model_id = self.base_model_id
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            logger.info("SAM3 视频模型已卸载")

    def health(self) -> dict[str, Any]:
        data = super().health()
        data.update({
            "sessions": len(self._active_sessions), "vram_gb": self.vram_gb,
            "model_id": self.active_model_id,
        })
        return data

    # ------------------------------------------------------------------ #
    # 底层请求封装
    # ------------------------------------------------------------------ #

    def _request(self, request: dict[str, Any]) -> dict[str, Any]:
        if not self._loaded or self.predictor is None:
            self.load()
        assert self.predictor is not None
        return self.predictor.handle_request(request)

    def _stream(self, request: dict[str, Any]) -> Iterable[dict[str, Any]]:
        if not self._loaded or self.predictor is None:
            self.load()
        assert self.predictor is not None
        yield from self.predictor.handle_stream_request(request)

    def _start(self, frames_dir: Path) -> str:
        resp = self._request({
            "type": "start_session",
            "resource_path": str(frames_dir),
            # 帧按需从磁盘读取；状态/记忆尽量放 CPU，长视频显存占用可控。
            "offload_video_to_cpu": self.offload_video_to_cpu,
            "offload_state_to_cpu": self.offload_state_to_cpu,
        })
        sid = str(resp["session_id"])
        self._active_sessions.add(sid)
        return sid

    def _close(self, sid: str) -> None:
        try:
            self._request({"type": "close_session", "session_id": sid})
        except Exception as exc:  # noqa: BLE001
            logger.debug("关闭视频会话失败 %s: %s", sid, exc)
        self._active_sessions.discard(sid)

    # ------------------------------------------------------------------ #
    # 帧输出聚合
    # ------------------------------------------------------------------ #

    @staticmethod
    def _default_direction(direction: str, prompt_frame: int, frame_count: int) -> str:
        if direction in ("forward", "backward", "both"):
            return direction
        if frame_count <= 1:
            return "forward"
        if prompt_frame <= 0:
            return "forward"
        if prompt_frame >= frame_count - 1:
            return "backward"
        return "both"

    def _collect_tracks(
        self,
        sid: str,
        *,
        video: dict[str, Any],
        prompt_frame: int,
        direction: str,
        frame_count: int,
        confidence: float,
        min_track_frames: int,
        cancel_cb: Callable[[], bool] | None = None,
        progress_cb: Callable[[int], None] | None = None,
    ) -> list[dict[str, Any]]:
        aw = int(video.get("analysis_width") or 0)
        ah = int(video.get("analysis_height") or 0)
        sw = int(video.get("width") or 0) or aw
        sh = int(video.get("height") or 0) or ah
        if aw <= 0 or ah <= 0:
            raise ValueError("视频分析尺寸无效，请先准备分析帧")

        from annotate_ag.utils import rle as rle_utils

        by_obj: dict[int, dict[int, dict[str, Any]]] = {}
        req = {
            "type": "propagate_in_video",
            "session_id": sid,
            "start_frame_index": int(prompt_frame),
            "propagation_direction": direction,
            "output_prob_thresh": float(confidence),
        }
        stream = self._stream(req)
        last_progress = 0.0
        try:
            for resp in stream:
                if cancel_cb is not None and cancel_cb():
                    try:
                        self._request({
                            "type": "cancel_propagation", "session_id": sid,
                        })
                    except Exception:  # noqa: BLE001
                        pass
                    break
                frame_idx = int(resp.get("frame_index", 0))
                outputs = resp.get("outputs") or {}
                ids = _to_numpy(outputs.get("out_obj_ids", []))
                masks = outputs.get("out_binary_masks")
                boxes = _to_numpy(outputs.get("out_boxes_xywh", []))
                probs_raw = outputs.get("out_probs")
                probs = _to_numpy(probs_raw) if probs_raw is not None else None
                if len(ids) == 0 or masks is None:
                    if progress_cb and frame_count > 0:
                        now = time.time()
                        if now - last_progress >= 0.5:
                            progress_cb(min(frame_idx + 1, frame_count))
                            last_progress = now
                    continue
                masks_np = _to_numpy(masks)
                for i, raw_id in enumerate(ids):
                    try:
                        obj_id = int(raw_id)
                    except (TypeError, ValueError):
                        continue
                    if i >= len(masks_np):
                        continue
                    mask = np.asarray(masks_np[i]).astype(bool)
                    if not mask.any():
                        continue
                    score = float(probs[i]) if probs is not None and i < len(probs) else 1.0
                    if score < float(confidence):
                        continue
                    if i < len(boxes):
                        bx, by, bw, bh = [float(v) for v in boxes[i][:4]]
                        ax1 = max(0.0, min(float(aw), bx * aw))
                        ay1 = max(0.0, min(float(ah), by * ah))
                        ax2 = max(0.0, min(float(aw), (bx + bw) * aw))
                        ay2 = max(0.0, min(float(ah), (by + bh) * ah))
                    else:
                        ys, xs = np.nonzero(mask)
                        ax1, ax2 = float(xs.min()), float(xs.max() + 1)
                        ay1, ay2 = float(ys.min()), float(ys.max() + 1)
                    area_analysis = float(mask.sum())
                    if area_analysis <= 0 or ax2 <= ax1 or ay2 <= ay1:
                        continue
                    sx = sw / float(aw)
                    sy = sh / float(ah)
                    bbox = _scale_xy((ax1, ay1, ax2, ay2), aw, ah, sw, sh)
                    orig_idx, ts = _frame_meta(video, frame_idx)
                    frame_rec = {
                        "frame_index": frame_idx,
                        "orig_frame_index": orig_idx,
                        "timestamp": ts,
                        "bbox": bbox,
                        "area": round(area_analysis * sx * sy, 2),
                        "analysis_area": area_analysis,
                        "score": round(score, 6),
                        "rle": rle_utils.encode(mask),
                        "mask_width": aw,
                        "mask_height": ah,
                    }
                    obj_frames = by_obj.setdefault(obj_id, {})
                    old = obj_frames.get(frame_idx)
                    if old is None or frame_rec["score"] > old.get("score", 0.0):
                        obj_frames[frame_idx] = frame_rec
                if progress_cb and frame_count > 0:
                    now = time.time()
                    if now - last_progress >= 0.5:
                        progress_cb(min(frame_idx + 1, frame_count))
                        last_progress = now
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass

        tracks: list[dict[str, Any]] = []
        for obj_id, frames_map in sorted(by_obj.items()):
            frames = [frames_map[i] for i in sorted(frames_map)]
            if len(frames) < max(1, int(min_track_frames)):
                continue
            mean_score = sum(float(f["score"]) for f in frames) / len(frames)
            tracks.append({
                "obj_id": int(obj_id),
                "score": round(mean_score, 6),
                "start_frame": frames[0]["frame_index"],
                "end_frame": frames[-1]["frame_index"],
                "frames": frames,
            })
        return tracks

    # ------------------------------------------------------------------ #
    # 自动视频标注
    # ------------------------------------------------------------------ #

    def annotate_video(
        self,
        frames_dir: str | Path,
        prompts: Sequence[dict[str, Any]],
        *,
        video: dict[str, Any],
        prompt_frame: int = 0,
        confidence: float = 0.35,
        min_track_frames: int = 3,
        propagation_direction: str = "auto",
        cancel_cb: Callable[[], bool] | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        on_class_done: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """逐类别文本检测并传播，返回每类轨道；每类完成即回调部分结果。"""
        frame_count = int(video.get("analysis_frame_count") or 0)
        if frame_count <= 0:
            raise ValueError("视频没有分析帧")
        pf = max(0, min(int(prompt_frame), frame_count - 1))
        direction = self._default_direction(propagation_direction, pf, frame_count)
        results: list[dict[str, Any]] = []
        total_tracks = total_frames = 0
        cancelled = False
        t0 = time.time()

        with self._lock:
            sid = self._start(Path(frames_dir))
            try:
                for ci, item in enumerate(prompts):
                    if cancel_cb is not None and cancel_cb():
                        cancelled = True
                        break
                    class_id = int(item["class_id"])
                    prompt = str(item.get("prompt") or "").strip()
                    if not prompt:
                        continue
                    cls_conf = float(item.get("confidence") or confidence)
                    if progress_cb:
                        progress_cb({
                            "stage": "detect", "class_index": ci,
                            "class_total": len(prompts), "class_id": class_id,
                            "prompt": prompt,
                        })
                    # SAM3 视频文本提示：切换提示词前必须 reset，否则状态串扰。
                    self._request({"type": "reset_session", "session_id": sid})
                    self._request({
                        "type": "add_prompt",
                        "session_id": sid,
                        "frame_index": pf,
                        "text": prompt,
                        "output_prob_thresh": cls_conf,
                    })
                    if progress_cb:
                        progress_cb({
                            "stage": "track", "class_index": ci,
                            "class_total": len(prompts), "class_id": class_id,
                        })
                    tracks = self._collect_tracks(
                        sid, video=video, prompt_frame=pf, direction=direction,
                        frame_count=frame_count, confidence=cls_conf,
                        min_track_frames=min_track_frames,
                        cancel_cb=cancel_cb,
                        progress_cb=(
                            (lambda done, _ci=ci, _cid=class_id: progress_cb({
                                "stage": "track", "class_index": _ci,
                                "class_total": len(prompts), "class_id": _cid,
                                "frames_done": int(done),
                                "frames_total": frame_count,
                            }))
                            if progress_cb else None
                        ),
                    )
                    for tr in tracks:
                        tr["track_key"] = f"auto:{class_id}:{tr['obj_id']}"
                    payload = {
                        "class_id": class_id,
                        "prompt": prompt,
                        "prompt_frame": pf,
                        "tracks": tracks,
                        "track_count": len(tracks),
                        "frame_count": sum(len(t["frames"]) for t in tracks),
                    }
                    total_tracks += len(tracks)
                    total_frames += payload["frame_count"]
                    results.append(payload)
                    if on_class_done is not None:
                        on_class_done(payload)
                    if cancel_cb is not None and cancel_cb():
                        cancelled = True
                        break
            finally:
                self._close(sid)
        return {
            "classes": [
                {k: v for k, v in r.items() if k != "tracks"} | {"tracks": r["tracks"]}
                for r in results
            ],
            "tracks": total_tracks,
            "frames": total_frames,
            "cancelled": cancelled,
            "prompt_frame": pf,
            "direction": direction,
            "seconds": round(time.time() - t0, 3),
            "model": self.active_model_id,
            "model_id": self.active_model_id,
        }

    # ------------------------------------------------------------------ #
    # 交互新增单条轨道
    # ------------------------------------------------------------------ #

    def add_track(
        self,
        frames_dir: str | Path,
        *,
        video: dict[str, Any],
        class_id: int,
        frame_index: int,
        mode: str = "box",
        box: Sequence[float] | None = None,
        points: Sequence[dict[str, Any]] | None = None,
        confidence: float = 0.35,
        cancel_cb: Callable[[], bool] | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        frame_count = int(video.get("analysis_frame_count") or 0)
        if frame_count <= 0:
            raise ValueError("视频没有分析帧")
        fi = max(0, min(int(frame_index), frame_count - 1))
        aw = int(video.get("analysis_width") or 0)
        ah = int(video.get("analysis_height") or 0)
        sw = int(video.get("width") or 0) or aw
        sh = int(video.get("height") or 0) or ah
        sx = aw / float(sw) if sw else 1.0
        sy = ah / float(sh) if sh else 1.0
        direction = self._default_direction("both", fi, frame_count)

        req: dict[str, Any] = {
            "type": "add_prompt",
            "session_id": "",
            "frame_index": fi,
            "output_prob_thresh": float(confidence),
        }
        prompt_bbox: list[float] | None = None
        if mode == "points":
            pts = list(points or [])
            if not pts:
                raise ValueError("points 模式至少需要一个点")
            rel_pts = []
            labels = []
            for p in pts:
                px = float(p.get("x", 0.0)) * sx
                py = float(p.get("y", 0.0)) * sy
                rel_pts.append([
                    max(0.0, min(1.0, px / aw if aw else 0.0)),
                    max(0.0, min(1.0, py / ah if ah else 0.0)),
                ])
                # 上游/前端可能用 1/-1 表示正负点；SAM tracker 只认 1=正、0=负
                labels.append(1 if int(p.get("label", 1)) > 0 else 0)
            req["points"] = rel_pts
            req["point_labels"] = labels
            req["obj_id"] = 1
            req["rel_coordinates"] = True
        else:
            if not box or len(box) < 4:
                raise ValueError("box 模式需要 [x1, y1, x2, y2]")
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            x1, x2 = sorted((max(0.0, min(float(sw), x1)), max(0.0, min(float(sw), x2))))
            y1, y2 = sorted((max(0.0, min(float(sh), y1)), max(0.0, min(float(sh), y2))))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("box 面积必须大于 0")
            # 该版本 SAM3 视频模型的实例交互接口只接受点提示（tracker points）；
            # 文本/框的视觉提示路径没有接入可用的 visual_prompt_embed。
            # 因此框选等价为框中心的正点实例提示，再从当前帧向两侧传播。
            cx = (x1 + x2) * 0.5 * sx
            cy = (y1 + y2) * 0.5 * sy
            req["points"] = [[
                max(0.0, min(1.0, cx / aw if aw else 0.0)),
                max(0.0, min(1.0, cy / ah if ah else 0.0)),
            ]]
            req["point_labels"] = [1]
            req["obj_id"] = 1
            req["rel_coordinates"] = True
            prompt_bbox = [x1, y1, x2, y2]

        with self._lock:
            sid = self._start(Path(frames_dir))
            try:
                req["session_id"] = sid
                self._request(req)
                if progress_cb:
                    progress_cb({"stage": "track", "frames_done": 1,
                                 "frames_total": frame_count})
                tracks = self._collect_tracks(
                    sid, video=video, prompt_frame=fi, direction=direction,
                    frame_count=frame_count, confidence=confidence,
                    min_track_frames=1, cancel_cb=cancel_cb,
                    progress_cb=(
                        (lambda done: progress_cb({
                            "stage": "track", "frames_done": int(done),
                            "frames_total": frame_count,
                        })) if progress_cb else None
                    ),
                )
            finally:
                self._close(sid)

        if not tracks:
            raise RuntimeError("SAM3 没有跟踪到目标（提示过弱或目标不可见）")
        chosen = self._choose_track(tracks, prompt_bbox, mode)
        chosen["class_id"] = int(class_id)
        chosen["prompt_frame"] = fi
        chosen["meta"] = {
            "mode": mode,
            "prompt_box": list(prompt_bbox) if prompt_bbox else None,
            "points": list(points or []) if mode == "points" else None,
        }
        return chosen

    @staticmethod
    def _choose_track(tracks: list[dict[str, Any]], prompt_bbox: list[float] | None,
                      mode: str) -> dict[str, Any]:
        if len(tracks) == 1:
            return tracks[0]
        if mode == "points":
            # 点提示显式指定 obj_id=1，优先取该轨道
            for tr in tracks:
                if int(tr.get("obj_id", -1)) == 1:
                    return tr
        if prompt_bbox:
            def overlap(tr: dict[str, Any]) -> tuple[float, float]:
                frames = tr.get("frames") or []
                if not frames:
                    return (0.0, 0.0)
                f = frames[0]
                b = f.get("bbox") or [0, 0, 0, 0]
                ix1, iy1 = max(prompt_bbox[0], b[0]), max(prompt_bbox[1], b[1])
                ix2, iy2 = min(prompt_bbox[2], b[2]), min(prompt_bbox[3], b[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_p = max(1.0, (prompt_bbox[2] - prompt_bbox[0]) *
                             (prompt_bbox[3] - prompt_bbox[1]))
                return (inter / area_p, float(tr.get("score") or 0.0))
            return max(tracks, key=overlap)
        return max(tracks, key=lambda tr: float(tr.get("score") or 0.0))
