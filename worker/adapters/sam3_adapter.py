"""SAM3 适配器：文本概念分割 + 框/点交互式精修。

对应 sam3-main 的 `sam3/model/sam3_image_processor.py`，关键接口：
    build_sam3_image_model(bpe_path, device, eval_mode, checkpoint_path,
                           load_from_HF, enable_segmentation, enable_inst_interactivity,
                           compile)
    Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.5)
      .set_image(pil)                    -> state
      .set_text_prompt(prompt, state)    -> state   （开放式词表，返回全部实例）
      .add_geometric_prompt(box, label, state) -> state （**会累加**）
      .reset_all_prompts(state)
      .set_confidence_threshold(t, state)
    state: {"boxes": (N,4) xyxy 像素, "masks": (N,H,W) bool, "scores": (N,)}

⚠️ 两个必须记住的坑：
  1. `load_from_HF` 默认为 True，会去 huggingface.co 下载权重。本机不通 hf，
     必须传本地 checkpoint_path 且显式 load_from_HF=False。
  2. `add_geometric_prompt` 把框**累加**到 state["geometric_prompt"] 上，且每次调用都会
     跑一遍 grounding。重置必须 `del state["geometric_prompt"]`。

另注：`_grounding()` 复制了 Sam3Processor._forward_grounding 的逻辑，唯一目的是额外拿到
原始的 presence 分数（库里把它折进了 scores 但没暴露出来）。自实现失败会自动回退到
库的 `_forward_grounding`（文本特征已编码好，不重复编码），因此不会因为库版本变化而失效。
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal


from .base import Adapter, Detection, pick_dtype, to_torch_dtype

logger = logging.getLogger(__name__)


def _cuda_sync() -> None:
    """计时专用：等此前提交的 GPU 工作完成，避免异步执行让分段失真。

    只在调用方显式传 ``timings`` 时使用；任何异常都不能影响推理主流程。
    """
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001 - 计时失败不影响标注
        pass


def load_image_rgb(path: str | Path):
    """以 RGB 读取图片，并**应用 EXIF 旋转**。

    这一步必须全系统一致（标注 / 显示 / 导出都走它），否则竖屏照片会出现
    框整体偏移，而且极难排查——Sam3-AN-main 的作者也踩过这个坑。
    """
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def _disable_activation_checkpointing() -> None:
    """把 `torch.utils.checkpoint.checkpoint` 换成直通调用。

    纯性能优化：激活检查点（gradient checkpointing）是**训练**用的显存优化——
    前向不保存中间激活，反向传播时重算。推理没有反向传播，所以它只有额外开销、
    没有收益，关掉它省下的是包装与重算管理的开销。

    注：一开始我误以为它是某个 dtype 报错的原因，后来实测证明不是
    （真因是模型没被搬到 GPU，见 load() 里的说明）。这里保留此项是因为它对
    推理确实没有意义，而不是因为它能修什么。

    `act_ckpt_utils.py` 是 `import torch.utils.checkpoint as checkpoint` 后按属性调用
    （`checkpoint.checkpoint(...)`），所以在属性上打补丁即可生效。
    """
    import torch.utils.checkpoint as ckpt

    if getattr(ckpt, "_annotate_ag_passthrough", False):
        return

    def passthrough(function, *args, **kwargs):
        # 这些是 checkpoint 专有参数，直通调用时不需要
        for key in ("use_reentrant", "context_fn", "determinism_check",
                    "debug", "early_stop", "preserve_rng_state"):
            kwargs.pop(key, None)
        return function(*args, **kwargs)

    ckpt.checkpoint = passthrough
    ckpt._annotate_ag_passthrough = True  # type: ignore[attr-defined]
    logger.debug("已关闭激活检查点（推理不需要，且会与 autocast 冲突）")


def _ensure_pkg_resources() -> None:
    """保证 `import pkg_resources` 可用。

    新版 setuptools（>=81 起逐步移除，82+ 已删）不再提供 pkg_resources，
    而 `sam3/model_builder.py` 在模块顶层就 `import pkg_resources`，缺了它
    整个 sam3 包都导入不了。

    它只在 `bpe_path is None` 时才真正调用（用 `resource_filename` 找包内词表）。
    我们总是显式传 bpe_path，所以这里给一个最小替身就够了——比改动用户的
    sam3 源码或降级 setuptools 都更干净。
    """
    try:
        import pkg_resources  # noqa: F401
        return
    except ImportError:
        pass

    import importlib.util
    import types

    def resource_filename(package_or_requirement, resource_name):
        spec = importlib.util.find_spec(str(package_or_requirement))
        if spec is None or not spec.submodule_search_locations:
            raise ModuleNotFoundError(
                f"pkg_resources 替身：找不到包 {package_or_requirement!r} 的资源目录"
            )
        return str(Path(next(iter(spec.submodule_search_locations))) / resource_name)

    shim = types.ModuleType("pkg_resources")
    shim.resource_filename = resource_filename  # type: ignore[attr-defined]
    sys.modules["pkg_resources"] = shim
    logger.debug("环境缺少 pkg_resources，已注入最小替身（因 bpe_path 显式传入，不会用到）")


class Sam3Adapter(Adapter):
    name = "sam3"

    def __init__(
        self,
        *,
        repo_path: str | Path,
        checkpoint: str | Path,
        bpe_path: str | Path | None = None,
        device: str = "cuda:0",
        dtype: str = "auto",
        resolution: int = 1008,
        feature_cache_size: int = 6,
        job_feature_cache_size: int = 12,
        text_cache_size: int = 32,
        disable_act_ckpt: bool = True,
        registry_root: str | Path | None = None,
        base_model_id: str = "base-sam3",
    ):
        super().__init__(device=device, dtype=dtype)
        self.repo_path = Path(repo_path)
        self.checkpoint = Path(checkpoint)
        self.bpe_path = Path(bpe_path) if bpe_path else None
        self.resolution = resolution
        self.feature_cache_size = max(0, feature_cache_size)
        self.job_feature_cache_size = max(0, job_feature_cache_size)
        self.text_cache_size = max(0, text_cache_size)
        self.disable_act_ckpt = bool(disable_act_ckpt)
        self.registry_root = Path(registry_root) if registry_root else None
        self.base_model_id = base_model_id
        self.active_model_id = base_model_id
        self._base_state: dict[str, Any] = {}
        self._active_manifest: dict[str, Any] | None = None
        self._active_backbone_compatible = True

        self.model = None
        self.processor = None
        self._grounding_warned = False
        # 单推理线程：GPU 独占，避免多线程争抢显存与 CUDA 上下文
        self._lock = threading.RLock()
        # 交互式精修 / probe 与批量 job 分池，互不淘汰。
        self._feature_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._job_feature_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # 文本编码只依赖 prompt/device，可按 prompt 跨图、跨任务复用。
        self._text_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        if self._loaded:
            return
        import torch

        if self.dtype == "auto":
            self.dtype = pick_dtype(self.device)

        # 让 sam3 包可被 import（优先用已安装的 sam3，其次回退到 repo 源码）
        repo_str = str(self.repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        # 必须在 import sam3 之前：sam3/model_builder.py 顶层就 import pkg_resources
        _ensure_pkg_resources()
        if self.disable_act_ckpt:
            _disable_activation_checkpointing()

        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        if not self.checkpoint.exists():
            raise FileNotFoundError(f"SAM3 权重不存在: {self.checkpoint}")

        bpe = str(self.bpe_path) if (self.bpe_path and self.bpe_path.exists()) else None
        if bpe is None:
            # 回退到包内自带词表
            try:
                import pkg_resources  # noqa: PLC0415

                bpe = pkg_resources.resource_filename(
                    "sam3", "assets/bpe_simple_vocab_16e6.txt.gz"
                )
            except Exception:
                bpe = None

        logger.info("加载 SAM3: ckpt=%s device=%s dtype=%s", self.checkpoint, self.device, self.dtype)

        # ⚠️ 坑：model_builder._setup_device_and_mode 只在 device **精确等于 "cuda"** 时
        # 才执行 model.cuda()：
        #     def _setup_device_and_mode(model, device, eval_mode):
        #         if device == "cuda":
        #             model = model.cuda()
        # 传 "cuda:0" 会被忽略，模型留在 CPU，然后在推理时报
        #     RuntimeError: Input type (torch.cuda.HalfTensor) and weight type
        #     (torch.FloatTensor) should be the same
        # —— 报错用 dtype 的措辞描述，实际是设备不一致，极难定位。
        # 所以：传 "cuda" 让它搬上去，再精确指定落到哪张卡。
        # set_device 必须在 model.cuda() 之前，否则会落到默认卡（本机默认 cuda:0）。
        try:
            torch.cuda.set_device(self.device)
        except Exception as exc:  # noqa: BLE001
            logger.warning("set_device(%s) 失败，将使用默认卡: %s", self.device, exc)

        model = build_sam3_image_model(
            bpe_path=bpe,
            device="cuda",  # 必须是精确的 "cuda"，见上方说明
            eval_mode=True,
            checkpoint_path=str(self.checkpoint),
            # 关键：必须 False，否则会尝试联网下载权重（本机不通 huggingface.co）
            load_from_HF=False,
            enable_segmentation=True,
        )
        # 再显式搬到目标卡（若上面 set_device 没生效，这一步兜底）
        model = model.to(self.device)
        self.model = model
        self.processor = Sam3Processor(
            model, resolution=self.resolution, device=self.device,
            confidence_threshold=0.5,
        )
        # Transformer 引擎在 fp16 下更快；bf16 仅在 Ampere+ 才有硬件支持
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # 基座可训练部分的 CPU 快照（约 120MB）：切回基座/失败回退不需要重载整模型
        self._base_state = {
            k: v.detach().cpu().clone()
            for k, v in model.named_parameters()
            if not k.startswith("backbone.")
        }
        self._loaded = True
        self.active_model_id = self.base_model_id
        self._active_manifest = None
        self._active_backbone_compatible = True
        if self.registry_root is not None:
            from annotate_ag.services import model_registry as mr

            base = mr.ensure_base_manifest(self.registry_root, self.checkpoint,
                                           resolution=self.resolution)
            if mr.sha256_file(self.checkpoint) != base.get("sha256"):
                raise mr.ModelRegistryError("本地基座权重与注册表 sha256 不一致")
        logger.info("SAM3 加载完成")

    # ------------------------------------------------------------------ #
    # 模型记忆：基座 + 单激活 delta 热切换
    # ------------------------------------------------------------------ #

    def _clear_all_caches(self) -> None:
        self._feature_cache.clear()
        self._job_feature_cache.clear()
        self._text_cache.clear()

    def _restore_base_params(self) -> None:
        import torch

        with torch.no_grad():
            params = dict(self.model.named_parameters())
            for key, tensor in self._base_state.items():
                p = params.get(key)
                if p is not None:
                    p.copy_(tensor.to(device=p.device, dtype=p.dtype))
        self.active_model_id = self.base_model_id
        self._active_manifest = None
        self._active_backbone_compatible = True

    def switch_model(self, model_id: str | None) -> str:
        """切换到指定 model_id；失败时保留/恢复上一个可用状态并回退基座。

        返回实际激活的 model_id。单基座 + 单激活 delta，由 self._lock 串行化。
        """
        from annotate_ag.services import model_registry as mr

        target = (model_id or "").strip() or self.base_model_id
        with self._lock:
            if not self._loaded:
                self.load()
            if target == self.active_model_id:
                return target
            if self.registry_root is None:
                logger.warning("未配置 registry_root，模型 %s 无法加载，保持基座", target)
                if self.active_model_id != self.base_model_id:
                    self._restore_base_params()
                    self._clear_all_caches()
                return self.active_model_id
            if target == self.base_model_id:
                prev_compatible = self._active_backbone_compatible
                self._restore_base_params()
                if not prev_compatible:
                    self._clear_all_caches()
                self._active_backbone_compatible = True
                return self.active_model_id
            manifest = mr.load_manifest(self.registry_root, target)
            if manifest.get("status") == "retired":
                raise mr.ModelRegistryError(f"模型已退役: {target}")
            tensors = mr.load_delta_tensors(self.registry_root, manifest)  # 校验 + CPU 张量
            import torch

            params = dict(self.model.named_parameters())
            for key, tensor in tensors.items():
                p = params.get(key)
                if p is None:
                    raise mr.ModelRegistryError(f"delta key 不存在于模型: {key}")
                if tuple(p.shape) != tuple(tensor.shape):
                    raise mr.ModelRegistryError(
                        f"delta 形状不匹配 {key}: {tuple(tensor.shape)} vs {tuple(p.shape)}"
                    )
            # 兼容性：backbone 冻结且基座 hash 相同才可复用视觉/文本特征缓存
            compatible = bool(manifest.get("backbone_frozen")) and (
                manifest.get("base_sha256") == mr.expected_base_sha(self.registry_root)
            )
            try:
                with torch.no_grad():
                    # 从基座切到 delta 前，模型可能残留其他 delta：先恢复全部基座参数
                    if self.active_model_id != self.base_model_id:
                        for key, tensor in self._base_state.items():
                            p = params.get(key)
                            if p is not None:
                                p.copy_(tensor.to(device=p.device, dtype=p.dtype))
                    for key, tensor in tensors.items():
                        params[key].copy_(tensor.to(device=params[key].device,
                                                     dtype=params[key].dtype))
            except Exception as exc:  # noqa: BLE001
                logger.exception("delta 应用失败，回退基座: %s", target)
                try:
                    self._restore_base_params()
                except Exception:
                    logger.exception("恢复基座参数也失败")
                self._clear_all_caches()
                raise mr.ModelRegistryError(f"delta 应用失败: {exc}") from exc
            self.active_model_id = target
            self._active_manifest = manifest
            if not (self._active_backbone_compatible and compatible):
                self._clear_all_caches()
            self._active_backbone_compatible = compatible
            logger.info("SAM3 模型切换: %s（backbone 缓存%s）",
                        target, "复用" if compatible else "已清空")
            return target

    def unload(self) -> None:
        with self._lock:
            self._feature_cache.clear()
            self._job_feature_cache.clear()
            self._text_cache.clear()
            self.model = None
            self.processor = None
            self._loaded = False
            self._base_state = {}
            self._active_manifest = None
            self.active_model_id = self.base_model_id
            self._active_backbone_compatible = True
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("SAM3 已卸载，显存已释放")

    def vram_estimate_gb(self) -> float:
        return 3.5

    # ------------------------------------------------------------------ #
    # 图像编码（含特征 LRU 缓存）
    # ------------------------------------------------------------------ #

    def _autocast(self):
        import torch

        return torch.autocast(
            device_type="cuda" if "cuda" in self.device else "cpu",
            dtype=to_torch_dtype(self.dtype),
            enabled="cuda" in self.device and self.dtype != "float32",
        )

    # ------------------------------------------------------------------ #
    # 可选耗时统计（benchmark / profiling 用；不传 timings 时零额外开销）
    # ------------------------------------------------------------------ #

    def _mark(self, timings: dict[str, Any] | None) -> float:
        """记录一个已同步的起点；timings 为空时返回 0。"""
        if timings is None:
            return 0.0
        _cuda_sync()
        return time.perf_counter()

    @staticmethod
    def _acc(timings: dict[str, Any] | None, key: str, started: float) -> None:
        """把 started 到现在的耗时累加到 timings[key]。"""
        if timings is None or not started:
            return
        _cuda_sync()
        timings[key] = round(
            float(timings.get(key, 0.0)) + (time.perf_counter() - started), 4,
        )

    def _cache_for_pool(self, cache_pool: str) -> OrderedDict[str, dict[str, Any]]:
        return self._job_feature_cache if cache_pool == "job" else self._feature_cache

    def _cache_size_for_pool(self, cache_pool: str) -> int:
        return (
            self.job_feature_cache_size
            if cache_pool == "job" else self.feature_cache_size
        )

    def _encode_cache_hit(self, cache_key: str | None,
                          cache_pool: str = "interactive") -> bool:
        if not cache_key:
            return False
        cache = self._cache_for_pool(cache_pool)
        return f"{cache_key}@{self.resolution}" in cache

    def encode(self, image, cache_key: str | None = None,
               cache_pool: Literal["interactive", "job"] = "interactive",
               ) -> dict[str, Any]:
        """跑 backbone，返回 inference_state。

        带 LRU 缓存：编辑器里换提示词 / 拖框重算时省掉 backbone 前向
        （几百毫秒 -> 几十毫秒），这是交互流畅度的关键。

        ``cache_pool="job"`` 使用独立的批量任务缓存，避免几百张图的
        单类任务把交互式精修/probe 的缓存挤掉。
        """
        self.load()
        cache = self._cache_for_pool(cache_pool)
        cache_key = f"{cache_key}@{self.resolution}" if cache_key else None
        if cache_key and cache_key in cache:
            cache.move_to_end(cache_key)
            return cache[cache_key]

        with self._lock, self._autocast():
            state = self.processor.set_image(image)
        # 只缓存编码结果，提示词与结果由调用方 reset 后重设
        encoded = {
            "backbone_out": state["backbone_out"],
            "original_height": state["original_height"],
            "original_width": state["original_width"],
        }
        cache_size = self._cache_size_for_pool(cache_pool)
        if cache_key and cache_size > 0:
            cache[cache_key] = encoded
            cache.move_to_end(cache_key)
            while len(cache) > cache_size:
                cache.popitem(last=False)
        return encoded

    def clear_job_cache(self) -> None:
        with self._lock:
            self._job_feature_cache.clear()

    def release_cache(self) -> None:
        with self._lock:
            self._feature_cache.clear()
            self._job_feature_cache.clear()
            self._text_cache.clear()

    def health(self) -> dict[str, Any]:
        data = super().health()
        data.update({
            "feature_cache_entries": len(self._feature_cache),
            "job_feature_cache_entries": len(self._job_feature_cache),
            "text_cache_entries": len(self._text_cache),
        })
        return data

    # ------------------------------------------------------------------ #
    # grounding（含 presence 分数捕获）
    # ------------------------------------------------------------------ #

    def _ensure_prompt_slots(self, state: dict[str, Any]) -> None:
        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.model._get_dummy_prompt()

    @staticmethod
    def _clone_text_outputs(outputs: dict[str, Any], torch_module) -> dict[str, Any]:
        """文本特征很小；clone 一次，避免 grounding 原地修改污染缓存。"""
        return {
            key: value.clone() if torch_module.is_tensor(value) else value
            for key, value in outputs.items()
        }

    def _forward_text_cached(self, text: str) -> dict[str, Any]:
        """按 prompt 缓存 `forward_text` 的输出。

        forward_text 只依赖文本和 device，与图片无关；同一项目中大量图片、
        多个任务反复用同一组 prompt 时，文本编码只需第一次。
        """
        import torch

        key = text
        if self.text_cache_size > 0 and key in self._text_cache:
            self._text_cache.move_to_end(key)
            return self._clone_text_outputs(self._text_cache[key], torch)

        with torch.inference_mode():
            outputs = self.model.backbone.forward_text(
                [text], device=self.device,
            )
        outputs = dict(outputs)
        if self.text_cache_size > 0:
            self._text_cache[key] = self._clone_text_outputs(outputs, torch)
            self._text_cache.move_to_end(key)
            while len(self._text_cache) > self.text_cache_size:
                self._text_cache.popitem(last=False)
        return outputs

    def _ensure_visual_text(self, state: dict[str, Any],
                            timings: dict[str, Any] | None = None) -> None:
        """纯几何提示（只有点/框、没有文本）时的占位文本。

        库里的 `add_geometric_prompt` 在 `backbone_out` 没有 language_features 时，
        会先用 `"visual"` 跑一次文本编码，让 grounding 只依赖几何提示。
        我们为了批量 append 绕过了这个方法，必须自己补这一步；否则
        forward_grounding 拿不到文本特征，结果会是 0 检出（或直接回退失败）。
        """
        backbone = state.get("backbone_out") or {}
        if "language_features" in backbone:
            return
        cached = (
            self.text_cache_size > 0 and "visual" in self._text_cache
        )
        if timings is not None:
            timings["text_calls"] = int(timings.get("text_calls", 0)) + 1
            timings["text_hits"] = int(timings.get("text_hits", 0)) + int(cached)
            timings["text_cached"] = bool(cached)
        backbone.update(self._forward_text_cached("visual"))

    def _encode_text(self, state: dict[str, Any], text: str,
                     timings: dict[str, Any] | None = None) -> None:
        """只跑文本编码，写回 backbone_out；不跑 grounding。

        替代 `Sam3Processor.set_text_prompt` 的文本部分：后者内部会立刻执行
        一次 `_forward_grounding`，而调用方紧接着还会用 `_grounding` 再跑一次
        （为了拿 presence 分数），第一次的结果会被完全覆盖。这里只做
        `forward_text`，让每次标注只执行一次 grounding。
        """
        key = text
        cached = self.text_cache_size > 0 and key in self._text_cache
        if timings is not None:
            timings["text_calls"] = int(timings.get("text_calls", 0)) + 1
            timings["text_hits"] = int(timings.get("text_hits", 0)) + int(cached)
            timings["text_cached"] = bool(cached)
        state["backbone_out"].update(self._forward_text_cached(text))

    def _grounding(
        self, state: dict[str, Any], threshold: float,
    ) -> dict[str, Any]:
        """跑 grounding 并把结果写回 state，额外记录 presence 分数。

        复刻 Sam3Processor._forward_grounding（见模块 docstring 的说明），
        失败则回退到库的 `_forward_grounding`。调用方此时已经完成文本编码
        （`_encode_text`）或 `"visual"` 占位编码，回退只需要重跑 grounding。

        ⚠️ 必须在本函数内进入 inference_mode：`set_image` 带
        `@torch.inference_mode()` 装饰器，其产出的 `backbone_out` 是**推理张量**，
        在开启了 autograd 的上下文里使用会报
        `Inference tensors cannot be saved for backward`。
        库自带的 `set_text_prompt` 能用，正是因为它自己也带同样的装饰器。
        """
        import torch
        from sam3.model import box_ops
        from sam3.model.data_misc import interpolate

        try:
            with torch.inference_mode():
                outputs = self.model.forward_grounding(
                    backbone_out=state["backbone_out"],
                    find_input=self.processor.find_stage,
                    geometric_prompt=state["geometric_prompt"],
                    find_target=None,
                )
                out_bbox = outputs["pred_boxes"]
                out_logits = outputs["pred_logits"]
                out_masks = outputs["pred_masks"]
                out_probs = out_logits.sigmoid()
                presence = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
                out_probs = (out_probs * presence).squeeze(-1)

                keep = out_probs > threshold
                out_probs = out_probs[keep]
                out_masks = out_masks[keep]
                out_bbox = out_bbox[keep]

                boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
                img_h = state["original_height"]
                img_w = state["original_width"]
                scale = torch.tensor([img_w, img_h, img_w, img_h], device=self.device)
                boxes = boxes * scale[None, :]

                # 注意：interpolate 前 unsqueeze(1)，所以 masks 的形状是 (N, 1, H, W)，
                # 不是 (N, H, W)。取用时需要剥掉通道维（见 _to_detections）。
                out_masks = interpolate(
                    out_masks.unsqueeze(1), (img_h, img_w),
                    mode="bilinear", align_corners=False,
                ).sigmoid()

                state["masks_logits"] = out_masks
                state["masks"] = out_masks > 0.5
                state["boxes"] = boxes
                state["scores"] = out_probs
                state["presence"] = float(presence.mean().item())
                return state
        except Exception as exc:  # noqa: BLE001 - 回退路径必须宽容
            # 首次失败要显式告警：静默回退会把「自实现 grounding 坏了」这件事藏起来，
            # 表现只是 presence 分数变成 None，很难发现。
            if not self._grounding_warned:
                self._grounding_warned = True
                logger.warning(
                    "自实现 grounding 失败，已回退到库实现（presence 分数将不可用）: "
                    "%s: %s", type(exc).__name__, exc,
                )
            else:
                logger.debug("自实现 grounding 失败(%s)，回退到库实现", exc)
            return self._grounding_fallback(state, threshold)

    def _grounding_fallback(
        self, state: dict[str, Any], threshold: float,
    ) -> dict[str, Any]:
        """自实现 grounding 失败时走库的 `_forward_grounding`。

        文本特征（或 `"visual"` 占位特征）在进入 `_grounding` 前已经写好，
        这里不再调用 `set_text_prompt`——否则它会按遗留阈值先 ground 一次，
        再被下面的调用覆盖，回退路径反而最慢。先设置阈值再 grounding，只跑一次。

        ⚠️ 回退本身失败时**不吞异常**：尤其是 OOM——吞掉会让 worker 写出一个
        「成功但 0 检出」的作业，重试与 `oom_guard` 都失效。让异常向上抛，
        由作业级重试/显存保护处理。
        """
        self._ensure_prompt_slots(state)
        self.processor.confidence_threshold = threshold
        state = self.processor._forward_grounding(state)
        state["presence"] = None
        return state

    @staticmethod
    def _to_detections(state: dict[str, Any], label: str) -> list[Detection]:
        masks = state.get("masks")
        boxes = state.get("boxes")
        scores = state.get("scores")
        presence = state.get("presence")

        if boxes is None or len(boxes) == 0:
            return []

        masks_np = masks.detach().float().cpu().numpy() if masks is not None else None
        boxes_np = boxes.detach().float().cpu().numpy()
        scores_np = scores.detach().float().cpu().numpy()

        out: list[Detection] = []
        for i in range(len(boxes_np)):
            mask = None
            if masks_np is not None:
                m = masks_np[i]
                # state["masks"] 是 (N, 1, H, W)（interpolate 前 unsqueeze 过），
                # 这里剥掉多余的维度，得到 (H, W)。
                # 不剥的话后续 mask_to_polygon / RLE 编码都会因为 3D 输入报错。
                while m.ndim > 2:
                    m = m[0]
                mask = m > 0.5
            out.append(
                Detection(
                    bbox=tuple(float(v) for v in boxes_np[i][:4]),  # type: ignore[arg-type]
                    score=float(scores_np[i]),
                    mask=mask,
                    label=label,
                    presence=presence,
                )
            )
        return out

    # ------------------------------------------------------------------ #
    # 对外推理接口
    # ------------------------------------------------------------------ #

    def annotate(
        self,
        image,
        *,
        text: str = "",
        confidence: float = 0.5,
        label: str = "",
        cache_key: str | None = None,
        cache_pool: Literal["interactive", "job"] = "interactive",
        reset: bool = True,
        timings: dict[str, Any] | None = None,
    ) -> list[Detection]:
        """文本提示：分割出图中该概念的全部实例。

        ``timings`` 传入时原地累加各阶段耗时（秒），供 benchmark 拆解：
        load / encode / text / grounding / postprocess / total。
        每次调用只执行一次 grounding（文本编码单独做）。
        """
        t_all = self._mark(timings)
        t = self._mark(timings)
        self.load()
        self._acc(timings, "load_s", t)

        cached = self._encode_cache_hit(cache_key, cache_pool)
        t = self._mark(timings)
        state = self.encode(image, cache_key=cache_key, cache_pool=cache_pool)
        self._acc(timings, "encode_s", t)
        if timings is not None:
            timings["encode_calls"] = int(timings.get("encode_calls", 0)) + 1
            timings["encode_hits"] = int(timings.get("encode_hits", 0)) + int(cached)
            timings["encode_cached"] = bool(cached)

        with self._lock, self._autocast():
            if reset:
                self.processor.reset_all_prompts(state)
            if text:
                self._ensure_prompt_slots(state)
                t = self._mark(timings)
                self._encode_text(state, text, timings)
                self._acc(timings, "text_s", t)

                t = self._mark(timings)
                state = self._grounding(state, confidence)
                self._acc(timings, "grounding_s", t)
                if timings is not None:
                    timings["grounding_calls"] = int(
                        timings.get("grounding_calls", 0)
                    ) + 1
            else:
                state["masks"] = state["boxes"] = state["scores"] = None
                if timings is not None:
                    timings["total_s"] = round(time.perf_counter() - t_all, 4)
                return []

        t = self._mark(timings)
        dets = self._to_detections(state, label or text)
        self._acc(timings, "postprocess_s", t)
        if timings is not None:
            timings["total_s"] = round(time.perf_counter() - t_all, 4)
        return dets

    def annotate_with_boxes(
        self,
        image,
        *,
        boxes: list[tuple[float, float, float, float, bool]],
        text: str = "",
        confidence: float = 0.5,
        label: str = "",
        cache_key: str | None = None,
        cache_pool: Literal["interactive", "job"] = "interactive",
        timings: dict[str, Any] | None = None,
    ) -> list[Detection]:
        """框提示（正/负样本）。

        ⚠️ 坐标是**本图**归一化 cxcywh。跨图搬运框只在同机位序列下有意义，
        跨图迁移请用文本提示。``timings`` 语义与 ``annotate`` 相同。
        """
        # 历史上「没有框也没有文本」会什么都不跑、返回空结果；保持该语义，
        # 避免用 dummy geometric prompt 跑出无意义的检出。
        if not boxes and not text:
            return []
        t_all = self._mark(timings)
        t = self._mark(timings)
        self.load()
        self._acc(timings, "load_s", t)

        cached = self._encode_cache_hit(cache_key, cache_pool)
        t = self._mark(timings)
        state = self.encode(image, cache_key=cache_key, cache_pool=cache_pool)
        self._acc(timings, "encode_s", t)
        if timings is not None:
            timings["encode_calls"] = int(timings.get("encode_calls", 0)) + 1
            timings["encode_hits"] = int(timings.get("encode_hits", 0)) + int(cached)
            timings["encode_cached"] = bool(cached)

        with self._lock, self._autocast():
            self.processor.reset_all_prompts(state)
            self._ensure_prompt_slots(state)
            t = self._mark(timings)
            if text:
                self._encode_text(state, text, timings)
            else:
                self._ensure_visual_text(state, timings)
            # 框挂载也算提示准备；逐框回退的 grounding 会在这里被计数。
            self._append_boxes_bulk(boxes, state, timings=timings)
            self._acc(timings, "text_s", t)

            t = self._mark(timings)
            state = self._grounding(state, confidence)
            self._acc(timings, "grounding_s", t)
            if timings is not None:
                timings["grounding_calls"] = int(
                    timings.get("grounding_calls", 0)
                ) + 1

        t = self._mark(timings)
        dets = self._to_detections(state, label or text)
        self._acc(timings, "postprocess_s", t)
        if timings is not None:
            timings["total_s"] = round(time.perf_counter() - t_all, 4)
        return dets

    def _append_boxes_bulk(
        self, boxes: list[tuple[float, float, float, float, bool]],
        state: dict[str, Any], *,
        timings: dict[str, Any] | None = None,
    ) -> None:
        """一次性把所有框挂到 geometric_prompt 上。

        `add_geometric_prompt` 每调一次就跑一遍 grounding，N 个框就是 N 次前向；
        这里直接批量 append，只跑一次。失败则回退到逐个调用（慢但一定对），
        逐个调用产生的 grounding 数记进 ``timings["grounding_calls"]``。
        """
        import torch

        if not boxes:
            return
        self._ensure_prompt_slots(state)
        self._ensure_visual_text(state, timings)
        coords = [[b[0], b[1], b[2], b[3]] for b in boxes]
        labels = [bool(b[4]) for b in boxes]
        try:
            t_boxes = torch.tensor(coords, device=self.device, dtype=torch.float32).view(1, -1, 4)
            t_labels = torch.tensor(labels, device=self.device, dtype=torch.bool).view(1, -1)
            state["geometric_prompt"].append_boxes(t_boxes, t_labels)
        except Exception as exc:  # noqa: BLE001
            logger.debug("批量 append_boxes 失败(%s)，回退逐框调用", exc)
            for (cx, cy, w, h, is_pos) in boxes:
                self.processor.add_geometric_prompt([cx, cy, w, h], bool(is_pos), state)
                if timings is not None:
                    timings["grounding_calls"] = int(
                        timings.get("grounding_calls", 0)
                    ) + 1

    def refine(
        self,
        image,
        *,
        points: list[tuple[float, float, int]] | None = None,
        boxes: list[tuple[float, float, float, float, bool]] | None = None,
        text: str = "",
        confidence: float = 0.3,
        label: str = "",
        cache_key: str | None = None,
        cache_pool: Literal["interactive", "job"] = "interactive",
    ) -> list[Detection]:
        """交互式精修：用户在画布上点选/拖框后重新分割。

        点坐标是像素 xy，内部转成小框（与 Sam3-AN-main 的做法一致：
        正样本点用小框精确定位，负样本点用稍大的框确保覆盖）。
        """
        self.load()
        w = h = 0
        state = self.encode(image, cache_key=cache_key, cache_pool=cache_pool)
        w, h = state["original_width"], state["original_height"]

        norm_boxes: list[tuple[float, float, float, float, bool]] = []
        for b in boxes or []:
            norm_boxes.append(b)
        for (x, y, is_pos) in points or []:
            half = 15 if is_pos else 30
            x1, y1 = max(0, x - half), max(0, y - half)
            x2, y2 = min(w, x + half), min(h, y + half)
            norm_boxes.append((
                (x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                (x2 - x1) / w, (y2 - y1) / h, bool(is_pos),
            ))

        with self._lock, self._autocast():
            self.processor.reset_all_prompts(state)
            self._ensure_prompt_slots(state)
            if text:
                self._encode_text(state, text)
            else:
                self._ensure_visual_text(state)
            self._append_boxes_bulk(norm_boxes, state)
            state = self._grounding(state, confidence)
        return self._to_detections(state, label)
