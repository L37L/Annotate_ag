"""本地视觉服务（方案 D）：embedding 常开 + Qwen3-VL 按需加载。

为什么单独一个进程：
  - API 进程不 import torch（现有边界）；
  - SAM3 worker 独占一张卡、显存紧张；视觉服务默认绑 A6000（48GB），
    与 2080 Ti 上的标注 worker 隔离；
  - VLM 启动后后台预加载、空闲自动卸载（下次请求从本地 SSD 重载）；
    embedding（2B）常开，用于便宜的
    裁剪-类别相似度打分。

端点：
    GET  /health
    POST /warmup        主动加载 VLM（API 启动 / 打开 Agent 面板时预热）
    POST /score         {image_path|image_b64, box?, texts[], instruction?}
    POST /score_batch   {items:[{image_path|image_b64, box?, texts[]}], instruction?}
    POST /describe      {image_path|image_b64, box?, question?, max_new_tokens?}
    POST /name_crop     {image_path|image_b64, box, candidates[]?, max_new_tokens?}
    POST /verify        {image_path|image_b64, box, class_name, class_name_en?,
                         mask_rle?, max_new_tokens?}

启动：
    PYTHONPATH=. /home/ddc/miniconda3/envs/drop/bin/python worker/vision_server.py \
        --host 127.0.0.1 --port 9102 --device A6000
"""

from __future__ import annotations

import argparse
import base64
import gc
import importlib.util
import io
import json
import logging
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "backend"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from annotate_ag.config import (  # noqa: E402
    apply_runtime_env,
    get_config,
    resolve_local_model_dir,
)
from annotate_ag.services import storage  # noqa: E402
from worker import device as device_utils  # noqa: E402

logger = logging.getLogger("vision.server")

# 必须在 import torch 之前设置 CUDA_DEVICE_ORDER；但不在这里把进程钉死到
# 某一张卡——embedding / VLM 在真正加载时按空闲显存自动选卡，才能换卡重试。
# 若外部设置了 CUDA_VISIBLE_DEVICES，device_utils.list_gpus() 会只返回可见卡。
device_utils.ensure_cuda_device_order()
_cfg = get_config()
_GPU = None
_PREFERRED_EMBED = None
_PREFERRED_VLM = None
for _key, _target in (
    ("vision.embedding.device", "_PREFERRED_EMBED"),
    ("vision.vlm.device", "_PREFERRED_VLM"),
):
    _selector = str(_cfg.get(_key, "auto") or "auto")
    if _selector.strip().lower() in device_utils.AUTO_TOKENS:
        continue
    try:
        _gpu = device_utils.resolve_device(_selector)
        if _target == "_PREFERRED_EMBED":
            _PREFERRED_EMBED = _gpu
        else:
            _PREFERRED_VLM = _gpu
    except Exception as exc:  # noqa: BLE001
        logger.warning("解析 %s=%r 失败，改用 auto：%s", _key, _selector, exc)
try:
    _GPU = device_utils.resolve_device(_cfg.get("vision.device", "auto"))
    logger.info("视觉服务首选卡：%s", _GPU.describe())
except Exception as exc:  # noqa: BLE001 - 没有 nvidia-smi 时仍允许 CPU 调试
    logger.warning("GPU 选择失败，退回 cuda:0：%s", exc)
apply_runtime_env(_cfg)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from annotate_ag.utils import rle as rle_utils  # noqa: E402
from annotate_ag.utils.vision_input import (  # noqa: E402
    DEFAULT_MAX_PIXELS,
    cap_message_images,
)

# --------------------------------------------------------------------------- #
# 模型状态
# --------------------------------------------------------------------------- #

_EMBEDDER: Any = None
_EMBED_LOCK = threading.RLock()
_EMBED_DEVICE: device_utils.GpuInfo | None = None
_EMBED_DTYPE = ""
_EMBED_LAST_ERROR = ""
_VLM: Any = None
_VLM_PROCESSOR: Any = None
_VLM_DEVICE = ""
_VLM_DTYPE = ""
_VLM_LOCK = threading.RLock()
_VLM_LAST_ACTIVE = 0.0
_VLM_LAST_ERROR = ""
_VLM_LOADING = False
_VLM_LOAD_SECONDS = 0.0


def _embedding_model_path() -> Path:
    return resolve_local_model_dir(
        _cfg.get("vision.embedding.model", ""),
        _cfg.get("vision.embedding.local_model"),
    )


def _vlm_model_path() -> Path:
    return resolve_local_model_dir(
        _cfg.get("vision.vlm.model", ""),
        _cfg.get("vision.vlm.local_model"),
    )


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(str(name).lower(), torch.bfloat16)


def _choose_load_device(
    selector: str, *, need_gb: float, dtype: str,
    preferred: device_utils.GpuInfo | None,
    exclude: tuple[str | int, ...] = (),
    min_free_after_gb: float = 1.5,
) -> device_utils.GpuInfo:
    """加载前选卡：auto 用空闲显存；显式 selector 作为首选。"""
    sel = str(selector or "auto").strip()
    if sel.lower() in device_utils.AUTO_TOKENS:
        return device_utils.select_idle_gpu(
            need_gb, dtype=dtype, exclude=exclude,
            min_free_after_gb=min_free_after_gb,
        )
    pinned = device_utils.resolve_device(sel)
    device_utils.check_free_vram_fast(
        pinned.index, need_gb, min_free_after_gb, gpu_name=pinned.name,
    )
    return pinned


def _load_embedder() -> Any:
    """加载 Qwen3-VL-Embedding（模型自带 scripts/qwen3_vl_embedding.py）。

    embedder 内部用 ``torch.device("cuda")``（当前卡），所以先选卡并
    ``torch.cuda.set_device``，再构造。
    """
    global _EMBED_DEVICE, _EMBED_DTYPE, _EMBED_LAST_ERROR
    model_path = _embedding_model_path()
    if not model_path.exists():
        raise RuntimeError(f"embedding 模型不存在：{model_path}")
    script = model_path / "scripts" / "qwen3_vl_embedding.py"
    if not script.exists():
        raise RuntimeError(f"embedding 脚本不存在：{script}")

    selector = str(_cfg.get("vision.embedding.device", "auto"))
    need_gb = float(_cfg.get("vision.embedding.vram_estimate_gb", 3.0))
    dtype_req = str(_cfg.get("vision.embedding.dtype", "auto"))
    try:
        gpu = _choose_load_device(
            selector, need_gb=need_gb, dtype=dtype_req,
            preferred=_PREFERRED_EMBED,
        )
        dtype_name = device_utils.resolve_dtype(gpu, dtype_req)
        torch.cuda.set_device(gpu.index)
        _EMBED_DEVICE = gpu
        _EMBED_DTYPE = dtype_name
        _EMBED_LAST_ERROR = ""
        logger.info(
            "加载 embedding：设备 cuda:%d（%s），dtype=%s",
            gpu.index, gpu.name, dtype_name,
        )
        spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", script)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载 embedding 脚本：{script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = getattr(mod, "Qwen3VLEmbedder")
        return cls(str(model_path), dtype=_dtype(dtype_name))
    except Exception as exc:  # noqa: BLE001
        _EMBED_LAST_ERROR = str(exc)
        raise


def _ensure_embedder() -> Any:
    global _EMBEDDER
    with _EMBED_LOCK:
        if _EMBEDDER is None:
            logger.info("加载 embedding 模型：%s", _embedding_model_path())
            _EMBEDDER = _load_embedder()
            logger.info("embedding 模型就绪")
        return _EMBEDDER


def _load_vlm() -> tuple[Any, Any]:
    global _VLM_DEVICE, _VLM_DTYPE, _VLM_LAST_ERROR
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_path = str(_vlm_model_path())
    if not Path(model_path).exists():
        raise RuntimeError(f"VLM 模型不存在：{model_path}")

    selector = str(_cfg.get("vision.vlm.device", "auto"))
    need_gb = float(_cfg.get("vision.vlm.vram_estimate_gb", 10.0))
    min_after = float(_cfg.get("vision.vlm.min_free_after_gb", 1.5))
    dtype_req = str(_cfg.get("vision.vlm.dtype", "auto"))
    attempts = max(1, int(_cfg.get("vision.vlm.max_load_attempts", 3)))
    auto = selector.strip().lower() in device_utils.AUTO_TOKENS
    exclude: list[str | int] = []
    last_error: Exception | None = None

    for attempt in range(attempts):
        gpu = None
        try:
            gpu = _choose_load_device(
                selector, need_gb=need_gb, dtype=dtype_req,
                preferred=_PREFERRED_VLM, exclude=tuple(exclude),
                min_free_after_gb=min_after,
            )
            dtype_name = device_utils.resolve_dtype(gpu, dtype_req)
            logger.info(
                "加载 VLM：%s -> cuda:%d（%s），dtype=%s，尝试 %d/%d",
                model_path, gpu.index, gpu.name, dtype_name,
                attempt + 1, attempts,
            )
            # 先按 CPU 加载，再整体搬到选中的卡。关键是先 set_device：
            # 请求在 FastAPI 线程池里执行，线程的当前卡默认是 cuda:0；
            # 跨卡 .to() 会走很慢的 staging（实测 8GB 加载几十秒、生成慢 10 倍）。
            torch.cuda.set_device(gpu.index)
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                dtype=_dtype(dtype_name),
                low_cpu_mem_usage=True,
                attn_implementation=str(
                    _cfg.get("vision.vlm.attn_implementation", "sdpa")
                ),
            )
            model = model.to(f"cuda:{gpu.index}").eval()
            processor = AutoProcessor.from_pretrained(model_path)
            try:
                places = sorted({str(p.device) for p in model.parameters()})
                dtypes = sorted({str(p.dtype) for p in model.parameters()})
                logger.info("VLM 参数分布：device=%s dtype=%s", places, dtypes)
            except Exception:  # noqa: BLE001 - 仅诊断
                pass
            _VLM_DEVICE = f"cuda:{gpu.index}"
            _VLM_DTYPE = dtype_name
            _VLM_LAST_ERROR = ""
            return model, processor
        except torch.OutOfMemoryError as exc:
            last_error = exc
            if gpu is not None:
                exclude.append(gpu.uuid or gpu.index)
            logger.warning(
                "VLM 加载 OOM（cuda:%s），清理后重试：%s",
                getattr(gpu, "index", "?"), exc,
            )
            torch.cuda.empty_cache()
            gc.collect()
            if not auto:
                break
        except Exception as exc:  # noqa: BLE001 - 模型/参数错误不重试
            last_error = exc
            logger.warning("VLM 加载失败：%s", exc)
            if auto and "out of memory" in str(exc).lower():
                if gpu is not None:
                    exclude.append(gpu.uuid or gpu.index)
                torch.cuda.empty_cache()
                gc.collect()
                continue
            torch.cuda.empty_cache()
            gc.collect()
            break

    _VLM_LAST_ERROR = str(last_error) if last_error else "VLM 加载失败"
    raise RuntimeError(_VLM_LAST_ERROR)


def _ensure_vlm() -> tuple[Any, Any]:
    global _VLM, _VLM_PROCESSOR, _VLM_LOADING, _VLM_LOAD_SECONDS
    global _VLM_LAST_ACTIVE
    with _VLM_LOCK:
        if _VLM is None:
            _VLM_LOADING = True
            started = time.time()
            try:
                _VLM, _VLM_PROCESSOR = _load_vlm()
                _VLM_LOAD_SECONDS = round(time.time() - started, 2)
                _VLM_LAST_ACTIVE = time.time()
                logger.info(
                    "VLM 就绪（%s，加载 %.1fs，权重 %s）",
                    _VLM_DEVICE, _VLM_LOAD_SECONDS, _vlm_model_path(),
                )
            finally:
                _VLM_LOADING = False
        return _VLM, _VLM_PROCESSOR


def _vlm_generate(messages: list[dict], max_new_tokens: int) -> str:
    global _VLM_LAST_ACTIVE
    # 12MP 整图在 Qwen3-VL 的默认预处理下约 4.9 万视觉 token，单次查验
    # 会从秒级涨到分钟级；按像素预算缩小后再送模型（只缩小、不放大）。
    max_pixels = int(_cfg.get("vision.vlm.max_pixels",
                              DEFAULT_MAX_PIXELS) or 0)
    before = [
        item["image"].size
        for msg in messages for item in (msg.get("content") or [])
        if isinstance(item, dict) and item.get("type") == "image"
        and isinstance(item.get("image"), Image.Image)
    ]
    messages = cap_message_images(messages, max_pixels)
    if before:
        after = [
            item["image"].size
            for msg in messages for item in (msg.get("content") or [])
            if isinstance(item, dict) and item.get("type") == "image"
            and isinstance(item.get("image"), Image.Image)
        ]
        if before != after:
            logger.debug(
                "VLM 输入缩图 %s -> %s（max_pixels=%d）",
                before, after, max_pixels,
            )
    with _VLM_LOCK:
        try:
            model, processor = _ensure_vlm()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503, detail=f"VLM 不可用：{exc}",
            ) from exc
        _VLM_LAST_ACTIVE = time.time()
        t_pre = time.time()
        device = _VLM_DEVICE or "cuda:0"
        # FastAPI 的同步端点在线程池里跑；每个线程的当前卡默认是 cuda:0。
        # 不设当前卡时，往 cuda:N 的 .to() 会走跨卡 staging，实测慢 10 倍。
        try:
            torch.cuda.set_device(torch.device(device))
        except Exception:  # noqa: BLE001 - 保持原行为
            pass
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(device)
        input_tokens = int(inputs["input_ids"].shape[1])
        t_gen = time.time()
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                use_cache=True,
            )
        t_done = time.time()
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        log = logger.info if t_done - t_gen >= 5 else logger.debug
        log(
            "VLM 生成：预处理 %.1fs，推理 %.1fs（输入 %d token，输出 %d token）",
            t_gen - t_pre, t_done - t_gen, input_tokens, int(new_tokens.shape[1]),
        )
        return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def _unload_vlm() -> None:
    global _VLM, _VLM_PROCESSOR, _VLM_DEVICE, _VLM_DTYPE
    with _VLM_LOCK:
        if _VLM is None:
            return
        logger.info("空闲卸载 VLM（%s）", _VLM_DEVICE or "?")
        _VLM = None
        _VLM_PROCESSOR = None
        _VLM_DEVICE = ""
        _VLM_DTYPE = ""
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _idle_watchdog() -> None:
    while True:
        time.sleep(30)
        idle = int(_cfg.get("vision.vlm.idle_unload_seconds", 600))
        if idle <= 0 or _VLM is None:
            continue
        with _VLM_LOCK:
            if _VLM is not None and time.time() - _VLM_LAST_ACTIVE > idle:
                _unload_vlm()


# --------------------------------------------------------------------------- #
# 图像 / 请求辅助
# --------------------------------------------------------------------------- #

class ImageBoxIn(BaseModel):
    image_path: str | None = None
    image_b64: str | None = None
    box: list[float] | None = None


class ScoreIn(ImageBoxIn):
    texts: list[str] = Field(default_factory=list)
    instruction: str = ""


class ScoreItem(ImageBoxIn):
    texts: list[str] = Field(default_factory=list)


class ScoreBatchIn(BaseModel):
    items: list[ScoreItem] = Field(default_factory=list)
    instruction: str = ""


class DescribeIn(ImageBoxIn):
    question: str = ""
    max_new_tokens: int = 256


class NameCropIn(ImageBoxIn):
    candidates: list[str] = Field(default_factory=list)
    max_new_tokens: int = 160


class VerifyIn(ImageBoxIn):
    class_name: str = ""
    class_name_en: str = ""
    mask_rle: dict[str, Any] | None = None
    full_image: bool = False
    max_new_tokens: int = 160


def _load_image(req: ImageBoxIn) -> Image.Image:
    if req.image_b64:
        try:
            raw = base64.b64decode(req.image_b64.split(",")[-1])
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"image_b64 解析失败：{exc}") from exc
    if not req.image_path:
        raise HTTPException(status_code=400, detail="需要 image_path 或 image_b64")
    try:
        path = storage.resolve_under_roots(req.image_path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"图片不存在：{path}")
    try:
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"图片读取失败：{exc}") from exc


def _crop_box(img: Image.Image, box: list[float] | None) -> tuple[Image.Image, tuple[int, int, int, int]]:
    w, h = img.size
    if not box:
        return img, (0, 0, w, h)
    if len(box) < 4:
        raise HTTPException(status_code=400, detail="box 需要 4 个数值")
    x1, y1, x2, y2 = (int(round(float(v))) for v in box[:4])
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(x1 + 1, min(x2, w)), max(y1 + 1, min(y2, h))
    return img.crop((x1, y1, x2, y2)), (x1, y1, x2, y2)


def _overlay_mask(crop: Image.Image, mask_rle: dict | None,
                  box: tuple[int, int, int, int], full_size: tuple[int, int]) -> Image.Image:
    if not mask_rle:
        return crop
    try:
        mask = rle_utils.decode(mask_rle)
    except Exception:  # noqa: BLE001
        return crop
    x1, y1, x2, y2 = box
    if mask.shape != (full_size[1], full_size[0]):
        return crop
    m = mask[y1:y2, x1:x2]
    arr = np.array(crop).astype(np.float32)
    if m.shape != arr.shape[:2]:
        return crop
    green = np.array([0.0, 255.0, 0.0], dtype=np.float32)
    arr[m] = arr[m] * 0.55 + green * 0.45
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def _parse_json_object(text: str) -> dict[str, Any]:
    """从 VLM 回复里尽量提取一个 JSON 对象。"""
    if not text:
        return {}
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lstrip().lower().startswith("json"):
            cleaned = cleaned.lstrip()[4:]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        val = json.loads(cleaned[start:end + 1])
        return val if isinstance(val, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _verdict(value: Any) -> str:
    v = str(value or "").strip().lower()
    if v in {"accept", "accepted", "yes", "true", "correct", "是", "对", "正确"}:
        return "accept"
    if v in {"reject", "rejected", "no", "false", "incorrect", "否", "错", "错误"}:
        return "reject"
    return "uncertain"


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

def _preload_vlm() -> None:
    """启动后在后台预加载 VLM（不阻塞视觉服务对外提供 embedding）。"""
    started = time.time()
    try:
        _ensure_vlm()
        logger.info("VLM 启动预加载完成：%.1fs", time.time() - started)
    except Exception as exc:  # noqa: BLE001 - 首次请求会重试
        logger.warning("VLM 启动预加载失败（首次请求再试）：%s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_idle_watchdog, name="vlm-idle", daemon=True).start()
    if bool(_cfg.get("vision.embedding.enabled", True)):
        try:
            _ensure_embedder()
        except Exception as exc:  # noqa: BLE001
            logger.warning("embedding 预加载失败（首次请求再试）：%s", exc)
    if bool(_cfg.get("vision.vlm.enabled", True)) and bool(
        _cfg.get("vision.vlm.warmup_on_startup", True)
    ):
        threading.Thread(
            target=_preload_vlm, name="vlm-prewarm", daemon=True,
        ).start()
    yield
    _unload_vlm()


app = FastAPI(title="Annotate_ag Vision Service", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    embed_enabled = bool(_cfg.get("vision.embedding.enabled", True))
    vlm_enabled = bool(_cfg.get("vision.vlm.enabled", True))
    return {
        "status": "ok",
        "gpu": _GPU.describe() if _GPU is not None else "auto",
        "embedding": {
            "enabled": embed_enabled,
            "available": bool(embed_enabled and not _EMBED_LAST_ERROR),
            "loaded": _EMBEDDER is not None,
            "device": _EMBED_DEVICE.describe() if _EMBED_DEVICE else None,
            "dtype": _EMBED_DTYPE or None,
            "last_error": _EMBED_LAST_ERROR,
            "model": str(_embedding_model_path()),
        },
        "vlm": {
            "enabled": vlm_enabled,
            "available": bool(vlm_enabled and not _VLM_LAST_ERROR),
            "loaded": _VLM is not None,
            "loading": bool(_VLM_LOADING),
            "load_seconds": _VLM_LOAD_SECONDS or None,
            "device": _VLM_DEVICE or None,
            "dtype": _VLM_DTYPE or None,
            "last_error": _VLM_LAST_ERROR,
            "model": str(_vlm_model_path()),
            "idle_seconds": int(_cfg.get("vision.vlm.idle_unload_seconds", 600)),
        },
    }


@app.post("/warmup")
def warmup() -> dict:
    """主动加载 VLM。API 启动/打开 Agent 面板时调用，避免首次 inspect 等 1 分钟。"""
    global _VLM_LAST_ACTIVE
    if not bool(_cfg.get("vision.vlm.enabled", True)):
        return {"ok": True, "skipped": "vision.vlm.enabled=false"}
    t0 = time.time()
    try:
        _ensure_vlm()
    except Exception as exc:  # noqa: BLE001 - 显存不足等按 503 返回
        raise HTTPException(
            status_code=503, detail=f"VLM 预热失败：{exc}",
        ) from exc
    _VLM_LAST_ACTIVE = time.time()
    return {
        "ok": True,
        "seconds": round(time.time() - t0, 2),
        "device": _VLM_DEVICE or None,
    }


@app.post("/score")
def score(req: ScoreIn) -> dict:
    texts = [t.strip() for t in req.texts if t and t.strip()][:64]
    if not texts:
        raise HTTPException(status_code=400, detail="texts 不能为空")
    img = _load_image(req)
    crop, _ = _crop_box(img, req.box)
    instruction = req.instruction or str(
        _cfg.get("vision.embedding.instruction",
                 "Represent the image or text for zero-shot classification.")
    )
    inputs = [{"image": crop, "instruction": instruction}]
    inputs += [{"text": t, "instruction": instruction} for t in texts]
    with _EMBED_LOCK:
        emb = _ensure_embedder().process(inputs)
    sims = (emb[0] @ emb[1:].T).float().cpu().tolist()
    pairs = sorted(
        ({"text": t, "score": round(float(s), 4)} for t, s in zip(texts, sims)),
        key=lambda x: x["score"], reverse=True,
    )
    return {"scores": pairs, "top": pairs[0] if pairs else None, "available": True}


@app.post("/score_batch")
def score_batch(req: ScoreBatchIn) -> dict:
    """批量裁剪-文本打分。probe 一次给十几张图用，比逐条 HTTP 便宜。"""
    items = [it for it in req.items if it.texts][:32]
    if not items:
        return {"results": [], "available": True}
    instruction = req.instruction or str(
        _cfg.get("vision.embedding.instruction",
                 "Represent the image or text for zero-shot classification.")
    )
    # 去重文本，所有图片 + 所有文本一次前向
    unique_texts: list[str] = []
    for it in items:
        for t in it.texts[:16]:
            t = t.strip()
            if t and t not in unique_texts:
                unique_texts.append(t)
    crops: list[Image.Image] = []
    for it in items:
        img = _load_image(it)
        crop, _ = _crop_box(img, it.box)
        crops.append(crop)

    inputs = [{"image": c, "instruction": instruction} for c in crops]
    inputs += [{"text": t, "instruction": instruction} for t in unique_texts]
    with _EMBED_LOCK:
        emb = _ensure_embedder().process(inputs)
    n_img = len(crops)
    img_emb = emb[:n_img]
    text_emb = emb[n_img:]
    text_index = {t: i for i, t in enumerate(unique_texts)}
    results = []
    for i, it in enumerate(items):
        scores = []
        for t in it.texts[:16]:
            t = t.strip()
            if not t:
                continue
            j = text_index.get(t)
            if j is None:
                continue
            scores.append({
                "text": t,
                "score": round(float((img_emb[i] @ text_emb[j]).item()), 4),
            })
        scores.sort(key=lambda x: x["score"], reverse=True)
        results.append({"scores": scores, "top": scores[0] if scores else None})
    return {"results": results, "available": True}


@app.post("/describe")
def describe(req: DescribeIn) -> dict:
    img = _load_image(req)
    crop, _ = _crop_box(img, req.box)
    question = req.question.strip() or "用一句中文描述这张图里有什么，重点说明主要目标。"
    text = _vlm_generate(
        [{"role": "user", "content": [
            {"type": "image", "image": crop},
            {"type": "text", "text": question},
        ]}],
        max_new_tokens=max(32, min(int(req.max_new_tokens), 512)),
    )
    return {"text": text, "model": "qwen3-vl", "available": True}


@app.post("/name_crop")
def name_crop(req: NameCropIn) -> dict:
    img = _load_image(req)
    crop, _ = _crop_box(img, req.box)
    candidates = [c.strip() for c in req.candidates if c and c.strip()][:20]

    cand_scores: list[dict] = []
    if candidates:
        instruction = str(_cfg.get("vision.embedding.instruction",
                                    "Represent the image or text for zero-shot classification."))
        inputs = [{"image": crop, "instruction": instruction}]
        inputs += [{"text": t, "instruction": instruction} for t in candidates]
        with _EMBED_LOCK:
            emb = _ensure_embedder().process(inputs)
        sims = (emb[0] @ emb[1:].T).float().cpu().tolist()
        cand_scores = sorted(
            ({"text": t, "score": round(float(s), 4)} for t, s in zip(candidates, sims)),
            key=lambda x: x["score"], reverse=True,
        )

    hint = ""
    if candidates:
        hint = "优先从这些候选类别中选择（英文/中文均可）：" + "、".join(candidates) + "。"
    prompt = (
        "这是从一张图里裁剪出的区域。请判断里面主要是什么目标或类别。"
        + hint
        + "只返回 JSON："
        '{"name_en":"英文类别名","name_zh":"中文类别名","confidence":0到1,"reason":"一句话"}'
    )
    raw = _vlm_generate(
        [{"role": "user", "content": [
            {"type": "image", "image": crop},
            {"type": "text", "text": prompt},
        ]}],
        max_new_tokens=max(48, min(int(req.max_new_tokens), 512)),
    )
    parsed = _parse_json_object(raw)
    return {
        "name_en": str(parsed.get("name_en") or parsed.get("name") or ""),
        "name_zh": str(parsed.get("name_zh") or parsed.get("name") or ""),
        "confidence": float(parsed.get("confidence") or 0.0),
        "reason": str(parsed.get("reason") or ""),
        "candidates": cand_scores,
        "raw": raw,
        "model": "qwen3-vl",
        "available": True,
    }


@app.post("/verify")
def verify(req: VerifyIn) -> dict:
    img = _load_image(req)
    full_size = img.size
    if req.full_image:
        # 整图视图：用于判断「mask 有没有漏掉目标」，不能被裁剪框限制
        crop = img
        box = (0, 0, full_size[0], full_size[1])
    else:
        crop, box = _crop_box(img, req.box)
    crop = _overlay_mask(crop, req.mask_rle, box, full_size)

    cls = (req.class_name or "").strip()
    cls_en = (req.class_name_en or cls).strip()
    if not cls and not cls_en:
        raise HTTPException(status_code=400, detail="需要 class_name 或 class_name_en")

    if req.full_image:
        prompt = (
            f"这是整幅图（若有绿色覆盖，表示当前预测的「{cls or cls_en}」mask）。"
            f"请判断绿色覆盖是否完整：画面里还有哪些明显的「{cls or cls_en}」区域"
            "没有被绿色覆盖？如果没有绿色覆盖，则直接说明画面里的目标分布。"
            "只返回 JSON："
            '{"verdict":"accept|reject|uncertain","coverage_issues":["简短描述",...],'
            '"confidence":0到1,"reason":"一句话"}'
        )
    else:
        prompt = (
            f"这是从图中裁剪出的区域（若有绿色覆盖，表示待检查的 mask）。"
            f"请判断它是否主要是「{cls or cls_en}」（英文：{cls_en}）。"
            "只返回 JSON："
            '{"verdict":"accept|reject|uncertain","confidence":0到1,"reason":"一句话"}'
        )
    raw = _vlm_generate(
        [{"role": "user", "content": [
            {"type": "image", "image": crop},
            {"type": "text", "text": prompt},
        ]}],
        max_new_tokens=max(48, min(int(req.max_new_tokens), 512)),
    )
    parsed = _parse_json_object(raw)
    issues = parsed.get("coverage_issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]

    # embedding 作为便宜的辅助证据
    texts = [t for t in {cls_en, cls, "background / other"} if t]
    clip_scores: list[dict] = []
    try:
        instruction = str(_cfg.get("vision.embedding.instruction",
                                    "Represent the image or text for zero-shot classification."))
        inputs = [{"image": crop, "instruction": instruction}]
        inputs += [{"text": t, "instruction": instruction} for t in texts]
        with _EMBED_LOCK:
            emb = _ensure_embedder().process(inputs)
        sims = (emb[0] @ emb[1:].T).float().cpu().tolist()
        clip_scores = sorted(
            ({"text": t, "score": round(float(s), 4)} for t, s in zip(texts, sims)),
            key=lambda x: x["score"], reverse=True,
        )
    except Exception:  # noqa: BLE001 - embedding 失败不影响 VLM 结论
        logger.debug("verify 的 embedding 打分失败", exc_info=True)

    return {
        "verdict": _verdict(parsed.get("verdict")),
        "confidence": float(parsed.get("confidence") or 0.0),
        "reason": str(parsed.get("reason") or ""),
        "coverage_issues": [str(x)[:200] for x in issues][:5],
        "clip_scores": clip_scores,
        "full_image": bool(req.full_image),
        "raw": raw,
        "model": "qwen3-vl",
        "available": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9102)
    ap.add_argument("--device", default="", help="覆盖 vision.device（名称子串/UUID）")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args()
    if args.device:
        # 重新选卡需要重启进程；这里只提示
        logger.warning("--device 只在进程启动前通过 vision.device 生效，当前已选：%s",
                       _GPU.describe() if _GPU is not None else "cuda:0")
    import faulthandler
    import signal

    import uvicorn

    # 视觉服务自己的 logger 之前没有 handler，加载/换卡/生成耗时全被丢掉，
    # 出问题只能靠 uvicorn 的 access log。这里和 worker.server 保持一致。
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
        logger.info("收到 SIGUSR1 时打印所有线程栈（排查卡顿用）")
    except Exception:  # noqa: BLE001 - 诊断功能失败不影响服务
        pass
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
