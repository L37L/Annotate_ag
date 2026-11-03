"""本地视觉服务（方案 D）：embedding 常开 + Qwen3-VL 按需加载。

为什么单独一个进程：
  - API 进程不 import torch（现有边界）；
  - SAM3 worker 独占一张卡、显存紧张；视觉服务默认绑 A6000（48GB），
    与 2080 Ti 上的标注 worker 隔离；
  - VLM 首次请求才加载，空闲自动卸载；embedding（2B）常开，用于便宜的
    裁剪-类别相似度打分。

端点：
    GET  /health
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
import importlib.util
import io
import json
import logging
import os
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

from annotate_ag.config import apply_runtime_env, get_config  # noqa: E402
from annotate_ag.services import storage  # noqa: E402
from worker import device as device_utils  # noqa: E402

logger = logging.getLogger("vision.server")

# 必须在 import torch 之前选卡并设置 CUDA_VISIBLE_DEVICES / CUDA_DEVICE_ORDER
device_utils.ensure_cuda_device_order()
_cfg = get_config()
try:
    _GPU = device_utils.resolve_device(_cfg.get("vision.device", "A6000"))
except Exception as exc:  # noqa: BLE001 - 没有 nvidia-smi 时仍允许 CPU 调试
    logger.warning("GPU 选择失败，退回 cuda:0：%s", exc)
    _GPU = None
if _GPU is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _GPU.uuid
    logger.info("视觉服务使用：%s", _GPU.describe())
apply_runtime_env(_cfg)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from annotate_ag.utils import rle as rle_utils  # noqa: E402

# --------------------------------------------------------------------------- #
# 模型状态
# --------------------------------------------------------------------------- #

_EMBEDDER: Any = None
_EMBED_LOCK = threading.RLock()
_VLM: Any = None
_VLM_PROCESSOR: Any = None
_VLM_LOCK = threading.RLock()
_VLM_LAST_ACTIVE = 0.0


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(str(name).lower(), torch.bfloat16)


def _load_embedder() -> Any:
    """加载 Qwen3-VL-Embedding（模型自带 scripts/qwen3_vl_embedding.py）。"""
    model_path = Path(str(_cfg.get("vision.embedding.model", ""))).expanduser()
    if not model_path.exists():
        raise RuntimeError(f"embedding 模型不存在：{model_path}")
    script = model_path / "scripts" / "qwen3_vl_embedding.py"
    if not script.exists():
        raise RuntimeError(f"embedding 脚本不存在：{script}")

    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 embedding 脚本：{script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = getattr(mod, "Qwen3VLEmbedder")
    return cls(
        str(model_path),
        dtype=_dtype(_cfg.get("vision.embedding.dtype", "bfloat16")),
    )


def _ensure_embedder() -> Any:
    global _EMBEDDER
    with _EMBED_LOCK:
        if _EMBEDDER is None:
            logger.info("加载 embedding 模型：%s", _cfg.get("vision.embedding.model"))
            _EMBEDDER = _load_embedder()
            logger.info("embedding 模型就绪")
        return _EMBEDDER


def _load_vlm() -> tuple[Any, Any]:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_path = str(_cfg.get("vision.vlm.model", ""))
    if not Path(model_path).exists():
        raise RuntimeError(f"VLM 模型不存在：{model_path}")
    logger.info("加载 VLM：%s", model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=_dtype(_cfg.get("vision.vlm.dtype", "bfloat16")),
        device_map="cuda:0",
        attn_implementation=str(_cfg.get("vision.vlm.attn_implementation", "sdpa")),
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def _ensure_vlm() -> tuple[Any, Any]:
    global _VLM, _VLM_PROCESSOR
    with _VLM_LOCK:
        if _VLM is None:
            _VLM, _VLM_PROCESSOR = _load_vlm()
            logger.info("VLM 就绪")
        return _VLM, _VLM_PROCESSOR


def _vlm_generate(messages: list[dict], max_new_tokens: int) -> str:
    global _VLM_LAST_ACTIVE
    with _VLM_LOCK:
        model, processor = _ensure_vlm()
        _VLM_LAST_ACTIVE = time.time()
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda:0")
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            )
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def _unload_vlm() -> None:
    global _VLM, _VLM_PROCESSOR
    with _VLM_LOCK:
        if _VLM is None:
            return
        logger.info("空闲卸载 VLM")
        _VLM = None
        _VLM_PROCESSOR = None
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

@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_idle_watchdog, name="vlm-idle", daemon=True).start()
    if bool(_cfg.get("vision.embedding.enabled", True)):
        try:
            _ensure_embedder()
        except Exception as exc:  # noqa: BLE001
            logger.warning("embedding 预加载失败（首次请求再试）：%s", exc)
    yield
    _unload_vlm()


app = FastAPI(title="Annotate_ag Vision Service", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "gpu": _GPU.describe() if _GPU is not None else "cuda:0",
        "embedding": {
            "enabled": bool(_cfg.get("vision.embedding.enabled", True)),
            "loaded": _EMBEDDER is not None,
            "model": str(_cfg.get("vision.embedding.model", "")),
        },
        "vlm": {
            "enabled": bool(_cfg.get("vision.vlm.enabled", True)),
            "loaded": _VLM is not None,
            "model": str(_cfg.get("vision.vlm.model", "")),
            "idle_seconds": int(_cfg.get("vision.vlm.idle_unload_seconds", 600)),
        },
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
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
