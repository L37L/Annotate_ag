"""SAM3 冒烟测试：验证模型能否加载并真正产出分割结果。

用法（必须用 sam3 conda 环境）：
    cd /media/ddc/新加卷/hys/ljf/Annotate_ag
    HF_ENDPOINT=https://hf-mirror.com \
    /home/ddc/miniconda3/envs/sam3/bin/python -m worker.smoke \
        --image /path/to/img.jpg --prompt "ship" --out /tmp/sam3_smoke

产物：
    <out>/overlay.png   框 + mask 叠加图（肉眼确认框对不对）
    <out>/result.json   检测结果（分数、框、面积、presence）
    <out>/report.txt    环境与耗时报告
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path

# 让 worker 与 annotate_ag 两个包都可被导入
_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "backend"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _draw_overlay(image, detections, out_path: Path) -> None:
    """把检测结果画到图上（不依赖 cv2，只用 PIL）。"""
    from PIL import Image, ImageDraw

    vis = image.copy()
    draw = ImageDraw.Draw(vis, "RGBA")

    # mask 半透明填充
    for det in detections:
        if det.mask is None:
            continue
        alpha = (det.mask > 0).astype("uint8") * 90
        if alpha.ndim != 2:            # 保险：理论上 _to_detections 已剥成 2D
            alpha = alpha.reshape(alpha.shape[-2], alpha.shape[-1])
        mask_img = Image.fromarray(alpha)
        if mask_img.size != vis.size:
            mask_img = mask_img.resize(vis.size, Image.NEAREST)
        color = Image.new("RGBA", vis.size, (34, 211, 238, 255))
        vis.paste(color, (0, 0), mask_img)

    draw = ImageDraw.Draw(vis, "RGBA")
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox
        draw.rectangle([x1, y1, x2, y2], outline=(255, 64, 64, 255), width=3)
        tag = f"#{i} {det.score:.2f}"
        draw.rectangle([x1, max(0, y1 - 16), x1 + 8 * len(tag), y1], fill=(255, 64, 64, 200))
        draw.text((x1 + 3, max(0, y1 - 15)), tag, fill=(255, 255, 255, 255))

    vis.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM3 冒烟测试")
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", default="ship")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--out", default="/tmp/sam3_smoke")
    parser.add_argument(
        "--device", default="2080",
        help="设备选择器：名称子串(2080/A6000) | UUID | 索引。默认 2080",
    )
    parser.add_argument("--keep-loaded", action="store_true", help="测完不卸载（观察显存）")
    args = parser.parse_args()

    # 让 worker 模块里的 logger.warning 能显示出来（默认只有 WARNING 以上，
    # 但不配置 basicConfig 的话连 WARNING 都不会输出）
    logging.basicConfig(
        level=logging.INFO,
        format="  [%(levelname)s] %(name)s: %(message)s",
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        report.append(msg)

    # ---------------------------------------------------------------- #
    # 环境检查
    # ---------------------------------------------------------------- #
    import os

    from annotate_ag.config import apply_runtime_env, get_config

    cfg = get_config()
    apply_runtime_env(cfg)  # 必须在 import torch 之前

    import torch

    log(f"torch           : {torch.__version__} (cuda {torch.version.cuda})")
    log(f"cuda available  : {torch.cuda.is_available()}")
    log(f"device count    : {torch.cuda.device_count()}")
    log(f"HF_ENDPOINT     : {os.environ.get('HF_ENDPOINT')}")
    log(f"HF_HOME         : {os.environ.get('HF_HOME')}")

    from worker import device as device_utils

    log("--- 所有可见 GPU（索引已与 nvidia-smi 对齐）---")
    try:
        for g in device_utils.list_gpus():
            log("  " + g.describe())
    except Exception as exc:  # noqa: BLE001
        log(f"  列举 GPU 失败: {exc}")

    gpu = device_utils.resolve_device(args.device)
    log(f"选中设备        : {gpu.describe()}")
    dev_str = device_utils.device_string(gpu)
    log(f"bf16 原生支持    : {'是' if gpu.supports_bf16 else '否（Turing，必须用 fp16）'}")

    img_path = Path(args.image).expanduser().resolve()
    if not img_path.exists():
        log(f"❌ 图片不存在: {img_path}")
        return 2

    # ---------------------------------------------------------------- #
    # 加载模型
    # ---------------------------------------------------------------- #
    from worker.adapters.sam3_adapter import Sam3Adapter, load_image_rgb

    adapter = Sam3Adapter(
        repo_path=cfg.path("paths.sam3_repo"),
        checkpoint=cfg.path("paths.sam3_checkpoint"),
        bpe_path=cfg.get("paths.sam3_bpe"),
        device=dev_str,
        dtype="auto",
        resolution=1008,
        feature_cache_size=2,
    )
    log(f"配置精度        : {adapter.dtype}（auto 表示加载时按算力自动选）")

    t0 = time.time()
    try:
        adapter.load()
    except Exception:
        log("❌ SAM3 加载失败:\n" + traceback.format_exc())
        (out_dir / "report.txt").write_text("\n".join(report), encoding="utf-8")
        return 1
    log(f"实际精度        : {adapter.dtype}")
    log(f"加载耗时        : {time.time() - t0:.1f}s")

    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info(gpu.index)
        log(f"加载后空闲显存  : {free / 1e9:.1f}GB  (占用 {gpu.free_gb - free / 1e9:.1f}GB)")

    # ---------------------------------------------------------------- #
    # 推理
    # ---------------------------------------------------------------- #
    image = load_image_rgb(img_path)
    log(f"图片            : {img_path.name}  {image.size[0]}x{image.size[1]} (EXIF 转正后)")

    t0 = time.time()
    dets = adapter.annotate(
        image, text=args.prompt, confidence=args.confidence,
        label=args.prompt, cache_key="smoke",
    )
    infer_s = time.time() - t0
    log(f"推理耗时        : {infer_s:.2f}s  检出 {len(dets)} 个实例")

    # 第二次（命中特征缓存）—— 这是编辑器交互流畅度的依据
    t0 = time.time()
    adapter.annotate(image, text=args.prompt, confidence=args.confidence,
                     label=args.prompt, cache_key="smoke")
    log(f"缓存命中耗时    : {time.time() - t0:.2f}s  (对比首次 {infer_s:.2f}s)")

    for i, d in enumerate(dets[:10]):
        x1, y1, x2, y2 = d.bbox
        log(f"  #{i} score={d.score:.3f} box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
            f"area={d.area:.0f} presence={d.presence}")

    _draw_overlay(image, dets, out_dir / "overlay.png")
    (out_dir / "result.json").write_text(
        json.dumps({
            "image": str(img_path),
            "prompt": args.prompt,
            "confidence": args.confidence,
            "count": len(dets),
            "infer_seconds": infer_s,
            "dtype": adapter.dtype,
            "detections": [d.to_dict() for d in dets],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"叠加图          : {out_dir / 'overlay.png'}")

    if not args.keep_loaded:
        adapter.unload()
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info(gpu.index)
            log(f"卸载后空闲显存  : {free / 1e9:.1f}GB")

    (out_dir / "report.txt").write_text("\n".join(report), encoding="utf-8")
    log("✅ 冒烟测试通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
