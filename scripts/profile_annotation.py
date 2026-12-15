#!/usr/bin/env python
"""单图标注耗时拆解：image encoder / text / grounding / 后处理 / 序列化。

目的：回答「一张图到底慢在哪」——不是换 TensorRT 之前靠猜，而是先把
``annotate_image`` 的各阶段量出来。脚本直接加载 SAM3（不走 API / worker），
适合在 worker 空闲时跑；每轮重复调用，结果写 JSON 并打印表格。

用法（drop 环境，与 worker 相同）：

    python scripts/profile_annotation.py \
        --images /path/a.jpg /path/b.jpg --prompt car --repeats 3

    # 同图多提示词：量化 image encoder 缓存复用（car → vehicle 时 encode 命中）
    python scripts/profile_annotation.py --images /path/a.jpg \
        --prompts car,vehicle,automobile --repeats 2 --cache-key

    # 分块模式
    python scripts/profile_annotation.py --images /path/a.jpg --prompt buoy --tiling on

注意：默认不复用 backbone 缓存，模拟批量任务里「每类一张图跑一次」的真实成本；
加 ``--cache-key`` 后第二次起命中 LRU，用来看多类别任务的理论收益。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "backend"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STAGE_KEYS = (
    "load_s", "encode_s", "text_s", "grounding_s",
    "postprocess_s", "nms_s", "preprocess_s",
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="单图标注耗时拆解")
    parser.add_argument("--images", nargs="+", required=True, help="图片路径")
    parser.add_argument("--prompt", default="car", help="默认提示词")
    parser.add_argument(
        "--prompts", default="",
        help="逗号分隔的多个提示词（覆盖 --prompt，用于测 encoder 缓存复用）",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1, help="预热轮数（不计入结果）")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--tiling", choices=("off", "on"), default="off")
    parser.add_argument(
        "--cache-key", action="store_true",
        help="同一张图复用 backbone 特征（模拟多类别任务/交互式）",
    )
    parser.add_argument(
        "--cache-pool", choices=("interactive", "job"), default="interactive",
        help="特征缓存池；批量任务复用编码用 job",
    )
    parser.add_argument(
        "--clear-job-cache", action="store_true",
        help="每张图开始前清空 job 池（测冷启动/换图成本）",
    )
    parser.add_argument("--out", default="", help="结果 JSON 路径")
    return parser.parse_args(argv)


def _build_runtime(cfg) -> Any:
    from worker.adapters.sam3_adapter import Sam3Adapter
    from worker.runtime import Runtime

    devices = cfg.get("worker.devices") or ["auto"]
    selector = devices[0] if isinstance(devices, list) else devices
    runtime = Runtime(
        device_selector=selector,
        idle_unload_seconds=0,
        dtype=str(cfg.get("worker.dtype", "auto")),
        allow_device_failover=True,
        worker_id="profile",
    )
    runtime.register("sam3", lambda: Sam3Adapter(
        repo_path=cfg.path("paths.sam3_repo"),
        checkpoint=cfg.path("paths.sam3_checkpoint"),
        bpe_path=cfg.get("paths.sam3_bpe"),
        device=runtime.device,
        dtype=runtime.dtype,
        resolution=1008,
        feature_cache_size=int(cfg.get("worker.feature_cache_size", 12)),
        job_feature_cache_size=int(
            cfg.get("worker.job_feature_cache_size", 12)
        ),
        text_cache_size=int(cfg.get("worker.text_cache_size", 32)),
    ))
    return runtime


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    from annotate_ag.config import get_config
    from worker.adapters.sam3_adapter import load_image_rgb
    from worker.ops.annotate_batch import annotate_image, serialize_detections

    cfg = get_config()
    runtime = _build_runtime(cfg)
    adapter = runtime.get("sam3")
    prompts = (
        [p.strip() for p in args.prompts.split(",") if p.strip()]
        or [args.prompt]
    )
    tiling = (
        {"enabled": True, "grid": [2, 2], "overlap": 0.2}
        if args.tiling == "on" else {"enabled": False}
    )

    print(
        f"设备：{runtime.gpu.describe()}  dtype={runtime.dtype}  "
        f"tiling={args.tiling}  cache_key={args.cache_key}  "
        f"cache_pool={args.cache_pool}",
        flush=True,
    )

    runs: list[dict[str, Any]] = []
    for image_path in args.images:
        if args.clear_job_cache and hasattr(adapter, "clear_job_cache"):
            adapter.clear_job_cache()
        image = load_image_rgb(image_path)
        width, height = image.size
        cache_key = str(image_path) if args.cache_key else None
        print(f"\n== {image_path} ({width}x{height}) ==", flush=True)

        for prompt in prompts:
            # 预热：排除模型加载/首次 kernel 编译；不计入结果
            for _ in range(max(0, args.warmup)):
                annotate_image(
                    adapter, image, text=prompt, confidence=args.confidence,
                    label=prompt, cache_key=cache_key,
                    cache_pool=args.cache_pool, tiling=dict(tiling),
                )
            for i in range(args.repeats):
                dets, times = annotate_image(
                    adapter, image, text=prompt, confidence=args.confidence,
                    label=prompt, cache_key=cache_key,
                    cache_pool=args.cache_pool, tiling=dict(tiling),
                )
                t_ser = time.perf_counter()
                records, _rles = serialize_detections(
                    dets, width=width, height=height,
                )
                serialize_s = round(time.perf_counter() - t_ser, 4)
                runs.append({
                    "image": str(image_path),
                    "width": width, "height": height,
                    "prompt": prompt,
                    "repeat": i,
                    "detections": len(records),
                    **{key: float(times.get(key, 0.0) or 0.0) for key in STAGE_KEYS},
                    "serialize_s": serialize_s,
                    "total": float(times.get("total", 0.0) or 0.0),
                    "tiles": int(times.get("tiles", 1) or 1),
                    "encode_calls": int(times.get("encode_calls", 0) or 0),
                    "encode_hits": int(times.get("encode_hits", 0) or 0),
                    "text_calls": int(times.get("text_calls", 0) or 0),
                    "text_hits": int(times.get("text_hits", 0) or 0),
                    "grounding_calls": int(times.get("grounding_calls", 0) or 0),
                })

    # 按 (图, 提示词) 汇总
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        groups.setdefault((run["image"], run["prompt"]), []).append(run)
    summary = []
    for (image, prompt), items in groups.items():
        summary.append({
            "image": image,
            "prompt": prompt,
            "runs": len(items),
            "detections": _mean([i["detections"] for i in items]),
            **{key: _mean([i[key] for i in items]) for key in STAGE_KEYS},
            "serialize_s": _mean([i["serialize_s"] for i in items]),
            "total_s": _mean([i["total"] for i in items]),
            "encode_calls": _mean([i["encode_calls"] for i in items]),
            "encode_hits": _mean([i["encode_hits"] for i in items]),
            "text_calls": _mean([i["text_calls"] for i in items]),
            "text_hits": _mean([i["text_hits"] for i in items]),
            "grounding_calls": _mean([i["grounding_calls"] for i in items]),
        })

    header = (
        f"{'image':32} {'prompt':12} {'total':>7} {'encode':>7} {'text':>7} "
        f"{'ground':>7} {'post':>7} {'nms':>6} {'serial':>7} {'gnd#':>5} "
        f"{'txtHit':>6}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for row in summary:
        name = Path(row["image"]).name[:31]
        txt_calls = row.get("text_calls") or 0
        txt_hit = (row.get("text_hits") or 0) / txt_calls if txt_calls else 0.0
        print(
            f"{name:32} {row['prompt'][:11]:12} "
            f"{row['total_s']:7.3f} {row['encode_s']:7.3f} {row['text_s']:7.3f} "
            f"{row['grounding_s']:7.3f} {row['postprocess_s']:7.3f} "
            f"{row['nms_s']:6.3f} {row['serialize_s']:7.3f} "
            f"{row['grounding_calls']:5.1f} {txt_hit:6.2f}"
        )
    print("=" * len(header))

    # 阶段占比：serialize 在 annotate_image.total 之外，分母要一起加回来
    print("\n阶段占比（mean，占 total+serialize）：")
    for row in summary:
        denom = (row["total_s"] or 0.0) + (row["serialize_s"] or 0.0)
        denom = denom or 1.0
        parts = [
            f"{key[:-2]}={row[key] / denom:.0%}"
            for key in ("encode_s", "text_s", "grounding_s", "postprocess_s",
                        "nms_s", "serialize_s")
        ]
        print(f"  {Path(row['image']).name} / {row['prompt']}: " + "  ".join(parts))

    payload = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": runtime.gpu.describe(),
        "dtype": runtime.dtype,
        "resolution": 1008,
        "tiling": args.tiling,
        "cache_key": bool(args.cache_key),
        "confidence": args.confidence,
        "repeats": args.repeats,
        "runs": runs,
        "summary": summary,
    }
    out = Path(args.out) if args.out else (
        ROOT / "data/benchmarks/profile"
        / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_profile.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"\n结果：{out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
