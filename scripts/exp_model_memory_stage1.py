#!/usr/bin/env python
"""阶段 1 GPU 集成验证：Sam3Adapter 单基座 + 单激活 delta 热切换。

覆盖 T1 输出等价、T2 缓存复用、T4 加载失败不动当前模型。
结果写到 data/experiments/model_memory_stage1/switch_report.json。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from PIL import Image  # noqa: E402

from worker.adapters.sam3_adapter import Sam3Adapter  # noqa: E402

REGISTRY = Path("/home/ddc/models/annotate_ag")
OUT = ROOT / "data/experiments/model_memory_stage1/switch_report.json"
IMAGES = [
    "/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP/visible/train/010002.jpg",
    "/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP/visible/train/010004.jpg",
]


def _dets(adapter, image, key):
    rows = adapter.annotate(image, text="person", confidence=0.5, label="person",
                            cache_key=key)
    return sorted(
        ([round(float(d.bbox[0]), 3), round(float(d.bbox[1]), 3),
          round(float(d.bbox[2]), 3), round(float(d.bbox[3]), 3),
          round(float(d.score), 6)]
         for d in rows),
        key=lambda r: (r[0], r[1], r[4]),
    )


def _same(a, b) -> bool:
    if len(a) != len(b):
        return False
    return all(max(abs(x - y) for x, y in zip(r, s)) <= 1e-6 for r, s in zip(a, b))


def main() -> None:
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    adapter = Sam3Adapter(
        repo_path="/media/ddc/新加卷/hys/ljf/sam3-main",
        checkpoint="/media/ddc/新加卷/hys/ljf/sam3-main/sam3.pt",
        bpe_path="/media/ddc/新加卷/hys/ljf/sam3-main/assets/bpe_simple_vocab_16e6.txt.gz",
        device=device, dtype="auto", resolution=1008,
        registry_root=REGISTRY,
    )
    adapter.load()
    images = []
    for p in IMAGES:
        if Path(p).exists():
            images.append((p, Image.open(p).convert("RGB")))
    if not images:
        raise RuntimeError("测试图片不存在")
    report: dict = {"images": [p for p, _ in images], "checks": {}}

    base = {p: _dets(adapter, im, f"{p}#job") for p, im in images}
    cache_before = len(adapter._feature_cache), len(adapter._text_cache)
    delta_id = adapter.switch_model("M1-visible-person")
    cache_after_switch = len(adapter._feature_cache), len(adapter._text_cache)
    delta = {p: _dets(adapter, im, f"{p}#job") for p, im in images}
    delta_changed = any(not _same(base[p], delta[p]) for p, _ in images)

    adapter.switch_model("")
    restored = {p: _dets(adapter, im, f"{p}#job") for p, im in images}
    report["checks"] = {
        "switched_to": delta_id,
        "delta_output_differs_from_base": delta_changed,
        "back_to_base_equals_initial": all(_same(base[p], restored[p]) for p, _ in images),
        "cache_kept_on_compatible_switch": cache_before == cache_after_switch,
        "counts": {
            "base_dets": {p: len(v) for p, v in base.items()},
            "delta_dets": {p: len(v) for p, v in delta.items()},
        },
    }
    # 加载失败不能影响当前激活模型
    adapter.switch_model("M1-visible-person")
    active_before = adapter.active_model_id
    failed = False
    try:
        adapter.switch_model("no-such-model")
    except Exception:
        failed = True
    report["checks"]["bad_model_rejected"] = failed
    report["checks"]["active_unchanged_after_failure"] = (
        adapter.active_model_id == active_before
    )
    adapter.switch_model("")
    report["checks"]["final_active"] = adapter.active_model_id
    # T6：连续切换不增长显存
    import time as _time
    import torch as _torch
    _torch.cuda.synchronize()
    mem0 = _torch.cuda.memory_allocated()
    t0 = _time.time()
    for _ in range(10):
        adapter.switch_model("M1-visible-person")
        assert adapter.active_model_id == "M1-visible-person"
        adapter.switch_model("")
        assert adapter.active_model_id == adapter.base_model_id
    _torch.cuda.synchronize()
    mem1 = _torch.cuda.memory_allocated()
    report["checks"]["repeat_switch_20x_s"] = round(_time.time() - t0, 2)
    report["checks"]["gpu_mem_growth_bytes"] = int(mem1 - mem0)
    report["checks"]["gpu_mem_stable"] = (mem1 - mem0) <= 4 * 1024 * 1024
    report["ok"] = all([
        delta_changed,
        report["checks"]["back_to_base_equals_initial"],
        report["checks"]["cache_kept_on_compatible_switch"],
        failed,
        report["checks"]["active_unchanged_after_failure"],
        report["checks"]["gpu_mem_stable"],
        adapter.active_model_id == adapter.base_model_id,
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    adapter.unload()
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
