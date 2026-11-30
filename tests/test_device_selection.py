"""多卡自动选择 / dtype 回退 / failover 的纯函数测试（不需要 GPU）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from worker import device as dv  # noqa: E402


def _gpu(index, name, free, cap=(8, 6), uuid=None):
    return dv.GpuInfo(
        index=index, uuid=uuid or f"GPU-{index}", name=name,
        total_gb=48.0, free_gb=free, compute_capability=cap,
    )


def test_resolve_device_auto_picks_most_free(monkeypatch):
    gpus = [_gpu(0, "2080 Ti", 1.0, (7, 5)), _gpu(1, "A6000", 20.0)]
    monkeypatch.setattr(dv, "list_gpus", lambda: gpus)
    assert dv.resolve_device("auto").index == 1
    assert dv.resolve_device("idle").index == 1
    assert dv.resolve_device(None).index == 1


def test_resolve_dtype_falls_back_on_turing():
    turing = _gpu(0, "2080 Ti", 10.0, (7, 5))
    ampere = _gpu(1, "A6000", 10.0, (8, 6))
    assert dv.resolve_dtype(turing, "bfloat16") == "float16"
    assert dv.resolve_dtype(turing, "auto") == "float16"
    assert dv.resolve_dtype(ampere, "bfloat16") == "bfloat16"
    assert dv.resolve_dtype(ampere, "auto") == "bfloat16"
    assert dv.resolve_dtype(ampere, "float32") == "float32"


def test_select_idle_gpu_respects_exclude_and_free(monkeypatch):
    gpus = [
        _gpu(0, "A6000", 12.0),
        _gpu(1, "A6000", 22.0),
        _gpu(2, "2080 Ti", 20.0, (7, 5)),
    ]
    free = {0: 12.0, 1: 22.0, 2: 20.0}
    monkeypatch.setattr(dv, "list_gpus", lambda: gpus)
    monkeypatch.setattr(dv, "free_vram_gb", lambda i: free[i])

    chosen = dv.select_idle_gpu(10.0, exclude=("GPU-1",))
    assert chosen.index == 2  # A6000#1 excluded，2080 Ti 次优
    chosen = dv.select_idle_gpu(10.0, dtype="bfloat16")
    assert chosen.index == 1  # bf16 优先 Ampere，且空闲最多
    with pytest.raises(dv.DeviceError):
        dv.select_idle_gpu(21.0)


def test_pick_device_for_load_failover_and_exclude(monkeypatch):
    gpus = [_gpu(0, "A6000", 2.0), _gpu(1, "A6000", 30.0)]
    free = {0: 2.0, 1: 30.0}
    monkeypatch.setattr(dv, "list_gpus", lambda: gpus)
    monkeypatch.setattr(dv, "free_vram_gb", lambda i: free[i])

    preferred = gpus[0]
    assert dv.pick_device_for_load(preferred, 10.0).index == 1
    # 排除 1 号卡后没有可用卡
    with pytest.raises(dv.DeviceError):
        dv.pick_device_for_load(preferred, 10.0, exclude=("GPU-1",))


def test_apply_visibility_maps_uuids_to_local_indices(monkeypatch):
    gpus = [_gpu(0, "A6000", 10.0, uuid="GPU-a"), _gpu(1, "2080 Ti", 10.0, uuid="GPU-b")]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b")
    visible = dv._apply_visibility(gpus)
    assert len(visible) == 1
    assert visible[0].index == 0
    assert visible[0].uuid == "GPU-b"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert [g.index for g in dv._apply_visibility(gpus)] == [0, 1]
