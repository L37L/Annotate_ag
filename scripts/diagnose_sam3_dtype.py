"""定位 SAM3 的 dtype 不匹配问题。

报错：`Input type (torch.cuda.HalfTensor) and weight type (torch.FloatTensor)`
出现在 vitdet 的 patch_embed conv 上。

这个脚本钩住 `torch.nn.functional.conv2d`，打印每次调用时的
输入/权重 dtype 与 autocast 状态，从而判断到底是
  (a) autocast 没生效，还是
  (b) 输入被上游提前转成了 fp16。

依次测试三种配置，看哪种能跑通。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/diagnose_sam3_dtype.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from annotate_ag.config import apply_runtime_env, get_config  # noqa: E402

apply_runtime_env()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from worker import device as device_utils  # noqa: E402

_orig_conv2d = F.conv2d


def _install_spy(limit: int = 6):
    state = {"n": 0}

    def spy(input, weight, *args, **kwargs):
        state["n"] += 1
        if state["n"] <= limit:
            ac = torch.is_autocast_enabled()
            try:
                ac_cuda = torch.is_autocast_enabled("cuda")
            except Exception:
                ac_cuda = "?"
            print(f"      conv#{state['n']}: input={input.dtype} weight={weight.dtype} "
                  f"autocast={ac} autocast('cuda')={ac_cuda}")
        return _orig_conv2d(input, weight, *args, **kwargs)

    F.conv2d = spy
    return lambda: state["n"]


def _restore():
    F.conv2d = _orig_conv2d


def main() -> int:
    cfg = get_config()
    gpu = device_utils.resolve_device("2080")
    print(f"设备: {gpu.describe()}\n")

    from worker.adapters.sam3_adapter import Sam3Adapter, load_image_rgb

    adapter = Sam3Adapter(
        repo_path=cfg.path("paths.sam3_repo"),
        checkpoint=cfg.path("paths.sam3_checkpoint"),
        bpe_path=cfg.path("paths.sam3_bpe"),
        device=device_utils.device_string(gpu),
        dtype="float16",
        resolution=1008,
        feature_cache_size=0,
    )
    adapter.load()
    model = adapter.model
    processor = adapter.processor
    print(f"模型参数 dtype 统计: ", end="")
    from collections import Counter
    print(Counter(p.dtype for p in model.parameters()))

    img_path = Path("/media/ddc/新加卷/hys/ljf/drop/dataset/test_2.jpg")
    image = load_image_rgb(img_path)
    print(f"图片: {img_path.name} {image.size}\n")

    def run(name: str, *, autocast_dtype, model_half: bool):
        print(f"── {name} ──")
        if model_half:
            model.half()
        else:
            model.float()
        get_n = _install_spy()
        try:
            with torch.inference_mode():
                if autocast_dtype is None:
                    st = processor.set_image(image)
                else:
                    with torch.autocast("cuda", dtype=autocast_dtype):
                        st = processor.set_image(image)
            out = st["backbone_out"]
            fpn = out.get("backbone_fpn")
            dt = None
            if isinstance(fpn, (list, tuple)) and fpn:
                dt = fpn[0].dtype
            print(f"   ✅ 成功  conv 调用次数={get_n()}  backbone_fpn[0].dtype={dt}")
        except Exception as exc:
            print(f"   ❌ 失败: {type(exc).__name__}: {exc}")
        finally:
            _restore()
        print()

    # 场景 1：不太可能出问题的基线——全 fp32、不用 autocast
    run("场景1: fp32 + 无 autocast（基线）", autocast_dtype=None, model_half=False)

    # 场景 2：我们当前的实现——fp32 权重 + autocast(fp16)
    run("场景2: fp32 权重 + autocast(fp16)（当前实现）",
        autocast_dtype=torch.float16, model_half=False)

    # 场景 3：显式半精度权重 + autocast(fp16)
    run("场景3: 半精度权重 + autocast(fp16)",
        autocast_dtype=torch.float16, model_half=True)

    # 场景 4：显式半精度权重，不用 autocast（输入需自己转半）
    run("场景4: 半精度权重 + 无 autocast", autocast_dtype=None, model_half=True)

    adapter.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
