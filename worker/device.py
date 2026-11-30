"""GPU 设备选择与显存预检。

**为什么不能直接用 `cuda:0`**：
nvidia-smi 按 PCI 总线顺序列出显卡，而 CUDA runtime 默认按「最快的排前面」
（CUDA_DEVICE_ORDER=FASTEST_FIRST）。本机三张卡里两块 A6000 都比 2080 Ti 快，
于是出现：

    nvidia-smi:  GPU0=2080Ti   GPU1=A6000    GPU2=A6000
    torch:       cuda:0=A6000  cuda:1=A6000  cuda:2=2080Ti

实测确认过这个错位。如果按索引绑卡，本意是绑空闲的 2080 Ti，实际会绑到被别人
占满的 A6000 上——所以这里一律**按 UUID 选择**，索引只作为最后手段。

同时把 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 强制设上（在 import torch 之前），
让 torch 的索引与 nvidia-smi 保持一致，减少所有人的困惑。
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# 低于这个空闲显存就拒绝启动/加载，避免把同机其他用户的任务挤爆
MIN_FREE_VRAM_GB = 4.0

#: 这些选择器都表示“自动挑空闲卡”，不当作名称子串。
AUTO_TOKENS = {"", "auto", "idle", "any"}


class DeviceError(RuntimeError):
    """设备不存在或资源不足。"""


@dataclass
class GpuInfo:
    index: int
    uuid: str
    name: str
    total_gb: float
    free_gb: float
    compute_capability: tuple[int, int]

    @property
    def supports_bf16(self) -> bool:
        """Ampere(sm_80) 及以上才有原生 bf16。Turing(sm_75) 只能 fp16。"""
        return self.compute_capability[0] >= 8

    @property
    def preferred_dtype(self) -> str:
        return "bfloat16" if self.supports_bf16 else "float16"

    def describe(self) -> str:
        cap = f"sm_{self.compute_capability[0]}{self.compute_capability[1]}"
        return (f"[{self.index}] {self.name} {cap} "
                f"free={self.free_gb:.1f}/{self.total_gb:.1f}GB "
                f"dtype={self.preferred_dtype} uuid={self.uuid}")


def ensure_cuda_device_order() -> None:
    """让 torch 的索引顺序与 nvidia-smi 一致。必须在 import torch 之前调用。"""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _nvidia_smi_uuids() -> list[str]:
    """取 PCI 顺序的 UUID 列表（与 nvidia-smi 一致）。

    仅用 torch 拿不到稳定的 UUID，所以直接问 nvidia-smi。
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001
        logger.debug("读取 nvidia-smi UUID 失败: %s", exc)
        return []


def _nvidia_smi_gpus() -> list[GpuInfo]:
    """只通过 nvidia-smi 读取 GPU 信息（不 import torch）。

    worker 启动时只需要选卡和显存信息，没必要为此初始化 CUDA 上下文。
    torch 的 import + cuda init 在本机要十几秒，会让 /health 迟迟不可用；
    真正加载模型时再 import torch 即可。
    """
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except Exception as exc:  # noqa: BLE001
        logger.debug("nvidia-smi 查询失败，回退 torch: %s", exc)
        return []

    infos: list[GpuInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            cap = parts[5]
            major, _, minor = cap.partition(".")
            if not major.isdigit():
                raise ValueError(f"无法解析 compute_cap={cap!r}")
            infos.append(GpuInfo(
                index=int(parts[0]),
                uuid=parts[1],
                name=parts[2],
                total_gb=float(parts[3]) / 1024,   # nvidia-smi 单位 MiB
                free_gb=float(parts[4]) / 1024,
                compute_capability=(int(major), int(minor or 0)),
            ))
        except Exception as exc:  # noqa: BLE001
            logger.debug("解析 nvidia-smi 行失败 %r: %s", line, exc)
    return sorted(infos, key=lambda g: g.index)


def _visible_tokens() -> list[str] | None:
    """解析 CUDA_VISIBLE_DEVICES；None 表示不限制。"""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw or raw == "-1":
        return None
    return [t.strip() for t in raw.split(",") if t.strip()]


def _apply_visibility(gpus: list[GpuInfo]) -> list[GpuInfo]:
    """把物理 GPU 列表映射成 CUDA 可见列表。

    CUDA_VISIBLE_DEVICES 可能是物理索引、UUID 或 MIG 名称。匹配不到
    的项直接跳过；返回的 index 是**本地 cuda:N**，与 torch 一致。
    """
    tokens = _visible_tokens()
    if tokens is None:
        return gpus
    by_uuid = {g.uuid: g for g in gpus if g.uuid}
    by_index = {str(g.index): g for g in gpus}
    out: list[GpuInfo] = []
    for local_index, token in enumerate(tokens):
        match = by_uuid.get(token) or by_index.get(token)
        if match is None:
            continue
        out.append(GpuInfo(
            index=local_index,
            uuid=match.uuid,
            name=match.name,
            total_gb=match.total_gb,
            free_gb=match.free_gb,
            compute_capability=match.compute_capability,
        ))
    return out


def list_gpus() -> list[GpuInfo]:
    """列出所有可见 GPU（index 与本地 cuda:N 对齐）。

    优先走 nvidia-smi（快、不初始化 CUDA）；只有查询失败时才回退 torch。
    若设置了 CUDA_VISIBLE_DEVICES，只返回其中可见的卡，并重映射为本地索引。
    """
    ensure_cuda_device_order()
    smi = _apply_visibility(_nvidia_smi_gpus())
    if smi:
        return smi

    import torch

    if not torch.cuda.is_available():
        return []

    uuids = _nvidia_smi_uuids()
    infos: list[GpuInfo] = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        cap = torch.cuda.get_device_capability(i)
        infos.append(GpuInfo(
            index=i,
            uuid=uuids[i] if i < len(uuids) else "",
            name=torch.cuda.get_device_name(i),
            total_gb=total / 1e9,
            free_gb=free / 1e9,
            compute_capability=(int(cap[0]), int(cap[1])),
        ))
    return infos


def resolve_device(selector: str | int | None = None) -> GpuInfo:
    """把配置里的选择器解析成具体 GPU。

    支持三种写法（按优先级）：
      - UUID 全串或前缀：`GPU-xxxxxxxx-...`
      - 名称子串（不区分大小写）：`2080`、`A6000`
      - 纯数字索引：`0`（**与 nvidia-smi 对齐**，因为已强制 PCI_BUS_ID 顺序）

    名称子串最实用：`device: "2080"` 语义清晰，且换机器/换插槽都不会绑错卡。
    """
    gpus = list_gpus()
    if not gpus:
        raise DeviceError("没有可用的 CUDA 设备（torch.cuda.is_available() 为 False）")

    sel = str(selector).strip() if selector is not None else ""
    if sel.lower() in AUTO_TOKENS:
        # 默认挑空闲显存最多的卡
        best = max(gpus, key=lambda g: g.free_gb)
        logger.info("自动选择设备（空闲显存最多）：%s", best.describe())
        return best

    # UUID（全串或前缀）
    if sel.startswith("GPU-"):
        for g in gpus:
            if g.uuid == sel or g.uuid.startswith(sel):
                return g
        raise DeviceError(f"找不到 UUID 匹配 {sel!r} 的 GPU。现有："
                          + "; ".join(g.uuid for g in gpus))

    # 纯索引：**只在索引确实存在时**才当索引用。
    # 否则继续往下按名称匹配——"2080" 是显卡型号的一部分，不是索引 2080。
    # （一开始把这两个判断的顺序写反了，"2080" 会走进索引分支并越界报错。）
    if sel.isdigit() and int(sel) < len(gpus):
        return gpus[int(sel)]

    # 名称子串
    needle = sel.lower()
    matches = [g for g in gpus if needle in g.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise DeviceError(
            f"无法把 {sel!r} 解析成设备。它不是有效的索引（共 {len(gpus)} 张卡），"
            f"也没有 GPU 名称包含它。现有："
            + "; ".join(f"[{g.index}] {g.name}" for g in gpus)
        )
    # 多个同型号时挑最空闲的
    best = max(matches, key=lambda g: g.free_gb)
    logger.info("名称 %r 匹配到 %d 张卡，选择最空闲的：%s", sel, len(matches), best.describe())
    return best


def resolve_dtype(gpu: GpuInfo, requested: str | None = "auto") -> str:
    """把配置里的 dtype 落到当前卡能用的精度。

    - ``auto``：Ampere+ 用 bfloat16，Turing 用 float16；
    - 显式 bfloat16 但卡不支持（如 2080 Ti）时回退 float16 并 warning；
    - 其它显式值原样返回（float32 等）。
    """
    req = str(requested or "auto").strip().lower()
    if req in ("", "auto"):
        return gpu.preferred_dtype
    if req in ("bfloat16", "bf16"):
        if gpu.supports_bf16:
            return "bfloat16"
        logger.warning(
            "显卡 %s 不支持原生 bfloat16，回退 float16", gpu.describe(),
        )
        return "float16"
    if req in ("float16", "fp16", "half"):
        return "float16"
    if req in ("float32", "fp32"):
        return "float32"
    return req


def _selector_matches(gpu: GpuInfo, selector: str | int) -> bool:
    sel = str(selector).strip()
    if not sel:
        return False
    if sel.startswith("GPU-"):
        return gpu.uuid == sel or gpu.uuid.startswith(sel)
    if sel.isdigit():
        return gpu.index == int(sel)
    return sel.lower() in gpu.name.lower()


def select_idle_gpu(
    need_gb: float,
    *,
    min_free_after_gb: float = 1.5,
    dtype: str | None = "auto",
    exclude: tuple[str | int, ...] = (),
    allowlist: tuple[str | int, ...] | None = None,
) -> GpuInfo:
    """挑一张现在装得下模型的空闲卡。

    这是给视觉服务（embedding / VLM）用的：加载前才查显存，按空闲量选卡，
    不绑定死某一张。``dtype`` 给定时优先选支持该精度的卡（例如 bf16 优先
    Ampere），但找不到时仍会返回可用卡，由调用方 ``resolve_dtype`` 回退。
    """
    gpus = list_gpus()
    if not gpus:
        raise DeviceError("没有可见的 CUDA 设备")

    candidates: list[GpuInfo] = []
    for gpu in gpus:
        if any(_selector_matches(gpu, ex) for ex in exclude):
            continue
        if allowlist and not any(_selector_matches(gpu, ok) for ok in allowlist):
            continue
        free = free_vram_gb(gpu.index)
        if free - float(need_gb) < float(min_free_after_gb):
            continue
        candidates.append(gpu)

    if not candidates:
        detail = ", ".join(
            f"[{g.index}] {g.name} {free_vram_gb(g.index):.1f}GB" for g in gpus
        )
        raise DeviceError(
            f"没有显卡装得下模型（需要约 {need_gb:.1f}GB + "
            f"{min_free_after_gb:.1f}GB 余量）。现有：{detail}"
        )

    req = str(dtype or "auto").strip().lower()
    prefer_bf16 = req in ("bfloat16", "bf16")
    candidates.sort(
        key=lambda g: (
            0 if (prefer_bf16 and g.supports_bf16) else 1,
            -free_vram_gb(g.index),
        )
    )
    chosen = candidates[0]
    logger.info(
        "自动选择加载卡：%s（需要 %.1fGB，精度 %s）",
        chosen.describe(), need_gb, resolve_dtype(chosen, dtype),
    )
    return chosen


def free_vram_gb(index: int) -> float:
    """只查某张卡的空闲显存（GB）。

    比 `list_gpus()` 便宜得多：后者要起 `nvidia-smi` 子进程，在显卡繁忙时
    查询驱动会被阻塞——实测在本机（另一用户的任务刚占满 A6000 时）
    这一步花了 **20 秒**，而它只是加载模型前的一次预检。

    预检只需要一个数字，`torch.cuda.mem_get_info` 直接问 CUDA runtime 就够了，
    不碰驱动层的外部命令。
    """
    import torch

    if not torch.cuda.is_available():
        return 0.0
    free, _total = torch.cuda.mem_get_info(index)
    return free / 1e9


def check_free_vram_fast(index: int, need_gb: float,
                         min_free_after_gb: float = 1.5,
                         gpu_name: str = "") -> None:
    """加载前的显存预检（快路径，不起子进程）。

    宁可明确拒绝并给出可操作的报错，也不要 OOM 崩掉——在共享机器上，
    OOM 会连带影响同机的其他任务。
    """
    free = free_vram_gb(index)
    if free - need_gb < min_free_after_gb:
        name = gpu_name or f"cuda:{index}"
        raise DeviceError(
            f"显存不足：{name} 当前空闲 {free:.1f}GB，"
            f"需要约 {need_gb:.1f}GB，并预留 {min_free_after_gb:.1f}GB 余量。\n"
            f"可尝试：换一张卡（设备选择支持名称子串，如 device: \"2080\"）、"
            f"关闭其他占用显存的程序，或调小 batch_size。"
        )


def pick_device_for_load(
    preferred: GpuInfo,
    need_gb: float,
    *,
    min_free_after_gb: float = 1.5,
    allow_failover: bool = True,
    exclude: tuple[str | int, ...] = (),
) -> GpuInfo:
    """挑一张现在装得下模型的卡。

    先看配置指定的卡；它空间不够时，在**其它卡**里找一张空闲足够的。

    为什么需要这个：本机是三张卡共享的，别的人任务随时可能把某张卡占满——
    实测就遇到过「worker 绑的 2080 Ti 只剩 3.8GB，而两块 A6000 各有 10GB 空闲」。
    绑死一张卡的话，别人一占我们就完全没法干活。

    安全边界不变：对每张候选卡用的是**同一套余量要求**，所以不会去挤占
    别人的任务；找不到合适的卡仍然明确报错，绝不会 OOM。

    Raises:
        DeviceError: 所有卡都不满足余量要求。
    """
    if (
        not any(_selector_matches(preferred, ex) for ex in exclude)
        and free_vram_gb(preferred.index) - need_gb >= min_free_after_gb
    ):
        return preferred

    if not allow_failover:
        check_free_vram_fast(preferred.index, need_gb, min_free_after_gb,
                             gpu_name=preferred.name)  # 抛出带说明的错误
        return preferred

    candidates: list[tuple[float, GpuInfo]] = []
    for g in list_gpus():
        if g.index == preferred.index:
            continue
        if any(_selector_matches(g, ex) for ex in exclude):
            continue
        free = free_vram_gb(g.index)
        if free - need_gb >= min_free_after_gb:
            candidates.append((free, g))

    if not candidates:
        preferred_free = free_vram_gb(preferred.index)
        all_free = ", ".join(
            f"[{g.index}] {g.name} {free_vram_gb(g.index):.1f}GB" for g in list_gpus()
        )
        raise DeviceError(
            f"没有显卡装得下模型（需要约 {need_gb:.1f}GB + {min_free_after_gb:.1f}GB 余量）。\n"
            f"  首选 {preferred.name} 空闲 {preferred_free:.1f}GB\n"
            f"  全部显卡：{all_free}\n"
            f"等别人释放显存后再试，或调小配置里的模型/批大小。"
        )

    candidates.sort(key=lambda kv: -kv[0])
    free_gb, chosen = candidates[0]
    logger.warning(
        "首选显卡 %s 空闲不足（%.1fGB），自动切换到 %s（空闲 %.1fGB）",
        preferred.name, free_vram_gb(preferred.index), chosen.name, free_gb,
    )
    return chosen


def check_free_vram(gpu: GpuInfo, need_gb: float,
                    min_free_after_gb: float = 1.5) -> None:
    """加载模型前的显存预检。

    宁可明确拒绝并给出可操作的报错，也不要 OOM 崩掉——在共享机器上，
    OOM 会连带影响同机的其他任务。
    """
    if gpu.free_gb - need_gb < min_free_after_gb:
        raise DeviceError(
            f"显存不足：{gpu.name} 当前空闲 {gpu.free_gb:.1f}GB，"
            f"需要约 {need_gb:.1f}GB，并预留 {min_free_after_gb:.1f}GB 余量。\n"
            f"可尝试：换一张卡（设备选择支持名称子串，如 device: \"2080\"）、"
            f"关闭其他占用显存的程序，或调小 batch_size。"
        )


def device_string(gpu: GpuInfo) -> str:
    return f"cuda:{gpu.index}"


def describe_all() -> str:
    gpus = list_gpus()
    if not gpus:
        return "没有可用的 CUDA 设备"
    return "\n".join(g.describe() for g in gpus)
