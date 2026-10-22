"""路径沙箱、文件夹索引、缩略图与拼图的管理。

**路径沙箱**：用户会以自然语言给出文件夹路径（"标出 /data/imgs 里的船"），
Agent 把它解析成真实路径。任何写操作或遍历都必须先过 `resolve_under_roots`，
确保目标落在配置的白名单目录内——否则一个提示词理解错误就可能遍历到系统目录。
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from ..config import Config, get_config
from ..utils import imageio

logger = logging.getLogger(__name__)


class PathNotAllowed(PermissionError):
    """路径不在白名单内。"""


class PathNotFound(FileNotFoundError):
    """路径不存在或类型不符。"""


# --------------------------------------------------------------------------- #
# 路径沙箱
# --------------------------------------------------------------------------- #

def resolve_under_roots(path: str | Path, roots: Iterable[Path] | None = None,
                        cfg: Config | None = None) -> Path:
    """解析路径并校验它位于白名单根目录之下。

    用 `Path.resolve()` 展开 `..` 与符号链接后再比较——只在字符串层面做前缀
    匹配是无效的（`/root/allowed/../../etc` 会绕过）。

    Raises:
        PathNotAllowed: 解析后的路径不在任何白名单根目录下。
    """
    cfg = cfg or get_config()
    roots = list(roots) if roots is not None else cfg.allowed_roots

    raw = Path(str(path)).expanduser()
    try:
        resolved = raw.resolve(strict=False)
    except OSError as exc:
        raise PathNotAllowed(f"无法解析路径 {raw}: {exc}") from exc

    for root in roots:
        root_r = Path(root).resolve()
        if resolved == root_r or root_r in resolved.parents:
            return resolved

    roots_str = ", ".join(str(r) for r in roots)
    raise PathNotAllowed(
        f"路径不在允许的范围内：{resolved}\n允许的根目录：{roots_str}\n"
        f"如需访问其他位置，请把该目录加入 configs/default.yaml 的 paths.allowed_roots。"
    )


def resolve_dir(path: str | Path, **kwargs) -> Path:
    """解析并要求是一个存在的目录。"""
    p = resolve_under_roots(path, **kwargs)
    if not p.exists():
        raise PathNotFound(f"目录不存在：{p}")
    if not p.is_dir():
        raise PathNotFound(f"不是目录：{p}")
    return p


def is_under(path: Path, roots: Iterable[Path]) -> bool:
    p = Path(path).resolve()
    return any(p == Path(r).resolve() or Path(r).resolve() in p.parents for r in roots)


# --------------------------------------------------------------------------- #
# 文件夹索引
# --------------------------------------------------------------------------- #

@dataclass
class ImageRef:
    """索引阶段得到的一张图片的元信息。"""

    abs_path: Path
    rel_path: str
    width: int
    height: int
    size_bytes: int
    mtime: float

    @property
    def file_key(self) -> str:
        """特征缓存的键：路径 + 大小 + 修改时间。

        比内容哈希便宜得多（不用读文件内容），且足以判断文件是否被改动过。
        需要内容级去重时才另算 sha1。
        """
        return f"{self.abs_path}:{self.size_bytes}:{int(self.mtime * 1000)}"


def _describe_image(full: Path) -> tuple[int, int, int, float] | None:
    """读取单张图片的 (宽, 高, 字节数, mtime)。失败返回 None。

    只读文件头，不解码像素；放在线程池里跑以掩盖磁盘 I/O 等待。
    """
    try:
        st = full.stat()
        w, h = imageio.image_size(full)
        return w, h, st.st_size, st.st_mtime
    except Exception as exc:  # noqa: BLE001
        logger.warning("跳过无法读取的图片 %s: %s", full, exc)
        return None


def index_folder(
    root_dir: str | Path,
    *,
    recursive: bool = True,
    cfg: Config | None = None,
    limit: int | None = None,
) -> list[ImageRef]:
    """遍历文件夹，收集所有图片的元信息。

    - 尺寸是 **EXIF 转正之后**的（与后续标注、导出保持一致）
    - 不解码完整像素，只读头部
    - 读不出来的文件会被跳过并记录，不会中断整个索引
    - 元信息读取是 I/O 密集的，用线程池并行（默认 8 线程，实测约 4~5×）
    """
    cfg = cfg or get_config()
    root = resolve_dir(root_dir, cfg=cfg)
    exts = {e.lower() for e in cfg.get("indexing.image_extensions", [])}
    ignore = set(cfg.get("indexing.ignore_dirs", []))

    # 先收集候选文件：os.walk 本身很快，真正慢的是逐文件 stat + 读头
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # 就地裁剪 dirnames，os.walk 就不会进入这些目录
        dirnames[:] = [d for d in dirnames if d not in ignore and not d.startswith(".")]
        if not recursive:
            dirnames.clear()

        for name in sorted(filenames):
            if Path(name).suffix.lower() not in exts:
                continue
            files.append(Path(dirpath) / name)
            if limit is not None and len(files) >= limit:
                logger.info("索引达到上限 %d，提前结束", limit)
                break
        if limit is not None and len(files) >= limit:
            break

    workers = max(1, int(cfg.get("indexing.workers", 8)))
    if workers > 1 and len(files) >= 32:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            described = list(pool.map(_describe_image, files))
    else:
        described = [_describe_image(f) for f in files]

    refs: list[ImageRef] = []
    skipped = 0
    for full, info in zip(files, described):
        if info is None:
            skipped += 1
            continue
        w, h, size_bytes, mtime = info
        refs.append(ImageRef(
            abs_path=full,
            rel_path=str(full.relative_to(root)),
            width=w, height=h,
            size_bytes=size_bytes,
            mtime=mtime,
        ))

    logger.info("索引完成：%s -> %d 张图片（跳过 %d）", root, len(refs), skipped)
    return refs


def folder_summary(root_dir: str | Path, *, cfg: Config | None = None,
                   sample: int = 0, refs: list[ImageRef] | None = None) -> dict:
    """给 Agent 的 `folder_stats` 工具用：文件数、总大小、尺寸分布、样例文件名。

    只读元信息，不解码图片。调用方可以传入已索引好的 `refs`（例如会话内的
    短 TTL 缓存），避免同一轮对话里反复扫描同一个大目录。
    """
    if refs is None:
        refs = index_folder(root_dir, cfg=cfg)
    if not refs:
        return {"path": str(root_dir), "count": 0, "sample_names": []}

    widths = sorted(r.width for r in refs)
    heights = sorted(r.height for r in refs)
    total_bytes = sum(r.size_bytes for r in refs)

    def pct(vals: list[int], q: float) -> int:
        return vals[min(len(vals) - 1, int(len(vals) * q))]

    by_ext: dict[str, int] = {}
    for r in refs:
        by_ext[r.abs_path.suffix.lower()] = by_ext.get(r.abs_path.suffix.lower(), 0) + 1

    return {
        "path": str(root_dir),
        "count": len(refs),
        "total_bytes": total_bytes,
        "total_human": _human_bytes(total_bytes),
        "extensions": by_ext,
        "width": {"min": widths[0], "median": pct(widths, 0.5), "max": widths[-1]},
        "height": {"min": heights[0], "median": pct(heights, 0.5), "max": heights[-1]},
        # 平均尺寸提示「是不是超大图」——直接关系到是否需要分块放大
        "mean_megapixels": round(
            sum(r.width * r.height for r in refs) / len(refs) / 1e6, 2
        ),
        "sample_names": [r.rel_path for r in refs[: max(0, sample)]],
    }


def _human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def sample_refs(refs: list[ImageRef], n: int, *, seed: int | None = 0) -> list[ImageRef]:
    """抽样。默认固定种子——探测结果必须可复现，否则同一需求两次得到不同建议。"""
    if n >= len(refs):
        return list(refs)
    if seed is None:
        import random
        return random.sample(refs, n)
    import random
    rng = random.Random(seed)
    return rng.sample(refs, n)


# --------------------------------------------------------------------------- #
# 派生文件（缩略图 / 拼图 / 金字塔）
# --------------------------------------------------------------------------- #

def thumbnail_path(image_id: int, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    return cfg.subdir("thumbs") / f"{image_id}.webp"


def ensure_thumbnail(image_id: int, src: str | Path, *, cfg: Config | None = None,
                     box: tuple[float, float, float, float] | None = None,
                     force: bool = False) -> Path:
    """生成（或复用）缩略图。"""
    cfg = cfg or get_config()
    dst = thumbnail_path(image_id, cfg)
    if dst.exists() and not force:
        return dst
    size = int(cfg.get("storage.thumbnail_size", 256))
    fmt = str(cfg.get("storage.thumbnail_format", "WEBP"))
    imageio.make_thumbnail(src, dst, size=size, fmt=fmt, box=box)
    return dst


def sheet_path(name: str, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    return cfg.subdir("sheets") / name


def project_dir(project_id: str, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    return cfg.subdir("projects", project_id)


def masks_dir(project_id: str, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    p = project_dir(project_id, cfg) / "masks"
    p.mkdir(parents=True, exist_ok=True)
    return p


def mask_file(project_id: str, image_id: int, cfg: Config | None = None) -> Path:
    """一张图的所有 mask 存在同一个文件里（按图读一次拿到全部，缓存友好）。"""
    return masks_dir(project_id, cfg) / f"{image_id}.json"


def export_dir(name: str, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    return cfg.subdir("exports", name)


def safe_export_name(name: str) -> str:
    """导出目录名清洗：只保留安全字符，防止 `../` 之类逃出 exports 目录。"""
    keep = [c if (c.isalnum() or c in "-_.") else "_" for c in name.strip()]
    cleaned = "".join(keep).strip("._") or "export"
    return cleaned[:64]
