"""路径沙箱、文件夹索引、缩略图与拼图的管理。

**路径沙箱**：用户会以自然语言给出文件夹路径（"标出 /data/imgs 里的船"），
Agent 把它解析成真实路径。任何写操作或遍历都必须先过 `resolve_under_roots`，
确保目标落在配置的白名单目录内——否则一个提示词理解错误就可能遍历到系统目录。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..config import Config, get_config
from ..utils import imageio

logger = logging.getLogger(__name__)


class PathNotAllowed(PermissionError):
    """路径不在白名单内。"""


class PathNotFound(FileNotFoundError):
    """路径不存在或类型不符。"""


class IndexLimitError(RuntimeError):
    """目录内图片数超过索引上限（防止误选整个大盘）。"""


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


def resolve_file(path: str | Path, **kwargs) -> Path:
    """解析并要求是一个存在的文件（用于 COCO JSON 导入）。"""
    p = resolve_under_roots(path, **kwargs)
    if not p.exists():
        raise PathNotFound(f"文件不存在：{p}")
    if not p.is_file():
        raise PathNotFound(f"不是文件：{p}")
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


def count_images_in_dir(path: str | Path, *, cfg: Config | None = None) -> int:
    """快速统计目录**直接包含**的图片数（不读文件头、不递归）。

    目录浏览器只需要一个数量级正确的数字。之前这里复用了 `index_folder`，
    在 NTFS/FUSE 上会对每张图做 stat + 读头，几千张就要几分钟，导致点一次
    目录卡几十秒。这里只做 readdir + 后缀过滤，通常几十毫秒。
    """
    cfg = cfg or get_config()
    exts = {e.lower() for e in cfg.get("indexing.image_extensions", [])}
    n = 0
    try:
        with os.scandir(path) as it:
            for entry in it:
                if os.path.splitext(entry.name)[1].lower() not in exts:
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                n += 1
    except (PermissionError, OSError):
        return 0
    return n


def has_subdirs(path: str | Path) -> bool:
    """目录下是否还有非隐藏子目录。

    用 `os.scandir` 的 DirEntry.is_dir()：Linux 上通常直接使用 readdir 的
    d_type，不会为每个文件额外 stat；`Path.is_dir()` 则一定会 stat。
    """
    try:
        with os.scandir(path) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        return True
                except OSError:
                    continue
    except (PermissionError, OSError):
        return False
    return False


def index_folder(
    root_dir: str | Path,
    *,
    recursive: bool = True,
    cfg: Config | None = None,
    limit: int | None = None,
    max_images: int | None = None,
    rel_root: str | Path | None = None,
) -> list[ImageRef]:
    """遍历文件夹，收集所有图片的元信息。

    - 尺寸是 **EXIF 转正之后**的（与后续标注、导出保持一致）
    - 不解码完整像素，只读头部
    - 读不出来的文件会被跳过并记录，不会中断整个索引
    - 元信息读取是 I/O 密集的，用线程池并行（默认 8 线程，实测约 4~5×）

    `rel_root`：生成 rel_path 的基准目录。任务只处理项目根下的子目录时传入
    项目根目录，避免同一个文件以「子目录内文件名」再次入库造成重复图片。
    """
    cfg = cfg or get_config()
    started = time.perf_counter()
    root = resolve_dir(root_dir, cfg=cfg)
    rel_base = root
    if rel_root:
        candidate = Path(rel_root).resolve()
        try:
            root.relative_to(candidate)
        except ValueError:
            pass
        else:
            rel_base = candidate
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
            if max_images is not None and len(files) > max_images:
                raise IndexLimitError(
                    f"目录内图片超过索引上限 {max_images} 张（{root}）。"
                    "请选择更具体的子目录，或调大 configs/default.yaml 的 "
                    "indexing.max_images。"
                )
            if limit is not None and len(files) >= limit:
                logger.info("索引达到上限 %d，提前结束", limit)
                break
        if limit is not None and len(files) >= limit:
            break
    walk_done = time.perf_counter()

    # 0/负数 = 自动。NTFS/FUSE 等网络或用户态文件系统单次 open/stat 延迟很高，
    # 8 线程只能跑 ~50 张/秒；64 线程可到 ~300 张/秒。纯 CPU 机器上线程多一点
    # 也只是等待 I/O，不会占满 CPU，因此按 CPU 核数自动放大并封顶 64。
    raw_workers = int(cfg.get("indexing.workers", 0) or 0)
    workers = raw_workers if raw_workers > 0 else min(
        64, max(8, (os.cpu_count() or 8) * 2)
    )
    workers = max(1, min(workers, max(1, len(files))))
    if workers > 1 and len(files) >= 32:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            described = list(pool.map(_describe_image, files))
    else:
        described = [_describe_image(f) for f in files]
    describe_done = time.perf_counter()

    refs: list[ImageRef] = []
    skipped = 0
    for full, info in zip(files, described):
        if info is None:
            skipped += 1
            continue
        w, h, size_bytes, mtime = info
        refs.append(ImageRef(
            abs_path=full,
            rel_path=str(full.relative_to(rel_base)),
            width=w, height=h,
            size_bytes=size_bytes,
            mtime=mtime,
        ))

    logger.info(
        "索引完成：%s -> %d 张图片（跳过 %d）；目录遍历 %.2fs，读头 %.2fs，"
        "workers=%d，合计 %.2fs",
        root, len(refs), skipped,
        walk_done - started, describe_done - walk_done, workers,
        time.perf_counter() - started,
    )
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


def sample_refs_stratified(
    refs: list[ImageRef], n: int, *, seed: int = 0, strata: int = 3,
) -> list[ImageRef]:
    """按图像短边分层抽样：每层都有名额，覆盖尺寸的两端。

    纯随机抽样在文件夹里小图占多数时，很可能抽不到大图；而 probe 的结论
    （零检出率、目标相对尺寸、是否该分块）恰恰对图幅敏感。这里按短边排序
    均分 strata 层，按名额轮转分配后在每层内用 ``Random(f"{seed}:{层号}")``
    抽样，结果按 ``rel_path`` 排序，保证两次调用完全一致。
    """
    n = max(1, int(n))
    if n >= len(refs):
        return sorted(refs, key=lambda r: r.rel_path)
    import random

    strata = max(1, min(int(strata), n, len(refs)))
    ordered = sorted(
        refs, key=lambda r: (min(int(r.width or 0), int(r.height or 0)), r.rel_path),
    )
    groups: list[list[ImageRef]] = [[] for _ in range(strata)]
    for i, ref in enumerate(ordered):
        groups[min(strata - 1, i * strata // len(ordered))].append(ref)

    quota = [n // strata + (1 if i < n % strata else 0) for i in range(strata)]
    picked: list[ImageRef] = []
    for gi, group in enumerate(groups):
        take = min(quota[gi], len(group))
        if take:
            picked.extend(random.Random(f"{seed}:{gi}").sample(group, take))
    if len(picked) < n:
        chosen = {r.rel_path for r in picked}
        rest = [r for group in groups for r in group if r.rel_path not in chosen]
        picked.extend(random.Random(f"{seed}:topup").sample(rest, n - len(picked)))
    return sorted(picked, key=lambda r: r.rel_path)


# --------------------------------------------------------------------------- #
# 派生文件（缩略图 / 拼图 / 金字塔）
# --------------------------------------------------------------------------- #

_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _path_lock(dst: Path) -> threading.Lock:
    """同一派生文件串行生成：预热线程与前台请求不会重复解码/写坏文件。"""
    key = str(dst)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def thumbnail_path(image_id: int, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    return cfg.subdir("thumbs") / f"{image_id}.webp"


def ensure_thumbnail(image_id: int, src: str | Path, *, cfg: Config | None = None,
                     box: tuple[float, float, float, float] | None = None,
                     force: bool = False) -> Path:
    """生成（或复用）缩略图。"""
    cfg = cfg or get_config()
    dst = thumbnail_path(image_id, cfg)
    with _path_lock(dst):
        if dst.exists() and not force:
            return dst
        size = int(cfg.get("storage.thumbnail_size", 256))
        fmt = str(cfg.get("storage.thumbnail_format", "WEBP"))
        imageio.make_thumbnail(src, dst, size=size, fmt=fmt, box=box)
        return dst


def display_path(image_id: int, cfg: Config | None = None) -> Path:
    """画布显示用 WebP 的缓存路径（与缩略图分开，质量更高）。"""
    cfg = cfg or get_config()
    return cfg.subdir("display") / f"{image_id}.webp"


def ensure_display(image_id: int, src: str | Path, *, cfg: Config | None = None,
                   force: bool = False) -> Path:
    """生成（或复用）画布显示图；原图更新后按 mtime 自动重建。"""
    cfg = cfg or get_config()
    dst = display_path(image_id, cfg)
    src_path = Path(src)
    with _path_lock(dst):
        if not force:
            try:
                st = dst.stat()
                if st.st_size > 0 and st.st_mtime >= src_path.stat().st_mtime:
                    return dst
            except OSError:
                pass
        max_side = int(cfg.get("storage.display_max_side", 2560))
        quality = int(cfg.get("storage.display_quality", 82))
        method = int(cfg.get("storage.display_method", 2))
        imageio.make_display_webp(
            src_path, dst, max_side=max_side, quality=quality, method=method,
        )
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


def import_staging_dir(project_id: str, import_id: str,
                       cfg: Config | None = None) -> Path:
    """导入期间的暂存目录（RLE 只在有 mask 来源时才写这里）。"""
    p = project_dir(project_id, cfg) / "imports" / import_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def import_mask_file(project_id: str, import_id: str, image_id: int,
                     cfg: Config | None = None) -> Path:
    return import_staging_dir(project_id, import_id, cfg) / f"{image_id}.json"


def comparison_dir(project_id: str, comparison_id: str,
                   cfg: Config | None = None) -> Path:
    return project_dir(project_id, cfg) / "comparisons" / comparison_id


def comparison_mask_file(project_id: str, comparison_id: str, image_id: int,
                         cfg: Config | None = None) -> Path:
    p = comparison_dir(project_id, comparison_id, cfg) / "masks"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{image_id}.json"


def write_json_atomic(path: Path, payload) -> None:
    """原子写 JSON：临时文件 + os.replace，避免半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# 视频派生文件路径
# --------------------------------------------------------------------------- #

def video_dir(video_id: int, cfg: Config | None = None) -> Path:
    """视频派生文件根目录（不创建；调用方需要时 mkdir）。"""
    cfg = cfg or get_config()
    return Path(cfg.data_root) / "videos" / str(int(video_id))


def video_thumb_path(video_id: int, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    return video_dir(video_id, cfg) / "thumb.webp"


def video_proxy_path(video_id: int, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    return video_dir(video_id, cfg) / "proxy.mp4"


def video_analysis_dir(video_id: int, profile_key: str = "",
                       cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    base = video_dir(video_id, cfg) / "analysis"
    return base / profile_key if profile_key else base


def video_analysis_manifest(video_id: int, profile_key: str = "",
                            cfg: Config | None = None) -> Path:
    return video_analysis_dir(video_id, profile_key, cfg) / "manifest.json"


@dataclass
class VideoRef:
    """索引阶段得到的一条视频元数据。"""

    abs_path: Path
    rel_path: str
    width: int
    height: int
    fps: float
    duration: float
    frame_count: int
    rotation: int
    codec: str
    container: str
    size_bytes: int
    mtime: float


def video_extensions(cfg: Config | None = None) -> set[str]:
    cfg = cfg or get_config()
    raw = cfg.get("indexing.video_extensions")
    if raw is None:
        raw = [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"]
    return {str(e).lower() for e in raw}


def count_videos_in_dir(path: str | Path, *, cfg: Config | None = None) -> int:
    """快速统计目录直接包含的视频数（只 readdir，不探测元数据）。"""
    cfg = cfg or get_config()
    exts = video_extensions(cfg)
    n = 0
    try:
        with os.scandir(path) as it:
            for entry in it:
                if os.path.splitext(entry.name)[1].lower() not in exts:
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                n += 1
    except (PermissionError, OSError):
        return 0
    return n


def collect_video_paths(paths: Iterable[str | Path], *,
                        recursive: bool = True,
                        cfg: Config | None = None,
                        limit: int | None = None,
                        max_videos: int | None = None) -> tuple[list[Path], Path]:
    """收集白名单内的视频文件；paths 可为目录或单个视频文件。"""
    cfg = cfg or get_config()
    exts = video_extensions(cfg)
    ignore = set(cfg.get("indexing.ignore_dirs", []))
    resolved_paths: list[Path] = []
    for raw in paths:
        p = resolve_under_roots(raw, cfg=cfg)
        if not p.exists():
            raise PathNotFound(f"路径不存在：{p}")
        resolved_paths.append(p)
    if not resolved_paths:
        raise PathNotFound("未提供视频文件或目录")

    # 多来源时 rel_root 取第一个目录的父级或首个文件所在目录；调用方可按需覆盖
    first = resolved_paths[0]
    rel_base = first if first.is_dir() else first.parent

    files: list[Path] = []
    for p in resolved_paths:
        if p.is_file():
            if p.suffix.lower() not in exts:
                raise ValueError(f"不是支持的视频文件：{p}")
            files.append(p)
            continue
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = [d for d in dirnames if d not in ignore and not d.startswith(".")]
            if not recursive:
                dirnames.clear()
            for name in sorted(filenames):
                if Path(name).suffix.lower() not in exts:
                    continue
                files.append(Path(dirpath) / name)
                if limit is not None and len(files) >= limit:
                    break
                if max_videos is not None and len(files) > max_videos:
                    raise IndexLimitError(
                        f"目录内视频超过索引上限 {max_videos} 个。请选择更具体的子目录，"
                        "或调大 configs/default.yaml 的 indexing.max_videos。"
                    )
            if limit is not None and len(files) >= limit:
                break
        if limit is not None and len(files) >= limit:
            break
    # 去重（同文件被目录+文件重复指定）
    seen: set[str] = set()
    unique: list[Path] = []
    for f in files:
        key = str(f.resolve())
        if key in seen:
            continue
        seen.add(key)
        unique.append(f)
    return unique, rel_base


def index_videos(paths: Iterable[str | Path], *,
                 recursive: bool = True,
                 limit: int | None = None,
                 max_videos: int | None = None,
                 rel_root: str | Path | None = None,
                 cfg: Config | None = None) -> list[VideoRef]:
    """遍历视频并读取元数据（ffprobe / OpenCV 回退）。无法识别的文件跳过。"""
    from . import video_media

    cfg = cfg or get_config()
    files, default_base = collect_video_paths(
        paths, recursive=recursive, cfg=cfg, limit=limit, max_videos=max_videos,
    )
    base = Path(rel_root).resolve() if rel_root else default_base
    refs: list[VideoRef] = []
    for full in files:
        try:
            rel = str(full.resolve().relative_to(base))
        except ValueError:
            rel = full.name
        meta = video_media.probe_video(full)
        if meta is None:
            logger.warning("跳过无法读取的视频 %s", full)
            continue
        st = full.stat()
        refs.append(VideoRef(
            abs_path=full.resolve(), rel_path=rel,
            width=int(meta.get("width", 0)), height=int(meta.get("height", 0)),
            fps=float(meta.get("fps", 0.0)), duration=float(meta.get("duration", 0.0)),
            frame_count=int(meta.get("frame_count", 0)),
            rotation=int(meta.get("rotation", 0)),
            codec=str(meta.get("codec", "")), container=str(meta.get("container", "")),
            size_bytes=int(st.st_size), mtime=float(st.st_mtime),
        ))
    return refs


def exports_root(cfg: Config | None = None) -> Path:
    """导出根目录路径（只计算，不创建目录）。"""
    cfg = cfg or get_config()
    return Path(cfg.data_root) / "exports"


def export_path(name: str, cfg: Config | None = None) -> Path:
    """单个导出目录的路径（只计算，不创建；预览不能有写盘副作用）。"""
    return exports_root(cfg) / name


def export_dir(name: str, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    return cfg.subdir("exports", name)


def safe_export_name(name: str) -> str:
    """导出目录名清洗：只保留安全字符，防止 `../` 之类逃出 exports 目录。"""
    keep = [c if (c.isalnum() or c in "-_.") else "_" for c in name.strip()]
    cleaned = "".join(keep).strip("._") or "export"
    return cleaned[:64]
