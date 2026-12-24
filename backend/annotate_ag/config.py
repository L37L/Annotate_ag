"""配置加载。

从 configs/*.yaml 读取，支持 ${ENV_VAR} 占位符展开（用于 API key 之类不想写进文件的
敏感值）。所有路径在这里就展开成绝对路径，后续模块不再做路径拼接的猜测。
"""

from __future__ import annotations

import logging
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ${VAR} 或 ${VAR:-default}
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
# .env 里允许的键名
_ENV_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ConfigError(RuntimeError):
    """配置缺失或非法。"""


def _expand_env(value: Any) -> Any:
    """递归展开字符串里的 ${ENV} 占位符。未设置或为空的变量使用默认值（无默认则空串）。

    整段值只有一个占位符（如 ``${VISION_ENABLED:-true}``）且展开结果是
    ``true``/``false`` 时转成 bool：YAML 里 ``vision.enabled`` 等开关会被
    直接 ``bool(cfg.get(...))`` 消费，字符串 ``"false"`` 在 Python 里是真值。
    """
    if isinstance(value, str):
        def repl(m: re.Match[str]) -> str:
            var, default = m.group(1), m.group(2)
            raw_value = os.environ.get(var)
            # 与 shell 的 ${VAR:-default} 一致：未设置或空串都使用默认值。
            if raw_value is None or raw_value == "":
                return default if default is not None else ""
            return raw_value

        full = _ENV_PATTERN.fullmatch(value)
        if full is not None:
            expanded = repl(full)
            lowered = expanded.strip().lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
            return expanded
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def load_dotenv(path: str | Path | None = None) -> dict[str, str]:
    """读取 `.env` 并注入 `os.environ`，返回本次真正注入的键值。

    支持 `KEY=VALUE`、`export KEY=VALUE`、`#` 注释、单/双引号；
    未加引号的值中，` #` 之后视为行尾注释。

    **已存在的环境变量优先**——shell 里 export 的值不会被 .env 覆盖。
    解析不了的行直接跳过：一个笔误不应该让服务起不来。

    默认读取项目根目录的 `.env`。API、worker、冒烟脚本都会经过
    `get_config()`，因此这一处加载即可覆盖所有入口。
    """
    if path is None:
        path = find_project_root() / ".env"
    p = Path(path).expanduser()
    if not p.is_file():
        return {}

    try:
        text = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.warning("读取 .env 失败（忽略）：%s", exc)
        return {}

    loaded: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export"):].lstrip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_PATTERN.match(key):
            continue

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            quote = value[0]
            value = value[1:-1]
            if quote == '"':
                value = (value.replace("\\n", "\n")
                              .replace("\\t", "\t")
                              .replace('\\"', '"'))
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()

        if key in os.environ:
            continue
        os.environ[key] = value
        loaded[key] = value

    if loaded:
        logger.debug("已从 %s 加载 %d 个环境变量：%s",
                     p, len(loaded), ", ".join(sorted(loaded)))
    return loaded


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是 mapping: {path}")
    return _expand_env(data)


class Config:
    """配置访问器。用点号路径取值，例如 cfg.get("paths.data_root")。"""

    def __init__(self, raw: dict[str, Any], project_root: Path):
        self._raw = raw
        self.project_root = project_root
        # 路径属性会在每个请求/每条 DB 查询里被反复读取。数据盘是 NTFS/FUSE，
        # 一次 resolve()/mkdir() 就要几十毫秒；这里只解析、创建一次并缓存。
        self._lock = threading.RLock()
        self._paths: dict[str, Path] = {}
        self._subdirs: dict[tuple[str, ...], Path] = {}
        self._data_root: Path | None = None
        self._allowed_roots: list[Path] | None = None
        self._db_path: Path | None = None

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self._raw
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def require(self, dotted: str) -> Any:
        sentinel = object()
        val = self.get(dotted, sentinel)
        if val is sentinel or val in ("", None):
            raise ConfigError(
                f"缺少必需配置项 `{dotted}`。"
                + ("（看起来是环境变量没设置，例如 DEEPSEEK_API_KEY）"
                   if "api_key" in dotted else "")
            )
        return val

    def path(self, dotted: str) -> Path:
        """取一个路径型配置，展开 ~ 并转绝对路径（按 key 缓存）。"""
        with self._lock:
            cached = self._paths.get(dotted)
            if cached is not None:
                return cached
        raw = self.require(dotted)
        value = Path(str(raw)).expanduser().resolve()
        with self._lock:
            self._paths[dotted] = value
        return value

    def as_dict(self) -> dict[str, Any]:
        return self._raw

    # --- 常用派生属性 ---

    @property
    def data_root(self) -> Path:
        with self._lock:
            if self._data_root is None:
                p = self.path("paths.data_root")
                p.mkdir(parents=True, exist_ok=True)
                self._data_root = p
            return self._data_root

    @property
    def allowed_roots(self) -> list[Path]:
        with self._lock:
            if self._allowed_roots is not None:
                return self._allowed_roots
        roots = [Path(str(r)).expanduser().resolve()
                 for r in self.get("paths.allowed_roots", [])]
        if not roots:
            raise ConfigError("paths.allowed_roots 不能为空——路径沙箱必须有白名单")
        with self._lock:
            self._allowed_roots = roots
        return roots

    @property
    def db_path(self) -> Path:
        with self._lock:
            if self._db_path is None:
                self._db_path = self.data_root / "annotate.db"
            return self._db_path

    def subdir(self, *parts: str) -> Path:
        """data_root 下的子目录，首次创建后缓存（不会每次 mkdir）。"""
        key = tuple(str(p) for p in parts)
        with self._lock:
            cached = self._subdirs.get(key)
            if cached is not None:
                return cached
        p = self.data_root.joinpath(*key)
        with self._lock:
            if key not in self._subdirs:
                p.mkdir(parents=True, exist_ok=True)
                self._subdirs[key] = p
            return self._subdirs[key]


def _has_model_weights(path: Path) -> bool:
    """目录里是否有非空的模型权重文件（防止把未复制完的目录当成模型）。"""
    try:
        for child in path.iterdir():
            if not child.is_file():
                continue
            name = child.name
            if not (
                name.endswith(".safetensors")
                or name.endswith(".bin")
                or name.endswith(".pt")
                or name.endswith(".pth")
            ):
                continue
            try:
                if child.stat().st_size > 0:
                    return True
            except OSError:
                continue
    except OSError:
        return False
    return False


def resolve_local_model_dir(
    configured: str | Path | None,
    local: str | Path | None,
    *,
    marker: str = "config.json",
) -> Path:
    """优先使用本地 SSD 副本，否则回退到配置路径。

    FUSE/NTFS 挂载盘上读几 GB 权重会让整个盘 I/O 饱和；本地盘有完整副本时
    直接读本地，既缩短加载时间，也不和 API 的图片/数据库读取抢 I/O。
    """
    configured_path = Path(str(configured or "")).expanduser()
    if local is not None and str(local).strip():
        local_path = Path(str(local)).expanduser()
        try:
            if (local_path / marker).is_file() and _has_model_weights(local_path):
                return local_path
        except OSError:
            pass
    return configured_path


def find_project_root(start: Path | None = None) -> Path:
    """从当前文件向上找到含 configs/ 的目录。

    也支持用 ``ANNOTATE_AG_CONFIG_ROOT`` 显式指定配置根目录，供调试脚本
    启动一套隔离数据目录的 API/worker；不设置时行为与以前完全一致。
    """
    override = os.environ.get("ANNOTATE_AG_CONFIG_ROOT", "").strip()
    if override:
        root = Path(override).expanduser().resolve()
        if (root / "configs" / "default.yaml").is_file():
            return root
        raise ConfigError(
            f"ANNOTATE_AG_CONFIG_ROOT={root} 下找不到 configs/default.yaml"
        )

    cur = (start or Path(__file__)).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "configs" / "default.yaml").exists():
            return candidate
    raise ConfigError("找不到项目根目录（应包含 configs/default.yaml）")


@lru_cache(maxsize=1)
def get_config() -> Config:
    root = find_project_root()
    # 必须在读 YAML 之前加载：YAML 里的 ${VAR} 在加载时就展开成实际值。
    # shell 中已有的环境变量优先于 .env，便于临时覆盖。
    load_dotenv(root / ".env")
    raw: dict[str, Any] = {}
    # local.yaml 是可选的“本机覆盖”（由 scripts/quickstart.py 生成，不进 Git），
    # 放在最后加载，优先级高于 default/models/llm，适合写本机路径与临时覆盖。
    for name in ("default.yaml", "models.yaml", "llm.yaml", "local.yaml"):
        f = root / "configs" / name
        if f.exists():
            raw = _merge(raw, _load_yaml(f))
    cfg = Config(raw, root)
    # 目录预先建好，避免运行期到处 mkdir
    cfg.data_root
    cfg.subdir("thumbs")
    cfg.subdir("display")
    cfg.subdir("sheets")
    cfg.subdir("projects")
    cfg.subdir("exports")
    return cfg


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """浅层递归合并：override 覆盖 base。"""
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def apply_runtime_env(cfg: Config | None = None) -> None:
    """把 HF/Torch 缓存目录等环境变量设好。

    必须在 `import torch` / `import transformers` **之前**调用，
    否则缓存会落到根分区（只剩 62GB）。
    """
    cfg = cfg or get_config()
    os.environ.setdefault("HF_HOME", str(cfg.path("paths.hf_home")))
    os.environ.setdefault("TORCH_HOME", str(cfg.path("paths.torch_home")))
    # huggingface.co 在本机不通，必须走镜像
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # 避免 tokenizers 并行告警与线程爆炸
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # 关键：让 torch 的 cuda:N 与 nvidia-smi 的编号一致。
    # 默认的 FASTEST_FIRST 顺序下，本机 cuda:0 是 A6000 而不是 2080 Ti，
    # 按索引绑卡会绑错。必须在 import torch 之前设置。
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
