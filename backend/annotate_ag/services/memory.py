"""Agent 长期记忆：Mem0 适配层。

分工（重要，避免「替换」变成误伤）：

- `agent_session` / `agent_message`（SQLite）仍然是**对话原文**：界面重放、
  最近上下文、断点续聊都靠它，不迁移到 Mem0。
- Mem0 只负责**跨会话仍然有用的长期记忆**：项目约定、用户偏好、已确认结论、
  人工纠正等。每轮对话结束后抽取入库，下一轮或下一个会话开始时按相关性召回，
  拼进系统提示词。
- Mem0 不可用（未安装 / 初始化失败 / 后端不可达）时自动降级为空实现，
  绝不影响标注主流程——这与项目里「没配 LLM key 时 Agent 不可用、但纯人工
  标注不受影响」的边界一致。

配置见 `configs/default.yaml` 的 `memory:` 段。
"""

from __future__ import annotations

import inspect
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..config import Config, get_config

# 本项目的记忆是内部数据，不上报 Mem0 的 PostHog 遥测。
# 必须在 import mem0 之前设置（mem0 在导入时读取该变量）。
os.environ.setdefault("MEM0_TELEMETRY", "false")

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #

@dataclass
class MemoryItem:
    """一条长期记忆（已归一化，屏蔽 Mem0 各版本的返回差异）。"""

    id: str = ""
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float | None = None


class BaseMemory:
    """记忆后端接口。默认实现是「什么都没做」，便于降级。"""

    name = "none"
    available = False
    reason = ""

    def add(
        self,
        messages: Sequence[dict[str, str]] | str,
        *,
        user_id: str,
        metadata: dict[str, Any] | None = None,
        infer: bool | None = None,
    ) -> list[MemoryItem]:
        return []

    def search(self, query: str, *, user_id: str, limit: int = 5) -> list[MemoryItem]:
        return []

    def get_all(self, *, user_id: str, limit: int = 100) -> list[MemoryItem]:
        return []

    def delete(self, memory_id: str, *, user_id: str) -> bool:
        """删除前必须校验该记忆属于 user_id，避免跨项目误删。"""
        return False

    def reset(self, *, user_id: str) -> bool:
        return False


class NullMemory(BaseMemory):
    """未启用或初始化失败时的空实现；调用方无需判空。"""

    name = "null"

    def __init__(self, reason: str = "disabled"):
        self.reason = reason


# --------------------------------------------------------------------------- #
# Mem0 适配器
# --------------------------------------------------------------------------- #

def _normalize_items(payload: Any) -> list[MemoryItem]:
    """把 Mem0 各版本/各接口的返回统一成 ``list[MemoryItem]``。

    见过的形态：
      - {"results": [{"id", "memory", "score", "metadata"}]}
      - {"memories": [...]}
      - [{"id", "memory", ...}]
      - ["纯文本", ...]
    """
    if isinstance(payload, dict):
        rows = payload.get("results") or payload.get("memories") or []
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []

    items: list[MemoryItem] = []
    for row in rows:
        if isinstance(row, str):
            items.append(MemoryItem(text=row))
            continue
        if not isinstance(row, dict):
            continue
        text = row.get("memory") or row.get("text") or row.get("data") or ""
        if not str(text).strip():
            continue
        score = row.get("score")
        items.append(MemoryItem(
            id=str(row.get("id") or ""),
            text=str(text).strip(),
            metadata=dict(row.get("metadata") or {}),
            score=float(score) if isinstance(score, (int, float)) else None,
        ))
    return items


class Mem0Memory(BaseMemory):
    """Mem0 的轻量封装。所有调用串行化：Mem0 的本地实例不是线程安全的。"""

    name = "mem0"
    available = True

    def __init__(self, config: dict[str, Any], *, default_user: str = "annotate_ag"):
        from mem0 import Memory  # 延迟导入：没装 mem0 时项目仍能启动

        self.default_user = default_user
        self._lock = threading.RLock()
        self._memory = Memory.from_config(config)

    # -- 写 ------------------------------------------------------------- #

    def add(
        self,
        messages: Sequence[dict[str, str]] | str,
        *,
        user_id: str,
        metadata: dict[str, Any] | None = None,
        infer: bool | None = None,
    ) -> list[MemoryItem]:
        kwargs: dict[str, Any] = {
            "user_id": user_id or self.default_user,
            "metadata": metadata or {},
        }
        # 老版本的 add() 没有 infer 参数。用签名判断而不是 catch TypeError，
        # 否则会把 mem0 内部真正的 TypeError 也吞掉并重试一次。
        params = inspect.signature(self._memory.add).parameters
        supports_infer = (
            "infer" in params
            or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        )
        if infer is not None and supports_infer:
            kwargs["infer"] = infer

        with self._lock:
            try:
                result = self._memory.add(messages, **kwargs)
            except Exception:
                if kwargs.get("infer") is False:
                    raise
                # 抽取失败（LLM 超时/JSON 不合法）时退回原文存储，
                # 至少保证「用户说过的话」不丢。
                logger.warning("Mem0 抽取失败，退回 infer=False 原文存储", exc_info=True)
                kwargs["infer"] = False
                result = self._memory.add(messages, **kwargs)
        return _normalize_items(result)

    # -- 读 ------------------------------------------------------------- #

    @staticmethod
    def _search_kwargs(method: Any, uid: str, limit: int) -> tuple[dict, dict]:
        """按 Mem0 版本选择参数。

        Mem0 2.x：``search(query, top_k=..., filters={"user_id": ...})``
        Mem0 0.x/1.x：``search(query, user_id=..., limit=...)``
        用签名判断，避免用异常做版本探测。
        """
        params = inspect.signature(method).parameters
        if "filters" in params and "top_k" in params:
            return {"top_k": limit, "filters": {"user_id": uid}}, {}
        return {"user_id": uid, "limit": limit}, {}

    def search(self, query: str, *, user_id: str, limit: int = 5) -> list[MemoryItem]:
        uid = user_id or self.default_user
        with self._lock:
            kwargs, _ = self._search_kwargs(self._memory.search, uid, limit)
            result = self._memory.search(query, **kwargs)
        return _normalize_items(result)[:limit]

    def get_all(self, *, user_id: str, limit: int = 100) -> list[MemoryItem]:
        uid = user_id or self.default_user
        with self._lock:
            params = inspect.signature(self._memory.get_all).parameters
            if "filters" in params and "top_k" in params:
                result = self._memory.get_all(
                    top_k=limit, filters={"user_id": uid},
                )
            else:
                result = self._memory.get_all(user_id=uid)
        return _normalize_items(result)[:limit]

    def _delete_unchecked(self, memory_id: str) -> bool:
        with self._lock:
            try:
                self._memory.delete(memory_id)
                return True
            except Exception:  # noqa: BLE001 - 删除失败如实返回
                logger.warning("删除 Mem0 记忆失败 id=%s", memory_id, exc_info=True)
                return False

    def delete(self, memory_id: str, *, user_id: str) -> bool:
        """只删除属于 user_id 的记忆；id 来自别的项目时返回 False。"""
        if not memory_id:
            return False
        owned = {item.id for item in self.get_all(user_id=user_id, limit=1000)}
        if memory_id not in owned:
            logger.warning(
                "拒绝删除不属于 %s 的记忆 id=%s", user_id, memory_id,
            )
            return False
        return self._delete_unchecked(memory_id)

    def reset(self, *, user_id: str) -> bool:
        """只清空指定用户的记忆。

        不能用 Mem0 的 ``reset()``：它会删掉整个向量集合（所有项目/用户）。
        逐条删除虽然慢一点，但边界安全。
        """
        target = user_id or self.default_user
        ok = True
        for _ in range(100):  # 防御性上限，避免后端异常时死循环
            items = self.get_all(user_id=target, limit=200)
            if not items:
                break
            removed = 0
            for item in items:
                # items 已经来自 get_all(user_id=target)，无需再查一次归属；
                # 逐条重查会让 reset 的复杂度变成 O(n²)。
                if item.id and self._delete_unchecked(item.id):
                    removed += 1
            if removed == 0:
                ok = False
                break
        return ok


# --------------------------------------------------------------------------- #
# 配置与工厂
# --------------------------------------------------------------------------- #

def _resolve_path(cfg: Config, value: Any) -> str:
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = cfg.data_root / p
    return str(p)


def build_mem0_config(cfg: Config) -> tuple[dict[str, Any], str]:
    """从项目配置生成 Mem0 的 config 字典，返回 (config, default_user)。"""
    mem = cfg.get("memory", {}) or {}
    if not isinstance(mem, dict):
        raise ValueError("memory 配置必须是 mapping")

    user = str(mem.get("user_id") or "annotate_ag")

    vector_store = dict(mem.get("vector_store") or {})
    vs_config = dict(vector_store.get("config") or {})
    if "path" in vs_config:
        vs_config["path"] = _resolve_path(cfg, vs_config["path"])
    vector_store["config"] = vs_config
    if not vector_store.get("provider"):
        vector_store["provider"] = "qdrant"
    vs_config.setdefault("collection_name", "annotate_ag")

    config: dict[str, Any] = {
        "vector_store": vector_store,
        "llm": dict(mem.get("llm") or {}),
        "embedder": dict(mem.get("embedder") or {}),
        "version": "v1.1",
    }

    history = mem.get("history_db_path", "memory/history.db")
    config["history_db_path"] = _resolve_path(cfg, history)

    # 记忆的 LLM 默认跟随主 provider（DeepSeek / 本地 vLLM 都是 OpenAI 兼容）。
    # MEMORY_LLM_* 里显式写了的字段优先；留空才回落到 llm.default。
    llm_cfg = config.get("llm") or {}
    llm_inner = dict(llm_cfg.get("config") or {})
    if not llm_cfg.get("provider"):
        llm_cfg["provider"] = "openai"
    active = str(cfg.get("llm.default", "deepseek") or "deepseek")
    prefix = f"llm.providers.{active}"
    fallbacks = {
        "model": cfg.get(f"{prefix}.model", "deepseek-chat"),
        "api_key": cfg.get(f"{prefix}.api_key", ""),
        "openai_base_url": cfg.get(
            f"{prefix}.base_url", "https://api.deepseek.com",
        ),
    }
    for key, value in fallbacks.items():
        if not llm_inner.get(key):
            llm_inner[key] = value
    llm_cfg["config"] = llm_inner
    config["llm"] = llm_cfg

    return config, user


def memory_user_id(project_id: str = "", cfg: Config | None = None) -> str:
    """Mem0 的 user_id：按项目隔离，避免项目之间的记忆互相污染。"""
    cfg = cfg or get_config()
    base = str(cfg.get("memory.user_id", "annotate_ag"))
    return f"{base}:{project_id}" if project_id else base


_MEMORY: BaseMemory | None = None
_MEMORY_LOCK = threading.Lock()


def build_memory(cfg: Config | None = None) -> BaseMemory:
    """按配置构造记忆后端；失败时返回 NullMemory（不抛异常）。"""
    cfg = cfg or get_config()
    if not cfg.get("memory.enabled", False):
        return NullMemory("memory.enabled=false")
    try:
        # sentence-transformers 会读 HF_HOME/HF_ENDPOINT；必须在加载模型前设好，
        # 否则模型会落到根分区，且直连 huggingface.co（本机不通）。
        try:
            from ..config import apply_runtime_env

            apply_runtime_env(cfg)
        except Exception:  # noqa: BLE001 - 环境变量不是硬依赖
            logger.debug("设置 HF/Torch 环境变量失败（忽略）", exc_info=True)

        config, user = build_mem0_config(cfg)
        # Mem0 / SQLAlchemy 只会创建文件，不会创建父目录；qdrant 本地模式同理
        try:
            Path(config["history_db_path"]).parent.mkdir(parents=True, exist_ok=True)
            vs_path = config["vector_store"]["config"].get("path")
            if vs_path:
                Path(str(vs_path)).mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.debug("创建记忆目录失败（交给 Mem0 报错）", exc_info=True)

        mem = Mem0Memory(config, default_user=user)
        logger.info("Mem0 长期记忆已启用（user=%s）", user)
        return mem
    except Exception as exc:  # noqa: BLE001 - 记忆不可用不能影响主流程
        logger.warning("Mem0 初始化失败，长期记忆降级为空：%s", exc)
        return NullMemory(str(exc))


def get_memory(cfg: Config | None = None) -> BaseMemory:
    """进程级单例。API 是多线程的，用锁保证只初始化一次。"""
    global _MEMORY
    with _MEMORY_LOCK:
        if _MEMORY is None:
            _MEMORY = build_memory(cfg)
        return _MEMORY


def get_memory_if_ready() -> BaseMemory | None:
    """不等待初始化：预热线程还在构建 Mem0 时返回 None。

    ``build_memory`` 要加载本地 embedding，首次约 30 秒，并且 ``get_memory``
    会一直持锁。首条消息不应为此排队——拿不到就跳过本轮记忆，预热完成后
    后续轮次自然恢复。
    """
    return _MEMORY


# --------------------------------------------------------------------------- #
# 拼进系统提示词
# --------------------------------------------------------------------------- #

def format_memory_context(items: Sequence[MemoryItem], *, max_chars: int = 1600) -> str:
    """把召回的记忆排成系统提示词里的一段。没有记忆时返回空串。"""
    lines = [item.text.strip() for item in items if item.text.strip()]
    if not lines:
        return ""
    out: list[str] = ["", "# 长期记忆（来自 Mem0，可能不完整，仅作参考）"]
    used = 0
    for text in lines:
        line = f"- {text}"
        if used + len(line) > max_chars:
            break
        out.append(line)
        used += len(line)
    return "\n".join(out)
