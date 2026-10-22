"""LLM Provider 层。

统一接口，多个后端：
  - `OpenAICompatProvider`：DeepSeek（默认）与本地 vLLM 都是 OpenAI 兼容接口，
    共用一份实现，只是 base_url / model 不同。
  - 视觉能力不在这一层——DeepSeek 没有视觉。看图的活儿交给本地视觉栈
    （CLIP 常开打分 + Qwen3-VL 按需查验，见方案第 4.3 节）。

几个必须遵守的细节：
  1. **规划与工具调用固定用带 function calling 的模型**（DeepSeek 上是
     `deepseek-chat`）。`deepseek-reasoner` 历史上不支持 Function Calling /
     JSON Output，用了会静默拿不到工具调用。
  2. **稳定前缀放最前面**（系统提示词 → 工具定义 → 历史消息），且其中不能出现
     时间戳 / UUID / 未排序 JSON。DeepSeek 有自动上下文缓存，前缀一变缓存全失效，
     成本和延迟都会涨。
  3. 结构化输出用 `response_format={"type":"json_object"}` + pydantic 校验，
     解析失败时把错误回灌让模型自我修正（见 planner）。
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..config import get_config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """LLM 调用失败（含配置缺失）。"""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_openai(cls, raw: Any) -> "ToolCall":
        try:
            args = json.loads(raw.function.arguments or "{}")
        except json.JSONDecodeError:
            # 模型偶尔会给出非严格 JSON。这里不抛异常——把它当成空参数交给
            # 工具层去报「缺参数」，比在解析层炸掉更容易诊断。
            logger.warning("工具 %s 的参数不是合法 JSON：%r", raw.function.name,
                           (raw.function.arguments or "")[:300])
            args = {}
        return cls(id=raw.id, name=raw.function.name, arguments=args)


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""
    model: str = ""

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def to_message(self) -> dict[str, Any]:
        """转回 OpenAI 兼容的 assistant 消息，用于追加到对话历史。"""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name,
                                 "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                }
                for tc in self.tool_calls
            ]
        return msg


class LLMProvider(ABC):
    """所有后端的统一接口。"""

    name: str = "base"

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """一次对话补全。"""

    def health(self) -> dict[str, Any]:
        return {"provider": self.name}

    # --- 便捷封装 ---

    def ask_json(self, system: str, user: str, *, tools=None,
                 max_tokens: int | None = None) -> LLMResponse:
        """要求返回 JSON 对象。

        注意 messages 的顺序固定为 [system, user]，系统提示词在前——
        这样前缀稳定，能命中 DeepSeek 的上下文缓存。
        """
        return self.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            tools=tools,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
        )


class OpenAICompatProvider(LLMProvider):
    """OpenAI 兼容后端（DeepSeek / 本地 vLLM / 其他同构服务）。"""

    def __init__(self, cfg: dict[str, Any], name: str = "openai_compat"):
        self.name = name
        self.base_url = str(cfg.get("base_url", ""))
        self.api_key = str(cfg.get("api_key", "") or "EMPTY")
        self.model = str(cfg.get("model", ""))
        self.reasoning_model = str(cfg.get("reasoning_model", "") or self.model)
        self.max_tokens = int(cfg.get("max_tokens", 4096))
        self.temperature = float(cfg.get("temperature", 0.2))
        self.timeout = float(cfg.get("timeout", 120))
        self.max_retries = int(cfg.get("max_retries", 2))
        self.context_cache = bool(cfg.get("context_cache", False))
        self._client = None

    # ------------------------------------------------------------------ #

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import openai
        except ImportError as exc:
            raise LLMError(
                "缺少 openai 包。DeepSeek 与本地 vLLM 都是 OpenAI 兼容接口，"
                "用同一客户端：pip install openai"
            ) from exc

        if not self.base_url:
            raise LLMError(f"provider {self.name} 没配置 base_url")
        if self.api_key in ("", "${DEEPSEEK_API_KEY}"):
            raise LLMError(
                "DeepSeek API key 为空。请填写项目根目录的 .env"
                "（DEEPSEEK_API_KEY=sk-...），"
                "或设置环境变量 DEEPSEEK_API_KEY，"
                "或写进 configs/llm.yaml 的 providers.deepseek.api_key。"
            )

        self._client = openai.OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        return self._client

    # ------------------------------------------------------------------ #

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format:
            kwargs["response_format"] = response_format

        try:
            raw = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"{self.name} 调用失败：{type(exc).__name__}: {exc}") from exc

        choice = raw.choices[0]
        msg = choice.message
        usage_raw = getattr(raw, "usage", None)

        return LLMResponse(
            content=(msg.content or ""),
            tool_calls=[ToolCall.from_openai(tc) for tc in (msg.tool_calls or [])],
            usage={
                "prompt_tokens": int(getattr(usage_raw, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_raw, "completion_tokens", 0) or 0),
                # DeepSeek 的上下文缓存命中量（字段名各家不同，尽力而为）
                "cached_tokens": int(
                    getattr(usage_raw, "prompt_cache_hit_tokens", 0)
                    or getattr(usage_raw, "cache_read_input_tokens", 0)
                    or 0
                ),
            },
            finish_reason=str(choice.finish_reason or ""),
            model=str(getattr(raw, "model", kwargs["model"])),
        )

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "has_key": bool(self.api_key and self.api_key != "EMPTY"),
        }


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #

_PROVIDERS: dict[str, LLMProvider] = {}


def get_provider(name: str | None = None) -> LLMProvider:
    """按配置取 provider（带缓存）。不传 name 则用 `llm.default`。"""
    cfg = get_config()
    name = name or str(cfg.get("llm.default", "deepseek"))
    if name in _PROVIDERS:
        return _PROVIDERS[name]

    pcfg = cfg.get(f"llm.providers.{name}")
    if not pcfg:
        raise LLMError(
            f"未配置 provider {name!r}。已有："
            f"{list((cfg.get('llm.providers') or {}).keys())}"
        )

    ptype = str(pcfg.get("type", "openai_compat"))
    if ptype != "openai_compat":
        raise LLMError(f"暂不支持的 provider 类型：{ptype}")

    provider = OpenAICompatProvider(pcfg, name=name)
    _PROVIDERS[name] = provider
    return provider


def reset_providers() -> None:
    """测试用：清掉缓存的 provider（改了配置后强制重建）。"""
    _PROVIDERS.clear()


def tool_schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: Iterable[str] = (),
) -> dict[str, Any]:
    """构造 OpenAI 兼容的工具定义。

    工具顺序会影响提示词前缀——**必须保持稳定**（不要在运行时按需排序或过滤），
    否则每次请求前缀都变，DeepSeek 的上下文缓存就全失效了。
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }
