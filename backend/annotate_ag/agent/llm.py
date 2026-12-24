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
import os
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..config import get_config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """LLM 调用失败（含配置缺失）。"""


def _as_bool(value: Any, default: bool = False) -> bool:
    """YAML/环境变量展开后布尔值可能是字符串（"true"/"false"）。"""
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并两个 dict；override 优先（用于环境变量补充 extra_body）。"""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _message_chars(message: dict[str, Any]) -> int:
    """消息占用的字符数（content + tool_calls 参数）。"""
    content = message.get("content")
    size = len(content) if isinstance(content, str) else 0
    calls = message.get("tool_calls")
    if calls:
        size += len(json.dumps(calls, ensure_ascii=False))
    return size


def _truncate_tool_results(
    messages: list[dict[str, Any]], max_chars: int,
) -> list[dict[str, Any]]:
    """单条 tool 结果过长时截断，保留开头（通常含 total / 前几条）。

    本地模型上下文有限，而 tool 可能返回几十 KB 的标注列表；整条带进
    提示词会挤掉对话历史。截断后模型仍能看到总数和样本，需要更多数据
    时可以再调一次工具。
    """
    if max_chars <= 0:
        return messages
    out: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if (
            message.get("role") == "tool"
            and isinstance(content, str)
            and len(content) > max_chars
        ):
            message = dict(message)
            message["content"] = (
                content[:max_chars]
                + f"\n…[工具结果过长，已截断；原长 {len(content)} 字符]"
            )
        out.append(message)
    return out


def _trim_history(
    messages: list[dict[str, Any]], max_chars: int, tool_max_chars: int,
) -> list[dict[str, Any]]:
    """保留 system + 最近若干轮，避免小上下文模型报 400。

    按「用户消息」切轮次：绝不从 tool 消息或 assistant 中间截断，
    否则会留下孤立的 tool_call。历史仍完整保存在数据库里，只是本轮
    不发给模型；模型需要旧信息时可以重新调用工具。
    """
    if not messages or max_chars <= 0:
        return messages

    msgs = _truncate_tool_results(messages, tool_max_chars)
    head_end = 0
    while head_end < len(msgs) and msgs[head_end].get("role") == "system":
        head_end += 1
    head, body = msgs[:head_end], msgs[head_end:]
    if not body:
        return msgs

    sizes = [_message_chars(m) for m in body]
    budget = max_chars - sum(_message_chars(m) for m in head)
    starts = [i for i, m in enumerate(body) if m.get("role") == "user"]
    if not starts:
        return head + body[-1:]

    best = starts[-1]
    used = sum(sizes[best:])
    for idx in reversed(starts[:-1]):
        extra = sum(sizes[idx:best])
        if used + extra > budget:
            break
        used += extra
        best = idx
    return head + body[best:]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_openai(cls, raw: Any) -> "ToolCall":
        raw_args = raw.function.arguments
        if isinstance(raw_args, dict):
            # 少数本地服务/代理直接把参数解析成对象返回（非标准但常见）
            args = raw_args
        else:
            try:
                args = json.loads(raw_args or "{}")
            except (json.JSONDecodeError, TypeError):
                # 模型偶尔会给出非严格 JSON。这里不抛异常——把它当成空参数交给
                # 工具层去报「缺参数」，比在解析层炸掉更容易诊断。
                logger.warning("工具 %s 的参数不是合法 JSON：%r", raw.function.name,
                               str(raw_args or "")[:300])
                args = {}
        return cls(id=raw.id, name=raw.function.name, arguments=args)


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""
    model: str = ""
    #: 流式输出被取消（未完整生成）
    cancelled: bool = False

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

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        on_delta=None,
        should_stop=None,
    ) -> LLMResponse:
        """流式对话补全的默认实现。

        回退到 :meth:`chat` 并把完整内容一次性交给 ``on_delta``，方便只实现了
        非流式接口的 provider/测试假实现；OpenAI 兼容后端会覆盖为真正的逐 chunk
        流式解析。
        """
        if should_stop is not None and should_stop():
            return LLMResponse(cancelled=True, finish_reason="cancelled")
        resp = self.chat(
            messages,
            tools=tools,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if on_delta is not None and resp.content:
            try:
                on_delta(resp.content)
            except Exception:  # noqa: BLE001 - 回调异常不能弄坏对话
                logger.debug("chat_stream on_delta 回调异常（忽略）", exc_info=True)
        return resp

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
        # 模型上下文窗口（token）。0=未配置，此时 AgentLoop 的上下文保护关闭。
        self.context_window_tokens = int(cfg.get("context_window_tokens", 0) or 0)
        self.temperature = float(cfg.get("temperature", 0.2))
        self.timeout = float(cfg.get("timeout", 120))
        self.max_retries = int(cfg.get("max_retries", 2))
        self.context_cache = _as_bool(cfg.get("context_cache"), default=False)
        self._client = None

        self.auth_required = _as_bool(cfg.get("auth_required"), default=True)
        self.supports_json_mode = _as_bool(
            cfg.get("supports_json_mode"), default=True,
        )
        self.tool_choice = str(cfg.get("tool_choice") or "auto")

        # 服务端特有的请求体字段（vLLM 的 chat_template_kwargs 等）。
        # YAML 里可以写对象，也可以用 JSON 字符串走环境变量。
        extra = cfg.get("extra_body") or {}
        if isinstance(extra, str):
            try:
                extra = json.loads(extra) if extra.strip() else {}
            except json.JSONDecodeError as exc:
                raise LLMError(
                    f"provider {name} 的 extra_body 不是合法 JSON：{exc}"
                ) from exc
        if not isinstance(extra, dict):
            extra = {}
        # 通用覆盖：provider 名为 local_llm 时可用 LOCAL_LLM_EXTRA_BODY 传 JSON，
        # 用来适配不同模型的模板参数（如 Qwen 的 enable_thinking、其他服务的开关）。
        env_key = f"{name.upper().replace('-', '_')}_EXTRA_BODY"
        raw_env_extra = os.environ.get(env_key, "").strip()
        if raw_env_extra:
            try:
                env_extra = json.loads(raw_env_extra)
            except json.JSONDecodeError as exc:
                raise LLMError(
                    f"环境变量 {env_key} 不是合法 JSON：{exc}"
                ) from exc
            if isinstance(env_extra, dict):
                extra = _deep_merge(extra, env_extra)
        # YAML 里 ${LOCAL_LLM_ENABLE_THINKING:-false} 展开后是字符串 "false"；
        # 聊天模板按真值判断，必须转成布尔值，否则字符串 "false" 仍是真。
        chat_kwargs = extra.get("chat_template_kwargs")
        if (
            isinstance(chat_kwargs, dict)
            and "enable_thinking" in chat_kwargs
            and not isinstance(chat_kwargs["enable_thinking"], bool)
        ):
            chat_kwargs = dict(chat_kwargs)
            chat_kwargs["enable_thinking"] = _as_bool(
                chat_kwargs["enable_thinking"], default=False,
            )
            extra = {**extra, "chat_template_kwargs": chat_kwargs}
        self.extra_body = extra
        # 0 = 不限制（DeepSeek 等大上下文模型保持原行为）；本地小上下文模型
        # 在 llm.yaml 里设值，超出时只保留最近几轮。
        self.history_max_chars = int(cfg.get("history_max_chars", 0) or 0)
        self.tool_result_max_chars = int(
            cfg.get("tool_result_max_chars", 12000) or 0,
        )
        self._probe_cache: tuple[float, dict[str, Any]] | None = None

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
        if self.auth_required and (
            not self.api_key or self.api_key in ("EMPTY", "${DEEPSEEK_API_KEY}")
            ):
            raise LLMError(
                f"provider {self.name} 需要 API key。请在项目根目录 .env 中设置"
                "DEEPSEEK_API_KEY（DeepSeek）或 LOCAL_LLM_API_KEY（本地服务），"
                "或直接在 configs/llm.yaml 里填写 api_key；"
                "本地服务不校验 key 时设 auth_required: false。"
            )

        self._client = openai.OpenAI(
            base_url=self.base_url,
            api_key=self.api_key or "EMPTY",    # OpenAI SDK 要求非空字符串
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        return self._client

    # ------------------------------------------------------------------ #

    def _request_kwargs(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
        tool_choice: str | None = None,
    ) -> dict[str, Any]:
        if self.history_max_chars > 0:
            messages = _trim_history(
                messages, self.history_max_chars, self.tool_result_max_chars,
            )
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or self.tool_choice
        if response_format and self.supports_json_mode:
            kwargs["response_format"] = response_format
        if self.extra_body:
            # OpenAI SDK 会把 extra_body 合并进请求 JSON
            kwargs["extra_body"] = self.extra_body
        return kwargs

    @staticmethod
    def _usage_dict(usage_raw: Any) -> dict[str, int]:
        details = getattr(usage_raw, "prompt_tokens_details", None)
        return {
            "prompt_tokens": int(getattr(usage_raw, "prompt_tokens", 0) or 0),
            "completion_tokens": int(
                getattr(usage_raw, "completion_tokens", 0) or 0
            ),
            # 缓存命中量各家字段不同：DeepSeek / Anthropic 兼容 / OpenAI & vLLM
            "cached_tokens": int(
                getattr(usage_raw, "prompt_cache_hit_tokens", 0)
                or getattr(usage_raw, "cache_read_input_tokens", 0)
                or getattr(details, "cached_tokens", 0)
                or 0
            ),
        }

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        client = self._get_client()
        kwargs = self._request_kwargs(
            messages,
            tools=tools,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=temperature,
            model=model,
            tool_choice=tool_choice,
        )

        try:
            raw = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"{self.name} 调用失败：{type(exc).__name__}: {exc}") from exc

        choice = raw.choices[0]
        msg = choice.message
        usage_raw = getattr(raw, "usage", None)
        details = getattr(usage_raw, "prompt_tokens_details", None)

        return LLMResponse(
            content=(msg.content or ""),
            tool_calls=[ToolCall.from_openai(tc) for tc in (msg.tool_calls or [])],
            usage={
                "prompt_tokens": int(getattr(usage_raw, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_raw, "completion_tokens", 0) or 0),
                # 缓存命中量各家字段不同：DeepSeek / Anthropic 兼容 / OpenAI & vLLM
                "cached_tokens": int(
                    getattr(usage_raw, "prompt_cache_hit_tokens", 0)
                    or getattr(usage_raw, "cache_read_input_tokens", 0)
                    or getattr(details, "cached_tokens", 0)
                    or 0
                ),
            },
            finish_reason=str(choice.finish_reason or ""),
            model=str(getattr(raw, "model", kwargs["model"])),
        )

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
        tool_choice: str | None = None,
        on_delta=None,
        should_stop=None,
    ) -> LLMResponse:
        """逐 chunk 流式调用；累积正文与分片 tool_calls 后返回完整 LLMResponse。

        - ``on_delta(text)`` 在每个正文增量到达时调用（异常会被吞掉，不影响流）。
        - ``should_stop()`` 为真时尽早关闭流并返回 ``cancelled=True``；
          半截内容不会落库（由 AgentLoop 丢弃）。
        """
        client = self._get_client()
        kwargs = self._request_kwargs(
            messages,
            tools=tools,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=temperature,
            model=model,
            tool_choice=tool_choice,
        )
        kwargs["stream"] = True

        if should_stop is not None and should_stop():
            return LLMResponse(cancelled=True, finish_reason="cancelled")

        try:
            stream = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"{self.name} 调用失败：{type(exc).__name__}: {exc}") from exc

        content_parts: list[str] = []
        tool_parts: dict[int, dict[str, str]] = {}
        usage_raw = None
        finish_reason = ""
        model_name = str(kwargs["model"])
        cancelled = False

        def close_stream() -> None:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass

        try:
            for chunk in stream:
                if should_stop is not None and should_stop():
                    cancelled = True
                    close_stream()
                    break
                if getattr(chunk, "usage", None) is not None:
                    usage_raw = chunk.usage
                chunk_model = getattr(chunk, "model", None)
                if chunk_model:
                    model_name = str(chunk_model)
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice = choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = str(choice.finish_reason)
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                text = getattr(delta, "content", None)
                if text:
                    content_parts.append(text)
                    if on_delta is not None:
                        try:
                            on_delta(text)
                        except Exception:  # noqa: BLE001 - 回调异常不能弄坏流
                            logger.debug("chat_stream on_delta 回调异常（忽略）",
                                         exc_info=True)
                for tc in (getattr(delta, "tool_calls", None) or []):
                    idx = int(getattr(tc, "index", 0) or 0)
                    part = tool_parts.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""},
                    )
                    tc_id = getattr(tc, "id", None)
                    if tc_id:
                        # 部分服务每个 chunk 都重复同一个 id；不要重复拼接
                        if not part["id"]:
                            part["id"] = str(tc_id)
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        name = getattr(fn, "name", None)
                        if name:
                            part["name"] += str(name)
                        args = getattr(fn, "arguments", None)
                        if args is not None:
                            part["arguments"] += (
                                args if isinstance(args, str) else json.dumps(args)
                            )
                # 回调里或处理期间收到停止信号：不再拉取下一个 chunk
                if should_stop is not None and should_stop():
                    cancelled = True
                    close_stream()
                    break
        except Exception as exc:  # noqa: BLE001
            close_stream()
            raise LLMError(
                f"{self.name} 流式调用失败：{type(exc).__name__}: {exc}"
            ) from exc

        if cancelled or (should_stop is not None and should_stop()):
            return LLMResponse(
                content="".join(content_parts),
                finish_reason="cancelled",
                model=model_name,
                cancelled=True,
            )

        tool_calls: list[ToolCall] = []
        for idx in sorted(tool_parts):
            part = tool_parts[idx]
            raw_args = part["arguments"] or "{}"
            try:
                arguments = json.loads(raw_args)
            except (json.JSONDecodeError, TypeError):
                logger.warning(
                    "工具 %s 的流式参数不是合法 JSON：%r",
                    part["name"], raw_args[:300],
                )
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {"value": arguments}
            tool_calls.append(ToolCall(
                id=part["id"] or f"call_{idx}",
                name=part["name"],
                arguments=arguments,
            ))

        return LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            usage=self._usage_dict(usage_raw),
            finish_reason=finish_reason,
            model=model_name,
        )

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "has_key": bool(self.api_key and self.api_key != "EMPTY"),
            "auth_required": self.auth_required,
            "configured": bool(self.base_url and self.model),
            "supports_json_mode": self.supports_json_mode,
            "extra_body": bool(self.extra_body),
            "context_window_tokens": self.context_window_tokens,
            "history_max_chars": self.history_max_chars,
        }

    def probe(self, *, force: bool = False, cache_seconds: float = 10.0,
              timeout: float = 2.0) -> dict[str, Any]:
        """轻量探测服务是否可达（GET {base_url}/models）。

        只用于健康提示，不参与调用决策。结果缓存 10 秒，
        避免面板反复打开时每次都卡 2 秒。
        """
        now = time.time()
        if (
            not force
            and self._probe_cache is not None
            and now - self._probe_cache[0] < cache_seconds
        ):
            return self._probe_cache[1]

        import httpx

        url = self.base_url.rstrip("/") + "/models"
        headers = {}
        if self.auth_required and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = httpx.get(url, headers=headers, timeout=timeout)
            ok = resp.status_code < 500
            result = {
                "reachable": ok,
                "reachable_status": resp.status_code,
                "reachable_error": "" if ok else f"HTTP {resp.status_code}",
            }
        except Exception as exc:  # noqa: BLE001 - 探测失败只影响提示
            result = {
                "reachable": False,
                "reachable_status": 0,
                "reachable_error": f"{type(exc).__name__}: {exc}",
            }

        self._probe_cache = (now, result)
        return result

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
