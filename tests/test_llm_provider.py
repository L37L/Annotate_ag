"""LLM Provider 适配层的离线测试。

不连真实服务：用假的 ``openai`` / ``httpx`` 模块验证请求参数与返回解析。
覆盖本地部署（vLLM/SGLang）与 DeepSeek 共用的那层逻辑。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from annotate_ag.agent.llm import (
    LLMError,
    OpenAICompatProvider,
    ToolCall,
)

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# 假 OpenAI SDK
# --------------------------------------------------------------------------- #

class _Msg:
    def __init__(self, content: str = "", tool_calls: list[Any] | None = None):
        self.content = content
        self.tool_calls = tool_calls


class _Choice:
    def __init__(self, message: _Msg, finish_reason: str = "stop"):
        self.message = message
        self.finish_reason = finish_reason


class _UsageDetails:
    def __init__(self, cached_tokens: int = 0):
        self.cached_tokens = cached_tokens


class _Usage:
    def __init__(self, prompt: int = 10, completion: int = 2,
                 cached: int = 0):
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.prompt_tokens_details = _UsageDetails(cached)


class _Response:
    def __init__(self, content: str = "收到", tool_calls=None,
                 finish_reason: str = "stop", usage: _Usage | None = None):
        self.choices = [_Choice(_Msg(content, tool_calls), finish_reason)]
        self.usage = usage or _Usage()
        self.model = "fake-model"


def install_fake_openai(monkeypatch, response: _Response) -> list[dict]:
    """把 ``import openai`` 替换成假模块，返回捕获的请求 kwargs 列表。"""
    captured: list[dict] = []

    class _Completions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return response

    class _Chat:
        def __init__(self):
            self.completions = _Completions()

    class _Client:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.chat = _Chat()

    fake = types.ModuleType("openai")
    fake.OpenAI = _Client
    monkeypatch.setitem(sys.modules, "openai", fake)
    return captured


def make_provider(**overrides) -> OpenAICompatProvider:
    cfg: dict[str, Any] = {
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "Qwen3.5-4B",
        "api_key": "EMPTY",
        "auth_required": False,
        "timeout": 5,
        "max_retries": 0,
    }
    cfg.update(overrides)
    return OpenAICompatProvider(cfg, name="test")


# --------------------------------------------------------------------------- #
# 鉴权语义
# --------------------------------------------------------------------------- #

def test_local_provider_without_key_is_usable(monkeypatch):
    captured = install_fake_openai(monkeypatch, _Response())
    provider = make_provider()
    assert provider.health()["has_key"] is False
    assert provider.health()["auth_required"] is False
    r = provider.chat([{"role": "user", "content": "hi"}])
    assert r.content == "收到"
    assert captured[-1]["model"] == "Qwen3.5-4B"


def test_remote_provider_requires_real_key():
    provider = make_provider(auth_required=True, api_key="EMPTY")
    with pytest.raises(LLMError, match="需要 API key"):
        provider._get_client()

    provider = make_provider(auth_required=True, api_key="")
    with pytest.raises(LLMError):
        provider._get_client()


def test_remote_provider_with_key_does_not_raise(monkeypatch):
    install_fake_openai(monkeypatch, _Response())
    provider = make_provider(auth_required=True, api_key="sk-real")
    assert provider._get_client() is not None


def test_as_bool_accepts_yaml_strings(monkeypatch):
    install_fake_openai(monkeypatch, _Response())
    provider = make_provider(
        auth_required="false", supports_json_mode="true",
    )
    assert provider.auth_required is False
    assert provider.supports_json_mode is True


# --------------------------------------------------------------------------- #
# 请求参数
# --------------------------------------------------------------------------- #

def test_json_mode_can_be_disabled(monkeypatch):
    captured = install_fake_openai(monkeypatch, _Response())
    provider = make_provider(supports_json_mode=False)
    provider.ask_json("sys", "user")
    assert "response_format" not in captured[-1]

    provider = make_provider(supports_json_mode=True)
    provider.ask_json("sys", "user")
    assert captured[-1]["response_format"] == {"type": "json_object"}


def test_tool_choice_default_and_override(monkeypatch):
    captured = install_fake_openai(monkeypatch, _Response())
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]

    provider = make_provider()
    provider.chat([{"role": "user", "content": "x"}], tools=tools)
    assert captured[-1]["tool_choice"] == "auto"

    provider.chat([{"role": "user", "content": "x"}], tools=tools,
                  tool_choice="required")
    assert captured[-1]["tool_choice"] == "required"

    # 没有 tools 时不应发送 tool_choice
    provider.chat([{"role": "user", "content": "x"}])
    assert "tool_choice" not in captured[-1]


def test_extra_body_from_json_string_and_object(monkeypatch):
    captured = install_fake_openai(monkeypatch, _Response())
    provider = make_provider(
        extra_body='{"chat_template_kwargs": {"enable_thinking": false}}',
    )
    provider.chat([{"role": "user", "content": "x"}])
    assert captured[-1]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False},
    }

    provider = make_provider(extra_body={"foo": "bar"})
    provider.chat([{"role": "user", "content": "x"}])
    assert captured[-1]["extra_body"] == {"foo": "bar"}

    # 空字符串（环境变量默认值）等价于不发送
    provider = make_provider(extra_body="")
    provider.chat([{"role": "user", "content": "x"}])
    assert "extra_body" not in captured[-1]

    with pytest.raises(LLMError, match="extra_body"):
        make_provider(extra_body="{not json}")


def test_extra_body_env_override_merges(monkeypatch):
    monkeypatch.setenv(
        "TEST_EXTRA_BODY",
        '{"chat_template_kwargs": {"enable_thinking": "true"}, "top_k": 5}',
    )
    provider = make_provider(extra_body={
        "chat_template_kwargs": {"enable_thinking": False},
        "keep": 1,
    })
    assert provider.extra_body == {
        "chat_template_kwargs": {"enable_thinking": True},
        "keep": 1,
        "top_k": 5,
    }

    monkeypatch.setenv("TEST_EXTRA_BODY", "{not json")
    with pytest.raises(LLMError, match="TEST_EXTRA_BODY"):
        make_provider()


# --------------------------------------------------------------------------- #
# 返回解析
# --------------------------------------------------------------------------- #

def test_tool_call_accepts_dict_arguments():
    raw = types.SimpleNamespace(
        id="call_1", function=types.SimpleNamespace(
            name="list_images", arguments={"path": "/data"},
        ),
    )
    tc = ToolCall.from_openai(raw)
    assert tc.arguments == {"path": "/data"}


def test_tool_call_accepts_json_string_arguments():
    raw = types.SimpleNamespace(
        id="call_1", function=types.SimpleNamespace(
            name="list_images", arguments='{"path": "/data"}',
        ),
    )
    assert ToolCall.from_openai(raw).arguments == {"path": "/data"}


def test_usage_cache_fields(monkeypatch):
    usage = _Usage(prompt=100, completion=5, cached=64)
    install_fake_openai(monkeypatch, _Response(usage=usage))
    provider = make_provider()
    r = provider.chat([{"role": "user", "content": "x"}])
    assert r.usage == {
        "prompt_tokens": 100,
        "completion_tokens": 5,
        "cached_tokens": 64,
    }


def test_history_trimming_keeps_system_and_recent_turn(monkeypatch):
    captured = install_fake_openai(monkeypatch, _Response())
    provider = make_provider(
        history_max_chars=300, tool_result_max_chars=80,
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "旧问题" * 100},
        {"role": "assistant", "content": "旧回答" * 100},
        {"role": "user", "content": "新问题"},
        {"role": "assistant", "content": "",
         "tool_calls": [{
             "id": "c1", "type": "function",
             "function": {"name": "f", "arguments": "{}"},
         }]},
        {"role": "tool", "tool_call_id": "c1", "content": "x" * 1000},
    ]
    provider.chat(messages)

    sent = captured[-1]["messages"]
    assert sent[0]["role"] == "system"
    assert sent[0]["content"] == "sys"
    assert sent[1]["role"] == "user"
    assert sent[1]["content"] == "新问题"
    # 工具调用与 tool 结果必须成对保留
    assert sent[2]["tool_calls"][0]["id"] == "c1"
    assert sent[3]["role"] == "tool"
    assert sent[3]["tool_call_id"] == "c1"
    # 超长工具结果被截断，且带说明
    assert len(sent[3]["content"]) < 200
    assert "截断" in sent[3]["content"]


def test_history_trimming_disabled_by_default(monkeypatch):
    captured = install_fake_openai(monkeypatch, _Response())
    provider = make_provider()
    messages = [{"role": "system", "content": "sys"}] + [
        {"role": "user", "content": "x" * 1000} for _ in range(5)
    ]
    provider.chat(messages)
    assert len(captured[-1]["messages"]) == len(messages)


def test_response_to_message_roundtrip(monkeypatch):
    raw = types.SimpleNamespace(
        id="call_1", function=types.SimpleNamespace(
            name="list_images", arguments='{"path": "/data"}',
        ),
    )
    install_fake_openai(monkeypatch, _Response("想先看看目录", [raw]))
    provider = make_provider()
    r = provider.chat([{"role": "user", "content": "x"}])
    msg = r.to_message()
    assert msg["role"] == "assistant"
    assert msg["tool_calls"][0]["function"]["name"] == "list_images"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {
        "path": "/data",
    }


# --------------------------------------------------------------------------- #
# 可达性探测
# --------------------------------------------------------------------------- #

def test_probe_caches_and_handles_failure(monkeypatch):
    calls: list[str] = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(url)
        return types.SimpleNamespace(status_code=200)

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.get = fake_get
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    provider = make_provider()
    first = provider.probe()
    second = provider.probe()
    assert first["reachable"] is True
    assert second == first
    assert len(calls) == 1  # 第二次命中缓存

    def failing_get(*args, **kwargs):
        raise ConnectionError("refused")

    fake_httpx.get = failing_get
    result = provider.probe(force=True)
    assert result["reachable"] is False
    assert "ConnectionError" in result["reachable_error"]


# --------------------------------------------------------------------------- #
# 仓库配置与 Mem0 跟随主 provider
# --------------------------------------------------------------------------- #

def test_repo_llm_yaml_local_providers(monkeypatch):
    from annotate_ag.config import _expand_env

    for var in ("LOCAL_LLM_JSON_MODE", "LOCAL_QWEN_JSON_MODE",
                "LOCAL_LLM_EXTRA_BODY", "LOCAL_QWEN_EXTRA_BODY"):
        monkeypatch.delenv(var, raising=False)

    raw = yaml.safe_load((ROOT / "configs" / "llm.yaml").read_text("utf-8"))
    llm = _expand_env(raw)["llm"]
    for name in ("local_llm", "local_qwen"):
        provider = OpenAICompatProvider(llm["providers"][name], name=name)
        assert provider.auth_required is False
        assert provider.supports_json_mode is True
        assert provider.base_url.endswith("/v1")
        assert provider.model


def test_expand_env_boolean_placeholder(monkeypatch):
    from annotate_ag.config import _expand_env

    var = "ANNOTATE_AG_TEST_BOOL"
    monkeypatch.delenv(var, raising=False)
    assert _expand_env({"v": "${ANNOTATE_AG_TEST_BOOL:-false}"})["v"] is False
    assert _expand_env({"v": "prefix-${ANNOTATE_AG_TEST_BOOL}"})["v"] == "prefix-"

    monkeypatch.setenv(var, "true")
    assert _expand_env({"v": "${ANNOTATE_AG_TEST_BOOL:-false}"})["v"] is True
    assert _expand_env({"v": "prefix-${ANNOTATE_AG_TEST_BOOL}"})["v"] == "prefix-true"


class _StubConfig:
    def __init__(self, data: dict, data_root: Path | None = None):
        self._data = data
        self.data_root = data_root or Path("/tmp/annotate_ag_test_data")

    def get(self, dotted: str, default=None):
        cur = self._data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def test_mem0_follows_active_local_provider():
    from annotate_ag.services.memory import build_mem0_config

    cfg = _StubConfig({
        "memory": {
            "enabled": True,
            "llm": {"provider": "openai",
                    "config": {"model": "", "api_key": "",
                               "openai_base_url": ""}},
        },
        "llm": {
            "default": "local_llm",
            "providers": {
                "deepseek": {"model": "deepseek-chat",
                             "api_key": "sk-deepseek",
                             "base_url": "https://api.deepseek.com"},
                "local_llm": {"model": "Qwen3.5-4B",
                              "api_key": "EMPTY",
                              "base_url": "http://127.0.0.1:8000/v1"},
            },
        },
    })
    config, _ = build_mem0_config(cfg)
    assert config["llm"]["config"] == {
        "model": "Qwen3.5-4B",
        "api_key": "EMPTY",
        "openai_base_url": "http://127.0.0.1:8000/v1",
    }


def test_mem0_explicit_config_wins():
    from annotate_ag.services.memory import build_mem0_config

    cfg = _StubConfig({
        "memory": {
            "enabled": True,
            "llm": {"provider": "openai",
                    "config": {"model": "cheap-model",
                               "api_key": "sk-memory",
                               "openai_base_url": "http://mem:9000/v1"}},
        },
        "llm": {
            "default": "deepseek",
            "providers": {"deepseek": {
                "model": "deepseek-chat", "api_key": "sk-deepseek",
                "base_url": "https://api.deepseek.com",
            }},
        },
    })
    config, _ = build_mem0_config(cfg)
    assert config["llm"]["config"]["model"] == "cheap-model"
    assert config["llm"]["config"]["api_key"] == "sk-memory"
    assert config["llm"]["config"]["openai_base_url"] == "http://mem:9000/v1"
