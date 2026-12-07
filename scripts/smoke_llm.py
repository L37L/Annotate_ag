"""LLM Provider 冒烟测试。

验证三件在方案里列为「实现时需实测确认」的事：
  1. API 从本机可达、鉴权配置正确；
  2. **function calling 真的可用**（规划与工具调用完全依赖它）；
  3. **JSON 输出模式可用**（TaskSpec 的结构化输出依赖它）。

DeepSeek 与本地 vLLM / SGLang / LM Studio 都是 OpenAI 兼容接口，本脚本对
两者一视同仁。顺带报告 token 用量与上下文缓存命中情况——若服务支持前缀缓存，
命中率是成本的主要杠杆。

用法：
    # 用 configs/llm.yaml 的默认 provider（默认 deepseek）
    export DEEPSEEK_API_KEY=sk-...
    python scripts/smoke_llm.py

    # 用配置里的本地 provider
    LLM_PROVIDER=local_llm python scripts/smoke_llm.py

    # 完全绕过 llm.yaml，直接测一个本地服务
    python scripts/smoke_llm.py --base-url http://127.0.0.1:8000/v1 \
        --model Qwen3.5-4B
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from annotate_ag.agent.llm import (  # noqa: E402
    LLMError,
    OpenAICompatProvider,
    get_provider,
    tool_schema,
)

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> bool:
    (PASS if ok else FAIL).append(name)
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  {detail}" if detail else ""))
    return ok


def build_provider(args: argparse.Namespace):
    """按 CLI 参数构造 provider。

    没有覆盖参数时走 llm.yaml 里的 provider；有覆盖时以该 provider 的配置为
    底，只替换命令行给出的字段——这样 `--model` 可以单独测「同一个服务换个
    模型」，`--base-url` 则可以直接指到一个没写进 llm.yaml 的本地服务。
    """
    if not (args.base_url or args.model or args.api_key):
        return get_provider(args.provider)

    from annotate_ag.config import get_config

    cfg = get_config()
    name = args.provider or str(cfg.get("llm.default", "deepseek"))
    pcfg = dict(cfg.get(f"llm.providers.{name}") or {})
    if not pcfg:
        raise LLMError(f"llm.yaml 中没有 provider {name!r}，请改用 --base-url/--model")

    if args.base_url:
        pcfg["base_url"] = args.base_url
        if args.api_key is None:
            # 显式指向本地地址时，默认它不校验 key（否则会被 has_key 拦住）。
            pcfg["auth_required"] = False
            pcfg.setdefault("api_key", "EMPTY")
    if args.model:
        pcfg["model"] = args.model
    if args.api_key is not None:
        pcfg["api_key"] = args.api_key
    return OpenAICompatProvider(pcfg, name=f"{name} (cli override)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None,
                    help="默认取 configs/llm.yaml 的 llm.default")
    ap.add_argument("--base-url", default=None,
                    help="覆盖 base_url（不写 llm.yaml 也能测本地服务）")
    ap.add_argument("--model", default=None, help="覆盖 model")
    ap.add_argument("--api-key", default=None, help="覆盖 api_key（本地服务可传 EMPTY）")
    args = ap.parse_args()

    print("[1] 构造 provider")
    try:
        provider = build_provider(args)
    except LLMError as exc:
        print(f"  ❌ {exc}")
        return 1
    info = provider.health()
    print(f"     provider = {info}")
    if not check("provider 指向的服务地址已配置", bool(info.get("base_url"))):
        return 1
    print(f"     model    = {info.get('model')}")

    configured = bool(info.get("configured", bool(
        info.get("base_url") and info.get("model")
    )))
    auth_ok = bool(info.get("has_key")) or not bool(
        info.get("auth_required", True)
    )
    if not (configured and auth_ok):
        print("\n  ❌ provider 未配置完整（base_url/model 或 API key）")
        if info.get("auth_required", True) and not info.get("has_key"):
            print("     云端服务：在项目根目录 .env 填写对应 API key，"
                  "或用 --api-key 传入。")
            print("     本地服务：在 llm.yaml 设 auth_required: false，"
                  "或确认 api_key 为 EMPTY。")
        print(f"\n  通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
        return 1

    if hasattr(provider, "probe"):
        probe = provider.probe(timeout=3.0)
        if probe.get("reachable"):
            print(f"     服务可达（HTTP {probe.get('reachable_status')}）")
        else:
            print(f"  ⚠️  服务不可达：{probe.get('reachable_error')}")
            print("     继续尝试真实调用，以便拿到完整错误。")

    # ---------------------------------------------------------------- #
    print("\n[2] 基础对话往返")
    try:
        t0 = time.time()
        r = provider.chat([{"role": "user", "content": "只回复两个字：收到"}],
                          max_tokens=32)
        dt = time.time() - t0
        content = r.content.strip()
        check("基础对话成功", bool(content), f"{dt:.1f}s, 回复={content[:40]!r}")
        if content.startswith("Thinking Process") or "<think" in content.lower():
            print("     ⚠️ 回复包含思考过程；本地 Qwen3.5 可在 llm.yaml 的 "
                  "extra_body 里设置 enable_thinking: false")
        print(f"     usage = {r.usage}")
    except LLMError as exc:
        check("基础对话成功", False, str(exc)[:300])
        return 1

    # ---------------------------------------------------------------- #
    print("\n[3] Function Calling（规划与工具调用依赖它）")
    tools = [tool_schema(
        "list_images",
        "列出某个文件夹里的图片数量与尺寸分布",
        {
            "path": {"type": "string", "description": "文件夹绝对路径"},
            "recursive": {"type": "boolean", "description": "是否递归子目录"},
        },
        required=["path"],
    )]
    messages = [
        {"role": "system", "content": "你是标注助手。需要了解文件夹内容时调用工具。"},
        {"role": "user", "content": "帮我看看 /data/ships 这个文件夹里有多少张图"},
    ]
    try:
        try:
            # required 能让「模型不肯调工具」变成确定性失败，而不是碰运气
            r = provider.chat(messages, tools=tools, max_tokens=256,
                              tool_choice="required")
        except LLMError as exc:
            print(f"     ⚠️  tool_choice=required 不被支持，回退 auto："
                  f"{str(exc)[:160]}")
            r = provider.chat(messages, tools=tools, max_tokens=256)

        ok = r.has_tool_calls and r.tool_calls[0].name == "list_images"
        detail = ""
        if r.has_tool_calls:
            tc = r.tool_calls[0]
            detail = f"{tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})"
            # 参数里应带上用户提到的路径
            ok = ok and "path" in tc.arguments
        check("返回了工具调用且参数正确", ok, detail or f"finish={r.finish_reason}")
    except LLMError as exc:
        check("返回了工具调用且参数正确", False, str(exc)[:300])

    # ---------------------------------------------------------------- #
    print("\n[4] JSON 输出模式（TaskSpec 结构化输出依赖它）")
    if not info.get("supports_json_mode", True):
        print("  ⚠️  provider 声明不支持 JSON 模式（supports_json_mode: false），跳过。")
    else:
        try:
            r = provider.ask_json(
                "你是标注助手。只输出 JSON，不要任何解释文字。",
                '把「标注 /data/ships 里的船只」这句话转成 JSON，'
                '字段：{"folder": 路径, "class_name": 中文类别名, "class_name_en": 英文提示词}',
                max_tokens=256,
            )
            try:
                data = json.loads(r.content)
                ok = isinstance(data, dict) and "folder" in data and "class_name_en" in data
                check("返回合法 JSON 且字段齐全", ok,
                      json.dumps(data, ensure_ascii=False)[:160])
            except json.JSONDecodeError as exc:
                check("返回合法 JSON 且字段齐全", False,
                      f"{exc}; 原文前 200 字：{r.content[:200]!r}")
            print(f"     usage = {r.usage}")
        except LLMError as exc:
            check("返回合法 JSON 且字段齐全", False, str(exc)[:300])

    # ---------------------------------------------------------------- #
    print("\n[5] 上下文缓存（重复同一前缀，若服务支持应命中缓存）")
    try:
        sys_prompt = "你是一个只回答单个数字的助手。" + ("（背景说明）" * 60)
        u = "1+1 等于几？只回复数字。"
        first = provider.chat([{"role": "system", "content": sys_prompt},
                               {"role": "user", "content": u}], max_tokens=8)
        second = provider.chat([{"role": "system", "content": sys_prompt},
                                {"role": "user", "content": u}], max_tokens=8)
        c1 = first.usage.get("cached_tokens", 0)
        c2 = second.usage.get("cached_tokens", 0)
        if c2 > 0:
            check("第二次命中上下文缓存", True, f"cached_tokens={c2}")
        else:
            print(f"  ⚠️  未观察到缓存命中（first={c1}, second={c2}）。")
            print("     若服务支持前缀缓存，说明前缀不稳定或缓存尚未生效；"
                  "不支持时本项不是失败。")
    except LLMError as exc:
        print(f"  ⚠️  缓存测试跳过：{str(exc)[:200]}")

    # ---------------------------------------------------------------- #
    print("\n" + "=" * 56)
    print(f"  通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        print("  失败项：" + "; ".join(FAIL))
    print("=" * 56)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
