"""LLM Provider 冒烟测试。

验证三件在方案里列为「实现时需实测确认」的事：
  1. api.deepseek.com 从本机可达，key 有效；
  2. **function calling 真的可用**（规划与工具调用完全依赖它）；
  3. **JSON 输出模式可用**（TaskSpec 的结构化输出依赖它）。

顺带报告 token 用量与上下文缓存命中情况——DeepSeek 的缓存命中价格低很多，
缓存命中率是成本的主要杠杆。

用法：
    export DEEPSEEK_API_KEY=sk-...
    /home/ddc/miniconda3/envs/drop/bin/python scripts/smoke_llm.py
    # 或指定 provider：--provider local_qwen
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

from annotate_ag.agent.llm import LLMError, get_provider, tool_schema  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> bool:
    (PASS if ok else FAIL).append(name)
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  {detail}" if detail else ""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None, help="默认取 configs/llm.yaml 的 llm.default")
    args = ap.parse_args()

    print(f"[1] 构造 provider")
    try:
        provider = get_provider(args.provider)
    except LLMError as exc:
        print(f"  ❌ {exc}")
        return 1
    info = provider.health()
    print(f"     provider = {info}")
    if not check("provider 已配置", bool(info.get("base_url"))):
        return 1
    if not info.get("has_key"):
        print("\n  ⚠️  没有可用的 API key，跳过后面的联网测试。")
        print("     设置方式：在项目根目录 .env 中填写 DEEPSEEK_API_KEY=sk-...")
        print("     或临时 export DEEPSEEK_API_KEY=sk-...")
        print("     或写入 configs/llm.yaml -> providers.deepseek.api_key")
        print(f"\n  通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
        return 1
    print(f"     model    = {info.get('model')}")

    # ---------------------------------------------------------------- #
    print("\n[2] 基础对话往返")
    try:
        t0 = time.time()
        r = provider.chat([{"role": "user", "content": "只回复两个字：收到"}],
                          max_tokens=32)
        dt = time.time() - t0
        check("基础对话成功", bool(r.content), f"{dt:.1f}s, 回复={r.content.strip()[:40]!r}")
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
    try:
        r = provider.chat(
            [
                {"role": "system", "content": "你是标注助手。需要了解文件夹内容时调用工具。"},
                {"role": "user", "content": "帮我看看 /data/ships 这个文件夹里有多少张图"},
            ],
            tools=tools,
            max_tokens=256,
        )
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
            check("返回合法 JSON 且字段齐全", ok, json.dumps(data, ensure_ascii=False)[:160])
        except json.JSONDecodeError as exc:
            check("返回合法 JSON 且字段齐全", False,
                  f"{exc}; 原文前 200 字：{r.content[:200]!r}")
        print(f"     usage = {r.usage}")
    except LLMError as exc:
        check("返回合法 JSON 且字段齐全", False, str(exc)[:300])

    # ---------------------------------------------------------------- #
    print("\n[5] 上下文缓存（重复同一前缀应命中缓存）")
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
            print("     若 provider 支持自动缓存，说明前缀不稳定或缓存尚未生效。")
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
