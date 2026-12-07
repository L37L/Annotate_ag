"""Mem0 长期记忆的联网/真后端验收脚本。

验证：
  1. Mem0 能按项目配置初始化（向量库、embedding、LLM）；
  2. add(infer=False) 能落库，search 能召回，get_all 能列出；
  3. delete / reset 生效；
  4. 可选：add(infer=True) 能调用当前 LLM provider（DeepSeek 或本地服务）
     抽取事实（--infer）。

用独立的 user_id（带时间戳）做测试，默认跑完 reset，不污染正式记忆。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/smoke_memory.py
    /home/ddc/miniconda3/envs/drop/bin/python scripts/smoke_memory.py --infer
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from annotate_ag.services.memory import get_memory  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> bool:
    (PASS if ok else FAIL).append(name)
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  {detail}" if detail else ""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", action="store_true",
                    help="额外测试 infer=True（会调用当前 LLM provider 抽取事实，较慢）")
    ap.add_argument("--keep", action="store_true", help="跑完不 reset，保留测试记忆")
    args = ap.parse_args()

    print("\n[1] 初始化 Mem0")
    mem = get_memory()
    print(f"     backend={mem.name} available={mem.available} reason={mem.reason}")
    if not check("Mem0 可用", mem.available, mem.reason):
        print("\n提示：安装 `mem0ai` 并确保 embedding 模型可用后重试。")
        return 1

    user_id = f"annotate_ag:smoke_{int(time.time())}"
    print(f"\n[2] 写入原文记忆（user_id={user_id}）")
    facts = [
        "gqyyz test2 的官方标注里 water 的像素值是 1，不是 0。",
        "这个项目的标注提示词优先使用英文。",
    ]
    added = mem.add(
        [{"role": "user", "content": facts[0]},
         {"role": "user", "content": facts[1]}],
        user_id=user_id, metadata={"source": "smoke"}, infer=False,
    )
    check("add(infer=False) 返回记忆", bool(added), f"{len(added)} 条")

    print("\n[3] 检索")
    hits = mem.search("water 的标签值是多少", user_id=user_id, limit=5)
    check("search 有结果", bool(hits), f"{len(hits)} 条")
    joined = " ".join(h.text for h in hits)
    check("召回内容包含 water", "water" in joined, joined[:120])

    print("\n[4] 列出")
    all_items = mem.get_all(user_id=user_id, limit=50)
    check("get_all 能看到刚写入的记忆", len(all_items) >= 2, f"{len(all_items)} 条")

    print("\n[5] 删除单条")
    target = (all_items or hits)[0]
    if target.id:
        check("delete 成功", mem.delete(target.id), target.id)
        left = mem.get_all(user_id=user_id, limit=50)
        check("删除后数量减少", len(left) < len(all_items),
              f"{len(all_items)} -> {len(left)}")

    if args.infer:
        print("\n[6] 事实抽取（infer=True，调用当前 LLM provider）")
        extracted = mem.add(
            [{"role": "user",
              "content": "以后标水面时统一用英文提示词 water，阈值 0.35。"},
             {"role": "assistant", "content": "记住了。"}],
            user_id=user_id, metadata={"source": "smoke_infer"}, infer=True,
        )
        check("infer=True 返回记忆", bool(extracted), f"{len(extracted)} 条")

    if not args.keep:
        print("\n[7] 清理测试记忆")
        check("reset 成功", mem.reset(user_id=user_id))

    print(f"\n结果：{len(PASS)} 通过，{len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
