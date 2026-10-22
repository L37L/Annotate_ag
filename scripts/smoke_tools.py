"""Agent 工具层冒烟测试（不需要 LLM）。

Agent 由两半构成：
  - **确定性的一半**：工具层（本脚本验证的对象）
  - **模型的一半**：规划与评述（需要 DeepSeek key，见 smoke_llm.py）

先验证确定性的这一半很有价值：它不依赖任何外部服务，而且一旦工具层的返回
结构有问题，LLM 再聪明也没用。

最关键的验证项是 `probe_prompt` —— 它是「DeepSeek 看不见图」这个约束下
的核心机制：把统计数字给模型、把拼图给人。

前置：worker 需在运行（探测要调它的 /annotate）。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/smoke_tools.py [--folder ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from annotate_ag.agent.tools import ToolContext, ToolRegistry, tool_schemas  # noqa: E402
from annotate_ag.services import repository as repo  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> bool:
    (PASS if ok else FAIL).append(name)
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  {detail}" if detail else ""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder",
                    default="/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP/visible/test")
    ap.add_argument("--prompt", default="person")
    ap.add_argument("--probe-n", type=int, default=6)
    args = ap.parse_args()

    # 建一个临时项目承载工具调用
    project = repo.create_project(name="tools_smoke", root_dir="",
                                  description="工具层冒烟测试")
    pid = project["id"]
    repo.find_or_create_class(pid, name="行人", name_en=args.prompt)

    ctx = ToolContext(project_id=pid, session_id="smoke",
                      draft_spec={"images": {"source": args.folder}})
    reg = ToolRegistry(ctx)

    print("[0] 工具定义")
    schemas = tool_schemas()
    names = [s["function"]["name"] for s in schemas]
    check("工具定义可生成", len(schemas) == 10, f"{len(schemas)} 个：{', '.join(names)}")
    # 顺序必须稳定，否则 DeepSeek 的提示词前缀每次都变、上下文缓存全失效
    check("工具顺序稳定", names == [s["function"]["name"] for s in tool_schemas()])

    # ---------------------------------------------------------------- #
    print("\n[1] folder_stats")
    r = reg.execute("folder_stats", {"path": args.folder})
    check("调用成功", r.get("ok"), r.get("error", ""))
    if r.get("ok"):
        print(f"     图片数={r['count']}  平均 {r['mean_megapixels']}MP  "
              f"尺寸中位数={r['width']['median']}x{r['height']['median']}")
        check("返回了图片数", r.get("count", 0) > 0)

    print("\n[2] folder_stats 的路径沙箱")
    r = reg.execute("folder_stats", {"path": "/etc"})
    check("越界路径被拒绝", not r.get("ok"), str(r.get("error", ""))[:80])

    print("\n[3] list_images_sample")
    r = reg.execute("list_images_sample", {"path": args.folder, "n": 4})
    check("调用成功", r.get("ok"), r.get("error", ""))
    if r.get("ok"):
        check("返回了抽样", len(r.get("sample", [])) == 4)
        print(f"     样例：{r['sample'][0]['rel_path']}")

    print("\n[4] 参数不匹配时的报错可读性")
    r = reg.execute("folder_stats", {})
    check("缺参数时返回结构化错误", not r.get("ok") and "参数" in str(r.get("error", "")),
          str(r.get("error", ""))[:80])

    print("\n[5] read_annotation_file（无标注文件的情况）")
    sample_img = str(Path(args.folder) / "190001.jpg")
    r = reg.execute("read_annotation_file", {"image_path": sample_img})
    check("调用成功", r.get("ok"), r.get("error", ""))
    if r.get("ok") and not r.get("found"):
        print(f"     未找到标注文件，已给出提示：{str(r.get('hint'))[:60]}...")
        check("未找到时给出了替代方案", bool(r.get("hint")))

    # ---------------------------------------------------------------- #
    print(f"\n[6] probe_prompt（最关键：数字给模型、拼图给人）")
    r = reg.execute("probe_prompt",
                    {"prompt": args.prompt, "n": args.probe_n, "confidence": 0.35})
    check("调用成功", r.get("ok"), str(r.get("error", ""))[:200])
    if r.get("ok"):
        keys = ("sampled", "total_detections", "images_with_zero_detection",
                "zero_rate", "mean_per_image", "median_of_medians_score", "per_image")
        check("返回了完整的统计数字", all(k in r for k in keys),
              f"sampled={r.get('sampled')} 检出={r.get('total_detections')} "
              f"零检出={r.get('images_with_zero_detection')} "
              f"分数中位数={r.get('median_of_medians_score')}")
        check("统计里不含图像数据（模型看不见图）",
              all("mask" not in str(v)[:200].lower() or not isinstance(v, dict)
                  for v in [r.get("per_image")]) and "rle" not in json.dumps(r.get("per_image")))
        url = r.get("contact_sheet_url")
        check("生成了给人看的拼图", bool(url), str(url))
        if url:
            p = ROOT / "data" / "sheets" / Path(url).name
            check("拼图文件确实存在", p.exists(), str(p))
        print(f"     每图检出：{[p['count'] for p in r.get('per_image', [])]}")
        if r.get("errors"):
            print(f"     ⚠️ 探测中的错误（前 3 条）：")
            for e in r["errors"][:3]:
                print(f"        - {e}")

    # ---------------------------------------------------------------- #
    print("\n[7] ask_human（挂起标记）")
    r = reg.execute("ask_human", {"question": "要标注哪个类别？",
                                  "options": ["船只", "浮标"]})
    check("返回挂起标记", r.get("ok") and r.get("awaiting_human"),
          str(r.get("question")))
    check("带上了选项", r.get("options") == ["船只", "浮标"])

    # ---------------------------------------------------------------- #
    print("\n[8] get_task_status（不存在的任务）")
    r = reg.execute("get_task_status", {"task_id": "nope"})
    check("不存在的任务返回结构化错误", not r.get("ok"), str(r.get("error", ""))[:60])

    # 清理
    repo.delete_project(pid)

    print("\n" + "=" * 56)
    print(f"  通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        print("  失败项：" + "; ".join(FAIL))
    print("=" * 56)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
