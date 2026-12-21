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

    # 建一个临时项目承载工具调用（项目根 = 被测目录，Agent 只能访问项目内数据）
    project = repo.create_project(name="tools_smoke", root_dir=args.folder,
                                  description="工具层冒烟测试")
    pid = project["id"]
    repo.find_or_create_class(pid, name="行人", name_en=args.prompt)

    ctx = ToolContext(project_id=pid, session_id="smoke",
                      draft_spec={"images": {"source": args.folder}})
    reg = ToolRegistry(ctx)

    print("[0] 工具定义")
    schemas = tool_schemas()
    names = [s["function"]["name"] for s in schemas]
    check("工具定义可生成", len(schemas) == 38, f"{len(schemas)} 个：{', '.join(names)}")
    for required in ("list_annotations", "list_zero_detection_images",
                     "verify_annotation", "list_review_queue",
                     "flag_for_review", "delete_annotations",
                     "list_imports", "create_comparison", "list_exports",
                     "list_tracks", "verify_tracks", "change_track_class",
                     "delete_tracks", "restore_tracks",
                     "get_model_state", "get_training_status", "start_training",
                     "select_model", "rollback_model", "set_model_automation"):
        check(f"包含工具 {required}", required in names)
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
    print("\n[6] probe_prompt（最关键：数字给模型、拼图给人）")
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
            print("     ⚠️ 探测中的错误（前 3 条）：")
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

    # ---------------------------------------------------------------- #
    print("\n[9] 标注检索 / 零检出 / 复核 / 删除确认（合成数据）")
    import shutil
    import tempfile

    from PIL import Image

    from annotate_ag.services import storage

    # 必须落在 allowed_roots 内；用项目 data/ 下的临时目录
    td = tempfile.mkdtemp(prefix="smoke_tools_", dir=ROOT / "data")
    try:
        for i in range(3):
            Image.new("RGB", (64, 48), (20 + i * 40, 30, 40)).save(
                Path(td) / f"img{i}.jpg")
        repo.upsert_images(pid, storage.index_folder(td))
        images = repo.list_images(pid, limit=10)
        check("合成图已入库", len(images) >= 3, f"{len(images)} 张")
        cls = repo.find_or_create_class(pid, name="水", name_en="water")
        if len(images) >= 3:
            repo.add_annotation(images[0]["id"], cls["id"], [1, 1, 20, 20],
                                score=0.9, area=361, source="auto")
            a2 = repo.add_annotation(images[0]["id"], cls["id"], [30, 20, 50, 40],
                                     score=0.4, area=400, source="auto")
            repo.add_annotation(images[1]["id"], cls["id"], [5, 5, 30, 30],
                                score=0.8, area=625, source="auto")

            r = reg.execute("list_annotations", {"order_by": "score_asc", "limit": 2})
            check("list_annotations 可检索", r.get("ok") and r.get("total") == 3,
                  f"total={r.get('total')}")
            items = r.get("items") or []
            check("最低分排第一", bool(items) and items[0]["score"] == 0.4,
                  f"first={items[0]['score'] if items else None}")
            r = reg.execute("list_annotations", {"max_score": 0.5})
            check("分数区间筛选生效", r.get("total") == 1, f"total={r.get('total')}")

            r = reg.execute("list_zero_detection_images", {})
            zero_ids = [i["image_id"] for i in (r.get("images") or [])]
            check("零检出图可列出", r.get("ok") and images[2]["id"] in zero_ids,
                  f"zero={zero_ids}")
            r2 = reg.execute("list_zero_detection_images", {"class_name": "水"})
            check("按类别查零检出", r2.get("total") == 1, f"total={r2.get('total')}")

            r = reg.execute("analyze_annotations",
                            {"scan_all": True, "low_confidence": 0.5})
            check("analyze 扫描全量图片",
                  r.get("ok") and (r.get("scope") or {}).get("scan_all") is True
                  and (r.get("scope") or {}).get("images_scanned", 0) >= 2,
                  f"scope={r.get('scope')}")
            check("低置信统计非 0", (r.get("quality") or {}).get("low_confidence") == 1,
                  f"low={ (r.get('quality') or {}).get('low_confidence') }")

            r = reg.execute("flag_for_review",
                            {"annotation_ids": [a2], "reason": "冒烟测试", "score": 0.9})
            check("flag_for_review 成功", r.get("ok") and r.get("flagged_images") == 1,
                  str(r.get("invalid_ids")))
            reviews = repo.list_review_items(pid)
            check("复核队列里能查到", any(x["image_id"] == images[0]["id"] for x in reviews),
                  f"{len(reviews)} 条")
            r = reg.execute("list_review_queue", {"state": "pending"})
            check("list_review_queue 可查询",
                  r.get("ok") and (r.get("counts") or {}).get("pending", 0) >= 1,
                  f"counts={r.get('counts')}")
            r = reg.execute("flag_for_review",
                            {"image_ids": [images[0]["id"]], "reason": "重复送检"})
            check("重复送检是更新而不是新建",
                  r.get("ok") and r.get("updated_existing") == 1
                  and r.get("created") == 0,
                  f"created={r.get('created')} updated={r.get('updated_existing')}")

            r = reg.execute("delete_annotations",
                            {"annotation_ids": [a2], "reason": "冒烟测试"})
            check("删除先生成确认卡片",
                  r.get("ok") and r.get("needs_confirmation")
                  and r.get("action") == "delete_annotations",
                  f"count={r.get('count')}")
            r = reg.apply_delete_annotations([a2])
            check("确认后软删除成功", r.get("deleted") == 1)
            remaining = repo.list_annotations(images[0]["id"])
            check("删除后标注数减少", all(x["id"] != a2 for x in remaining),
                  f"剩余 {len(remaining)}")

            reg.ctx.draft_spec = {"images": {"source": td}}
            # create_task 现在强制要求先 probe；这里直接写入一份最小统计。
            reg.ctx.probe_cache[("water", False)] = {
                "prompt": "water", "confidence": 0.35, "tiling": False,
                "sampled": 6, "images_with_zero_detection": 0, "zero_rate": 0.0,
                "mean_per_image": 1.0, "total_detections": 6,
                "threshold_scan": [
                    {"threshold": 0.35, "zero_rate": 0.0,
                     "total_detections": 6, "mean_per_image": 1.0},
                ],
            }
            r = reg.execute("create_task", {
                "prompt": "water", "class_name": "水",
                "image_ids": [images[2]["id"]],
            })
            check("create_task 支持 image_ids 子集",
                  r.get("ok") and (r.get("preview") or {}).get("image_count") == 1,
                  f"preview={r.get('preview')}")
    finally:
        shutil.rmtree(td, ignore_errors=True)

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
