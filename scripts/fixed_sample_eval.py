#!/usr/bin/env python
"""固定抽样评测：8 类 × 16 张，直接建任务（不走 Agent）。

用途：每次改动前后跑同一批固定图片，报告检测/后处理/复核指标变化，重点看
多检（pred、pred/GT、precision、marginal precision、重复对）。与
``bench_regression.py`` 的全量回归分工：

- 全量回归：Agent 计划 + 450 张，1~2 小时，记录到 docs/spec/benchmarks.md；
- 固定抽样：固定参数直接建任务，128 张，约 10 分钟，用于逐步比较改动。

用法（drop 环境）：

    python scripts/fixed_sample_eval.py build
    python scripts/fixed_sample_eval.py run --label step0_base --profile base
    python scripts/fixed_sample_eval.py run --label step2_before --profile tiling
    python scripts/fixed_sample_eval.py compare --old step0_base --new step3_after

profile:
    base          全部类别，conf 0.35，tiling 关
    tiling        gqyyz/water、yz_detect/boat、yz_detect/buoy，conf 0.35，
                  tiling 开 + 跨 tile seam 合并（nms_seam_containment=0.15）
    tiling_before 同 tiling，但 seam 合并关闭（1.0），用于前后对照
    agent         走 Agent 对话（本地模型规划），参数由 Agent 决定（可加 --classes 限制）

非 agent profile 会先对同一批文件夹跑一次 probe（12 张）生成复核校准值，
让复核信号（灰区/数量异常/近重复）也可测；probe 不影响检测指标。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "backend", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_metrics as bm  # noqa: E402
import bench_regression as br  # noqa: E402

SAMPLE_FILE = ROOT / "benchmarks/fixed_sample_v1.json"
OUT_DIR = ROOT / "data/benchmarks/fixed_samples"
PROJECT_NAME = "固定抽样 v1"
SAMPLE_SEED = 2026
PER_CLASS = 16
STRATA = 3

_TILING_CLASSES = {"gqyyz/water", "yz_detect/boat", "yz_detect/buoy"}

PROFILES: dict[str, dict[str, Any]] = {
    "base": {"confidence": 0.35, "tiling": False, "classes": None, "seam": None},
    "tiling": {
        "confidence": 0.35, "tiling": True,
        "classes": _TILING_CLASSES, "seam": 0.15,
    },
    # 跨 tile seam 合并上线前的等价设置（1.0 = 不合并），用于前后对照。
    "tiling_before": {
        "confidence": 0.35, "tiling": True,
        "classes": _TILING_CLASSES, "seam": 1.0,
    },
    "agent": {"confidence": None, "tiling": None, "classes": None, "seam": None},
}


# --------------------------------------------------------------------------- #
# 固定清单
# --------------------------------------------------------------------------- #

def _stratified_pick(
    items: Sequence[tuple[float, str]], n: int, seed: int, strata: int = STRATA,
) -> list[str]:
    """按尺寸短边分成 strata 层，每层按名额抽样；固定 seed，结果可复现。"""
    if n >= len(items):
        return [rel for _, rel in items]
    ordered = sorted(items, key=lambda x: (x[0], x[1]))
    groups: list[list[tuple[float, str]]] = [[] for _ in range(strata)]
    for i, item in enumerate(ordered):
        groups[min(strata - 1, i * strata // len(ordered))].append(item)

    rng = random.Random(seed)
    quota = [n // strata + (1 if i < n % strata else 0) for i in range(strata)]
    picked: list[tuple[float, str]] = []
    for gi, group in enumerate(groups):
        take = min(quota[gi], len(group))
        picked.extend(rng.sample(group, take))
    if len(picked) < n:
        chosen = {rel for _, rel in picked}
        rest = [it for group in groups for it in group if it[1] not in chosen]
        picked.extend(rng.sample(rest, n - len(picked)))
    return [rel for _, rel in picked]


def _project_meta(api: br.Api, pid: str) -> dict[str, dict[str, int]]:
    """rel_path -> {image_id, width, height}（分页拉全量）。"""
    out: dict[str, dict[str, int]] = {}
    cursor = 0
    while True:
        data = api.get(f"/api/projects/{pid}/images", cursor=cursor, limit=1000)
        for row in data["images"]:
            out[str(row["rel_path"])] = {
                "image_id": int(row["id"]),
                "width": int(row.get("width") or 0),
                "height": int(row.get("height") or 0),
            }
        if data.get("next_cursor") is None:
            break
        cursor = int(data["next_cursor"])
    return out


def _ensure_project(cfg: dict[str, Any], api: br.Api) -> tuple[str, dict[str, int]]:
    projects = [p for p in br.list_projects(api) if p.get("name") == PROJECT_NAME]
    if projects:
        pid = str(sorted(projects, key=lambda p: float(p.get("created_at") or 0))[-1]["id"])
    else:
        created = api.post("/api/projects", {
            "name": PROJECT_NAME,
            "root_dir": str(br._images_root(cfg)),
            "description": "固定抽样评测（scripts/fixed_sample_eval.py）",
            "classes": br.class_specs_from_datasets(cfg),
        })
        pid = created["project"]["id"]
        print(f"索引 {br._images_root(cfg)} …", flush=True)
        api.post(f"/api/projects/{pid}/index", {
            "path": str(br._images_root(cfg)), "recursive": True,
        }, timeout=1800)
    by_rel = br._project_images(api, pid)
    print(f"固定抽样项目 {pid}：{len(by_rel)} 张图", flush=True)
    return pid, by_rel


def _pil_size(path: str | Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:  # noqa: BLE001
        return 0, 0


def cmd_build(args: argparse.Namespace) -> int:
    cfg = br.load_config()
    runtime = br.ensure_runtime(cfg)
    api = br.Api(args.api)
    pid, by_rel = _ensure_project(cfg, api)
    meta = _project_meta(api, pid)

    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for entry in runtime["entries"]:
        by_dataset.setdefault(entry["dataset"], []).append(entry)

    sample: dict[str, list[str]] = {}
    for dataset, ds in cfg["datasets"].items():
        entries = by_dataset.get(dataset) or []
        for class_name in ds["classes"]:
            key = f"{dataset}/{class_name}"
            items: list[tuple[float, str]] = []
            for entry in entries:
                rel = entry["rel_path"]
                m = meta.get(rel) or {}
                w, h = int(m.get("width") or 0), int(m.get("height") or 0)
                if w <= 0 or h <= 0:
                    w, h = _pil_size(br.ROOT / cfg["runtime_root"] / "images" / rel)
                items.append((float(min(w, h)) if w and h else 0.0, rel))
            picked = _stratified_pick(items, PER_CLASS, SAMPLE_SEED)
            sample[key] = sorted(picked)
            print(f"  {key}: {len(picked)} 张", flush=True)

    SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_FILE.write_text(
        json.dumps({
            "version": 1, "seed": SAMPLE_SEED, "per_class": PER_CLASS,
            "strata": STRATA, "classes": sample,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"写入固定抽样清单 {SAMPLE_FILE}")
    return 0


# --------------------------------------------------------------------------- #
# 运行
# --------------------------------------------------------------------------- #

def _load_sample() -> dict[str, list[str]]:
    if not SAMPLE_FILE.exists():
        raise SystemExit(f"没有固定抽样清单：{SAMPLE_FILE}；先运行 build")
    data = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    return {str(k): [str(x) for x in v] for k, v in data["classes"].items()}


def _sample_spec(
    cfg: dict[str, Any], ds: dict[str, Any], class_name: str, prompt: str,
    folder: Path, image_ids: Sequence[int], *, confidence: float, tiling: bool,
    seam: float | None = None, calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """与回归基线 spec 一致，只是参数来自 profile。

    ``calibration`` 来自一次真实 probe（与 Agent 建任务时的复核校准同源），
    让复核信号（灰区/数量异常/近重复）在固定抽样里可测；它不影响检测结果。
    """
    b = cfg["baseline"]
    method: dict[str, Any] = {
        "type": "text_prompt",
        "prompt": prompt,
        "confidence": float(confidence),
        "tiling": {"enabled": bool(tiling)},
        "precision": str(b.get("precision", "standard")),
        "nms_iou": float(b.get("nms_iou", 0.6)),
        "nms_containment": float(b.get("nms_containment", 0.85)),
        "smooth_level": str(b.get("smooth_level", "medium")),
    }
    if seam is not None:
        method["nms_seam_containment"] = float(seam)
    verification: dict[str, Any] = {"enabled": True, "level": "basic"}
    if calibration and any(v is not None for v in calibration.values()):
        verification["review"] = calibration
    return {
        "intent": "annotate",
        "images": {"source": str(folder), "image_ids": list(image_ids)},
        "classes": [{
            "name": class_name, "name_en": prompt, "synonyms_en": [],
        }],
        "method": method,
        "granularity": "mask+polygon",
        "verification": verification,
    }


def _probe_calibration(
    pid: str, folder: Path, prompt: str, confidence: float,
) -> dict[str, Any]:
    """跑一次与 Agent 相同实现的 probe，生成复核校准值。

    直接复用 Agent 工具，避免脚本里维护第二套统计口径；probe 只读图片、
    不写标注，结果也不会进入评测指标。
    """
    from annotate_ag.agent.tools import (  # noqa: PLC0415 - 延迟导入，避免脚本启动依赖
        ToolContext,
        ToolRegistry,
        _plan_policy,
        _review_calibration,
    )

    ctx = ToolContext(project_id=pid)
    ctx.draft_spec = {"images": {"source": str(folder)}}
    out = ToolRegistry(ctx).execute("probe_prompt", {
        "prompt": prompt, "n": 12, "confidence": confidence,
        "thresholds": [0.35, 0.45, 0.5],
    })
    if not out.get("ok"):
        print(f"  probe 失败（复核校准留空）：{out.get('error')}", flush=True)
        return {}
    return _review_calibration(out, _plan_policy(), threshold=confidence)


def _tool_names(transcript: dict[str, Any]) -> list[str]:
    msgs = (transcript or {}).get("messages") or []
    return [str(m.get("name")) for m in msgs
            if m.get("role") == "tool" and m.get("name")]


def cmd_run(args: argparse.Namespace) -> int:
    cfg = br.load_config()
    runtime = br.ensure_runtime(cfg)
    sample = _load_sample()
    api = br.Api(args.api)
    pid, by_rel = _ensure_project(cfg, api)
    classes = br.project_classes(api, pid)

    entries_by_rel = {e["rel_path"]: e for e in runtime["entries"]}
    profile = PROFILES[args.profile]
    wanted = set(args.classes.split(",")) if args.classes else None
    if profile.get("classes"):
        wanted = (wanted & profile["classes"]) if wanted else set(profile["classes"])

    prompt_overrides: dict[str, str] = {}
    for item in (args.prompts or "").split(","):
        item = item.strip()
        if "=" in item:
            k, v = item.split("=", 1)
            if k.strip() and v.strip():
                prompt_overrides[k.strip()] = v.strip()

    results: dict[str, dict[str, Any]] = {}
    calibration_cache: dict[tuple[str, float, str], dict[str, Any]] = {}
    for key in sample:
        if wanted is not None and key not in wanted:
            continue
        dataset, class_name = key.split("/", 1)
        ds = cfg["datasets"][dataset]
        class_cfg = ds["classes"][class_name]
        prompt = prompt_overrides.get(key) or str(class_cfg["prompt"])
        folder = br._dataset_folder(cfg, dataset)
        rels = sample[key]
        missing = [r for r in rels if r not in entries_by_rel or r not in by_rel]
        if missing:
            print(f"  {key}: 跳过（清单图片缺失 {missing[:3]}）", flush=True)
            continue
        # 运行时清单只有 rel_path；评测需要本项目（固定抽样项目）的 image_id。
        entries = [
            {**entries_by_rel[r], "image_id": int(by_rel[r])} for r in rels
        ]
        image_ids = [int(by_rel[r]) for r in rels]

        print(f"\n== {key}（{len(entries)} 张，profile={args.profile}）==", flush=True)
        if args.profile == "agent":
            conv = br.agent_conversation(
                api, pid, cfg, dataset=dataset, class_name=class_name,
                prompt=prompt, folder=folder, image_ids=image_ids,
            )
            if not conv.get("ok"):
                print(f"  Agent 未产出计划：{conv.get('error')}", flush=True)
                results[key] = {
                    "task_id": "", "spec": {}, "summary": bm.summarize_rows([]),
                    "review": bm.review_metrics([]), "review_budget": {},
                    "tools": _tool_names(conv.get("transcript") or {}),
                    "error": conv.get("error"),
                }
                continue
            task = conv["task"]
            spec = conv.get("spec") or {}
            tool_names = _tool_names(conv.get("transcript") or {})
        else:
            conf = float(profile["confidence"])
            ck = (key, conf, prompt)
            if args.no_calibrate:
                calibration_cache.setdefault(ck, {})
            elif ck not in calibration_cache:
                print(f"  {key}: probe 生成复核校准 …", flush=True)
                calibration_cache[ck] = _probe_calibration(
                    pid, folder, prompt, conf,
                )
            spec = _sample_spec(
                cfg, ds, class_name, prompt, folder, image_ids,
                confidence=conf,
                tiling=bool(profile["tiling"]),
                seam=profile.get("seam"),
                calibration=calibration_cache[ck],
            )
            task = br.create_task(api, pid, spec, f"fixed · {key} · {args.label}")
            tool_names = []
        task = br.wait_task(api, str(task["id"]))
        timing = br._task_timing(api, str(task["id"]))
        ev = br.evaluate_class(
            api, pid, str(task["id"]), entries,
            class_name=class_name, class_by_id=classes,
            match_iou=float(cfg["matching"]["match_iou"]),
            perfect_iou=float(cfg["matching"]["perfect_iou"]),
            **br._eval_options(cfg, class_cfg),
        )
        summary = ev["summary"]
        summary["timing"] = timing
        results[key] = {
            "task_id": str(task["id"]),
            "task_state": task["state"],
            "spec": spec,
            "tools": tool_names,
            "summary": summary,
            "review": ev["review"],
            "review_budget": ev["review_budget"],
            "flagged": ev["flagged"],
            "error_images": ev["error_images"],
            "timing": timing,
        }
        print(
            f"  {key}: GT={summary.get('gt')} pred={summary.get('pred')} "
            f"recall={summary.get('recall')} precision={summary.get('precision')} "
            f"dup={summary.get('dup_pairs', 0)}",
            flush=True,
        )

    overall = bm.merge_summaries(
        [r["summary"] for r in results.values() if r.get("summary")], name="overall",
    )
    payload = {
        "label": args.label,
        "profile": args.profile,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SAMPLE_SEED,
        "classes": results,
        "overall": overall,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.label}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    _print_run_table(results)
    print(f"\n结果：{path}")
    return 0


def _f(v: Any, digits: int = 3) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}"


def _ratio(pred: Any, gt: Any) -> str:
    try:
        return f"{float(pred) / float(gt):.2f}" if float(gt) else "—"
    except (TypeError, ValueError):
        return "—"


def _rb(s: dict[str, Any], key: str = "0.20") -> Any:
    return ((s.get("review_budget") or {}).get(key) or {}).get("recall")


def _print_run_table(results: dict[str, dict[str, Any]]) -> None:
    print("\n" + "=" * 118)
    print(
        f"{'class':24} {'GT':>5} {'pred':>6} {'pred/GT':>7} {'matched':>7} "
        f"{'recall':>7} {'prec':>7} {'dup':>5} {'dupImg':>6} {'rev@.2':>7} "
        f"{'s/图':>7}"
    )
    for key, r in results.items():
        s = r.get("summary") or {}
        timing = r.get("timing") or s.get("timing") or {}
        print(
            f"{key:24} {s.get('gt', 0):5d} {s.get('pred', 0):6d} "
            f"{_ratio(s.get('pred'), s.get('gt')):>7} {s.get('matched', 0):7d} "
            f"{_f(s.get('recall')):>7} {_f(s.get('precision')):>7} "
            f"{s.get('dup_pairs', 0):5d} {s.get('dup_images', 0):6d} "
            f"{_f(_rb(r)):>7} "
            f"{_f(timing.get('engine_per_image_s'), 3):>7}"
        )
    print("=" * 118)


def _load_result(label: str) -> dict[str, Any]:
    path = OUT_DIR / f"{label}.json"
    if not path.exists():
        raise SystemExit(f"没有结果：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_compare(args: argparse.Namespace) -> int:
    old = _load_result(args.old)
    new = _load_result(args.new)
    print(f"\n对比：{args.old} -> {args.new}\n")
    header = (
        f"{'class':24} {'GT':>5} {'pred':>6} {'Δpred':>6} {'pred/GT':>7} "
        f"{'recall':>7} {'Δrec':>6} {'prec':>7} {'Δprec':>6} {'margP':>6} "
        f"{'dup':>4} {'Δdup':>5} {'rev@.2':>7} {'Δrev':>6} {'s/图':>7} {'Δs/图':>6}"
    )
    print(header)
    print("-" * len(header))
    for key, cur in new["classes"].items():
        old_r = (old["classes"].get(key) or {})
        a = old_r.get("summary") or {}
        b = cur.get("summary") or {}
        dpred = int(b.get("pred", 0)) - int(a.get("pred", 0))
        drec = _num_delta(b.get("recall"), a.get("recall"))
        dprec = _num_delta(b.get("precision"), a.get("precision"))
        marg = bm.marginal_precision(
            int(b.get("matched", 0)), int(a.get("matched", 0)),
            int(b.get("pred", 0)), int(a.get("pred", 0)),
        )
        ddup = int(b.get("dup_pairs", 0)) - int(a.get("dup_pairs", 0))
        drev = _num_delta(_rb(cur), _rb(old_r))
        t_new = cur.get("timing") or b.get("timing") or {}
        t_old = old_r.get("timing") or a.get("timing") or {}
        ds = _num_delta(
            t_new.get("engine_per_image_s"), t_old.get("engine_per_image_s"),
        )
        print(
            f"{key:24} {b.get('gt', 0):5d} {b.get('pred', 0):6d} {dpred:+6d} "
            f"{_ratio(b.get('pred'), b.get('gt')):>7} "
            f"{_f(b.get('recall')):>7} {_f(drec):>6} "
            f"{_f(b.get('precision')):>7} {_f(dprec):>6} "
            f"{_f(marg):>6} {b.get('dup_pairs', 0):4d} {ddup:+5d} "
            f"{_f(_rb(cur)):>7} {_f(drev):>6} "
            f"{_f(t_new.get('engine_per_image_s'), 3):>7} {_f(ds):>6}"
        )
    print("-" * len(header))
    return 0


def _num_delta(new: Any, old: Any) -> float | None:
    if new is None or old is None:
        return None
    return round(float(new) - float(old), 4)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="固定抽样评测（8 类 × 16 张）")
    parser.add_argument("--api", default=br.API_DEFAULT)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="生成固定抽样清单（只做一次）")
    p_build.set_defaults(func=cmd_build)

    p_run = sub.add_parser("run", help="跑一轮固定抽样")
    p_run.add_argument("--label", required=True)
    p_run.add_argument("--profile", choices=sorted(PROFILES), default="base")
    p_run.add_argument("--classes", default="", help="逗号分隔的 class key 子集")
    p_run.add_argument(
        "--prompts", default="",
        help="覆盖提示词，格式 class_key=prompt，逗号分隔（如 gqyyz/water=sea）",
    )
    p_run.add_argument(
        "--no-calibrate", action="store_true",
        help="跳过 probe 复核校准（只比较检测指标时更快）",
    )
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="对比两轮固定抽样")
    p_cmp.add_argument("--old", required=True)
    p_cmp.add_argument("--new", required=True)
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
