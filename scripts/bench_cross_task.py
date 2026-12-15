#!/usr/bin/env python
"""跨任务特征复用的墙钟对比（同一项目、同一批图片、两个单类任务）。

用法（drop 环境）：

    # sequential：car 跑完再跑 person，模拟改动前/严格任务顺序
    python scripts/bench_cross_task.py --project-id <pid> --limit 100 \
        --mode sequential --out data/benchmarks/cross_task_seq.json

    # concurrent：两个任务背靠背创建，worker 按 image_id 交错执行
    python scripts/bench_cross_task.py --project-id <pid> --limit 100 \
        --mode concurrent --out data/benchmarks/cross_task_conc.json

脚本只走公开 HTTP API，不经过 Agent/probe；任务使用 verification.level=basic，
固定 confidence/tiling，避免把 LLM 和 probe 时间混进墙钟。项目需提前建好并索引图片。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import httpx


def _json(response: httpx.Response) -> Any:
    if response.status_code >= 400:
        raise RuntimeError(
            f"{response.request.method} {response.request.url} -> "
            f"{response.status_code}: {response.text[:800]}"
        )
    return response.json()


class Api:
    def __init__(self, base: str, timeout: float = 1800.0):
        self.client = httpx.Client(
            base_url=base.rstrip("/"),
            timeout=httpx.Timeout(timeout, connect=15.0),
        )

    def get(self, path: str, **params: Any) -> Any:
        return _json(self.client.get(path, params=params or None))

    def post(self, path: str, body: Any = None, timeout: float | None = None) -> Any:
        return _json(self.client.post(path, json=body, timeout=timeout))


def _project_images(api: Api, project_id: str, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = 0
    while len(rows) < limit:
        data = api.get(
            f"/api/projects/{project_id}/images",
            cursor=cursor,
            limit=min(1000, limit - len(rows)),
        )
        batch = data.get("images") or []
        rows.extend(batch)
        next_cursor = data.get("next_cursor")
        if not batch or next_cursor is None:
            break
        cursor = int(next_cursor)
    return rows[:limit]


def _spec(project_id: str, name: str, prompt: str, confidence: float,
          tiling: bool) -> dict[str, Any]:
    return {
        "intent": "annotate",
        "project_id": project_id,
        "classes": [{"name": name, "name_en": prompt}],
        "method": {
            "type": "text_prompt",
            "prompt": prompt,
            "confidence": confidence,
            "tiling": {"enabled": tiling},
            "precision": "standard",
        },
        "granularity": "mask+polygon",
        "verification": {"enabled": True, "level": "basic"},
    }


def _create_task(api: Api, project_id: str, spec: dict[str, Any],
                 image_ids: Sequence[int], name: str) -> dict[str, Any]:
    return api.post(f"/api/projects/{project_id}/tasks", {
        "spec": spec,
        "name": name,
        "image_ids": list(image_ids),
    })["task"]


def _wait_task(api: Api, task_id: str, *, timeout: float = 7200.0,
               interval: float = 3.0) -> dict[str, Any]:
    started = time.time()
    last = ""
    retried = False
    while True:
        task = api.get(f"/api/tasks/{task_id}")["task"]
        progress = task.get("progress") or {}
        line = (
            f"state={task['state']} done={progress.get('done', 0)}/"
            f"{progress.get('total', 0)} failed={progress.get('failed', 0)}"
        )
        if line != last:
            print(f"  [{time.time() - started:7.1f}s] {line}", flush=True)
            last = line
        if task["state"] in ("done", "partial", "failed", "cancelled"):
            failed = int(progress.get("failed", 0))
            if not retried and failed > 0 and task["state"] != "cancelled":
                retried = True
                print(f"  重试 {failed} 个失败作业…", flush=True)
                try:
                    api.post(f"/api/tasks/{task_id}/retry")
                except Exception as exc:  # noqa: BLE001
                    print(f"  重试失败：{exc}", flush=True)
                time.sleep(2)
                continue
            return task
        if time.time() - started > timeout:
            raise TimeoutError(f"任务 {task_id} 超过 {timeout}s 未完成")
        time.sleep(interval)


def _timing(api: Api, task_id: str) -> dict[str, Any] | None:
    try:
        return (api.get(f"/api/tasks/{task_id}/timing") or {}).get("timing")
    except Exception as exc:  # noqa: BLE001
        print(f"  读取任务耗时失败（忽略）：{exc}", flush=True)
        return None


def _run_one(api: Api, project_id: str, image_ids: Sequence[int],
             name: str, prompt: str, confidence: float, tiling: bool,
             label: str) -> dict[str, Any]:
    spec = _spec(project_id, name, prompt, confidence, tiling)
    print(f"创建任务：{label}（{len(image_ids)} 张，{prompt}）", flush=True)
    task = _create_task(api, project_id, spec, image_ids, label)
    finished = _wait_task(api, task["id"])
    timing = _timing(api, task["id"]) or {}
    return {
        "task_id": task["id"],
        "name": finished.get("name", label),
        "started_at": finished.get("started_at"),
        "finished_at": finished.get("finished_at"),
        "total": finished.get("total"),
        "timing": timing,
    }


def _aggregate(tasks: list[dict[str, Any]], total_images: int) -> dict[str, Any]:
    starts = [float(t["started_at"]) for t in tasks if t.get("started_at")]
    ends = [float(t["finished_at"]) for t in tasks if t.get("finished_at")]
    wall_s = round(max(ends) - min(starts), 4) if starts and ends else None
    return {
        "wall_s": wall_s,
        "wall_per_image_s": (
            round(wall_s / total_images, 4)
            if wall_s is not None and total_images else None
        ),
    }


def _print_summary(mode: str, tasks: list[dict[str, Any]],
                   aggregate: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"mode={mode}")
    for task in tasks:
        timing = task.get("timing") or {}
        print(
            f"  {task['name']}: engine={timing.get('engine_per_image_s')} s/图 "
            f"wall={timing.get('wall_per_image_s')} s/图 "
            f"encode_hit={timing.get('encode_cache_hit_rate')} "
            f"text_hit={timing.get('text_cache_hit_rate')} "
            f"prefetch={timing.get('decode_prefetched_rate')} "
            f"ser_wait={timing.get('serialize_wait_per_image_s')} "
            f"overlap={timing.get('pipeline_overlap_per_image_s')} "
            f"overhead={timing.get('overhead_per_image_s')} s/图",
        )
    print(
        f"  聚合墙钟：{aggregate.get('wall_s')} s，"
        f"{aggregate.get('wall_per_image_s')} s/图",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="跨任务特征复用的墙钟对比")
    parser.add_argument("--api", default="http://127.0.0.1:8010")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--mode", choices=("sequential", "concurrent"),
                        default="concurrent")
    parser.add_argument("--class-a", default="car:car",
                        help="name:prompt，默认 car:car")
    parser.add_argument("--class-b", default="person:person",
                        help="name:prompt，默认 person:person")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--tiling", action="store_true")
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--out", default="", help="结果 JSON 路径")
    args = parser.parse_args(argv)

    def split_class(value: str) -> tuple[str, str]:
        name, _, prompt = value.partition(":")
        name = name.strip()
        prompt = (prompt or name).strip()
        if not name or not prompt:
            raise SystemExit(f"类别格式错误：{value!r}（需要 name:prompt）")
        return name, prompt

    a_name, a_prompt = split_class(args.class_a)
    b_name, b_prompt = split_class(args.class_b)
    api = Api(args.api)
    images = _project_images(api, args.project_id, args.limit)
    if len(images) < args.limit:
        print(f"项目只有 {len(images)} 张图，按实际数量运行", flush=True)
    image_ids = [int(row["id"]) for row in images]
    if not image_ids:
        raise SystemExit("项目没有图片")

    total_images = len(image_ids) * 2
    tasks: list[dict[str, Any]] = []
    if args.mode == "sequential":
        tasks.append(_run_one(
            api, args.project_id, image_ids, a_name, a_prompt,
            args.confidence, args.tiling, f"{a_name} · 顺序",
        ))
        tasks.append(_run_one(
            api, args.project_id, image_ids, b_name, b_prompt,
            args.confidence, args.tiling, f"{b_name} · 顺序",
        ))
    else:
        spec_a = _spec(args.project_id, a_name, a_prompt,
                       args.confidence, args.tiling)
        spec_b = _spec(args.project_id, b_name, b_prompt,
                       args.confidence, args.tiling)
        print(f"背靠背创建两个任务（{len(image_ids)} 张）", flush=True)
        task_a = _create_task(
            api, args.project_id, spec_a, image_ids, f"{a_name} · 并发",
        )
        task_b = _create_task(
            api, args.project_id, spec_b, image_ids, f"{b_name} · 并发",
        )
        for task, label in ((task_a, f"{a_name} · 并发"),
                            (task_b, f"{b_name} · 并发")):
            finished = _wait_task(api, task["id"], timeout=args.timeout)
            tasks.append({
                "task_id": task["id"],
                "name": finished.get("name", label),
                "started_at": finished.get("started_at"),
                "finished_at": finished.get("finished_at"),
                "total": finished.get("total"),
                "timing": _timing(api, task["id"]) or {},
            })

    aggregate = _aggregate(tasks, total_images)
    payload = {
        "project_id": args.project_id,
        "mode": args.mode,
        "images": len(image_ids),
        "classes": [a_name, b_name],
        "confidence": args.confidence,
        "tiling": args.tiling,
        "tasks": tasks,
        "aggregate": aggregate,
    }
    _print_summary(args.mode, tasks, aggregate)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(f"结果写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
