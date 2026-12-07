"""图库/接口性能诊断（只读 GET）。

目的：确认「部署后图库很慢」到底是服务端代码、Vite 代理、还是 SSH 隧道/网络。

对同一组接口分别请求：
  - 本地直连 API      http://127.0.0.1:8010
  - Vite 开发代理      http://127.0.0.1:5173
  - 可选的隧道地址     --tunnel https://your-host/...

输出每个请求的 HTTP 状态、TTFB、总耗时、响应字节数，以及服务端返回的
``Server-Timing``。**total - server ≈ 网络与传输开销**：
  - server 小、total 大  -> 隧道/带宽/并发问题；
  - server 本身就大      -> 继续查代码（SQL、缩略图生成、FUSE I/O）。

用法：
    python scripts/perf_probe.py
    python scripts/perf_probe.py --project-id <id> --image-id <id>
    python scripts/perf_probe.py --tunnel https://example.com
    python scripts/perf_probe.py --base http://127.0.0.1:8010 --repeat 3

脚本不会触发缩略图后台预热（列表接口带 ``warmup=0``）。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass

import httpx

DEFAULT_BASES = ("http://127.0.0.1:8010", "http://127.0.0.1:5173")
_SERVER_DUR = re.compile(r"dur=([0-9.]+)")


@dataclass
class Result:
    base: str
    path: str
    status: int
    ttfb_ms: float
    total_ms: float
    server_ms: float | None
    size: int
    error: str = ""


def probe(client: httpx.Client, base: str, path: str) -> Result:
    url = base.rstrip("/") + path
    started = time.perf_counter()
    try:
        with client.stream("GET", url) as resp:
            status = resp.status_code
            headers = resp.headers
            ttfb = None
            size = 0
            for chunk in resp.iter_bytes():
                if ttfb is None:
                    ttfb = (time.perf_counter() - started) * 1000.0
                size += len(chunk)
        total = (time.perf_counter() - started) * 1000.0
    except Exception as exc:  # noqa: BLE001 - 诊断脚本要报错而不是中断
        return Result(base, path, 0, 0, (time.perf_counter() - started) * 1000,
                      0, 0, f"{type(exc).__name__}: {exc}")

    timing = headers.get("server-timing", "")
    match = _SERVER_DUR.search(timing)
    server_ms = float(match.group(1)) if match else None
    ttfb = total if ttfb is None else ttfb
    return Result(base, path, status, ttfb, total, server_ms, size)


def fetch_json(client: httpx.Client, base: str, path: str):
    resp = client.get(base.rstrip("/") + path, timeout=30)
    resp.raise_for_status()
    return resp.json()


def pick_project(client: httpx.Client, base: str, wanted: str | None) -> str | None:
    if wanted:
        return wanted
    try:
        data = fetch_json(client, base, "/api/projects")
    except Exception as exc:  # noqa: BLE001
        print(f"  ! 取项目列表失败（{base}）：{exc}", file=sys.stderr)
        return None
    projects = data.get("projects") if isinstance(data, dict) else data
    if not projects:
        return None
    return str(projects[0]["id"])


def pick_image(client: httpx.Client, base: str, project_id: str,
               wanted: str | None) -> str | None:
    if wanted:
        return wanted
    try:
        data = fetch_json(
            client, base,
            f"/api/projects/{project_id}/images?cursor=1&limit=1&warmup=0",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  ! 取图片列表失败（{base}）：{exc}", file=sys.stderr)
        return None
    images = data.get("images") if isinstance(data, dict) else data
    if not images:
        return None
    return str(images[0]["id"])


def endpoints(project_id: str | None, image_id: str | None) -> list[tuple[str, str]]:
    """(说明, path)。拿不到 id 的端点自动跳过。"""
    items: list[tuple[str, str]] = [
        ("项目列表", "/api/projects"),
        ("配置", "/api/config"),
    ]
    if project_id:
        items += [
            ("项目详情", f"/api/projects/{project_id}"),
            # cursor=1 避开 cursor==0 的「首屏」路径；warmup=0 不触发预热
            ("图片列表 300", f"/api/projects/{project_id}/images"
                              "?cursor=1&limit=300&warmup=0"),
        ]
    if image_id:
        items += [
            ("缩略图", f"/api/images/{image_id}/thumbnail"),
            ("标注 JSON", f"/api/images/{image_id}/annotations"),
            ("原图文件", f"/api/images/{image_id}/file"),
        ]
    return items


def fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def fmt_size(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / 1024 / 1024:.1f}MB"
    if size >= 1024:
        return f"{size / 1024:.0f}KB"
    return f"{size}B"


def describe(result: Result) -> str:
    if result.error:
        return f"错误 {result.error}"
    if result.server_ms is None:
        return "无 Server-Timing（旧版本 API？）"
    overhead = result.total_ms - result.server_ms
    return f"网络/传输约 {overhead:.0f}ms"


def run_base(client: httpx.Client, base: str, items: list[tuple[str, str]],
             repeat: int) -> list[Result]:
    print(f"\n== {base} ==")
    header = (f"{'端点':<12} {'状态':>4} {'TTFB':>7} {'总耗时':>7} "
              f"{'服务端':>7} {'大小':>8}  说明")
    print(header)
    print("-" * len(header))
    results: list[Result] = []
    for label, path in items:
        runs = [probe(client, base, path) for _ in range(max(1, repeat))]
        best = min(runs, key=lambda r: (bool(r.error), r.total_ms))
        results.append(best)
        # 多跑几次时展示中位数，避免一次冷缓存误导
        total = statistics.median(r.total_ms for r in runs) if len(runs) > 1 else best.total_ms
        server = statistics.median(
            r.server_ms for r in runs if r.server_ms is not None
        ) if any(r.server_ms is not None for r in runs) else None
        print(
            f"{label:<12} {best.status:>4} {fmt_ms(best.ttfb_ms):>7} "
            f"{fmt_ms(total):>7} {fmt_ms(server):>7} "
            f"{fmt_size(best.size):>8}  {describe(best)}"
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Annotate_ag 图库性能诊断")
    parser.add_argument("--base", action="append", default=None,
                        help="API/代理地址，可重复；默认 8010 与 5173")
    parser.add_argument("--tunnel", default=None,
                        help="额外的隧道地址（如 https://host），也可用 PERF_TUNNEL_BASE")
    parser.add_argument("--project-id", default=None)
    parser.add_argument("--image-id", default=None)
    parser.add_argument("--repeat", type=int, default=1,
                        help="每个端点重复次数（取中位数；默认 1）")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    import os

    bases = list(args.base or DEFAULT_BASES)
    tunnel = args.tunnel or os.environ.get("PERF_TUNNEL_BASE", "")
    if tunnel and tunnel not in bases:
        bases.append(tunnel)

    client = httpx.Client(timeout=args.timeout, follow_redirects=True)
    project_id = pick_project(client, bases[0], args.project_id)
    image_id = (pick_image(client, bases[0], project_id, args.image_id)
                if project_id else args.image_id)
    items = endpoints(project_id, image_id)
    print(f"project={project_id or '-'} image={image_id or '-'} "
          f"endpoints={len(items)} repeat={args.repeat}")

    all_results: list[Result] = []
    for base in bases:
        all_results.extend(run_base(client, base, items, args.repeat))

    if args.json:
        print(json.dumps([r.__dict__ for r in all_results],
                         ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
