"""前端联调冒烟测试。

验证三件事：
  1. Vite 开发服务器能正常提供页面与入口脚本；
  2. **vite 的 /api 代理真的打通到后端**（配错了会表现为「前端一片空白」，
     这类问题在浏览器里排查很费劲，用脚本一秒钟能确认）；
  3. 前端启动时依赖的接口都存在（含新加的复核队列）。

前置：API(8010)、worker(9101)、vite(5173) 均在运行。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/smoke_frontend.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import httpx  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> bool:
    (PASS if ok else FAIL).append(name)
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  {detail}" if detail else ""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vite", default="http://127.0.0.1:5173")
    ap.add_argument("--api", default="http://127.0.0.1:8010")
    args = ap.parse_args()

    cli = httpx.Client(timeout=20.0, follow_redirects=True)

    # ---------------- 1. vite 提供页面 ----------------
    print("[1] Vite 开发服务器")
    try:
        r = cli.get(f"{args.vite}/")
        ok = r.status_code == 200
        check("首页可访问", ok, f"HTTP {r.status_code}, {len(r.text)} 字节")
        if ok:
            check("页面里有挂载点 #root", 'id="root"' in r.text)
            check("页面引入了入口脚本 /src/main.tsx", "/src/main.tsx" in r.text)
    except Exception as exc:  # noqa: BLE001
        check("首页可访问", False, f"{type(exc).__name__}: {exc}")
        print("\n  提示：vite 可能还没起来，或端口不是 5173")
        return 1

    # ---------------- 2. 入口模块能被转译 ----------------
    print("\n[2] 入口模块转译")
    try:
        r = cli.get(f"{args.vite}/src/main.tsx")
        ok = r.status_code == 200 and "createRoot" in r.text
        check("main.tsx 可转译", ok, f"HTTP {r.status_code}")
    except Exception as exc:  # noqa: BLE001
        check("main.tsx 可转译", False, str(exc))

    # ---------------- 3. /api 代理 ----------------
    print("\n[3] /api 代理（前端 → 后端）")
    try:
        r = cli.get(f"{args.vite}/api/config")
        ok = r.status_code == 200
        check("代理 /api/config 通", ok, f"HTTP {r.status_code}")
        if ok:
            cfg = r.json()
            check("返回了导出格式列表", len(cfg.get("export_formats", [])) > 0,
                  str(cfg.get("export_formats")))
            check("返回了允许的根目录", len(cfg.get("allowed_roots", [])) > 0,
                  str(cfg.get("allowed_roots")[:2]))
    except Exception as exc:  # noqa: BLE001
        check("代理 /api/config 通", False, f"{type(exc).__name__}: {exc}")

    # ---------------- 4. 前端启动依赖的接口 ----------------
    print("\n[4] 前端依赖的关键接口")
    try:
        projects = cli.get(f"{args.api}/api/projects").json()["projects"]
        check("项目列表", isinstance(projects, list), f"{len(projects)} 个项目")
    except Exception as exc:  # noqa: BLE001
        check("项目列表", False, str(exc))
        return 1

    if projects:
        # 优先选有图片的项目：没有图片时后面 3 个画布相关检查会被跳过，
        # 导致通过项数随项目顺序变化，不利于回归对比。
        pid = next(
            (
                p["id"] for p in projects
                if sum((p.get("image_counts") or {}).values()) > 0
            ),
            projects[0]["id"],
        )
        endpoints = [
            (f"/api/projects/{pid}", "项目详情"),
            (f"/api/projects/{pid}/classes", "类别列表"),
            (f"/api/projects/{pid}/images?limit=5", "图片列表"),
            (f"/api/projects/{pid}/tasks", "任务列表"),
            (f"/api/projects/{pid}/review?limit=5", "复核队列（新增）"),
            (f"/api/projects/{pid}/imports", "导入批次列表（v2）"),
            (f"/api/projects/{pid}/comparisons", "对比任务列表（v2）"),
            (f"/api/projects/{pid}/agent/sessions", "Agent 会话列表"),
            ("/api/agent/health", "Agent 健康检查"),
            ("/api/exports", "导出记录"),
        ]
        for path, label in endpoints:
            try:
                r = cli.get(f"{args.api}{path}")
                check(label, r.status_code == 200, f"HTTP {r.status_code}")
            except Exception as exc:  # noqa: BLE001
                check(label, False, str(exc))

        # 图片详情：前端画布要靠它
        try:
            imgs = cli.get(f"{args.api}/api/projects/{pid}/images?limit=1").json()["images"]
            if imgs:
                iid = imgs[0]["id"]
                r = cli.get(f"{args.api}/api/images/{iid}/annotations")
                check("单图标注（画布数据源）", r.status_code == 200, f"HTTP {r.status_code}")
                if r.status_code == 200:
                    d = r.json()
                    check("返回结构含 annotations/masks/classes",
                          {"annotations", "masks", "classes", "image"} <= set(d))
                r = cli.get(f"{args.api}/api/images/{iid}/thumbnail")
                check("缩略图", r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"),
                      r.headers.get("content-type", ""))
        except Exception as exc:  # noqa: BLE001
            check("单图标注（画布数据源）", False, str(exc))

    print("\n" + "=" * 56)
    print(f"  通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        print("  失败项：" + "; ".join(FAIL))
    print("=" * 56)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
