"""端到端验收测试：走完整链路，验证 MVP 是否真的跑得通。

链路：
    建项目 → 索引文件夹 → 建标注任务 → worker 主动认领并标注
    → 读回标注 → 导出 YOLO 数据集（含 train/val/test 划分）→ 校验产物

这是 Phase 1 的验收标准：**指向一个文件夹、输入一个类别名，得到划分好的
YOLO 数据集**。

前置：API（8010）与 worker（9101）都已在运行。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/e2e_test.py \
        [--folder <图片目录>] [--prompt person] [--limit 6]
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

import httpx  # noqa: E402

API = "http://127.0.0.1:8010"
WORKER = "http://127.0.0.1:9101"

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> bool:
    (PASS if ok else FAIL).append(name)
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  {detail}" if detail else ""))
    return ok


def _create_and_wait_for_task(cli: "httpx.Client", args, pid: str) -> bool:
    """建标注任务并等 worker 把它跑完。"""
    print(f"\n[3] 建标注任务（类别={args.prompt}，前 {args.limit} 张）")
    spec = {
        "intent": "annotate",
        "images": {"source": args.folder, "limit": args.limit},
        "classes": [{"name": args.class_name, "name_en": args.prompt,
                     "synonyms_en": ["people", "pedestrian"]}],
        "method": {"type": "text_prompt", "prompt": args.prompt, "confidence": 0.35},
        "granularity": "mask+polygon",
        "verification": {"enabled": True, "level": "basic"},
    }
    r = cli.post(f"{args.api}/api/projects/{pid}/tasks",
                 json={"spec": spec, "name": "e2e 标注"})
    if not check("POST /tasks", r.status_code == 200, r.text[:400]):
        return False
    task = r.json()["task"]
    tid = task["id"]
    print(f"     task_id = {tid}, 拆出 {task['total']} 个作业")

    print("\n[4] 等待 worker 认领并完成（含首次加载模型，可能 30-60s）")
    t0 = time.time()
    last = ""
    final = None
    while time.time() - t0 < args.timeout:
        r = cli.get(f"{args.api}/api/tasks/{tid}")
        if r.status_code != 200:
            break
        st = r.json()["task"]
        p = st["progress"]
        line = f"state={st['state']} done={p['done']}/{p['total']} failed={p['failed']}"
        if line != last:
            print(f"     [{time.time() - t0:5.1f}s] {line}")
            last = line
        if st["state"] in ("done", "partial", "failed", "cancelled"):
            final = st
            break
        time.sleep(2)

    if not check("任务在超时前结束", final is not None, f"耗时 {time.time() - t0:.1f}s"):
        return False
    p = final["progress"]
    check("有作业成功完成", p["done"] > 0, f"done={p['done']} failed={p['failed']}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder",
                    default="/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP/visible/test")
    ap.add_argument("--prompt", default="person")
    ap.add_argument("--class-name", default="行人")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--api", default=API)
    ap.add_argument("--timeout", type=float, default=900.0)
    # 复用已有项目：跳过建项目与索引（索引用时占整个测试的 80%），
    # 便于反复验证导出/标注等后续环节
    ap.add_argument("--reuse-project", default="",
                    help="复用已存在的 project_id，跳过建项目与索引")
    ap.add_argument("--skip-annotate", action="store_true",
                    help="跳过建任务与等待（项目已有标注时用）")
    args = ap.parse_args()

    cli = httpx.Client(timeout=300.0)
    t_start = time.time()

    # ---------------------------------------------------------------- #
    print("\n[0] 服务可用性")
    try:
        h = cli.get(f"{args.api}/health").json()
        check("API 在线", h.get("status") == "ok", f"data_root={h.get('data_root')}")
    except Exception as exc:  # noqa: BLE001
        check("API 在线", False, str(exc))
        return 1
    try:
        w = cli.get(f"{WORKER}/health").json()
        check("Worker 在线", w.get("status") == "ok", f"{w.get('gpu')} {w.get('dtype')}")
        pull = w.get("pull") or {}
        check("任务拉取线程在跑", bool(pull.get("alive")),
              f"processed={pull.get('processed')}")
    except Exception as exc:  # noqa: BLE001
        check("Worker 在线", False, str(exc))
        return 1

    # ---------------------------------------------------------------- #
    if args.reuse_project:
        pid = args.reuse_project
        print(f"\n[1-2] 复用已有项目 {pid}（跳过建项目与索引）")
        r = cli.get(f"{args.api}/api/projects/{pid}")
        if not check("项目存在", r.status_code == 200, r.text[:200]):
            return 1
        proj = r.json()["project"]
        print(f"     已有图片 {proj['image_counts']}")
        image_count = sum(proj["image_counts"].values())
        check("项目已索引图片", image_count > 0, f"{image_count} 张")
    else:
        print("\n[1] 建项目")
        r = cli.post(f"{args.api}/api/projects", json={
            "name": f"e2e_{int(t_start)}",
            "description": "端到端验收测试",
            "classes": [{"name": args.class_name, "name_en": args.prompt,
                         "synonyms": ["people", "pedestrian"]}],
        })
        if not check("POST /api/projects", r.status_code == 200, r.text[:200]):
            return 1
        project = r.json()["project"]
        pid = project["id"]
        print(f"     project_id = {pid}")

        # ------------------------------------------------------------ #
        print(f"\n[2] 索引文件夹（{args.folder}）")
        t0 = time.time()
        r = cli.post(f"{args.api}/api/projects/{pid}/index",
                     json={"path": args.folder, "recursive": True})
        if not check("POST /index", r.status_code == 200, r.text[:300]):
            return 1
        idx = r.json()
        print(f"     索引 {idx['indexed']} 张，耗时 {time.time() - t0:.1f}s")
        check("索引到图片", idx["indexed"] > 0)

        # 缩略图批量生成（网格滚动依赖它）
        t0 = time.time()
        r = cli.post(f"{args.api}/api/projects/{pid}/thumbnails",
                     json={"only_missing": True, "limit": 200})
        if r.status_code == 200:
            tb = r.json()
            print(f"     缩略图 {tb['made']} 张（跳过 {tb['skipped']}，失败 {tb['failed']}）"
                  f"，耗时 {time.time() - t0:.1f}s")
            check("缩略图生成", tb["made"] > 0 or tb["skipped"] > 0)

    # ---------------------------------------------------------------- #
    if args.skip_annotate:
        print("\n[3-4] 跳过建任务与等待（--skip-annotate）")
    else:
        ok = _create_and_wait_for_task(cli, args, pid)
        if not ok:
            return 1

    # ---------------------------------------------------------------- #
    print("\n[5] 读回标注")
    r = cli.get(f"{args.api}/api/projects/{pid}/images", params={"limit": 100})
    images = r.json()["images"]
    annotated = [im for im in images if im["annotation_count"] > 0]
    check("有图片带上了标注", len(annotated) > 0,
          f"{len(annotated)}/{len(images)} 张有标注")

    total_ann = 0
    masks_ok = 0
    if annotated:
        iid = annotated[0]["id"]
        r = cli.get(f"{args.api}/api/images/{iid}/annotations")
        data = r.json()
        anns = data["annotations"]
        masks = data["masks"]
        total_ann = len(anns)
        check("GET /images/{id}/annotations", len(anns) > 0, f"{len(anns)} 条")
        if anns:
            a = anns[0]
            w, h = data["image"]["width"], data["image"]["height"]
            box_ok = (0 <= a["bbox_x1"] <= w and 0 <= a["bbox_x2"] <= w
                      and 0 <= a["bbox_y1"] <= h and 0 <= a["bbox_y2"] <= h)
            check("框在图像范围内", box_ok, f"bbox=({a['bbox_x1']:.0f},{a['bbox_y1']:.0f},"
                                          f"{a['bbox_x2']:.0f},{a['bbox_y2']:.0f}) "
                                          f"图像 {w}x{h}")
            check("类别名已关联", a.get("class_name") == args.class_name,
                  f"class_name={a.get('class_name')}")
            # polygon 与 mask 都在才算「框 + mask/多边形」这一粒度达标
            check("多边形已提取", len(a.get("polygon_json") or []) >= 3,
                  f"{len(a.get('polygon_json') or [])} 个顶点")
            check("mask RLE 已存储", len(masks) > 0, f"{len(masks)} 个 mask")
            masks_ok = len(masks)

    # ---------------------------------------------------------------- #
    print("\n[6] 导出 YOLO（train/val/test 划分）")
    export_spec = {
        "format": "yolo-detect",
        "split_mode": "ratios",
        "ratios": [0.7, 0.15, 0.15],
        "seed": 42,
        "stratified": True,
        "image_mode": "symlink",   # 用软链接，避免复制几百 MB
        "include_empty": False,    # 只导出有标注的图
        "only_verified": False,
    }
    out_name = f"e2e_{pid}"
    r = cli.post(f"{args.api}/api/projects/{pid}/export",
                 json={"export": export_spec, "output_name": out_name})
    if not check("POST /export", r.status_code == 200, r.text[:500]):
        return 1
    payload = r.json()
    print(f"     counts = {payload.get('counts')}")
    print(f"     划分   = {payload.get('counts_by_split')}")
    if payload.get("warnings"):
        print(f"     警告   = {payload['warnings']}")

    out_dir = Path(payload["out_dir"])
    check("导出目录已创建", out_dir.exists(), str(out_dir))
    for rel in ("data.yaml", "classes.txt", "dataset_stats.json"):
        check(f"产物 {rel}", (out_dir / rel).exists())
    labels = list(out_dir.rglob("labels/**/*.txt"))
    check("生成了标签文件", len(labels) > 0, f"{len(labels)} 个")
    images_out = [p for p in out_dir.rglob("images/**/*") if p.is_file() or p.is_symlink()]
    check("生成了图片", len(images_out) > 0, f"{len(images_out)} 个")

    # 校验标签内容合法：类别号连续、坐标归一化且在 [0,1]
    bad = []
    for lp in labels:
        for line in lp.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                bad.append(f"{lp.name}: 字段数 {len(parts)}")
                continue
            vals = [float(v) for v in parts[1:]]
            if not all(0.0 <= v <= 1.0 for v in vals):
                bad.append(f"{lp.name}: 坐标越界 {vals}")
            if int(parts[0]) != 0:
                bad.append(f"{lp.name}: 类别号 {parts[0]} 非 0")
    check("标签内容合法", not bad, "; ".join(bad[:3]))

    if (out_dir / "data.yaml").exists():
        import yaml
        dy = yaml.safe_load((out_dir / "data.yaml").read_text())
        check("data.yaml 类别正确", dy.get("names", {}).get(0) == args.class_name,
              f"names={dy.get('names')}")

    # ---------------------------------------------------------------- #
    print("\n" + "=" * 56)
    print(f"  通过 {len(PASS)} 项，失败 {len(FAIL)} 项，总耗时 {time.time() - t_start:.1f}s")
    if FAIL:
        print("  失败项：" + "; ".join(FAIL))
    print("=" * 56)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
