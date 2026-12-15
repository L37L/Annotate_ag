"""本地视觉服务（方案 D）验收脚本。

前置：`./scripts/start_vision.sh` 已启动（默认 :9102）。
服务启动后会在后台预加载 VLM（本地 SSD 副本优先），空闲后会自动卸载并在下次请求时重载。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/smoke_vision.py
    ... --image /path/a.jpg --box 0,159,573,479 --class-name 水 --class-name-en water
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

API = "http://127.0.0.1:9102"
DEFAULT_IMAGE = (
    "/media/ddc/新加卷/hys/ljf/mmsegmentation-main/mmsegmentation-main/"
    "data/gqyyz/image/test2/00105.jpg"
)
PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> bool:
    (PASS if ok else FAIL).append(name)
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  {detail}" if detail else ""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=API)
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--box", default="0,159,573,479")
    ap.add_argument("--class-name", default="水")
    ap.add_argument("--class-name-en", default="water")
    args = ap.parse_args()

    box = [float(v) for v in args.box.split(",") if v.strip()]
    image = str(Path(args.image).expanduser())
    c = httpx.Client(timeout=600.0)

    print("\n[1] 健康检查")
    try:
        h = c.get(f"{args.api}/health").json()
        print("     " + json.dumps(h, ensure_ascii=False)[:400])
        check("视觉服务在线", h.get("status") == "ok")
        check("embedding 已加载", bool(h.get("embedding", {}).get("loaded")))
    except Exception as exc:  # noqa: BLE001
        check("视觉服务在线", False, str(exc))
        print("\n请先启动：./scripts/start_vision.sh")
        return 1

    print("\n[2] embedding 打分")
    r = c.post(f"{args.api}/score", json={
        "image_path": image, "box": box,
        "texts": [args.class_name_en, "background or other object", "empty scene"],
    }).json()
    check("score 可用", bool(r.get("available")), str(r.get("error", "")))
    top = (r.get("scores") or [{}])[0]
    check("目标文本排第一", top.get("text") == args.class_name_en,
          f"top={top}")
    print("     " + json.dumps(r.get("scores"), ensure_ascii=False))

    print("\n[3] VLM 命名（空闲卸载后首次会重载模型）")
    r = c.post(f"{args.api}/name_crop", json={
        "image_path": image, "box": box,
        "candidates": [args.class_name_en, "boat", "sky", "ground"],
    }).json()
    check("name_crop 可用", bool(r.get("available")), str(r.get("error", "")))
    check("返回了类别名", bool(r.get("name_en") or r.get("name_zh")),
          f"{r.get('name_en')} / {r.get('name_zh')}")
    print("     " + json.dumps({
        "name_en": r.get("name_en"), "name_zh": r.get("name_zh"),
        "confidence": r.get("confidence"), "reason": r.get("reason"),
    }, ensure_ascii=False))

    print("\n[4] 逐检出查验")
    r = c.post(f"{args.api}/verify", json={
        "image_path": image, "box": box,
        "class_name": args.class_name,
        "class_name_en": args.class_name_en,
    }).json()
    check("verify 可用", bool(r.get("available")), str(r.get("error", "")))
    check("verdict 合法", r.get("verdict") in ("accept", "reject", "uncertain"),
          str(r.get("verdict")))
    print("     " + json.dumps({
        "verdict": r.get("verdict"), "confidence": r.get("confidence"),
        "reason": r.get("reason"), "clip_scores": r.get("clip_scores"),
    }, ensure_ascii=False))

    print("\n[5] 场景描述")
    r = c.post(f"{args.api}/describe", json={
        "image_path": image,
        "question": "用一句中文描述这张图的场景。",
        "max_new_tokens": 128,
    }).json()
    check("describe 可用", bool(r.get("available")), str(r.get("error", "")))
    check("描述非空", bool((r.get("text") or "").strip()), (r.get("text") or "")[:100])

    print(f"\n结果：{len(PASS)} 通过，{len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
