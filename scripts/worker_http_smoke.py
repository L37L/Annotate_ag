"""通过 worker 的 HTTP 接口跑一次标注，并验证结果能否正确落回本地。

与 `worker/smoke.py`（进程内直接调模型）的区别：这里走的是**真实的服务路径**——
API 层将来就是这样调 worker 的。所以它同时验证了几件事：
  - worker 的 /annotate 接口返回结构正确
  - mask 的 RLE 能经 JSON 往返后正确解码（未压缩格式的关键前提）
  - 后端工具链（rle.decode / imageio.draw_detections）与 worker 的输出对得上

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/worker_http_smoke.py \
        --image <路径> --prompt <提示词> [--worker http://127.0.0.1:9101]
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

from annotate_ag.utils import rle as rle_utils  # noqa: E402
from annotate_ag.utils.imageio import draw_detections, load_image_rgb  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="通过 worker HTTP 接口做冒烟测试")
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", default="person")
    ap.add_argument("--confidence", type=float, default=0.35)
    ap.add_argument("--out", default="/tmp/sam3_smoke")
    ap.add_argument("--worker", default="http://127.0.0.1:9101")
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        report.append(msg)

    # 1) 健康检查
    try:
        h = httpx.get(f"{args.worker}/health", timeout=10.0).json()
        log(f"✅ worker 在线：{h.get('worker_id')} @ {h.get('gpu')} ({h.get('dtype')})")
        if h.get("loading"):
            log(f"   （正在加载：{h['loading']}）")
    except Exception as exc:  # noqa: BLE001
        log(f"❌ 连不上 worker（{args.worker}）：{exc}")
        log("   请先启动：bash scripts/start_worker.sh --device 2080 --port 9101")
        return 1

    # 2) 调用 /annotate
    payload = {
        "image_path": str(Path(args.image).expanduser().resolve()),
        "text": args.prompt,
        "label": args.prompt,
        "confidence": args.confidence,
        "return_masks": True,
    }
    t0 = time.time()
    try:
        resp = httpx.post(f"{args.worker}/annotate", json=payload, timeout=args.timeout)
    except Exception as exc:  # noqa: BLE001
        log(f"❌ 请求失败：{exc}")
        return 1
    elapsed = time.time() - t0

    if resp.status_code != 200:
        log(f"❌ /annotate 返回 HTTP {resp.status_code}")
        log(f"   {resp.text[:800]}")
        return 1

    data = resp.json()
    dets = data.get("detections", [])
    masks = data.get("masks", [])
    log(f"✅ /annotate 成功（{elapsed:.2f}s）")
    log(f"   图片尺寸      : {data.get('width')}x{data.get('height')}")
    log(f"   检出实例      : {data.get('count')}")
    log(f"   presence      : {data.get('presence')}")
    log(f"   服务端耗时    : {data.get('timings')}")
    log(f"   返回 mask 数  : {len(masks)}")

    # 3) 解码 RLE 并渲染叠加图 —— 这一步同时验证了未压缩 RLE 的往返正确性
    decoded = []
    for i, det in enumerate(dets):
        rec = dict(det)
        mi = int(det.get("mask_index", -1))
        if 0 <= mi < len(masks):
            try:
                rec["mask"] = rle_utils.decode(masks[mi])
            except Exception as exc:  # noqa: BLE001
                log(f"   ⚠️ 第 {i} 条 mask 解码失败：{exc}")
                rec["mask"] = None
        else:
            rec["mask"] = None
        decoded.append(rec)

    n_masks = sum(1 for d in decoded if d.get("mask") is not None)
    log(f"✅ RLE 解码成功 {n_masks}/{len(decoded)} 条")

    if decoded:
        log("   前几条结果：")
        for i, d in enumerate(decoded[:8]):
            x1, y1, x2, y2 = d["bbox"]
            mw = f"{d['mask'].shape}" if d.get("mask") is not None else "无"
            log(f"     #{i} score={d['score']:.3f} box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
                f"area={d.get('area', 0):.0f} mask_shape={mw}")

    # 4) 落盘
    image = load_image_rgb(payload["image_path"])
    overlay = draw_detections(image, decoded)
    overlay_path = out_dir / "overlay_http.png"
    overlay.save(overlay_path)
    log(f"叠加图          : {overlay_path}")

    (out_dir / "result_http.json").write_text(
        json.dumps({"request": payload, "response": data, "elapsed": elapsed},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "report_http.txt").write_text("\n".join(report), encoding="utf-8")
    log("✅ 通过 worker HTTP 的冒烟测试完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
