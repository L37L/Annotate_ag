#!/usr/bin/env bash
# SAM3 冒烟测试：验证模型能否加载并真正产出分割结果。
#
# 这是整个系统的地基验证——如果它不过，后面所有功能都无从谈起。
# 用 drop conda 环境（含 torch 2.7.1+cu118 与全套 SAM3 依赖）。
#
# 用法：
#   ./scripts/smoke_sam3.sh                          # 默认图与提示词（进程内推理）
#   ./scripts/smoke_sam3.sh <图片> <提示词>
#   ./scripts/smoke_sam3.sh <图片> <提示词> --via-worker   # 走 worker 的 HTTP 接口
#   ./scripts/smoke_sam3.sh <图片> <提示词> --confidence 0.15
#
# 产物：<out>/overlay.png（肉眼确认框对不对）、result.json、report.txt
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/home/ddc/miniconda3/envs/drop/bin/python

# 位置参数：第一个是图片，第二个是提示词；其余 --flag 原样透传。
IMG=""
PROMPT=""
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        -*)
            EXTRA+=("$1"); shift ;;
        *)
            if [ -z "$IMG" ]; then IMG="$1"
            elif [ -z "$PROMPT" ]; then PROMPT="$1"
            else EXTRA+=("$1")
            fi
            shift ;;
    esac
done

IMG="${IMG:-/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP/visible/test/190001.jpg}"
PROMPT="${PROMPT:-person}"
OUT="${OUT:-/tmp/sam3_smoke}"
WORKER_URL="${WORKER_URL:-http://127.0.0.1:9101}"

# huggingface.co 在本机不通，模型权重也已本地化，这里设上只是保险
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$ROOT/data/.cache/hf}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/data/.cache/torch}"

VIA_WORKER=0
for a in "${EXTRA[@]}"; do
    [ "$a" = "--via-worker" ] && VIA_WORKER=1
done

echo "图片   : $IMG"
echo "提示词 : $PROMPT"
echo "输出   : $OUT"
echo "解释器 : $PY"

if [ "$VIA_WORKER" = "1" ]; then
    echo "模式   : 通过 worker HTTP 接口（$WORKER_URL）"
    echo
    # 去掉 --via-worker，它只是本脚本的开关，不是 worker.smoke 的参数
    ARGS=()
    for a in "${EXTRA[@]}"; do
        [ "$a" = "--via-worker" ] && continue
        ARGS+=("$a")
    done
    exec "$PY" "$ROOT/scripts/worker_http_smoke.py" \
        --image "$IMG" --prompt "$PROMPT" --out "$OUT" \
        --worker "$WORKER_URL" "${ARGS[@]}"
fi

echo "模式   : 进程内直接推理"
echo
# 不指定 --device：让 worker 自动挑空闲显存最多的卡并打印映射
cd "$ROOT" && exec "$PY" -m worker.smoke \
    --image "$IMG" --prompt "$PROMPT" --out "$OUT" "${EXTRA[@]}"
