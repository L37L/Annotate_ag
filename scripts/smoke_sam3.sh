#!/usr/bin/env bash
# SAM3 冒烟测试：验证模型能否加载并真正产出分割结果。
#
# 用法：
#   ./scripts/smoke_sam3.sh <图片> [提示词]                  # 进程内推理
#   ./scripts/smoke_sam3.sh <图片> [提示词] --via-worker     # 走 worker HTTP 接口
#   ./scripts/smoke_sam3.sh <图片> person --confidence 0.15
#
# 也可以把图片路径写到环境变量 IMG：
#   IMG=/path/to/image.jpg ./scripts/smoke_sam3.sh
#
# 产物：<out>/overlay.png（肉眼确认框对不对）、result.json、report.txt
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

pick_worker_python() {
    local cand
    for cand in \
        "${WORKER_PY:-}" \
        "$ROOT/.venv-worker/bin/python" \
        "/home/ddc/miniconda3/envs/drop/bin/python" \
        "$HOME/miniconda3/envs/drop/bin/python" \
        "$HOME/anaconda3/envs/drop/bin/python" \
        "/opt/conda/envs/drop/bin/python"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

PY="$(pick_worker_python || true)"
if [ -z "$PY" ]; then
    echo "找不到 Worker Python 环境。"
    echo "  请先运行 python3 scripts/quickstart.py，或在 .env 设置 WORKER_PY。"
    exit 1
fi

# 位置参数：第一个是图片，第二个是提示词；其余 --flag 原样透传。
IMG_ARG=""
PROMPT=""
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        -*)
            EXTRA+=("$1"); shift ;;
        *)
            if [ -z "$IMG_ARG" ]; then IMG_ARG="$1"
            elif [ -z "$PROMPT" ]; then PROMPT="$1"
            else EXTRA+=("$1")
            fi
            shift ;;
    esac
done

IMG="${IMG_ARG:-${IMG:-}}"
if [ -z "$IMG" ]; then
    echo "用法：$0 <图片> [提示词] [--via-worker] [其他参数]" >&2
    echo "例如：$0 /path/to/image.jpg person" >&2
    exit 2
fi
if [ ! -f "$IMG" ]; then
    echo "图片不存在：$IMG" >&2
    exit 2
fi
PROMPT="${PROMPT:-person}"
OUT="${OUT:-/tmp/sam3_smoke}"
WORKER_URL="${WORKER_URL:-http://127.0.0.1:9101}"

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
    # 去掉 --via-worker，它只是本脚本的开关，不是 worker_http_smoke 的参数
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
