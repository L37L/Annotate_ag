#!/usr/bin/env bash
# 启动本地视觉服务（embedding 常开 + Qwen3-VL 按需）。
#
# 默认用 drop 环境（已含 transformers/accelerate/qwen_vl_utils），绑 A6000。
# 启动后后台预加载 VLM（优先读本地 SSD 权重副本），不阻塞 HTTP 就绪；空闲自动卸载。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 加载项目 .env（已 export 的同名变量优先）
# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

if [ -z "${VISION_PY:-}" ]; then
    for cand in \
        "$ROOT/.venv-worker/bin/python" \
        "${WORKER_PY:-}" \
        "/home/ddc/miniconda3/envs/drop/bin/python" \
        "$HOME/miniconda3/envs/drop/bin/python" \
        "$HOME/anaconda3/envs/drop/bin/python" \
        "/opt/conda/envs/drop/bin/python"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then VISION_PY="$cand"; break; fi
    done
fi
if [ -z "${VISION_PY:-}" ] || [ ! -x "$VISION_PY" ]; then
    echo "找不到 Vision Python 环境：${VISION_PY:-未设置}"
    echo "  请用 VISION_PY=/path/to/python 指定，或运行 python3 scripts/quickstart.py"
    exit 1
fi
PY="$VISION_PY"
HOST="${VISION_HOST:-127.0.0.1}"
PORT="${VISION_PORT:-9102}"

export PYTHONPATH="$ROOT:$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT" || exit 1

exec "$PY" worker/vision_server.py \
    --host "$HOST" --port "$PORT" "$@"
