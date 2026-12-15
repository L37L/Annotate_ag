#!/usr/bin/env bash
# 启动本地视觉服务（embedding 常开 + Qwen3-VL 按需）。
#
# 默认用 drop 环境（已含 transformers/accelerate/qwen_vl_utils），绑 A6000。
# 启动后后台预加载 VLM（优先读本地 SSD 权重副本），不阻塞 HTTP 就绪；空闲自动卸载。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 加载项目 .env（已 export 的同名变量优先）
if [ -f "$ROOT/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$ROOT/.env"
    set +a
fi

PY="${VISION_PY:-/home/ddc/miniconda3/envs/drop/bin/python}"
HOST="${VISION_HOST:-127.0.0.1}"
PORT="${VISION_PORT:-9102}"

export PYTHONPATH="$ROOT:$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT" || exit 1

exec "$PY" worker/vision_server.py \
    --host "$HOST" --port "$PORT" "$@"
