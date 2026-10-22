#!/usr/bin/env bash
# 启动 GPU Worker（conda 环境 drop）。
#
# 用法：
#   ./scripts/start_worker.sh                      # 用配置里的设备（默认 2080）
#   ./scripts/start_worker.sh --device A6000 --port 9102    # 加第二个 worker
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 先加载 .env，再设置下面的默认值——这样 .env 里的 HF_HOME / HF_ENDPOINT /
# WORKER_PY 等会生效，而 shell 里已 export 的值仍然优先。
if [ -f "$ROOT/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$ROOT/.env"
    set +a
fi

PY="${WORKER_PY:-/home/ddc/miniconda3/envs/drop/bin/python}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$ROOT/data/.cache/hf}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/data/.cache/torch}"
# 让 torch 的 cuda:N 与 nvidia-smi 对齐（代码里也会设，这里再保险一层）
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

cd "$ROOT" || exit 1
exec "$PY" -m worker.server "$@"
