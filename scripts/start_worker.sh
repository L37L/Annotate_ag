#!/usr/bin/env bash
# 启动 GPU Worker（conda 环境 drop）。
#
# 用法：
#   ./scripts/start_worker.sh                      # 用配置里的设备（默认 2080）
#   ./scripts/start_worker.sh --device A6000 --port 9102    # 加第二个 worker
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 先加载 .env，再设置下面的默认值——shell 里已 export 的值仍然优先。
# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

if [ -z "${WORKER_PY:-}" ]; then
    for cand in \
        "$ROOT/.venv-worker/bin/python" \
        "/home/ddc/miniconda3/envs/drop/bin/python" \
        "$HOME/miniconda3/envs/drop/bin/python" \
        "$HOME/anaconda3/envs/drop/bin/python" \
        "/opt/conda/envs/drop/bin/python"; do
        if [ -x "$cand" ]; then WORKER_PY="$cand"; break; fi
    done
fi
if [ -z "${WORKER_PY:-}" ] || [ ! -x "$WORKER_PY" ]; then
    echo "找不到 Worker Python 环境：${WORKER_PY:-未设置}"
    echo "  请用 WORKER_PY=/path/to/python 指定，或运行 python3 scripts/quickstart.py --worker-python /path/to/python"
    exit 1
fi
PY="$WORKER_PY"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# HF_HOME / TORCH_HOME 由 annotate_ag.config.apply_runtime_env() 在 import torch
# 之前根据配置（paths.hf_home / paths.torch_home，可由 configs/local.yaml 覆盖）
# 设置；如果 .env 或 shell 显式设置了这两个变量，setdefault 会保留它们。
# 让 torch 的 cuda:N 与 nvidia-smi 对齐（代码里也会设，这里再保险一层）
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

cd "$ROOT" || exit 1
exec "$PY" -m worker.server "$@"
