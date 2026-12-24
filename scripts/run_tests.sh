#!/usr/bin/env bash
# 跑全量离线单元测试（不需要 GPU）。
#
# 优先使用 API 环境（.venv-mem0 / .venv / conda annotate_ag），
# 没有时回退到 Worker 环境（.venv-worker / conda drop）。
# 与启动脚本共用 .env 读取规则，可通过 .env 的 API_PY / WORKER_PY 指定。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

pick_python() {
    local cand
    for cand in "$@"; do
        if [ -n "$cand" ] && [ -x "$cand" ] \
            && "$cand" -c "import pytest" >/dev/null 2>&1; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

API_CANDIDATES=(
    "${API_PY:-}"
    "$ROOT/.venv-mem0/bin/python"
    "$ROOT/.venv/bin/python"
    "/home/ddc/miniconda3/envs/annotate_ag/bin/python"
    "$HOME/miniconda3/envs/annotate_ag/bin/python"
    "$HOME/anaconda3/envs/annotate_ag/bin/python"
    "/opt/conda/envs/annotate_ag/bin/python"
)
WORKER_CANDIDATES=(
    "${WORKER_PY:-}"
    "$ROOT/.venv-worker/bin/python"
    "/home/ddc/miniconda3/envs/drop/bin/python"
    "$HOME/miniconda3/envs/drop/bin/python"
    "$HOME/anaconda3/envs/drop/bin/python"
    "/opt/conda/envs/drop/bin/python"
)

PY="$(pick_python "${API_CANDIDATES[@]}" || true)"
if [ -z "$PY" ]; then
    PY="$(pick_python "${WORKER_CANDIDATES[@]}" || true)"
    if [ -n "$PY" ]; then
        echo "提示：API 环境不可用，使用 Worker 环境跑测试：$PY"
    fi
fi
if [ -z "$PY" ]; then
    echo "找不到可用的测试解释器（需要 pytest）。"
    echo "  请先运行 python3 scripts/quickstart.py 配置环境，或在 .env 设置 API_PY。"
    exit 1
fi

cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" -m pytest tests -v --no-header "$@"
