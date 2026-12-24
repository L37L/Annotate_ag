#!/usr/bin/env bash
# 启动 API 服务。
#
# 优先用独立的 annotate_ag 环境（不含 torch，与 worker 隔离，Web 层重启不影响
# 正在跑的标注任务）。若该环境尚未创建，则回退到 worker 环境（drop）——
# drop 里已经有 fastapi / uvicorn / pydantic / Pillow / numpy / cv2 / httpx / openai，
# 跑 API 服务完全够用，只是会连带把 torch 也加载进依赖树（内存多占一些）。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 加载项目根目录的 .env（已 export 的同名变量优先）。
# Python 侧 config.py 也会自动加载一次，这里提前加载是为了让环境变量
# 对所有子进程（含 openai 客户端）都可见。
# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

if [ -z "${API_PY:-}" ]; then
    for cand in \
        "$ROOT/.venv-mem0/bin/python" \
        "$ROOT/.venv/bin/python" \
        "/home/ddc/miniconda3/envs/annotate_ag/bin/python" \
        "$HOME/miniconda3/envs/annotate_ag/bin/python" \
        "$HOME/anaconda3/envs/annotate_ag/bin/python" \
        "/opt/conda/envs/annotate_ag/bin/python"; do
        if [ -x "$cand" ]; then API_PY="$cand"; break; fi
    done
fi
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

if [ -n "${API_PY:-}" ] && [ -x "$API_PY" ]; then
    PY="$API_PY"
    echo "使用独立 API 环境：$PY"
elif [ -n "${WORKER_PY:-}" ] && [ -x "$WORKER_PY" ]; then
    PY="$WORKER_PY"
    echo "⚠️  未找到 API 环境，回退到 Worker 环境：$PY"
    echo "    如需完全隔离，请创建 .venv 并执行 pip install -e \".[dev]\"，或运行"
    echo "    python3 scripts/quickstart.py --api-python /path/to/python"
else
    echo "找不到可用的 Python 解释器。"
    echo "  请先创建 .venv（pip install -e .）或运行 python3 scripts/quickstart.py 自动检测。"
    exit 1
fi

export PYTHONPATH="$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT" || exit 1
# 注意：本机 8000 端口已被其他项目占用，默认用 8010
exec "$PY" -m uvicorn annotate_ag.main:app \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-8010}" "$@"
