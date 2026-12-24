#!/usr/bin/env bash
# 创建带 mem0ai 的 API 环境（可选）。
#
# 为什么复用 Worker 环境的包：
#   mem0 的 huggingface embedder 依赖 sentence-transformers → torch/transformers。
#   Worker 环境里已经有整套 torch，用 --system-site-packages 新建 venv 可以只装
#   mem0 及其新增依赖，避免重复下载数 GB 的 torch。
#
# 用法：
#   WORKER_PY=/path/to/worker-python ./scripts/install_mem0_env.sh
#   # 或让脚本自动探测 .venv-worker / conda drop 环境
#   python3 scripts/quickstart.py --api-python "$PWD/.venv-mem0/bin/python"
#
# 可选环境变量：
#   BASE_PY            复用哪个含 torch 的 Python（默认自动探测 WORKER_PY / .venv-worker / drop）
#   VENV               新环境路径（默认 .venv-mem0）
#   PIP_INDEX          pip 镜像地址（默认官方源；国内可设 https://pypi.tuna.tsinghua.edu.cn/simple）
#   PIP_TRUSTED_HOST   镜像证书主机名（可选）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

VENV="${VENV:-$ROOT/.venv-mem0}"
BASE_PY="${BASE_PY:-}"

if [ -z "$BASE_PY" ]; then
    for cand in \
        "${WORKER_PY:-}" \
        "$ROOT/.venv-worker/bin/python" \
        "/home/ddc/miniconda3/envs/drop/bin/python" \
        "$HOME/miniconda3/envs/drop/bin/python" \
        "$HOME/anaconda3/envs/drop/bin/python" \
        "/opt/conda/envs/drop/bin/python"; do
        if [ -n "$cand" ] && [ -x "$cand" ] \
            && "$cand" -c "import torch" >/dev/null 2>&1; then
            BASE_PY="$cand"
            break
        fi
    done
fi

if [ -z "$BASE_PY" ] || [ ! -x "$BASE_PY" ]; then
    echo "找不到含 torch 的 Worker Python 环境。"
    echo "  请先配置 Worker 环境，或显式指定：BASE_PY=/path/to/python $0"
    exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
    echo "==> 创建 venv（复用 Worker 环境的 torch）：$VENV"
    "$BASE_PY" -m venv --system-site-packages "$VENV"
fi

pip_install() {
    local -a opts=()
    [ -n "${PIP_INDEX:-}" ] && opts+=(-i "$PIP_INDEX")
    [ -n "${PIP_TRUSTED_HOST:-}" ] && opts+=(--trusted-host "$PIP_TRUSTED_HOST")
    "$VENV/bin/python" -m pip "$@" ${opts[@]+"${opts[@]}"}
}

echo "==> 升级 pip"
pip_install install -U pip

echo "==> 安装 mem0ai + sentence-transformers"
pip_install install mem0ai sentence-transformers

echo "==> 校验"
"$VENV/bin/python" - <<'PY'
import mem0
print("mem0", getattr(mem0, "__version__", "unknown"))
try:
    import sentence_transformers
    print("sentence-transformers", sentence_transformers.__version__)
except Exception as exc:  # noqa: BLE001
    print("sentence-transformers 不可用：", exc)
PY

echo
echo "完成。写入 .env 或重新运行 quickstart："
echo "  API_PY=$VENV/bin/python"
echo "  python3 scripts/quickstart.py --api-python \"$VENV/bin/python\""
