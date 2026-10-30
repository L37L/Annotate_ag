#!/usr/bin/env bash
# 创建带 mem0ai 的 API 环境。
#
# 为什么用 --system-site-packages：
#   mem0 的 huggingface embedder 依赖 sentence-transformers → torch/transformers。
#   drop 环境里已经有整套 torch，新建一个隔离 venv 并复用系统包，可以只装
#   mem0 及其新增依赖，避免重复下载 2GB+ 的 torch，也不污染 worker 环境。
#
# 用法：
#   ./scripts/install_mem0_env.sh
#   API_PY=.venv-mem0/bin/python ./scripts/start_api.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv-mem0}"
BASE_PY="${BASE_PY:-/home/ddc/miniconda3/envs/drop/bin/python}"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
# 清华镜像的证书链在本机校验失败，显式信任该主机
PIP_HOST="${PIP_TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}"

if [ ! -x "$VENV/bin/python" ]; then
    echo "==> 创建 venv（复用系统 torch）：$VENV"
    "$BASE_PY" -m venv --system-site-packages "$VENV"
fi

echo "==> 升级 pip"
"$VENV/bin/python" -m pip install -U pip \
    -i "$PIP_INDEX" --trusted-host "$PIP_HOST"

echo "==> 安装 mem0ai + sentence-transformers"
"$VENV/bin/python" -m pip install \
    -i "$PIP_INDEX" --trusted-host "$PIP_HOST" \
    mem0ai sentence-transformers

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
echo "完成。启动 API 时指定："
echo "  API_PY=$VENV/bin/python ./scripts/start_api.sh"
