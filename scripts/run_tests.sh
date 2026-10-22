#!/usr/bin/env bash
# 跑单元测试（不需要 GPU，几秒完成）。
#
# 覆盖：RLE 编解码、数据集划分、导出格式、路径沙箱。
# 这些都是「不依赖模型」的部分，能在没有 GPU 的情况下验证大部分逻辑。
#
# 测试只用到 numpy / Pillow / opencv / PyYAML / pytest，drop 环境同样具备，
# 所以 API 环境还没建时自动回退到 worker 环境——不必为了跑测试先建一个环境。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

API_PY="${API_PY:-/home/ddc/miniconda3/envs/annotate_ag/bin/python}"
WORKER_PY="${WORKER_PY:-/home/ddc/miniconda3/envs/drop/bin/python}"

if [ -x "$API_PY" ]; then
    PY="$API_PY"
elif [ -x "$WORKER_PY" ]; then
    PY="$WORKER_PY"
    echo "提示：API 环境尚未创建，用 worker 环境（drop）跑测试"
else
    echo "找不到可用解释器：$API_PY / $WORKER_PY"
    exit 1
fi

cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" -m pytest tests -v --no-header "$@"
