#!/usr/bin/env bash
# 创建 API 服务专用环境（**不含 torch**）。
#
# 为什么要独立环境：API 进程只做「编排 + 存储 + 导出 + 调 LLM」，不需要 GPU。
# 与 worker 分离后，Web 层重启不会影响正在跑的标注任务，也不会因为 torch
# 的版本问题被牵连（本机共享的 sam3 环境就是因为 numpy/pycocotools 的 ABI
# 不匹配而 import 失败）。
set -euo pipefail

ENV_NAME="${ENV_NAME:-annotate_ag}"
CONDA=/home/ddc/miniconda3/bin/conda

# 走国内镜像加速（本机直连 pypi.org 的 connect 就要 ~8 秒）
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

echo "==> 创建 conda 环境 $ENV_NAME (python 3.11)"
if $CONDA env list | grep -qE "^${ENV_NAME}\s"; then
    echo "    已存在，跳过创建"
else
    $CONDA create -y -n "$ENV_NAME" python=3.11
fi

PY="$($CONDA run -n "$ENV_NAME" which python)"

echo "==> 安装依赖（索引: $PIP_INDEX）"
$PY -m pip install -U pip -i "$PIP_INDEX"
$PY -m pip install -i "$PIP_INDEX" \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.27" \
    "pydantic>=2.6" \
    "pydantic-settings>=2.2" \
    "PyYAML>=6.0" \
    "Pillow>=10.0" \
    "numpy>=1.26" \
    "opencv-python-headless>=4.8" \
    "openai>=1.30" \
    "httpx>=0.27" \
    "python-multipart>=0.0.9" \
    "pytest>=8.0" \
    "pytest-asyncio>=0.23" \
    "pycocotools>=2.0.7"

echo
echo "==> 完成。解释器：$PY"
$PY -c "import fastapi, uvicorn, cv2, numpy, openai, PIL; print('依赖导入正常')"
