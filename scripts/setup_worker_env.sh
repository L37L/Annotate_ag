#!/usr/bin/env bash
# 给 drop 环境补上 worker 需要的少量依赖。
#
# drop 环境已经具备：torch 2.7.1+cu118、timm、transformers、pycocotools、
# ftfy、iopath、einops、decord、opencv、Pillow、numpy —— SAM3 推理所需的都有。
# 这里只补 HTTP 服务框架（用于 worker 的内部接口）。
#
# 注意：**不动 numpy / torch / pycocotools**。
# 另外 `pkg_resources` 不需要安装——代码里已内置最小替身（见
# worker/adapters/sam3_adapter.py 的 _ensure_pkg_resources）。
set -euo pipefail

ENV_NAME="${ENV_NAME:-drop}"
CONDA=/home/ddc/miniconda3/bin/conda
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

PY="$($CONDA run -n "$ENV_NAME" which python)"
echo "==> 目标解释器：$PY"

echo "==> 检查已有依赖"
$PY - <<'EOF' || true
import importlib.util as u
for m in ("fastapi", "uvicorn", "pydantic", "yaml", "PIL", "numpy", "cv2", "torch"):
    print(f"  {m:12s}", "已装" if u.find_spec(m) else "缺失")
EOF

echo
echo "==> 安装 worker 侧依赖（fastapi / uvicorn）"
$PY -m pip install -i "$PIP_INDEX" "fastapi>=0.110" "uvicorn[standard]>=0.27"

echo
echo "==> 复核"
$PY -c "import fastapi, uvicorn; print('  fastapi', fastapi.__version__, '| uvicorn', uvicorn.__version__)"
$PY -c "import torch; print('  torch', torch.__version__, '| cuda available', torch.cuda.is_available())"
echo
echo "完成。"
