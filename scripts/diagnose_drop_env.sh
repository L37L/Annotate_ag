#!/usr/bin/env bash
# 检查 drop 环境是否满足作为 Annotate_ag GPU Worker 的要求。只读。
P=/home/ddc/miniconda3/envs/drop/bin/python

echo "=== Python / torch ==="
$P -V 2>&1
$P -c "
import torch
print('  torch      ', torch.__version__, '| cuda', torch.version.cuda,
      '| available', torch.cuda.is_available(), '| devices', torch.cuda.device_count())
" 2>&1 | tail -2

echo
echo "=== 关键依赖 ==="
for m in numpy PIL cv2 timm transformers pycocotools ftfy iopath einops decord psutil yaml requests orjson; do
  $P -c "import $m, sys; print(f'  {\"$m\":14s} OK  ', getattr($m,'__version__',''))" 2>/dev/null \
    || echo "  $m           缺失"
done

echo
echo "=== pycocotools 能否真正调用（ABI 检查）==="
$P -c "
import numpy as np
from pycocotools import mask as mu
m = np.zeros((8,8), dtype=np.uint8, order='F'); m[2:5,2:5] = 1
r = mu.encode(m)
print('  encode OK ->', r['counts'][:20])
print('  area =', mu.area(r))
" 2>&1 | tail -4

echo
echo "=== sam3 包是否已安装 / 是否可编辑安装指向别处 ==="
$P -c "import sam3, os; print('  sam3 ->', os.path.dirname(sam3.__file__))" 2>&1 | tail -2
ls /home/ddc/miniconda3/envs/drop/lib/python3*/site-packages/ 2>/dev/null \
  | grep -iE '^sam3|^__editable__.*sam3' | sed 's/^/  /'

echo
echo "=== 用仓库源码导入 sam3（模拟 worker 的做法）==="
$P -c "
import sys
sys.path.insert(0, '/media/ddc/新加卷/hys/ljf/sam3-main')
import sam3
print('  sam3 从', sam3.__file__)
from sam3 import build_sam3_image_model
print('  build_sam3_image_model 导入成功')
" 2>&1 | tail -5
