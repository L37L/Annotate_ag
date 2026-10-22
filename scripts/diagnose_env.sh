#!/usr/bin/env bash
# 诊断 sam3 环境与 GPU 映射。只读，不修改任何东西。
P=/home/ddc/miniconda3/envs/sam3/bin/python

echo "=== numpy / pycocotools / torch 版本 ==="
$P -c "import numpy; print('  numpy        ', numpy.__version__)" 2>&1 | tail -1
$P -m pip show pycocotools 2>/dev/null | grep -E '^(Name|Version)' | sed 's/^/  /'
$P -c "import torch; print('  torch        ', torch.__version__)" 2>&1 | tail -1

echo
echo "=== pycocotools 单独导入测试 ==="
$P -c "import pycocotools.mask as m; print('  OK')" 2>&1 | tail -3

echo
echo "=== torch 看到的设备顺序（关键：是否与 nvidia-smi 一致）==="
$P -c "
import os, torch
print('  CUDA_DEVICE_ORDER   =', os.environ.get('CUDA_DEVICE_ORDER'))
print('  CUDA_VISIBLE_DEVICES=', os.environ.get('CUDA_VISIBLE_DEVICES'))
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    cap = torch.cuda.get_device_capability(i)
    print(f'  torch cuda:{i} -> {torch.cuda.get_device_name(i)}  sm_{cap[0]}{cap[1]}  free={free/1e9:.1f}GB / {total/1e9:.1f}GB')
" 2>&1 | tail -8

echo
echo "=== nvidia-smi 顺序（对照）==="
nvidia-smi --query-gpu=index,name,memory.free,memory.total,pci.bus_id --format=csv,noheader | sed 's/^/  /'
