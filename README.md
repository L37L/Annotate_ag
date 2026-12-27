# Annotate_ag

**视觉标注 Agent**：用自然语言驱动 SAM3 完成目标检测 / 实例分割标注，内置抽样探测、人工确认、复核队列、标签导入对比与多格式数据集导出。

> 核心约束：**规划模型看不到图**。探测时把统计数字给模型、把拼图给人，由用户在确认卡片上最终确认。

## 主要功能

- **图片 / 视频项目**：图片支持框、多边形、点/框 SAM 提示；视频一视频一项目，支持 SAM3 跟踪与轨道复核
- **Agent 对话**：自然语言描述需求 → 抽样试跑 → 确认卡片 → 建任务 → 复核 → 导出
- **人机协同**：低置信 / 零检出 / 极小目标进入复核队列；确认卡片可修改、拒绝、幂等防重
- **视觉辅助（可选）**：Qwen3-VL-Embedding 打分 + Qwen3-VL 按需查验，只写复核证据，不自动删改标注
- **导出**：图片支持 YOLO / COCO / VOC / LabelMe；视频支持 COCO-Video JSON、帧图像数据集、叠加预览 MP4
- **模型记忆**：项目级模型绑定、微调闸门评估、自动路由 / 回滚

## 系统架构

```text
前端 React + TS + Vite  :5173
  │ REST / WebSocket / SSE
  ▼
API（FastAPI，无 torch） :8010
  项目 / 标注 / 任务队列 / 复核 / 导出 / Agent 编排
  │ worker 主动拉取任务
  ▼
GPU Worker（SAM3） :9101
  常驻模型 · 特征缓存 · 空闲卸载 · 多卡故障转移
  可选 Vision 服务（embedding + VLM） :9102
```

## 环境要求

- **操作系统**：Linux 与 Windows（PowerShell）都可以运行完整流程（API + GPU Worker + 前端；Vision 可选）。Worker 本身是纯 Python 服务（PyTorch/CUDA + SAM3），不依赖 Linux；仓库里的 `doctor.sh` / `start_*.sh` / `run_tests.sh` 只是 Linux 的 bash 封装，Windows 按「快速开始 → Windows」分终端启动即可。WSL2 也可直接按 Linux 流程使用。
- **NVIDIA GPU / CUDA**（GPU Worker 运行 SAM3；Windows 上需安装 CUDA 版 PyTorch 与对应 NVIDIA 驱动；视频跟踪显存要求更高）
- **Python ≥ 3.10**（API 与 Worker 建议使用两个环境）
- **Node.js ≥ 18**（前端）
- **SAM3**：本地代码仓库 + 权重 `sam3.pt`（及仓库中的 BPE 词表）
- **LLM（可选）**：DeepSeek API Key，或任意 OpenAI 兼容本地服务（vLLM / SGLang / Ollama / LM Studio）
- **Vision 模型（可选）**：Qwen3-VL-Embedding / Qwen3-VL-Instruct
- **ffmpeg / ffprobe（可选）**：视频项目需要，需确保 `ffmpeg` / `ffprobe` 在 `PATH` 中可调用
- **Mem0（可选）**：长期记忆，未安装会自动降级

## 快速开始

### Linux（含 WSL2）

#### 1. 安装依赖

```bash
git clone <your-repo-url> Annotate_ag
cd Annotate_ag
```

**API 环境**（不需要 torch）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# 可选长期记忆：pip install -e ".[memory]"
# 也可复用 Worker 环境的 torch 单独建 .venv-mem0：./scripts/install_mem0_env.sh
```

**前端**：

```bash
cd frontend && npm install && cd ..
```

**Worker 环境**：使用一个已装好 PyTorch / CUDA 与 SAM3 依赖的 Python 环境，在其中补装项目依赖：

```bash
conda activate <your-worker-env>
pip install -e .
```

记下这个环境的 Python 路径（如 `.venv-worker/bin/python` 或 conda 环境的 `.../bin/python`），下一步会自动探测或由你手动指定。

#### 2. 运行配置助手

运行 `scripts/quickstart.py`，它会检测 Python 环境并生成：

- 最小 `.env`（LLM 配置、`API_PY` / `WORKER_PY` / `VISION_PY`）
- `configs/local.yaml`（本机路径覆盖：数据目录、允许访问的根目录、SAM3 路径、缓存目录；不会改动仓库里的 `configs/default.yaml`）

```bash
# 使用 DeepSeek（默认）
python3 scripts/quickstart.py --api-key sk-xxxx

# 或使用本地 OpenAI 兼容模型
python3 scripts/quickstart.py \
  --provider local \
  --local-url http://127.0.0.1:8000/v1 \
  --local-model Qwen3.5-4B

# Worker / SAM3 / 数据目录不在默认位置时显式指定
python3 scripts/quickstart.py --api-key sk-xxxx \
  --api-python /opt/envs/annotate_ag/bin/python \
  --worker-python /opt/envs/sam3/bin/python \
  --vision-python /opt/envs/sam3/bin/python \
  --data-dir /data/annotate_ag/data \
  --allowed-root /data/datasets/ships \
  --allowed-root /mnt/nas/raw_images \
  --sam3-repo /opt/models/sam3-main \
  --sam3-checkpoint /opt/models/sam3-main/sam3.pt \
  --sam3-bpe /opt/models/sam3-main/assets/bpe_simple_vocab_16e6.txt.gz

python3 scripts/quickstart.py --dry-run   # 只预览不写文件
python3 scripts/quickstart.py --help      # 查看全部参数
```

生成的 `.env` 通常只需要几行：

```dotenv
DEEPSEEK_API_KEY=sk-...
API_PY=/path/to/.venv/bin/python
WORKER_PY=/path/to/worker-env/bin/python
VISION_PY=/path/to/worker-env/bin/python
VISION_ENABLED=false
```

#### 3. 启动与检查

```bash
./scripts/doctor.sh        # 检查环境、路径、GPU、依赖、LLM 配置
./scripts/start_all.sh     # 启动 API + Worker + 训练 runner + 前端（Vision 按 VISION_ENABLED）
```

打开 **http://localhost:5173**。

```bash
./scripts/start_all.sh status    # 查看状态
./scripts/start_all.sh stop      # 停止
./scripts/start_all.sh restart   # 重启

# 也可以分开启动
./scripts/start_worker.sh --device auto --port 9101
./scripts/start_api.sh
./scripts/start_vision.sh        # 仅 VISION_ENABLED=true 时需要
cd frontend && npm run dev
```

### Windows（PowerShell）

Windows 原生可以运行 API、GPU Worker 和前端；下面按 PowerShell 完整走一遍。WSL2 则直接按上面 Linux 流程执行（路径用 `/mnt/d/...`）。

#### 1. 安装依赖

```powershell
git clone <your-repo-url> D:\Projects\Annotate_ag
cd D:\Projects\Annotate_ag

# API 环境（不需要 torch）
py -3 -m venv .venv          # 没有 py 启动器时改用 python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 前端
cd frontend
npm install
cd ..

# Worker 环境：在已装好 PyTorch CUDA 与 SAM3 依赖的 conda/venv 中补装项目依赖
conda activate <your-worker-env>
pip install -e .
(Get-Command python).Source   # 记下 python.exe 路径，如 D:\miniconda3\envs\sam3\python.exe
```

- Worker 环境可用 conda 或 venv，Python 可执行文件位于 `...\Scripts\python.exe`；下面命令以 `D:\miniconda3\envs\sam3\python.exe` 为例，按实际路径替换。
- 如果 PowerShell 提示禁止运行脚本（执行策略限制），可以跳过激活步骤，后面直接用 `.\.venv\Scripts\python.exe` 调用 Python。
- 视频项目需要先安装 `ffmpeg` / `ffprobe` 并加入 `PATH`（命令行执行 `ffmpeg -version` 能查到即可）。

#### 2. 运行配置助手

`quickstart.py` 可在 Windows 直接运行，但它的自动探测只认识 Linux 风格的 `venv/bin/python`，请用 `--api-python` / `--worker-python` / `--vision-python` 显式指定解释器；路径用单引号包住（避免反斜杠转义和 `$` 展开）。Windows 下不要加 `--check`（它会调用 bash 版 `doctor.sh`）。

```powershell
.\.venv\Scripts\python.exe scripts\quickstart.py `
  --api-key sk-xxxx `
  --api-python '.\.venv\Scripts\python.exe' `
  --worker-python 'D:\miniconda3\envs\sam3\python.exe' `
  --vision-python 'D:\miniconda3\envs\sam3\python.exe' `
  --data-dir 'D:\Annotate_ag_data\data' `
  --allowed-root 'D:\datasets\ships' `
  --allowed-root '\\fileserver\share\images' `
  --sam3-repo 'D:\models\sam3-main' `
  --sam3-checkpoint 'D:\models\sam3-main\sam3.pt' `
  --sam3-bpe 'D:\models\sam3-main\assets\bpe_simple_vocab_16e6.txt.gz'
```

使用本地 OpenAI 兼容模型时，在命令中加 `--provider local --local-url http://127.0.0.1:8000/v1 --local-model Qwen3.5-4B`；在命令末尾追加 `--dry-run` 可只预览不写文件，`--help` 查看全部参数。生成的 `.env` 中解释器路径形如：

```dotenv
DEEPSEEK_API_KEY=sk-...
API_PY='D:\Projects\Annotate_ag\.venv\Scripts\python.exe'
WORKER_PY='D:\miniconda3\envs\sam3\python.exe'
VISION_PY='D:\miniconda3\envs\sam3\python.exe'
VISION_ENABLED=false
```

#### 3. 启动与检查

`.sh` 脚本不能直接在 PowerShell / CMD 中运行；Windows 下打开多个 PowerShell 窗口，分别启动各服务（窗口之间环境变量不共享）：

**终端 1 — API：**

```powershell
cd D:\Projects\Annotate_ag
$env:PYTHONPATH = "$PWD\backend"
.\.venv\Scripts\python.exe -m uvicorn annotate_ag.main:app --host 127.0.0.1 --port 8010
```

**终端 2 — GPU Worker：**

```powershell
cd D:\Projects\Annotate_ag
& 'D:\miniconda3\envs\sam3\python.exe' -m worker.server --device auto --port 9101
```

> PowerShell 中调用带引号的绝对路径程序要用 `&`（调用运算符）。`worker.server` 会自己加载 `.env`、`configs/local.yaml` 并设置 CUDA / HF 环境变量；`--device auto` 按空闲显存选卡，也可换成显卡名称子串（如 `A6000`）或 UUID。

**终端 3 — 前端：**

```powershell
cd D:\Projects\Annotate_ag\frontend
npm run dev
```

打开 **http://localhost:5173**。另开一个 PowerShell 窗口检查健康状态：

```powershell
curl.exe -s http://127.0.0.1:8010/health   # API
curl.exe -s http://127.0.0.1:9101/health   # GPU Worker
```

**可选服务（按需新开终端）：**

```powershell
# Vision 服务（仅 VISION_ENABLED=true 时需要）
cd D:\Projects\Annotate_ag
& 'D:\miniconda3\envs\sam3\python.exe' worker\vision_server.py --host 127.0.0.1 --port 9102

# Training runner（模型微调队列）
cd D:\Projects\Annotate_ag
& 'D:\miniconda3\envs\sam3\python.exe' scripts\model_training_runner.py --poll 5
```

停止服务：在对应窗口按 `Ctrl+C` 或直接关闭窗口。导出时若选择「软链接」提示无权限（Windows 未开启开发者模式），改用「复制」即可。

### 服务地址与端口（通用）

| 服务 | 默认地址 |
|---|---|
| 前端工作台 | http://localhost:5173 |
| API（`/health`、`/docs`） | http://127.0.0.1:8010 |
| GPU Worker | http://127.0.0.1:9101 |
| Vision（可选） | http://127.0.0.1:9102 |

- 端口可用 `API_PORT` / `WORKER_PORT` / `VISION_PORT` / `WEB_PORT` 覆盖（Linux 启动脚本读取环境变量；Windows 在 API / Worker / Vision 启动命令里改 `--port`，前端先 `$env:WEB_PORT=5174; npm run dev`）；修改端口时同步修改 `configs/default.yaml` 的 `app.port`、`worker.api_base`、`worker.internal_base` 与 `configs/llm.yaml` 的 `vision.service.base_url`。
- 远程访问请使用 SSH 隧道：`ssh -L 5173:127.0.0.1:5173 user@server`；需要直接访问 API 时再加 `-L 8010:127.0.0.1:8010`（Linux 终端与 Windows PowerShell 同理）。
- ⚠️ API / Worker 默认只监听 `127.0.0.1` 且无应用层鉴权，不要直接暴露到公网。

## 使用说明

1. **创建项目**：首页新建图片或视频项目，在文件夹选择器中选取 `allowed_roots` 白名单内的**服务器目录**（Linux 例 `/data/datasets/ships`，Windows 原生例 `D:\datasets\ships`）。这里选的是运行 API / Worker 那台机器上的目录，不是打开网页的电脑本地盘；只索引，不复制原图。修改 `allowed_roots` 后需重启 API 生效。
2. **手动标注**：选择图片进入编辑页，支持 `V` 选择、`B` 画框、`G` 画多边形、`S` SAM 点提示、`Shift+B` SAM 框提示、`Ctrl/Cmd+S` 保存、`F` 适应窗口、`Ctrl/Cmd+滚轮` 缩放。
3. **Agent 对话**：在右侧面板直接说需求，例如“把项目里的船只标出来”“先试标前 50 张”“导出成 YOLO”。
   - 有副作用的动作先以确认卡片呈现，确认后才执行；支持自动模式，但导出仍需人工确认。
   - 回复通过 SSE 流式推送，可中途停止。
   - 没有配置 LLM 时 Agent 不可用，不影响手动标注。
4. **复核与导入对比**：低置信 / 零检出 / 极小目标进入复核队列；支持导入 COCO / YOLO 标签并与现有标注对比。导入时填写的也是服务器路径，例如 Linux `/data/datasets/ships/annotations/instances_train.json`、Windows 原生 `D:\datasets\ships\annotations\instances_train.json`；YOLO 类别文件可填 `...\classes.txt` 或 `...\data.yaml`。可直接粘贴到输入框，或点「浏览」在目录树中选择（输入框里不要带引号）。
5. **导出**：图片支持 YOLO / COCO / VOC / LabelMe；视频支持 COCO-Video JSON、帧图像数据集、叠加预览 MP4。确认卡片预览不写盘，确认后才导出。「输出目录名」只填 `data/exports` 下的目录名（如 `ship_yolo_v1`），实际输出到 `<data_root>/exports/ship_yolo_v1`，不是绝对路径。

## 配置说明

| 文件 | 用途 | 是否进 Git |
|---|---|---|
| `.env` | 密钥、LLM 选择、解释器路径、GPU 等环境变量 | 否 |
| `configs/llm.yaml` | LLM Provider 与 Vision 模型配置 | 是 |
| `configs/local.yaml` | 本机路径覆盖（`quickstart` 生成） | 否 |
| `configs/default.yaml` | 完整默认配置（端口、路径、worker、Agent 预算、记忆等） | 是 |

**配置约定**

- 首次配置默认关闭可选的视觉服务（`VISION_ENABLED=false`），配置好视觉模型后再改为 `true`。
- `allowed_roots` 默认是项目上级目录（若 `default.yaml` 里的白名单目录存在则沿用）；只允许特定数据目录时使用 `--allowed-root`（可重复传入）。
- 也可以手工配置：Linux 用 `cp .env.example .env`，Windows 用 `Copy-Item .env.example .env` 复制模板后编辑；路径写在 `configs/local.yaml`（优先级最高，已被 `.gitignore` 忽略）或 `configs/default.yaml`。
- 优先级：shell 已导出的环境变量 > `.env` > YAML 配置；`configs/local.yaml` 会覆盖其他 YAML。
- 修改 `paths.allowed_roots` 等配置后需重启 API 生效。

### 路径填写规则与示例

**通用规则**

- 配置、界面选择器和 API 里的路径都是 **API / Worker 所在机器上的路径**，不是浏览器客户端的路径；所选目录还必须位于 `allowed_roots` 白名单内。
- `project_root` 指向仓库根目录（`quickstart.py` 会自动填入脚本所在仓库）；`data_root` 建议指向容量足够的数据盘；`allowed_roots` 至少保留一个真实存在的目录。
- 网页输入框 / API 字段里只填路径本身，不要带引号。

#### Linux 配置

Linux 写 POSIX 绝对路径（如 `/data/datasets/ships`），`~` 会展开为当前用户主目录；命令行路径含空格时用引号包住。

`configs/local.yaml` 示例：

```yaml
paths:
  project_root: /opt/Annotate_ag
  data_root: /data/annotate_ag/data
  allowed_roots:
    - /data/datasets/ships
    - /mnt/nas/raw_images
  sam3_repo: /opt/models/sam3-main
  sam3_checkpoint: /opt/models/sam3-main/sam3.pt
  sam3_bpe: /opt/models/sam3-main/assets/bpe_simple_vocab_16e6.txt.gz
  hf_home: /data/annotate_ag/data/.cache/hf
  torch_home: /data/annotate_ag/data/.cache/torch
model_memory:
  registry_root: /data/annotate_ag/data/models
  training:
    work_root: /data/annotate_ag/data/experiments/model_training
```

`.env` 中的解释器路径：

```dotenv
API_PY=/opt/envs/annotate_ag/bin/python
WORKER_PY=/opt/envs/sam3/bin/python
VISION_PY=/opt/envs/sam3/bin/python
```

WSL2：Windows 的 `D:\datasets` 在 WSL2 内对应 `/mnt/d/datasets`；在 WSL2 里运行的服务始终填 Linux 路径（如 `/mnt/d/datasets/ships`、`/mnt/d/models/sam3-main/sam3.pt`），不要填 `D:\...`。WSL2 中按上面的 Linux 流程执行即可。

#### Windows 配置

Windows 写盘符绝对路径（`D:\datasets\ships`）或 UNC 路径（`\\fileserver\share\images`）；多个数据盘/目录都加入 `allowed_roots`。

- **PowerShell / CMD 命令行**用单引号包路径，避免 `$` 展开和反斜杠转义：`--allowed-root 'D:\datasets\ships'`；调用带引号的绝对路径程序用 `&`，例如 `& 'D:\miniconda3\envs\sam3\python.exe' -m worker.server --device auto --port 9101`。
- **YAML** 用正斜杠 `D:/datasets/ships` 或单引号 `'D:\datasets\ships'`；不要写成双引号 `"D:\datasets\ships"`（YAML 会把 `\d`、`\n`、`\t` 当转义而报错或改写路径）。非要双引号时写成 `"D:\\datasets\\ships"`。
- **`.env`** 用单引号包 Windows 路径（路径含空格时必须加引号），如 `API_PY='D:\Projects\Annotate_ag\.venv\Scripts\python.exe'`；避免用双引号包反斜杠路径（项目解析 `.env` 时会把 `\n`、`\t` 当转义）。

`configs/local.yaml` 示例：

```yaml
paths:
  project_root: 'D:\Projects\Annotate_ag'
  data_root: 'D:\Annotate_ag_data\data'
  allowed_roots:
    - 'D:\datasets\ships'
    - '\\fileserver\share\images'
  sam3_repo: 'D:\models\sam3-main'
  sam3_checkpoint: 'D:\models\sam3-main\sam3.pt'
  sam3_bpe: 'D:\models\sam3-main\assets\bpe_simple_vocab_16e6.txt.gz'
  hf_home: 'D:\Annotate_ag_data\data\.cache\hf'
  torch_home: 'D:\Annotate_ag_data\data\.cache\torch'
model_memory:
  registry_root: 'D:\Annotate_ag_data\data\models'
  training:
    work_root: 'D:\Annotate_ag_data\data\experiments\model_training'
```

`.env` 中的解释器路径：

```dotenv
API_PY='D:\Projects\Annotate_ag\.venv\Scripts\python.exe'
WORKER_PY='D:\miniconda3\envs\sam3\python.exe'
VISION_PY='D:\miniconda3\envs\sam3\python.exe'
```

（上面用单引号保留反斜杠；YAML 也可全部改用正斜杠，如 `D:/datasets/ships`。）

### 更换 Agent 使用的 LLM

所有 LLM 都通过 **OpenAI 兼容接口**调用。改完配置后**重启 API** 生效。

#### DeepSeek（默认）

```dotenv
DEEPSEEK_API_KEY=sk-...
# 可选：
# DEEPSEEK_MODEL=deepseek-chat
# DEEPSEEK_BASE_URL=https://api.deepseek.com
```

> Agent 规划需要 **Function Calling**；`deepseek-chat` 可用，`deepseek-reasoner` 不适合用于规划与工具调用。

#### 本地模型（vLLM / SGLang / Ollama / LM Studio 等）

以 vLLM 启动 Qwen3.5-4B 为例（Linux / WSL2；Windows 原生可用 Ollama / LM Studio 等 OpenAI 兼容服务）：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  vllm serve /path/to/Qwen3.5-4B \
  --served-model-name Qwen3.5-4B \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 65536 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml
```

在 `.env` 中配置（或直接运行 `quickstart.py --provider local --local-url ... --local-model ...`）：

```dotenv
LLM_PROVIDER=local_llm
LOCAL_LLM_BASE_URL=http://127.0.0.1:8000/v1
LOCAL_LLM_MODEL=Qwen3.5-4B
```

不同模型按需调整这些变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LOCAL_LLM_BASE_URL` | `http://127.0.0.1:8000/v1` | 服务地址；Ollama 通常是 `http://127.0.0.1:11434/v1`，LM Studio 通常是 `http://127.0.0.1:1234/v1` |
| `LOCAL_LLM_MODEL` | `Qwen3.5-4B` | 模型名（vLLM 的 `--served-model-name` / Ollama 的模型名） |
| `LOCAL_LLM_CONTEXT_WINDOW` | `65536` | 上下文窗口 token，需与模型实际窗口一致 |
| `LOCAL_LLM_MAX_TOKENS` | `4096` | 单次回复最大 token |
| `LOCAL_LLM_JSON_MODE` | `true` | 服务不支持 `response_format` 时设为 `false` |
| `LOCAL_LLM_ENABLE_THINKING` | `false` | Qwen3.5 默认关闭思考；其他模型不需要可忽略 |
| `LOCAL_LLM_EXTRA_BODY` | 无 | 额外请求字段（JSON），会与 `llm.yaml` 的 `extra_body` 合并，如 `{"chat_template_kwargs":{"enable_thinking":true}}` |
| `LOCAL_LLM_API_KEY` / `LOCAL_LLM_AUTH_REQUIRED` | `EMPTY` / `false` | 本地服务需要鉴权时设置 |
| `LOCAL_LLM_TEMPERATURE` / `LOCAL_LLM_TIMEOUT` / `LOCAL_LLM_MAX_RETRIES` | `0.2` / `300` / `1` | 采样温度、超时、客户端重试 |

常见本地服务的最小配置：

```dotenv
# Ollama（选择支持工具调用的模型）
LLM_PROVIDER=local_llm
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1
LOCAL_LLM_MODEL=qwen2.5:7b

# LM Studio
LLM_PROVIDER=local_llm
LOCAL_LLM_BASE_URL=http://127.0.0.1:1234/v1
LOCAL_LLM_MODEL=<loaded-model-name>
```

> 换本地模型时重点确认：服务支持 OpenAI tools（function calling）、启动参数里的工具解析器与模型匹配、`LOCAL_LLM_CONTEXT_WINDOW` 与实际窗口一致。

#### 其他 OpenAI 兼容服务

在 `configs/llm.yaml` 的 `llm.providers` 下新增一项，再设置 `LLM_PROVIDER=<name>`：

```yaml
llm:
  default: "${LLM_PROVIDER:-deepseek}"
  providers:
    my_provider:
      type: openai_compat
      base_url: "http://127.0.0.1:8000/v1"
      api_key: "${MY_PROVIDER_API_KEY:-EMPTY}"
      auth_required: false
      model: "my-model"
      max_tokens: 4096
      temperature: 0.2
      context_window_tokens: 65536
      supports_json_mode: true
      extra_body: {}          # 也可用 <NAME>_EXTRA_BODY 环境变量传 JSON
```

```dotenv
LLM_PROVIDER=my_provider
```

#### 验证

```bash
# 验证连通性、function calling、JSON 模式
python scripts/smoke_llm.py
# 或直接测试一个临时本地服务
python scripts/smoke_llm.py --base-url http://127.0.0.1:8000/v1 --model Qwen3.5-4B

# 重启 API 后查看当前 provider / model / 可达性
curl -s http://127.0.0.1:8010/api/agent/health
```

长期记忆（Mem0）与滚动摘要默认跟随当前 LLM；也可用 `MEMORY_LLM_BASE_URL` / `MEMORY_LLM_MODEL` / `MEMORY_LLM_API_KEY` 单独指定记忆用的模型。

### 更换 Vision 模型（可选）

配置在 `configs/llm.yaml` 的 `vision:` 段，可用 `.env` 覆盖：

```dotenv
VISION_ENABLED=true
VISION_EMBED_MODEL=/path/to/Qwen3-VL-Embedding-2B
VISION_VLM_MODEL=/path/to/Qwen3-VL-4B-Instruct
VISION_EMBED_DEVICE=auto
VISION_VLM_DEVICE=auto
VISION_VLM_MAX_PIXELS=2097152
# 本地 SSD 权重副本优先（可选）：
# VISION_EMBED_LOCAL_MODEL=/local/ssd/Qwen3-VL-Embedding-2B
# VISION_VLM_LOCAL_MODEL=/local/ssd/Qwen3-VL-4B-Instruct
```

模型目录的路径写法见上文「路径填写规则与示例」。修改后重启 Vision 服务，用 `python scripts/smoke_vision.py` 验证。视觉服务不可用时，Agent 仍可走 probe + 人工确认，只是没有视觉辅助证据。

### 更换 SAM3 权重与 GPU

- **路径**：`configs/local.yaml`（或 `configs/default.yaml`）的 `paths:` 下设置 `sam3_repo`、`sam3_checkpoint`、`sam3_bpe`，或运行 `quickstart.py --sam3-repo ... --sam3-checkpoint ...`；路径写法见上文「路径填写规则与示例」。
- **选卡**：`.env` 设置 `WORKER_DEVICE=auto`（按空闲显存自动选择）、显卡名称子串（如 `A6000`、`2080`）或 UUID；不要使用数字索引（`nvidia-smi` 与 CUDA 编号可能不一致）。
- **Worker 参数**：`configs/default.yaml` 的 `worker.dtype`、`worker.batch_size`、`worker.idle_unload_seconds`、`worker.video.*` 等。
- **其他配置**：Agent 预算与上下文压缩在 `agent:` 段；长期记忆在 `memory:` 段；模型记忆/微调在 `model_memory:` 段。

## 验证与测试

| 命令 | 内容 | 需要 GPU |
|---|---|---|
| `./scripts/doctor.sh` | 环境、路径、GPU、依赖、数据库、LLM 自检 | 否 |
| `./scripts/run_tests.sh` | 全量离线单测 | 否 |
| `python scripts/smoke_agent.py` | Agent 编排循环（假 provider） | 否 |
| `python scripts/smoke_llm.py` | 当前 LLM provider 的连通性 / function calling / JSON | 否 |
| `python scripts/smoke_tools.py` | Agent 工具层 | 部分 |
| `python scripts/smoke_vision.py` | 视觉服务 | 是 |
| `./scripts/smoke_sam3.sh <图片> [提示词]` | SAM3 真实推理 | 是 |
| `python scripts/smoke_memory.py` | Mem0 长期记忆 | 否 |
| `./scripts/e2e_test.py` | 端到端：索引 → 标注 → 复核 → 导出 | 是 |

> 上表的 `.sh` 命令是 Linux 的 bash 封装。Windows 下直接调用 Python / npm 即可，例如 API 环境 `.\.venv\Scripts\python.exe -m pytest tests`、`.\.venv\Scripts\python.exe scripts\smoke_llm.py`，Worker 环境 `& 'D:\miniconda3\envs\sam3\python.exe' -m worker.smoke --image 'D:\datasets\ships\a.jpg' --prompt ship --out 'D:\temp\sam3_smoke'`；需要 bash 脚本时在 WSL2 中运行。

## 目录结构

```text
Annotate_ag/
├── .env.example         最小环境变量模板
├── configs/             default.yaml（主配置）、llm.yaml（模型）、local.yaml（本机覆盖，不入库）
├── backend/annotate_ag/ api / agent / services / utils / config.py / main.py
├── worker/              GPU worker（server.py、vision_server.py、adapters、ops、pull）
├── frontend/            React + TypeScript + Vite 前端
├── scripts/             quickstart.py、smoke_*.py、e2e_test.py、Linux 启停/自检 .sh 脚本
├── tests/               离线单元测试
├── docs/spec/           需求、架构、功能与测试、基准文档
└── data/                运行时数据（不进 Git）
```

## 安全与限制

- **无应用层鉴权**：仅监听 `127.0.0.1`，远程访问请走 SSH 隧道。
- **路径沙箱**：只允许索引 / 标注 `allowed_roots` 下的目录。
- **Agent 边界**：有副作用的动作需确认卡片；自动模式仍不自动执行导出。
- **模型权重**：SAM3 / Qwen3-VL 等权重不随仓库分发，请自行准备并配置路径。
- **功能范围**：实例式标注（无语义分割专用模式）；视频为一视频一项目，不支持逐帧手绘 mask / 轨道精修合并。

## 文档

- [需求文档](docs/spec/requirements.md)
- [技术架构](docs/spec/architecture.md)
- [功能与测试](docs/spec/features_and_testing.md)
- [基准与回归评测](docs/spec/benchmarks.md)

---

**License**：仓库未包含开源许可证文件；如需公开分发，请先补充 LICENSE。
