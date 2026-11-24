# Annotate_ag 技术架构方案

> 版本：0.1（2026-11）
> 目标：讲清楚系统由哪些部分组成、请求怎么流动、为什么这样设计。

---

## 1. 总览

```text
┌──────────────────────────────────────────────┐
│ 前端 React + TS + Vite (:5173 开发 / 静态部署) │
│  项目列表 / 工作台(Konva) / 复核 / 导出        │
│  Agent 对话面板                               │
└───────────────┬──────────────────────────────┘
                │ REST + WebSocket
┌───────────────▼──────────────────────────────┐
│ API (FastAPI, 无 torch) :8010                 │
│  项目/图片/标注/任务/复核/导出/质量            │
│  Agent: llm + tools + loop → DeepSeek         │
│  SQLite (WAL) + 缩略图/拼图/导出               │
└───────────────┬──────────────────────────────┘
                │ worker 主动 pull（/internal/claim）
┌───────────────▼──────────────────────────────┐
│ GPU Worker (conda drop) :9101                 │
│  SAM3 (fp16/bf16) · tiling · NMS · mask 合并   │
│  特征 LRU 缓存 · 显存预检 · 空闲卸载           │
└──────────────────────────────────────────────┘

可选：
┌──────────────────────────────────────────────┐
│ Vision Service :9102                          │
│  Qwen3-VL-Embedding-2B（常开）                │
│  Qwen3-VL-4B-Instruct（按需加载/空闲卸载）     │
└──────────────────────────────────────────────┘
```

---

## 2. 技术栈

| 层 | 选型 | 版本/说明 |
|---|---|---|
| 前端框架 | React + TypeScript | 18.3 / 5.5 |
| 构建 | Vite | 5.4 |
| 画布 | Konva + react-konva | 9 / 18 |
| 状态 | Zustand | editorStore（画布状态 + 撤销栈） |
| 列表 | @tanstack/react-virtual | 大图列表虚拟滚动 |
| 请求 | 原生 fetch 封装 | `frontend/src/api/client.ts` |
| 路由 | react-router-dom | 6 |
| API | FastAPI + Uvicorn | Python 3.11 |
| 校验 | Pydantic | TaskSpec 等 |
| 数据库 | SQLite（WAL） | `data/annotate.db` |
| 存储 | 本地文件 | 图片、缩略图、mask、导出 |
| 标注模型 | SAM3 | 本地权重，GPU |
| 视觉模型 | Qwen3-VL-Embedding-2B / Qwen3-VL-4B | 可选服务 |
| LLM | DeepSeek Chat | function calling |
| 长期记忆 | Mem0 + 本地 qdrant | 可降级为空实现 |
| 部署 | Caddy + SSH 反向隧道 | 云服务器做门卫，GPU 机器做执行 |

---

## 3. 组件职责

### 3.1 前端

| 模块 | 职责 |
|---|---|
| `ProjectsPage` | 项目卡片：打开、重命名、重新索引、删除 |
| `WorkspacePage` | 图片网格 + 画布 + 标注列表 + Agent 面板 |
| `ReviewPage` | 复核队列：接受/修正/忽略 |
| `ExportPage` | 选择格式、划分、导出 |
| `AnnotationCanvas` | Konva 画布：框、多边形、拖拽、缩放、SAM 提示 |
| `editorStore` | 当前图片的标注状态、选中项、撤销/重做 |
| `AgentPanel` | 对话、工具轨迹、确认卡片、任务进度 |

### 3.2 API（FastAPI）

| 模块 | 职责 |
|---|---|
| `api/projects.py` | 项目、类别、索引、文件夹统计、路径浏览 |
| `api/images.py` | 图片列表、原图、缩略图、拼图 |
| `api/annotations.py` | 标注读写、软删除、恢复 |
| `api/tasks.py` | 任务创建、进度、取消、重试、汇总、预览 |
| `api/internal.py` | worker 专用：claim/heartbeat/progress/result |
| `api/review.py` | 复核队列与处理结果 |
| `api/quality.py` | 重复/嵌套分析与清理预览 |
| `api/exports.py` | 导出预览与执行 |
| `api/agent.py` | Agent 会话、消息、确认、记忆管理、健康检查 |
| `api/ws.py` | 任务进度、Agent 事件 WebSocket |

### 3.3 服务层

| 模块 | 职责 |
|---|---|
| `services/tasks.py` | TaskSpec 解析、图片选择、拆 job、建任务 |
| `services/storage.py` | 路径沙箱、索引、缩略图、拼图、目录 |
| `services/repository.py` | 所有 SQL 读写、软删除、复核、会话 |
| `services/quality.py` | 重复/嵌套/贴边/极小/低置信分析 |
| `services/exporters/` | YOLO/COCO/VOC/LabelMe 导出与划分 |
| `services/memory.py` | Mem0 封装、NullMemory 降级、记忆格式化 |
| `services/vision.py` | 视觉服务 HTTP 客户端，失败返回 `available=false` |

### 3.4 GPU Worker

| 模块 | 职责 |
|---|---|
| `worker/device.py` | 按名称/UUID 选卡、显存预检、故障转移 |
| `worker/runtime.py` | 模型加载/卸载、OOM 保护、空闲卸载 |
| `worker/adapters/sam3_adapter.py` | SAM3 文本/点/框推理 |
| `worker/ops/annotate_batch.py` | 批量标注、tiling、NMS、mask 合并 |
| `worker/pull.py` | 主动拉任务、心跳、回传结果 |
| `worker/server.py` | 内部 HTTP：annotate/refine/load/unload/health |
| `worker/vision_server.py` | embedding 打分、VLM 描述/命名/查验 |

### 3.5 Agent

| 模块 | 职责 |
|---|---|
| `agent/llm.py` | DeepSeek provider、function calling、JSON 模式 |
| `agent/tools.py` | 20 个确定性工具（探测、视觉、任务、导出等） |
| `agent/loop.py` | 工具轮次、挂起/确认、取消、记忆召回/写入 |
| `agent/prompts/system.md` | 系统提示词：流程、视觉能力、成本约束 |

---

## 4. 三条主流程

### 4.1 手动标注

```text
浏览器画布 → PUT /api/images/{id}/annotations
  → API 校验并写 annotation + mask
  → 前端更新 editorStore / 撤销栈
```

SAM 交互：

```text
画布点/框 → POST /api/images/{id}/refine
  → API 调 worker /refine
  → worker SAM3 推理 → 返回 mask → 前端预览 → 采用后保存
```

### 4.2 批量自动标注（pull 模式）

```text
创建任务 POST /api/projects/{id}/tasks
  → API 写 task + 每个图片一个 job（queued）
  → worker 每 2 秒 POST /internal/claim
  → API 返回一个 job（带租约）
  → worker /annotate 推理 → POST /internal/result
  → API 写 annotation/mask + 更新 job/task 进度
  → 达到条件写 review_item
```

为什么 worker 主动拉：

- GPU 机器不需要公网入站；
- API 重启不影响正在跑的任务；
- 加卡只是多起一个 worker。

### 4.3 Agent 对话

```text
用户消息 → POST /api/agent/sessions/{id}/messages
  → loop 召回 Mem0 记忆 + 拼系统提示词
  → DeepSeek 选择工具
  → 顺序执行工具（folder_stats / probe_prompt / inspect_image / ...）
  → 若 create_task / delete_annotations / ask_human：
       写 pending，会话挂起 awaiting_confirm
  → 用户确认 POST /confirm
  → 真正建任务 / 删除 / 继续
  → 回复用户；后台写入 Mem0
```

---

## 5. 关键设计决策

| 决策 | 原因 | 代价 |
|---|---|---|
| API 与 worker 分离 | Web 层不装 torch；重启 Web 不影响标注；GPU 资源独立 | 多一个进程和内部接口 |
| worker 主动 pull | 无需公网入站、天然支持多 worker | 任务有轮询延迟 |
| SQLite + WAL | 零运维、单文件、事务够用 | 多写进程会锁；不适合大规模并发 |
| mask 存未压缩 RLE | 浏览器几十行 JS 可解码；API 不需要 pycocotools | 文件比压缩 RLE 大 |
| 自动标注逐图确定性执行 | LLM 只做规划和评述，不进热循环 | Agent 不能逐图精细决策 |
| 自研 Agent loop | 场景确定性强，框架只增加抽象和版本风险 | 需要自己处理取消/挂起/记忆 |
| 视觉方案 D（embedding 常开 + VLM 按需） | 兼顾成本和能力；VLM 显存占用大 | 需要独立视觉服务 |
| Mem0 + NullMemory 降级 | 跨会话记忆；不可用不影响主流程 | 额外 CPU/模型依赖 |
| 计划卡片必须人工确认 | 建任务代价高，提示词错会浪费 GPU 小时 | 多一步点击 |
| 复核优先于追求全自动 | 模型不可能全对，挑出可疑样本更有价值 | 需要人工处理队列 |

---

## 6. 数据模型

| 表 | 关键字段 | 说明 |
|---|---|---|
| `project` | id, name, root_dir, settings_json | 一个图片根目录 |
| `class_label` | id, project_id, name, name_en, color | 类别 |
| `image` | id, project_id, rel_path, abs_path, width/height, sha1, thumb_path, split, status | 图片索引 |
| `annotation` | id, image_id, class_id, bbox, polygon_json, mask_index, score, clip_score, source, version, deleted_at | 一条标注 |
| `task` | id, project_id, spec_json, state, total/done/failed, stats_json | 一次批量任务 |
| `job` | id, task_id, image_id, state, worker_id, lease_until, result_json | 单图作业 |
| `review_item` | id, image_id, task_id, reason, score, signals_json, state | 复核项 |
| `agent_session` | id, project_id, task_id, state, pending_json, spec_json | 对话会话 |
| `agent_message` | session_id, role, content, tool_calls_json, usage | 对话消息 |
| `feature_cache` | cache_key, features | SAM3 特征缓存 |
| `event` | 任务/Agent 事件 | WebSocket 推送 |

mask 文件按图片存：`data/projects/<project_id>/masks/<image_id>.json`。
删除项目只删数据库/缩略图/mask，不删原始图片。

---

## 7. API 分组

| 前缀 | 分组 |
|---|---|
| `/api/projects` | 项目、类别、索引、文件夹统计 |
| `/api/images` | 列表、原图、缩略图、拼图 |
| `/api/annotations`、`/api/images/{id}/annotations` | 标注读写/软删除 |
| `/api/tasks` | 任务创建、进度、取消、重试、汇总 |
| `/api/review` | 复核队列 |
| `/api/projects/{id}/annotations/analyze|dedupe` | 质量分析 |
| `/api/projects/{id}/export`、`/api/exports` | 导出 |
| `/api/agent` | Agent 会话、确认、记忆、健康 |
| `/internal/*` | worker 专用（claim/heartbeat/progress/result） |
| `/ws/*` | WebSocket |

---

## 8. 部署架构

```text
浏览器 → Caddy（HTTPS + Basic Auth + 静态 dist）
        → 127.0.0.1:18010
        → SSH 反向隧道
        → GPU 机器 API 127.0.0.1:8010
        → worker 9101 / vision 9102
```

- 云服务器 2C2G：只做门卫，不跑 Python/GPU；
- GPU 机器：API、worker、vision、SQLite、图片；
- `/internal/*` 只在私网可达；
- 部署细节见本地 `docs/ops/`（不纳入版本管理）。

---

## 9. 目录结构

```text
Annotate_ag/
├── backend/annotate_ag/
│   ├── api/            REST/WS 路由
│   ├── agent/          llm / tools / loop / prompts
│   ├── services/       任务、存储、仓储、质量、导出、记忆、视觉
│   └── utils/          RLE、多边形、图像 IO
├── worker/             SAM3 worker、视觉服务、设备/运行时
├── frontend/src/       React 页面、组件、画布、store
├── configs/            default.yaml / llm.yaml / models.yaml
├── scripts/            启动、冒烟、评测、部署辅助
├── tests/              单元测试
└── docs/
    ├── spec/           本目录（纳入 Git）
    └── ops/            部署/调研等本地文档（不纳入 Git）
```

---

## 10. 扩展点与限制

**扩展点**

- 新增模型：实现 `worker/adapters/base.py` 接口，在 runtime 注册；
- 新增导出格式：实现 `services/exporters/base.py`；
- 新增 Agent 工具：在 `tools.py` 添加 schema + 实现 + 注册；
- 新增视觉能力：在 `vision_server.py` 加端点 + `services/vision.py` 客户端；
- 3D：新增帧/点云/3D 框表，worker 加检测/跟踪，前端加点云查看器。

**当前限制**

- 单机 SQLite，不适合多 API 写进程；
- 没有应用层鉴权，公网必须由反向代理保护；
- 多类别 UI/计划卡片仍以单类为主；
- stuff/语义分割、3D 尚未实现；
- Agent 同步返回，不逐 token 流式。
