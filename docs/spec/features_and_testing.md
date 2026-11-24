# Annotate_ag 功能与测试文档

> 版本：0.1（2026-11-24）
> 本文同时回答两个问题：**现在有什么功能**、**怎么验证它没坏**。

---

## 1. 功能总览

| 模块 | 功能 | 入口 | 状态 |
|---|---|---|---|
| 项目 | 创建、索引、重命名、重新索引、删除 | 首页项目卡片 | ✅ |
| 图片 | 网格、缩略图、原图、拼图 | 工作台 | ✅ |
| 手动标注 | 框、多边形、改类别、删除/恢复、撤销重做 | 画布 | ✅ |
| SAM 交互 | 点提示、框提示、AI 精修选中 | 画布 / 右侧标注列表 | ✅ |
| 批量标注 | 文本提示、tiling、precision、同义词兜底 | 任务 / Agent | ✅ |
| Agent | 自然语言规划、探测、计划卡片、建任务、汇报 | 右侧 Agent 页签 | ✅ |
| 视觉能力 | embedding 打分、VLM 描述/命名/查验 | Agent 工具 | ✅（需 Vision 服务） |
| 长期记忆 | Mem0 跨会话召回/写入 | Agent 自动 | ✅（可降级） |
| 复核 | 低置信、零检出、极小、异常长宽比 | 复核页 | ✅ |
| 质量 | 重复/嵌套分析、清理预览 | 顶部「检查重复」 | ✅ |
| 导出 | YOLO detect/segment、COCO、VOC、LabelMe | 导出页 | ✅ |
| 多类别 | 任务 spec 支持多个类别 | API | ⚠️ 引擎支持，UI 默认单类 |
| WebSocket | 任务进度、Agent 事件 | 前端自动 | ✅ |
| 应用层鉴权 | 用户/角色体系 | — | ❌ 由反向代理 Basic Auth 兜底 |
| 3D 标注 | 点云 3D 框/跟踪 | — | ❌ 调研阶段 |
| 语义分割 | stuff 类 | — | ❌ 未实现 |

---

## 2. 功能说明

### 2.1 项目与图片

- 项目 = 图片根目录 + 类别 + 标注；
- 索引只读元信息，不复制图片；
- 缩略图后台预热，网格滚动按需生成；
- 删除项目只清数据库/缩略图/mask，不删原图；
- 图片必须在 API 机器的 `paths.allowed_roots` 内。

### 2.2 手动标注

- `V` 选择、`B` 框、`G` 多边形；
- `S` SAM 点提示（左键正/Shift+左键负）、`Shift+B` 框提示；
- `Enter` 采用、`Esc` 清除；
- `←/→` 切图、`Ctrl+S` 保存、`F` 适应窗口；
- 拖拽期间合并撤销点，避免一像素一回退。

### 2.3 批量标注

- 建任务前先 probe 抽样，看零检出率、分数分布、框尺寸；
- 任务拆成按图 job，worker 主动拉取；
- 支持 tiling、precision=fast/standard/precise；
- 主提示词零检出时可用 synonyms 兜底；
- 失败 job 可重试，任务可取消。

### 2.4 Agent

20 个工具，分四类：

| 类别 | 工具 |
|---|---|
| 目录/探测 | folder_stats、list_images_sample、read_annotation_file、probe_prompt |
| 视觉 | name_crop、inspect_image、score_crop、verify_annotation |
| 查询/复查 | list_annotations、list_zero_detection_images、list_tasks、get_task_status、analyze_annotations、dedupe_annotations、list_review_queue |
| 动作 | flag_for_review、delete_annotations、create_task、export_dataset、ask_human |

流程：探测 → 计划卡片 → 人工确认 → 建任务 → 进度 → 复查。

### 2.5 复核与质量

- 复核原因：低置信、零检出、极小、异常长宽比、Agent 视觉标记；
- 处理结果：accepted / fixed / ignored；
- 重复检查以 mask 为准，人工标注优先保留；
- 清理动作必须人工确认。

### 2.6 导出

| 格式 | 说明 |
|---|---|
| yolo-detect | 归一化框，类别号为连续下标 |
| yolo-segment | 多边形，退化多边形丢弃 |
| coco | COCO JSON，pycocotools 可读 |
| voc | XML |
| labelme | JSON |

支持单文件夹或 train/val/test 划分。

---

## 3. 测试体系

### 3.1 单元测试（tests/）

| 文件 | 覆盖 |
|---|---|
| `test_rle.py` | COCO RLE 编解码、Fortran 顺序 |
| `test_split.py` | 小数据集划分、稀有类分层 |
| `test_exporters.py` | YOLO/COCO/VOC/LabelMe 产物 |
| `test_sandbox.py` | 路径沙箱、索引 |
| `test_quality.py` | 重复/嵌套、mask 优先 |
| `test_vision.py` | 视觉客户端、工具降级、annotation_id |
| `test_memory.py` | Mem0 封装、降级、会话 |

### 3.2 冒烟与端到端

| 脚本 | 验证内容 | 依赖 |
|---|---|---|
| `scripts/doctor.sh` | 环境、配置、GPU 映射、依赖 | 无 |
| `scripts/smoke_agent.py` | 编排循环（假 provider） | 无 |
| `scripts/smoke_tools.py` | 工具层、探测、复核、删除确认 | worker |
| `scripts/smoke_llm.py` | DeepSeek 连通/function calling/JSON | key |
| `scripts/smoke_vision.py` | embedding/VLM 端点 | GPU + Vision |
| `scripts/smoke_memory.py` | Mem0 add/search/delete | 本地 embedding |
| `scripts/smoke_frontend.py` | Vite + /api 代理 + 接口齐备 | Vite dev |
| `scripts/e2e_test.py` | 建项目→索引→任务→标注→导出 | API + worker |
| `scripts/eval_cityscapes_val.py` | Cityscapes 人工标注评测 | API |
| `scripts/eval_gqyyz_water.py` | gqyyz「水」评测 | API |

### 3.3 测试矩阵

| 层级 | 命令 | 覆盖 | 最近结果 |
|---|---|---|---|
| 单元 | `.venv-mem0/bin/python -m pytest tests -q` | RLE/划分/导出/沙箱/质量/视觉/记忆 | 62 通过 / 10 失败（见 3.4） |
| 编排 | `python scripts/smoke_agent.py` | Agent 循环、挂起、确认、取消 | 35/35（2026-11-24） |
| 工具 | `python scripts/smoke_tools.py` | 20 工具、探测、复核、删除 | 40/40（2026-11-24） |
| 模型 | `python scripts/smoke_llm.py` | DeepSeek 能力 | 需 key |
| 视觉 | `python scripts/smoke_vision.py` | 打分/命名/查验/描述 | 需 Vision |
| 记忆 | `python scripts/smoke_memory.py` | Mem0 全链路 | 历史 9/9 |
| 前端 | `python scripts/smoke_frontend.py` | Vite 代理与接口 | 历史 19/19（需 dev server） |
| 端到端 | `python scripts/e2e_test.py` | 全链路 | 历史 25/25 |
| 评测 | `python scripts/eval_gqyyz_water.py --project-id ...` | 与官方 mask 对比 | 历史 IoU 0.9669 |

### 3.4 当前已知失败（2026-11-24，共享环境）

`pytest` 共 72 项：62 通过、10 失败。失败集中在测试用例与当前实现/夹具的偏差，
不是部署问题：

| 用例 | 现象 | 初步判断 |
|---|---|---|
| `test_exporters.py`（7 项） | 导出产物行数为 0 | 测试夹具/输出目录与当前导出实现不一致 |
| `test_rle.py::test_fortran_order_not_transposed` | 解码顺序断言失败 | RLE 顺序断言需按当前解码实现更新 |
| `test_sandbox.py::test_index_folder_finds_images` | 伪造 jpg 无法解码被跳过 | 索引现在会校验图片可读，夹具需用真实图片 |
| `test_split.py::test_stratification_keeps_rare_class_in_all_splits` | 稀有类分层断言失败 | 划分策略需复核 |

**发布前应把这 10 项清零或明确标注为“预期失败”。**

---

## 4. 回归清单

改完代码后按影响面选择：

| 改动 | 至少跑 |
|---|---|
| Agent 工具/提示词 | `smoke_agent.py` + `smoke_tools.py` |
| worker / SAM3 | `smoke_sam3.sh` + `e2e_test.py`（小样本） |
| 视觉工具 | `smoke_vision.py` + `test_vision.py` |
| 导出器 | `pytest tests/test_exporters.py tests/test_split.py` |
| 前端画布/交互 | `npm run typecheck` + `npm run build` + 手动冒烟 |
| 部署/网络 | `/health`、`/api/config`、WebSocket、一张自动标注 |
| 数据模型 | `pytest tests/test_quality.py tests/test_rle.py` + e2e |

---

## 5. 发布标准

- P0 功能（项目/标注/任务/复核/导出）端到端通过；
- `smoke_agent.py`、`smoke_tools.py` 全绿；
- 单元测试无**新增**失败；已有失败需有明确记录；
- 前端 `npm run build` 通过；
- 部署环境 `/health`、登录、WebSocket、一张自动标注验证通过。

---

## 6. 文档维护约定

这三份文档（`docs/spec/`）随代码一起维护：

| 变更 | 更新 |
|---|---|
| 新增/修改用户可见功能 | 本文「功能总览/功能说明」 |
| 新增测试/脚本 | 本文「测试矩阵/回归清单」 |
| 组件、数据流、数据模型变化 | `architecture.md` |
| 需求优先级/验收标准变化 | `requirements.md` |
| 每次发布 | 更新三份文档顶部的版本/日期与测试结果 |

`docs/ops/` 下的部署手册、部署基础知识、3D 调研属于**本地运维资料**，
不纳入 Git；需要时单独维护。
