# Annotate_ag 需求文档

> 版本：0.2.30（2026-12-26）
> 一句话：用自然语言驱动 SAM3，完成图像检测/分割标注、复核与导出的视觉标注工作台。

---

## 1. 项目定位

Annotate_ag 面向需要批量做图像标注、但又不想完全依赖人工的团队：

- 输入一个图片文件夹和一句自然语言（如「把水标注出来」）；
- 系统自动探测、生成计划、调用 SAM3 批量标注；
- 人在工作台里复核、修改、清理；
- 最后导出 YOLO / COCO / VOC / LabelMe 数据集。

核心价值是**把「逐张画框」变成「确认 + 改错」**。

---

## 2. 目标用户

| 用户 | 典型需求 |
|---|---|
| 算法工程师 | 快速产出训练集，验证提示词/阈值是否有效 |
| 标注团队 | 批量预标注 + 人工复核，降低纯手工成本 |
| 研究者 | 在小样本上评估模型能力，做数据质量分析 |

---

## 3. 需求清单

### 3.1 P0：没有就不能用

| 编号 | 需求 | 说明 |
|---|---|---|
| R1 | 项目管理 | 创建项目、索引本地图片文件夹、重命名、重新索引、删除 |
| R2 | 图片工作台 | 网格浏览、只读画布预览、缩略图、大图按需加载；中央显示的图片在图库中高亮并自动定位；任意图片可点「编辑当前图 / 编辑此图」进入复核页直接编辑，不要求存在复核项 |
| R3 | 自动标注 | 输入英文提示词，SAM3 对单类目标输出框 + 多边形 + mask |
| R4 | 人工编辑 | 复核页三栏编辑器：画框、画多边形、改类别、删除/恢复、撤销重做 |
| R5 | SAM 交互 | 点提示/框提示生成 mask，支持 AI 精修选中标注 |
| R6 | 任务队列 | 建任务、worker 拉取、进度、取消、失败重试、结果落库 |
| R7 | 复核队列 | 左队列 + 中画布 + 右属性；低置信、零检出、极小目标、异常长宽比进入复核；只展示人类可读原因；没有进队列的图片也能从工作台直接进入编辑模式 |
| R8 | 导出 | YOLO detect/segment、COCO、VOC、LabelMe；支持 train/val/test 划分 |
| R9 | 重复检查 | 分析重复/嵌套标注，给出保留/可删建议（人工确认后清理） |

### 3.2 P1：显著提升效率

| 编号 | 需求 | 说明 |
|---|---|---|
| R10 | Agent 对话 | 自然语言完成「探测 → 计划卡片 → 确认 → 建任务 → 汇报」；回答按 Markdown 渲染，确认卡片始终带「其他」自由输入；对话变长后卡片保持完整高度，操作按钮不被挤出面板 |
| R11 | 视觉能力 | embedding 打分、VLM 场景描述/命名/标注查验、零检出/低分复查 |
| R12 | 长期记忆 | Mem0 跨会话记住项目偏好/事实；不可用时自动降级 |
| R13 | 质量复查工具 | 按分数/面积检索标注、列出零检出、送复核、按图补跑 |
| R14 | 多类别任务 | 引擎支持逐类推理并复用 image encoder；Agent/计划卡片/API 均可创建多类任务，每类独立提示词，每一类都需 probe；每类可独立设置 confidence/NMS（留空继承任务级），计划卡片展示逐类建议与偏差警告；类别名可在工作台图例双击修改并全项目同步，导出时可另设输出类别名；tiling 仍为任务级 |

### 3.3 P2：后续扩展

| 编号 | 需求 | 说明 |
|---|---|---|
| R15 | 3D 检测标注 | 点云 3D 框、跟踪、点级 mask（见调研文档） |
| R16 | stuff/语义分割 | 道路、建筑、天空等非实例类 |
| R17 | 应用层鉴权 | 当前只有反向代理 Basic Auth，无用户体系 |
| R18 | 流式输出 | 已由 R60 实现（2026-12-15）：Agent 逐 token / 事件 SSE 推送 + 停止按钮 |
| R19 | 多机 worker | 当前支持多 worker 拉取，但部署/监控仍需完善 |

### 3.4 v0.2 新增：已有标签导入与对比

| 编号 | 需求 | 说明 |
|---|---|---|
| R20 | 已有标签导入 | 导入 COCO JSON、YOLO detect / segment；YOLO 类别文件（`classes.txt`/`class.txt`/`names.txt`/`obj.names`/`data.yaml`/`.json`）可自动发现或单独指定；只有文件写明 ID（`0: ship`、YAML/JSON 字典）才精确对应，纯名称列表按标注里实际出现的 ID 校验行号，对不上时只给候选、不猜名称；缺失时只保留源 ID，由用户在映射表确认。映射建议按中文名 / name_en / 同义词对齐项目类别，并复用本项目历史导入里同一源 ID 的映射；禁止把 `class_<id>` 占位名写成新类别。标签作为正式标注，可编辑、可导出 |
| R21 | 显式对比任务 | 由 Agent 对话发起（`list_imports` → `create_comparison` → 人工确认）；用选定类别重新推理，结果只写候选；不改普通任务行为 |
| R22 | 逐实例决策 | 与普通复核共用同一个复核队列；中央画布上下分栏显示模型标注与导入标注（共享视角、同一套类别颜色），详情加载时先显示底图再补标注；逐条选择采用新 / 保留原 / 两者都留；missing 可删原标注，added 可忽略 |
| R26 | 完成对比 | 未处理差异弹窗三选一（全部保留原（默认）/ 全部采用新 / 取消）；收尾后删除候选行与候选 mask、保留差异记录和统计，回到工作台并提示采用/保留条数 |

### 3.5 性能要求（2026-11-24，2026-11-25 增补 R27）

| 编号 | 需求 | 说明 |
|---|---|---|
| R23 | 目录浏览要即时 | 只统计目录项，不读图片头；4500 张的目录目标 <1s |
| R24 | 大批量索引可接受 | 4500 张 NTFS/FUSE 目录目标 <30s（冷缓存）、<20s（热缓存）；索引期间 API 仍能响应浏览/健康检查 |
| R25 | 防误选大盘 | 建项目时点文件夹即选中；选中白名单根目录需二次确认；超过 `indexing.max_images` 直接拒绝（413） |
| R27 | 对比决策要跟手 | 单条决策一次请求完成（不再二次拉整页详情）；「本图全部采用新」批量一次事务、一次写 mask；100 条目标 <200ms |

### 3.6 回归评测（2026-11-25）

| 编号 | 需求 | 说明 |
|---|---|---|
| R28 | 固定回归评测集 | 2000 张五数据集（Cityscapes 400 / gqyyz 300 / yz_seg 300 / YZ检测 152 / LLVIP 848）、9 个代表类，seed=42 抽样后清单固定；指标：实例召回/精确率@0.5、像素 micro IoU、零检出率、复核命中率/召回率、人工修正率；清单变化时旧基线判为 `set-changed`，不参与回归判定 |
| R29 | 纯 SAM3 基线 + Agent 候选 | 第一次跑纯 SAM3 固定基线（不经过 Agent），写入 `benchmarks/baseline.json`；之后每次改动走 Agent 多轮对话 + 计划确认的完整流程，结果与基线比较；每轮完整产物在 `data/benchmarks/<run_id>/`，汇总表和指标口径见 `docs/spec/benchmarks.md`；报告必须区分实例级精确率与像素级指标（Cityscapes 语义 GT 连通域与 SAM3 碎片 mask 的过分割会造成低实例精确率），并标注当前耗时口径（2026-12-15 干净流水线实测顺序 0.7125、并发 0.4908 s/类别-图；历史全量 3.622 s/类别-图仅作整轮记录） |

### 3.7 Agent 体验（2026-12-03）

| 编号 | 需求 | 说明 |
|---|---|---|
| R30 | Agent 进度可观察 | 处理中显示当前工具步骤并轮询落库进度；只有 `probe_prompt` / `compare_tiling` / VLM 类工具才提示 SAM3/VLM 冷加载，纯文本生成慢不得误报 |
| R31 | 回答可读、可补充 | Agent 回答用 Markdown 渲染（标题、列表、表格、加粗、段落间距）；确认卡片在固定选项之外始终提供「其他」自由输入，提交意见时不执行原动作，而是让 Agent 按意见重规划 |
| R32 | 拼图可检查 | 中央区域的探测拼图支持 Ctrl+滚轮缩放、普通/Shift 滚轮平移、拖动和 `F` 适应窗口，与普通画布一致 |

### 3.8 可靠性与幂等（2026-12-04）

| 编号 | 需求 | 说明 |
|---|---|---|
| R33 | 副作用动作幂等 | 建任务/删除/导出都有幂等保护：确认卡片 pending 原子取走；同一张卡片超时重试带同一幂等键时直接返回第一次的响应，执行中重试返回 409；`/tasks` 与 `/export` 支持 `Idempotency-Key` 头 |
| R34 | 毒任务有尝试上限 | 同一 job 最多被认领 `tasks.job_max_attempts` 次（默认 3，0 表示不限）；超过后标 failed 并推进任务状态，手动重试把 attempts 归零 |
| R35 | Agent 中断可恢复 | assistant 的 tool_call 与 tool 结果分开落库；进程在两者之间中断时，下一轮自动补一条 `interrupted=true` 的 tool 消息，模型不会误以为成功，也不会因非法历史报 400；同一会话同一时刻只跑一轮 |
| R36 | 模型接口可本地部署 | Agent 的 LLM 层对 OpenAI 兼容服务通用（vLLM / SGLang / LM Studio / ollama `/v1`）：`auth_required` 控制是否校验 key（本地可用 `EMPTY`），`supports_json_mode` 控制是否发 `response_format`，`tool_choice` 与 `extra_body` 可按服务配置；本地 provider（`local_llm` / 兼容名 `local_qwen`）的 base_url/model/上下文窗口/max_tokens/JSON 模式/thinking/auth/温度/超时/重试均可用 `LOCAL_LLM_*`（或 `LOCAL_QWEN_*`）环境变量覆盖，`<PROVIDER>_EXTRA_BODY`（JSON）可递归合并/覆盖 `extra_body`，`chat_template_kwargs.enable_thinking` 的字符串布尔值归一化为布尔；配置按 `default.yaml → models.yaml（若存在）→ llm.yaml → local.yaml` 合并，`configs/local.yaml` 为本机覆盖（不入 Git，可由 `scripts/quickstart.py` 生成），`.env` 中 shell 已导出变量优先（后端 `config.py` 与启动/自检脚本 `scripts/load_env.sh` 语义一致），纯 `${VAR:-true|false}` 占位符展开后转为 bool；健康检查区分「配置完整」与「服务可达」，Mem0 事实抽取跟随 `llm.default`（可用 `MEMORY_LLM_*` 覆盖）；`smoke_llm.py` 不再以 `has_key` 提前退出 |

### 3.9 按需加载与长会话（2026-12-07）

| 编号 | 需求 | 说明 |
|---|---|---|
| R37 | 模型按需加载 | 默认不在 API 启动、打开 Agent 面板或聚焦输入框时预热 SAM3；SAM3 只有真正调用 probe/视觉工具时才由 worker 加载。VLM 由独立视觉服务启动后在后台预加载（本地 SSD 权重优先，见 R62），空闲后自动卸载、下次请求重载；纯文本问答不触发 API 侧模型加载。`agent.warmup_on_startup: true` 与 `POST /api/agent/warmup` 保留为显式提前加载 SAM3 入口 |
| R38 | 长会话滚动摘要 | 较早消息异步压缩成摘要，最近 `summary_keep_recent` 条保留原文，Mem0 继续存长期事实；按 user 消息边界切分，不拆开 tool_call/tool 结果；摘要注入系统提示词（项目上下文之后、Mem0 之前）。`list_messages` 返回最近 N 条而不是最旧 N 条。摘要失败保留旧摘要，`_trim_history` 仍作最后防线；可用 `agent.history.summary_enabled: false` 关闭 |
| R39 | 慢请求可定位 | 所有 HTTP 响应带 `Server-Timing: app;dur=<ms>` 与 `X-Response-Time-ms`；超过 `app.slow_request_ms`（默认 800ms）记 warning。`scripts/perf_probe.py` 对比直连/Vite 代理/隧道，区分服务端处理与网络传输；`GET /projects/{id}/images` 支持 `warmup=0` 避免诊断触发缩略图预热 |

### 3.10 数据安全与导出完整性（2026-12-08）

| 编号 | 需求 | 说明 |
|---|---|---|
| R40 | 整图保存是原子的 | `PUT /images/{id}/annotations` 的「软删旧标注 + 写入全部新标注 + 更新图片状态」必须在一个 SQLite 事务里完成：任何一步失败都整体回滚，原有标注原样保留，绝不出现「旧标注已删、新标注只写一半」。mask 文件在事务提交成功后再重建，回滚时旧标注仍指向原 mask |
| R41 | 导出图片跟随 image_mode | COCO 与 LabelMe 在 `copy`/`symlink` 时必须把图片真正放到导出目录：COCO 的 `file_name`、LabelMe 的 `imagePath` 指向导出目录内的真实文件；`none` 只写 JSON。不同子目录的同名图片（`a/x.png`、`b/x.png`）必须去重（冲突时追加 `image_id`），不能互相覆盖 |

### 3.11 规划协议与多检控制（2026-12-08）

| 编号 | 需求 | 说明 |
|---|---|---|
| R42 | 计划协议由工具层强制执行 | `create_task` 必须有同一 `(prompt, tiling)` 的 probe 记录；开启分块还必须已有 `compare_tiling` 的 off/on 两份统计且建议 `enabled=true`，否则直接拒绝并提示先探测。`confidence`/`tiling` 留空时采用 probe 推荐值；显式偏离 ≥0.05 时在计划卡片给出警告。计划返回 `recommendation` 与 probe 摘要（样本数/零检出率/每图检出），前端显示「按建议重置」 |
| R43 | 分块只在小目标、有收益时开启 | probe 增加「框短边中位数 / 图像短边」统计；该比例 ≥ `agent.plan_policy.max_box_ratio_for_tiling`（默认 0.15）时 `compare_tiling` 一律否决分块（大区域分块只会产生碎片）。worker 侧对分块结果做跨 tile seam 合并：不同 tile 的两条检出若 mask 交集 / 较小 mask 面积 ≥ `method.nms_seam_containment`（默认 0.15）则合并为一条，相邻的不同目标（无像素交集）不受影响 |
| R44 | 复核信号覆盖多检 | `basic_signals` 增加 `count_high`（每图检出数 ≥ max(factor × probe 均值, probe 均值 + min_extra)，默认 2.0 / 3）与 `dup_pairs`（同图同类近重复框对数，IoU > 0.5 或包含度 > 0.9）。二者不改变检测结果，只提高可疑图片的复核分；旧任务没有校准值时行为不变。阈值在 `verify.count_high_factor` / `count_high_min_extra` / `dup_iou` 可调 |
| R45 | probe 抽样覆盖尺寸两端 | `probe_prompt` 按图像短边分 3 层抽样（`seed` 固定），统计返回 `sample_summary`（抽样短边 min/中位/max 与全池中位）。同一文件夹的重复 probe（含 `compare_tiling` 的两次）使用同一确定性样本；纯随机抽样不得成为默认 |
| R46 | 提示词变体与 CLIP 负向 margin | `probe_variants` 在同一批分层样本上比较 2~4 个说法，返回每变体的零检出率/每图检出/CLIP margin/presence，并确定性推荐（先剔除零检出率 >50% 或零检出者，再按 margin 高、零检出低排序）。`probe_prompt` / `probe_variants` / `create_task` 接受 `negatives`，CLIP margin = pos − max(负词)；负词写入 `ClassSpec.negative_en`，复核补分优先使用，SAM3 文本接口不接受负向输入、检出不变。probe 的 CLIP 打分按每批 32 个裁剪发送，单批超时/失败只影响该批，不丢整图 margin |

### 3.12 推理耗时可观测（2026-12-09）

| 编号 | 需求 | 说明 |
|---|---|---|
| R47 | 单图耗时可拆解、可比较 | `annotate_image` 记录 `decode/load/encode/text/grounding/postprocess/nms/preprocess/serialize` 各阶段耗时与 `grounding_calls`，随 `job.result_json` 落库；`GET /api/tasks/{id}/timing` 聚合引擎 s/图、墙钟 s/图、p50/p90、阶段占比、encoder 缓存命中率。回归评测把 `s/图` 写进每轮报告（旧 run 显示 `—`）。耗时指标只做报告，**不参与** improved/regression 状态判定；不改变任何检出结果 |

### 3.13 逐类别推理参数（2026-12-11）

| 编号 | 需求 | 说明 |
|---|---|---|
| R48 | 每类可独立设置 confidence / NMS | `ClassSpec` 增加可选 `confidence` / `nms_iou` / `nms_containment` / `nms_seam_containment`，`None` 继承 `MethodSpec`；worker 按类解析并传入 `annotate_image`，同义词兜底同样生效；`job.result_json.timings.class_params` 记录每类有效值，worker 额外返回 `class_presence`。Agent/计划卡片逐类可编辑，缺省 confidence 用该类 probe 建议，`method.confidence` 写各类最小值仅作旧消费方兼容；逐类复核校准写入 `classes[].review`，复核分按类计算后取最大值合并、计数信号求和。旧任务/旧 spec 行为不变，对比任务仍使用任务级参数 |

### 3.14 会话/工具/记忆加固与类别改名（2026-12-11）

| 编号 | 需求 | 说明 |
|---|---|---|
| R49 | Agent 会话预算与工具时限 | 单轮会话累计 `prompt+completion` token、工具调用数、墙钟，分别受 `agent.max_tokens` / `max_tool_calls` / `max_seconds` 限制（0=不限）；超限后停止并返回明确原因 `stop_reason`，把当前回复里未执行的 tool_call 全部补成结构化错误，历史保持合法；收尾回复必须落库为 assistant 消息（正常最终回复不重复写），刷新会话仍可见。每次工具调用另受 `agent.tool_deadline_seconds` 整体时限约束；probe/export/VLM 在步骤之间检查 deadline，不杀线程；HTTP 请求有显式 connect/read 超时，worker 不可达时返回结构化 `{ok:false,error}`；VLM 超时返回部分结果并标 `stopped=deadline` |
| R50 | 类别改名全项目同步、导出名可改 | `PATCH /api/projects/{project_id}/classes/{class_id}` 修改名称/英文名/颜色/同义词；同项目类别名唯一，旧名自动进入 `synonyms`，运行中 worker 的旧 `class_name` 仍归到同一类别；pending/running 任务的 `spec_json` 同步替换类别名。工作台图例双击可改名；导出 `ExportIn.class_names` 支持 class_id→输出名覆盖，只影响本次 `classes.txt`/`categories`/各类 writer，不改项目数据 |
| R51 | 幂等 stale-running 回收 | `idempotency.begin()` 读到 `running` 且 `updated_at` 超过 `agent.confirm_stale_seconds`（默认 300s）时，在同一事务内删除并重新占坑；进程 kill -9/重启后同一确认卡片可在 5 分钟内恢复，正常 running 仍返回 409 |
| R52 | 长期记忆的两个安全边界 | 模型调用失败（`out.error` 非空或失败前缀文案）的回合不写 Mem0；`delete_agent_memory` 删除前用当前项目的 `memory_user_id` 校验 `memory_id` 归属，A 项目不能删 B 项目记忆 |
| R53 | 已有项目追加图片 + 离开编辑先保存 | `POST /api/projects/{id}/index` 可传项目根之外的目录：作为额外来源登记到 `project.settings.sources`，rel_path 用稳定别名前缀；root 内子目录以项目根为基准，重复扫描/全量扫描都不产生重复行；按 abs_path 去重。工作台「添加图片」提供目录浏览与扫描，扫描后刷新图库与计数。直接编辑模式下「完成编辑」「← 工作台」先保存再离开，保存失败留在原图并显示原因；Ctrl+S 即使焦点在类别下拉/输入框也触发保存 |

### 3.15 项目内跨任务特征复用与墙钟优化（2026-12-14）

| 编号 | 需求 | 说明 |
|---|---|---|
| R54 | 同一项目中相邻 job 自动复用图片编码 | `claim_job` 按 `image_id, job.id` 排序，使同一张图在不同任务里的 job 连续执行；所有批量 job 带 `image_path#job` 缓存键并使用独立 `job_feature_cache`，换图时清空；交互式精修/probe 仍用 `feature_cache`，互不淘汰。只覆盖同时在队列中的任务，不持久化特征；`worker.job_feature_cache_size` 默认 12，设 0 关闭 |
| R55 | 单图墙钟优化与可观测项 | 删除 job 完成后固定 2 秒等待，队列有任务时立即认领下一 job（空队列才等 `pull_idle_interval`）；同图后续 job 复用解码结果（`decode_cached`、`decode_s=0`）；SAM3 文本 embedding 按 prompt 缓存（`worker.text_cache_size` 默认 32，命中 clone 后写回），`timings` 记录 `text_calls/text_hits`；`GET /api/tasks/{id}/timing` 增加 `text_cache_hit_rate` 与 `overhead_per_image_s`。多任务交错时单任务墙钟可能变长，吞吐以聚合墙钟衡量 |

### 3.16 结果异步上传、落库合并与解码/序列化流水线（2026-12-15）

| 编号 | 需求 | 说明 |
|---|---|---|
| R56 | worker 结果异步上传 | `JobPuller` 完成 job 后把结果放入有界队列（`worker.result_queue_size`，默认 4），由独立 `_ResultReporter` 线程 FIFO POST `/internal/result`；网络错误/5xx 按 `worker.result_retry_attempts`（默认 2）指数退避重试，`worker.result_retry_backoff` 默认 1.0s，每次重试前心跳续租；4xx 视为终态不重试。队列满时主循环背压阻塞。停止时等待队列排空（`worker.shutdown_drain_timeout` 默认 30s），超时后放弃，未完成 job 由租约回收；`/health` 的 `pull` 增加 `upload_failed/result_queue_depth/uploading_job_id/claim_ahead` |
| R57 | `/internal/result` 落库合并 | 同图写锁（`locked_image`）内完成：mask 文件最多读一次、有新 mask 时只写一次；一个 immediate 事务内清掉任务的 auto 标注（保留人工标注）+ 批量插入检测 + 更新图片状态；`ensure_task_classes` 一次查询补齐缺失类别，仅新建/缺色时才 `normalize_class_colors`；`complete_job_and_advance` 在同一个事务内更新 job 结果与 task 进度/完成状态（不覆盖已取消任务），事件/VLM 复核/对比同步在提交后执行；`task_progress` 事件默认最小间隔 `tasks.progress_event_interval`（0.5s），`task_finished` 不节流。结果不变：未知类别仍归主类别并 warning |
| R58 | 解码/序列化/GPU 流水线与 claim-ahead | worker 维护当前 job + 最多 1 个 lookahead job（`worker.claim_ahead` 默认 true）；停止时通过 `POST /internal/release`（`repo.release_job`，仅允许本 worker 的 running job，`attempts` 回退）退回未开始 job。后台心跳线程覆盖当前、lookahead 与上传中的 job。解码缓存改为小 LRU（`worker.decode_cache_size` 默认 2，含 stat 失效），lookahead 图片在当前图推理时后台预解码（`worker.decode_prefetch` 默认 true）；`serialize_detections` 在独立线程执行且不持 GPU 推理锁，与下一 job 推理重叠；序列化失败保留 raw detections 重试，仍失败才上报 job error。`timings` 增加 `decode_prefetched/decode_wait_s/serialize_wait_s/pipeline_overlap_s`，`GET /api/tasks/{id}/timing` 汇总 `decode_prefetched_rate/decode_wait_s/serialize_wait_*/pipeline_overlap_*`。流水线深度固定为 1、结果队列有界，内存不随任务量增长 |

### 3.17 前端读取显示优化与 Agent SSE 流式输出（2026-12-15）

| 编号 | 需求 | 说明 |
|---|---|---|
| R59 | 前端标注读取/显示优化 | 后端 `GET /api/images/{id}/annotations?masks=0` 返回轻量元数据（默认仍返回全部 masks 兼容旧客户端）；新增 `GET /api/images/{id}/masks` 只返回被当前未删除标注引用的 mask，key 为磁盘绝对下标（不重映射、不改文件，过滤孤儿/已删引用），响应带同一 fingerprint。前端 `editorStore.loadImage` 先拉元数据立即渲染框/多边形/侧栏（`loading=false`），再异步拉稀疏 mask（`masksLoading`，缓存最近 3 张 imageId+fingerprint 响应；fingerprint 不一致且未编辑时自动重载；mask 失败不阻塞编辑/保存）。mask 解码移入 Web Worker（`utils/maskWorker.ts`，OffscreenCanvas→ImageBitmap，否则 RGBA buffer 回主线程），`utils/maskCache.ts` 提供单 Worker 请求队列与约 64MB LRU，key 含数据版本+下标+颜色+透明度；无 Worker/失败回退同步 `maskToCanvas`；AnnotationCanvas/SplitCanvas/SAM 预览共用，选框/轮廓先画、mask 异步补齐，换图取消旧结果。切图相邻图预取改为当前图加载后 `requestIdleCallback`（回退 120ms）；不改变 mask/polygon 双存与保存压缩语义 |
| R60 | Agent 大模型 SSE 流式输出 | `OpenAICompatProvider.chat_stream` 用 `stream=True` 逐 chunk 累积正文并解析分片 `tool_calls`（id/name/arguments）、usage/finish_reason；`should_stop()` 为真时关闭流返回 `cancelled=True`；其他 provider 默认回退 `chat` 并一次性回调全文。`AgentLoop(on_event=...)` 推送 `assistant_start` / `delta` / `assistant_done` / `tool_start` / `tool_result`；流式取消不落库半截 assistant 消息。新增 `POST /api/agent/sessions/{id}/messages/stream` 与 `/confirm/stream`（`text/event-stream`，`Cache-Control: no-cache`、`X-Accel-Buffering: no`，帧 `event: <type>\ndata: <json>\n\n`，空闲 15s 发 `: ping` 心跳，最终 `done` payload 与同步接口一致、异常 `error`）；会话忙返回 409；confirm 保留 pending 原子认领与幂等键重放（已 done 重放只发一条 done SSE，线程完成前写幂等，断连仍落库）；`/cancel` 可在下一个 chunk 前停止生成。保留旧 `/messages`、`/confirm` JSON 端点。前端 `client.streamMessage/streamConfirm` 用 fetch+ReadableStream 解析 SSE；AgentPanel 用 rAF + 字符预算平滑逐字显示草稿（短回答保证 0.42~1.6s 最短展示，积压加速追平；assistant_done/tool_start 不再清空草稿），等草稿全部显示完再用落库消息原子替换，最终回答仍用 Markdown；SSE 期间不轮询，流断开后回退轮询兜底 |

### 3.18 图像/图库加载加速与 VLM 冷启动优化（2026-12-15）

| 编号 | 需求 | 说明 |
|---|---|---|
| R61 | 前端图像与图库真实加速 | 新增 `GET /api/images/{id}/display`：按需生成并缓存 `data/display/<id>.webp`（默认 2560 长边、q82/method2；2048×1024 实测约 107KB vs 原图 2.3MB，源文件 mtime 更新时重建），画布/分栏/对比页/悬停与相邻图预取统一使用 `/display`；`/thumbnail` 与 `/display` 响应进 API 内存 LRU（32MB/64MB）+ ETag/304 + 一周浏览器缓存；`editorStore.loadImage` 并发请求 `annotations?masks=0` 与 `/masks`，元数据先渲染；复核页把队列项的 `width/height/thumb_path` 作为 hint 传给 `loadImage` 立即切底图与缩略图占位；图库页大小 300→500。后端：SQLite 只读连接按线程+库路径复用（FUSE 约 8.5ms/次连接→约 0.1ms/查询）；`gzip_json_response` 跳过 `jsonable_encoder` 直接序列化（保存不可序列化回退）；`list_images` 与 `list_review` 走 gzip JSON，其他大 JSON 由 `SelectiveGZipMiddleware` 压缩（只压 JSON，图片/文件/SSE 直通）；`list_images` 用状态计数求和省一次 count 查询；`annotations_fingerprint` 可复用已加载 annotations 免二次查询；缩略图预热批量默认 2000、按项目游标续跑，`/thumbnail` 与 `/display` 不再算前台 activity 阻塞预热；派生文件按路径锁串行并原子写入 |
| R62 | VLM/embedding 加载不再被 FUSE 拖慢 | `config.resolve_local_model_dir` 优先使用 `vision.embedding.local_model` / `vision.vlm.local_model`（需含 `config.json` 与非空权重，否则回退 `vision.*.model`）；视觉服务启动完成 embedding 预加载后由后台线程预加载 VLM（`vision.vlm.warmup_on_startup` 默认 true），不阻塞 HTTP 服务就绪；`_ensure_vlm` 记录 `_VLM_LOADING/_VLM_LOAD_SECONDS`，`/health` 返回解析后的模型路径与加载状态；空闲卸载后再次请求从本地 SSD 重载；`VisionClient.verify` 接受 timeout，`review_task_vlm` 使用 `verify.vlm_review.timeout_seconds`（默认 300s） |
| R63 | 模型训练进度面板与 Agent 模型确认卡片 | 工作台侧栏用与标注任务相同的进度面板样式展示排队/运行中的项目模型训练：`ProgressPanel` 复用 `.task-panel` / `.task-row` / `.progress-bar` / `.task-state`，`TaskProgress` 与 `TrainingProgress` 共同使用；`TrainingProgress` 轮询 `GET /api/projects/{id}/training-runs`，展示状态、阶段/轮次/步数/百分比，无法估算时使用不定进度动画；`training_run` schema v11 增加 `progress_json`，训练脚本回调与 `process_run` 写入准备/预计算/训练/验证/评估/绑定/完成/失败进度，旧 runner 在途任务从 `training_runner.log` 解析兜底。Agent 模型操作确认卡片始终提供确认/取消/其他意见按钮；用户确认后工具返回 `confirmed=true` 与已执行说明，模型不得再称“确认后才会入队/生效”或要求二次确认 |
| R64 | 按需上下文窗口保护 | 每次调用 LLM 前估算 system+tools+messages token，使用 provider 的 `context_window_tokens` 与 `agent.context`（`compact_ratio`、`output_reserve_tokens`、`keep_recent_tool_results`、`tool_result_max_chars`）；未超过 `window×ratio−output_reserve` 时原样发送且不拷贝/裁剪；超过时依次把旧工具结果替换为带工具名的占位符、截断超长工具结果、按完整 user 轮次丢弃最旧历史，始终保留 system、当前用户轮次和成对 tool_call/tool_result，不修改数据库历史；`configs/llm.yaml` 为 DeepSeek/本地模型配置窗口，旧的静态 `history_max_chars` 本地裁剪关闭 |
| R65 | 按范围选图与翻页循环保护 | `ImageSelection` / `TaskSpec` 增加 `offset`（默认 0，ge=0）与 `tail`（默认 false）：项目图片按 id 升序，`tail=false` 跳过前 `offset` 张后取 `limit` 张，`tail=true` 从末尾往前跳过 `offset` 张后取 `limit` 张，结果仍按 id 升序；`repository.list_project_image_ids` 实现查询，`resolve_image_ids` 用于 `create_task` 预览与建任务，`TaskSpec.summary` 与计划卡片展示/保留选取参数。`create_task` 工具暴露 `offset`/`tail`，支持「后一半」「最后 N 张」「第 X~Y 张」而无需枚举 `image_ids`。系统提示词与 `list_annotations` 工具说明明确禁止用标注翻页枚举图片；`AgentLoop` 对 `list_annotations`/`list_zero_detection_images` 同一查询（忽略 `offset`/`limit`）连续执行超过 3 次触发 `tool_loop` 停止并补齐未执行 tool_call，避免翻页空转耗尽单轮预算 |

### 3.19 Agent 对话式导出数据集（2026-12-16）

| 编号 | 需求 | 说明 |
|---|---|---|
| R66 | Agent 导出确认卡片与共用导出链路 | `export_dataset` 参数对齐导出页（`format`、`split_mode=none/ratios`、`ratios`、`seed`、`stratified`、`image_mode`、`only_verified`、`include_empty`、`output_name`、`class_names`），默认值同导出页；`class_names` 键支持项目标签名、英文名/同义词或 class_id，统一解析为 `class_id -> 导出标签名`，预览响应额外带项目原始 `class_labels` 供卡片对照展示；工具只调用共享 `build_export_preview` 返回待确认卡片（`needs_confirmation=true`、`action=export_dataset`、`spec`、`export_preview`、输出目录/警告），确认前不创建目录、不写文件；预览复用 `ExportSpec`/`ExportIn`/`_build_snapshot`，不存在的图片/参数错误返回可读 `ToolError`，输出目录解析使用只读路径并提示同名目录覆盖。`AgentLoop.confirm` 的 `export_dataset` 分支调用 `_resolve_export_dataset`：接受卡片编辑后的 `export`/`output_name`/`class_names`（忽略范围外字段），确认后调用共享 `execute_export`（与 `/export` 相同的快照、划分、写盘与 `set_image_split`），取消或「其他」反馈不导出，`should_stop` 响应会话取消，失败返回结构化错误；confirm pending 原子认领与幂等键语义不变，结果作为 tool 消息落库。`ExportOptions.meta` 将 `project_id`/`project_name`/`output_name`/`exported_at` 增量写入 `dataset_stats.json`；新增只读工具 `list_exports` 复用 `list_export_records` 按当前项目查询历史，`GET /api/exports` 支持可选 `project_id`/`limit` 并兼容旧目录（缺元数据的项目过滤不命中，全局列表仍可见）。前端 `ExportCard` 可编辑上述字段并用现有 `/export/preview` 防抖实时刷新（丢弃过期响应），展示数量/划分/分布/警告/目录树/输出目录，预览无图或出错时禁用确认；确认发 `{approved:true, spec}`；结果卡片与历史卡片由落库 `export_dataset`/`list_exports` tool 消息恢复，可关闭并跳转导出页；导出页改为共用导出选项常量并传 `output_name` 预览 |
| R67 | 确认卡片探测拼图上下文隔离 | 探测拼图只用于与提示词/分块匹配的计划卡片（跨轮按 `spec.method.prompt/tiling` 恢复）或同一轮刚探测后的 `ask_human`；`export_dataset`、`delete_annotations`、对比任务及跨轮 `ask_human` 不再自动附带会话历史中的旧探测拼图；系统提示词明确导出格式、划分、标签名、输出位置/图片处理应直接用 `export_dataset` 卡片，不先用 `ask_human` 询问。API 读取会话时兼容清理旧 pending 中不属于上述范围的 `probe_sheet_url/probe_stats` 字段（新 `ask_human` 以 `probe_context=same_turn` 标记同轮探测，返回客户端时移除内部标记） |

### 3.20 视频数据标注（2026-12-17）

| 编号 | 需求 | 说明 |
|---|---|---|
| R68 | 独立视频项目与导入参数（一视频一项目） | `project.media_type` 支持 `image / video`（默认 image，合并后 schema v11）；主页每个视频项目像图片数据集一样独立卡片（缩略图/文件名/时长/分辨率/分析帧数/代理与轨道状态）。新建视频项目通过 `FolderPickerDialog` 选择白名单目录后**单选一个视频文件**（`ProjectIn.paths` 恰好一个；目录内有多个视频或追加/重扫均拒绝 400），不复制源文件；扩展名取 `indexing.video_extensions`。导入参数 `VideoImportOptions`：`recursive`、`analysis_fps`（`source` 或 0.1~240）、`max_side`（0=原始）、`start_sec`/`end_sec`、`max_frames`（0=不限）、`proxy_mode=auto / always / never`、`proxy_max_side`（兼容旧 `create_proxy`）；校验失败返回可读 400，写入 `project.settings.video_defaults`。项目列表/详情/创建响应附唯一视频摘要 `project.video`（经 `video_media.decorate_playback` 补齐 `browser_playable`/`playable_source`/`stream_version`，与视频详情一致）；每个视频导入时确定规范分析网格（`analysis_fps/analysis_width/analysis_height/analysis_frame_count`），所有任务/交互/探测/导出共用。ffprobe（回退 OpenCV）读取元数据，首帧 WebP 缩略图，后台生成 H.264 yuv420p faststart 代理（强制偶数尺寸）并记录 `proxy_state`；`/api/browse?media=video` 返回视频文件/计数。旧版多视频库、`AddVideosDialog`、`VideoTaskDialog` 与追加视频入口已移除 |
| R69 | SAM3 原生视频跟踪与任务队列 | `Sam3VideoAdapter` 加载本地 SAM3 视频预测器（`build_sam3_video_predictor`，`gpus_to_use=[worker GPU]`，`paths.sam3_bpe` 不存在时回退包内 BPE）；`annotate_video` 每类别独立 reset→add_prompt(text)→propagate，支持提示帧、置信度、最小轨道帧数、传播方向（auto/both/forward/backward）与取消回调，输出按分析网格聚合为轨道（bbox 原图像素、zlib 压缩 RLE mask）。视频任务复用 `task`（`media_type=video`），每项目唯一视频对应一个 `video_job(kind=annotate)`；`VideoJobRunner` 经 `/internal/video/claim / release / heartbeat / progress / partial_result / result` 拉取/心跳/上报取消/类别级部分结果（替换旧 auto 轨道、保留 manual/edited/verified）与最终结果；重试失败视频、取消任务、租约与幂等；`worker.video.enabled=false` 时不注册适配器/不拉视频作业。适配器加载位于 runtime 推理锁与 OOM 保护内，与图片 SAM3 串行。`services/video_tasks.py::summarize` 输出与图片对齐的统一形状（`task_kind=media_type=video`、progress/percent/failure_reasons、results 含 videos/tracks/frames/verified_tracks/review_pending/source_counts/sample），供 `TaskResultCard` 与 Agent 共用 |
| R70 | 视频播放修复、交互新增轨道与轨道级复核工作台 | 视频 API：列表/详情/删除、`/stream`（GET/HEAD、Range 206/416、`ETag`/304；同时带 Range 与 If-None-Match 时优先 Range 返回 206，避免浏览器媒体元素收到无 body 的 304；代理 ready 优先代理 max-age=3600，可播源回退 max-age=300；不可播源在代理 pending/failed 时返回 409 JSON + `Cache-Control: no-store`，不返回不可解码字节）、`POST /api/videos/{id}/proxy` 重新生成、`/thumbnail`；视频行补 `browser_playable`/`playable_source`/`stream_version`（项目摘要同样补齐）；代理编码使用 H.264 CRF 26 + 2 秒 GOP，流分块 256KB；播放中不回写 `currentTime`、播放期间父组件不轮询当前帧 annotations（暂停/结束/定位后立即拉取）、Agent/TaskProgress memo 防重渲染；前端 `api/client.ts` 幂等 GET 10s 超时 + 最多 3 次尝试（网络错误/502/503/504），任务轮询防叠加、叠层并发限 2，以容忍 SSH/远程端口转发瞬时断连；新增 `GET /api/videos/{id}/overlay?start_frame=&end_frame=&mask_max_side=`（最多 120 帧，返回有标注帧的 bbox 与解码 RLE mask；`mask_max_side>0` 服务端按中心采样降采样 mask，前端播放传 320 使后段最大块 gzip 约 210KB→33KB，减轻远程/SSH 链路）与 `GET /api/videos/{id}/timing`（按实际播放文件的帧率/帧 PTS 返回分析帧的 `start_times` 起始 PTS 与 `seek_times` 帧中心时间；无可用播放源 409），`VideoStage` 用 `seek_times` 精确 seek、对 `start_times` 二分映射 `requestVideoFrameCallback` 的 `mediaTime` 帧号，修复 `analysis_fps` 与实际播放 fps 不一致导致的暂停/逐帧/定位慢一帧；播放时按约 1 秒帧块预取后 2 块，逐帧重绘框和降采样 mask（最长边 320、裁剪外接框、复用单个 scratch canvas；无 rVFC 回退 rAF），以最近呈现帧号驱动侧栏/帧号回报与暂停校准；rVFC 链自愈（绘制异常不中断、播放中 seek 重建链、500ms 看门狗重挂并补画），块请求 6s 中止超时、失败 800ms 重试、缓存淘汰保护当前块，避免播放到一半叠层永久消失；暂停定位后立即预取当前/下一块，当前帧块缺失或 seek 时清掉旧叠层，暂停叠层等 `annotationsFrame` 与当前帧一致后再绘制；暂停时仍按需拉全分辨率单帧 mask；前端路由与视频页 `AgentPanel` 均懒加载（主页首屏不再加载 Konva/AgentPanel 等重型模块）；`schedule_proxy` 进程内去重并同步写 pending，`resume_pending_proxies` 在 API 启动时恢复 pending。前端 `VideoStage` 不可播未就绪时显示缩略图/生成中/失败原因/重新生成按钮并按 `stream_version` + 重试 nonce 加载流，代理 pending→ready 自动挂载并静音起播（提供「开启声音」），重试不复用旧缓存；工作台轮询代理状态。`VideoWorkspacePage` 改为与图片工作台一致的左/中/右结构：左侧轨道面板（当前帧目标、筛选/搜索/含已删除/改类别/确认/删除/恢复、交互框/点新增）、中间 `VideoStage` + `VideoTimeline` + 操作横幅、右侧共享 `TaskProgress` + `AgentPanel(mediaType=video)`；三栏宽度可拖拽（两条 `.splitter`，宽度持久化到 `localStorage`，双击恢复默认，中间至少 320px）；单视频任务进度显示 job 中文阶段与真实百分比（不再显示「视频 0/1」）；时间轴 seek 时正在播放则从目标位置继续播放，打开拼图自动暂停且关闭按钮为「返回视频」；探测拼图加载失败自动重试；移除旧视频库、添加视频、新建标注任务弹窗，顶栏仅保留导出入口。交互新增仍走 `POST /api/videos/{vid}/tracks/prompt` 创建独立 `video_job(kind=add_track)`，适配器框转中心正点、点 1/-1 归一化 1/0、tracker 双向传播生成 `source=manual` 轨道 |
| R71 | 视频导出三形态与预览/历史（单视频不划分） | `VideoExportSpec`/`VideoExportIn` 支持 `kind=coco-video / frame-dataset / overlay-mp4`、帧选择（`frame_start/frame_end/frame_stride/only_annotated_frames`）、`only_verified/include_empty`、`video_mode=symlink / copy / none`、`segmentation_format=rle / polygon`、`frame_size/frame_max_side`、`image_format`、`overlay_fps/burn_score`、`materialize_frames`、`output_name/class_names`；移除 split_mode/ratios/seed/stratified，`VideoExportIn.video_ids` 最多一个 id。`POST /api/projects/{pid}/export/preview` 返回视频/帧/轨道/标注计数、类别分布、警告、输出目录与产物树（不写盘、无 split 字段）；执行生成：COCO-Video JSON（`videos/images/annotations`，固定 `split=all`、`annotations/instances_all.json`）、抽帧数据集（复用 YOLO detect/segment、COCO、VOC、LabelMe 导出器，`SplitOptions(mode="none")`，帧图按 `video_stem_<frame>.jpg/png` 落盘）、叠加预览 MP4（H.264 yuv420p，mask/框/类别/轨道号/可选分数）。`dataset_stats.json` 与导出历史带 `media_type`/`export_kind`；`ExportCard` 泛化为媒体感知，视频分支实时预览视频/帧/轨道/标注并确认执行；`ExportPage` 的 `VideoExportPanel` 同步移除切分设置 |
| R72 | 视频 Agent 对话流程（与图片复用） | 视频项目与图片共用 `AgentPanel`、SSE、确认卡片、幂等与会话恢复协议；`ToolRegistry` 按 `project.media_type` 分派并拒绝跨媒体工具：`folder_stats`/`list_images_sample` 返回唯一视频/抽样分析帧；`probe_prompt` 抽取最多 8 个规范分析帧复用图片 SAM3 探测内核/统计/拼图（`media_type=video`、`probe_mode=sampled_analysis_frames`、拒绝 tiling/compare_tiling/probe_variants）；`create_task` 强制先有同 prompt 的视频 probe 缓存并生成 `action=create_task/media_type=video` 计划卡（提示帧/置信度/最小轨道帧数/传播方向/替换自动轨道）；新增 `list_tracks`/`verify_tracks`/`change_track_class`/`delete_tracks`（`action=delete_tracks` 确认卡）/`restore_tracks`，均做项目归属校验与软删除/恢复；`export_dataset` 生成视频导出卡（拒绝 split_mode/ratios）；`list_exports` 带媒体类型。`AgentLoop` 按媒体组装提示词（`prompts/video.md`）与项目上下文，确认分支调用 `services/media.py` 统一任务/导出入口，`_resolve_delete_tracks` 确认后软删除并触发前端刷新。前端 `AgentPanel` 按 `mediaType` 分派 `VideoPlanCard`（无图片 tiling/precision/NMS/张数控件）、`DeleteCard` 轨道模式、`TaskResultCard` 视频轨道/帧统计、`ExportCard` 视频分支；流式草稿独立 `AgentStreamDraft` 组件（约 20fps、仅局部重绘）且历史 `ChatBubble` memo 化，Agent 思考/回复期间不阻塞视频播放；工作台右侧 `AgentPanel` 的 `onDataChanged` 刷新项目/视频/轨道/当前帧 |

### 3.21 视频模型记忆与微调同步（2026-12-21）

| 编号 | 需求 | 说明 |
|---|---|---|
| R73 | 视频训练数据口径与自动触发 | `services/video_training_data.py` 提供 `confirmed_video_counts` / `select_video_dataset` / `build_video_dataset`，`services/training_data.py::select_project_dataset` 等按 `project.media_type` 分派。仅人工确认轨道（`verified/manual/edited/imported`，纯 `auto` 轨道排除）的轨道帧进入训练；按帧去重并合并同帧多轨，源视频像素 bbox 换算/clamp 到规范分析帧坐标，帧上缺失的覆盖类别作为负样本；多类 COCO prompt 取 `name_en`（缺失用中文名并记录 warning，重复 prompt 明确报错）；最多 `model_memory.training.max_video_frames`（默认 200）帧均匀抽样；按连续时间段 `video_group_frames`（默认 8）分组划分 train/val/gate，整组不跨集合且 gate/val 至少满足 `min_gate_images`/`min_val_images` 帧；`build_video_dataset` 从分析帧缓存硬链接/复制实际帧并生成多类 COCO、`manifest.json`/`dataset_manifest.json`（含 `media_type=video`、轨道/视频/帧号/分组）。轨道确认、改类、删除、恢复、人工新增后调用 `video_tasks.notify_track_change` → `model_training.maybe_enqueue_on_labels`，按已确认帧数门槛、数据指纹、冷却/配额/单并发与开关自动触发训练并写 `training_run.config_json.media_type=video`；`training_state`/`training_hint` 与 Agent `get_model_state`/`start_training` 返回帧口径字段（`confirmed_unit`、`confirmed_frames`、`confirmed_tracks`、`max_video_frames`），确认卡片/提示显示“已确认 N 帧”、视频最多抽样帧数与已确认轨道数 |
| R74 | 训练产物媒体隔离与视频任务模型绑定 | 训练产物 delta `source`、manifest/metrics 与 API provenance 记录 `media_type`；`model_options`/模型状态对媒体类型与项目不一致的模型标记禁用并给出原因；共享模型匹配只允许同媒体类型，视频项目以 `video.sha1` 与 `video:{abs_path}` 重叠检测，`redacted_artifact`/`share_model_manifest_view` 保留 `media_type`；影子路由 `model_router.enqueue_async`/`process_run` 暂只处理图片项目（视频写 skipped）。`services/video_tasks.py::_resolve_task_model` 解析视频任务模型：显式 `method.model_id` > 所有类别绑定同一模型 > 基座；命中类别绑定时且请求未显式给阈值则写入绑定阈值并标 `threshold_source=binding`，结果写入 `spec.method.model_id`、payload `model_id` 与 `task.model_id`；混合绑定回退基座，异常回退基座；交互 `add_track` 通过 `_resolve_class_model_id` 将目标类绑定模型写入 `job.spec_json.model_id`；`video_tasks.summarize` 返回 `model_id`，`video_store.create_video_task` 持久化 `task.model_id` |
| R75 | 视频 worker delta 热切换、工作台与 Agent 同步 | `Sam3VideoAdapter.switch_model` 在单 GPU 主进程 detector（`Sam3ImageOnVideoMultiGPU`）上加载 registry 校验 base manifest 与 safetensors delta（key 兼容 `detector.` 前缀、拒绝 `backbone.*` 与形状不符），应用前恢复 CPU 基座快照，失败恢复基座并报错；`world_size>1` 不支持热切换报 `ModelRegistryError`；`worker/server.py` 在 `model_memory.enabled` 时把 `registry_root` 传给视频适配器；`worker/video_pull.py::VideoJobRunner._switch_model` 在 `annotate`/`add_track` 作业执行前按 spec 的 `model_id` 切换，异常回退基座并在结果/meta 记录 `model_requested`/`model_fallback`/`model_fallback_reason`，轨道/部分结果写实际模型。前端视频工作台渲染 `ModelStateCard` 与 `TrainingProgress`，`AgentPanel` 模型操作确认卡片与训练进度按视频显示“帧/已确认帧/已确认轨道/最多抽样帧数”；`agent/prompts/video.md` 增加视频模型微调/选择/回滚说明，模型工具（`get_model_state`/`get_training_status`/`start_training`/`select_model`/`rollback_model`/`set_model_automation`）可用且遵守确认卡片与媒体匹配限制。`configs/default.yaml` 增加 `model_memory.training.max_video_frames` 与 `video_group_frames`；新增 `tests/test_video_training.py` 覆盖帧级数据/分组/抽样/建集、确认触发自动训练/闸门绑定/任务解析/API 选项隔离/Agent 工具、适配器 delta 切换恢复与回退 |

### 3.22 视频逐帧/关键帧复核编辑（2026-12-21）

| 编号 | 需求 | 说明 |
|---|---|---|
| R76 | 视频帧级编辑（单工作台） | 不新增表、不迁移 schema，帧级修改直接落 `video_track_frame` 并维护 `video_track` 统计。`services/video_store.py` 新增 `frame_editor_payload` / `frame_editor_fingerprint` / `replace_frame_annotations` 及内部辅助：编辑器坐标统一为规范分析帧像素，服务端与源视频像素（bbox/polygon）互转；整帧 PUT 按 `track_id` diff，仅改当前帧观测，不改其他帧；原 `auto` 轨道被改框/改轮廓/删单帧/新增单帧后变 `edited`，其他来源保留并在 `meta_json.frame_edits` 记录帧号与计数审计；改类别仍按整条轨道生效；删除帧观测后重算 `start_frame/end_frame/frame_count/area_avg/score`，轨道无帧则软删除；没有 `track_id` 的新标注创建单帧 `source=manual`、`prompt='manual:frame'`、`track_key=manual:*` 轨道。mask 生命周期：几何未改保留原 mask；多边形 ≥3 点用 `utils/polygons.py::polygon_to_mask` + `utils/rle.py::encode` 生成分析分辨率 RLE 并保存源像素 polygon；仅改框清空 polygon/mask 存 bbox-only。乐观锁指纹含 `video_id/frame_index` 与当前帧观测（track/class/source/bbox/polygon/mask 摘要/尺寸），不一致返回 409。保存成功按变更发 `video_track_updated` / `video_track_deleted` 并调用 `video_tasks.notify_track_change` 触发训练检查；变化自动进入 `video_training_data.select_video_dataset` 与视频导出链路。API：`GET /api/videos/{id}/frames/{frame_index}/image`（规范分析帧 JPEG，缓存命中只读 manifest+stat，缓存生成按目录加锁）、`GET/PUT /api/videos/{id}/frames/{frame_index}/editor`（payload/整帧保存）；`video_schemas.py` 增加 `VideoFrameAnnotationIn`/`VideoFrameEditIn`；不提供独立复核队列端点。前端不设独立视频复核页：`App.tsx::ProjectReviewRoute` 对视频项目的旧 `/review` 链接重定向回工作台，`VideoWorkspacePage` 中间在「播放 / 编辑本帧」间切换，进入编辑暂停视频并复用 `EditorToolbar` + `AnnotationCanvas`，左栏当前帧标注复用 `AnnotationList`、类别管理弹窗复用 `ClassPanel`，轨道行「定位」「帧编辑」与 `?frame=` 定位，时间轴/帧导航切帧与退出前做 dirty 保存/取消，离开页面有 beforeunload 提醒，分析帧加载失败显示错误与重试；`editorStore` 扩展 `mediaKind/docKey/videoId/frameIndex/displayUrl/thumbnailUrl/refineEnabled/docMeta` 与 `loadVideoFrame`/视频帧保存分支，图片路径保持原行为，视频帧模式隐藏 SAM 点/框与 AI 精修。确认/取消确认保持轨道级并只在左侧轨道面板执行，帧保存只改当前帧几何/来源，不自动确认轨道；轨道级确认/改类/删除/恢复前若当前帧有未保存修改先保存再执行并刷新编辑器。第一版不做 tracker 重传播、轨道拆分/合并/关键帧插值、帧级独立类别或帧编辑页 SAM 精修。新增 `tests/test_video_frame_edit.py` 覆盖坐标换算/mask/帧级覆盖/清空 mask/多边形 RLE/来源与审计/乐观锁 409/删除单帧与删空软删/新增单帧轨道/训练数据指纹与导出预览联动/`notify_track_change` |

### 3.23 Agent 自动模式（2026-12-22）

| 编号 | 需求 | 说明 |
|---|---|---|
| R77 | Agent 自动模式（自动规划→标注→导出确认） | 会话级模式 `agent_session.mode`（`manual|auto`，默认 `manual`，SSE/API 面板可切换并持久化；`auto_running/waiting_task/waiting_training/auto_resume` 期间禁止切换/发新消息）。自动模式由服务端判定权限：`AUTO_APPROVE_ACTIONS`（`create_task` 含图片/视频/对比、`delete_annotations`、`delete_tracks`、`start_training`、`select_model`、`rollback_model`、`set_model_automation`）自动执行，`EXTERNAL_CONFIRM_ACTIONS`（`export_dataset` 写盘）及未知动作保持人工确认卡片；`ask_human` 在自动模式被拒绝并回灌提示，要求模型自行采用合理默认值继续。`AgentLoop` 抽取 `_execute_pending` 供手动确认与自动执行共用；`_run` 自动执行内部动作时写回实际 tool 结果、追加 `role=system` 自动执行回执（类别/范围/结果摘要，模型上下文以系统通知前缀承载）、发 `agent_auto_approved` SSE 事件；自动模式下在 `create_task`/`start_training` 产生异步任务时闭合 tool_call、写会话 `waiting_task`/`waiting_training` 与 `auto_wait_json` 并结束本轮，不在 LLM/HTTP 线程长等。新增 `services/agent_auto.py` 后台续跑器（`agent.auto_poll_seconds` 默认 2s，API lifespan `resume_pending` 启动）：轮询等待态会话，调用 `media.task_status`/`media.summarize_task` 或 `model_training.get_run` 判定任务/训练终态，后台任务结束或失败后通过 `session_guard` 调用 `AgentLoop.continue_auto` 追加系统通知并唤醒模型继续；核心自动流程为计划文字→自动建任务→等待完成→汇总→调用 `export_dataset` 生成导出确认卡片并挂起等待用户点击确认（确认前不写盘）。API 新增 `PUT /api/agent/sessions/{id}/mode`；`/cancel` 在等待态清除等待并提示后台任务仍在运行（不取消 worker 任务本身）；启动时 `auto_running` 会话转入 `auto_resume` 并在系统提示“检查任务/标注/导出历史后再继续”，连续恢复中断超过 2 次则停下提示，避免循环。前端 `AgentPanel` 增加手动/自动切换、自动状态条（执行/等待任务进度/训练/恢复）+ 停止按钮、自动态会话轮询（刷新续跑后的消息与导出卡片）、系统自动回执紧凑样式；导出确认卡片保持原交互绝不自动点击；手动模式既有确认卡片/幂等/取消行为不变。`agent/prompts/system.md`、`video.md` 增加模式说明，上下文末尾按模式注入自动模式规则；`configs/default.yaml` 增加 `agent.auto_poll_seconds`。自动模式提示词与训练完成通知明确：用户要求「微调模型后重新标注」时，训练完成后先检查闸门/模型绑定（必要时自动切换）并创建重新标注任务，等重新标注任务完成后再生成导出确认卡片，不得训练完直接导出旧标注；任务失败/取消的完成通知明确要求不导出旧标注并先如实汇报，训练通知摘要从 `classes_json/metrics_json` 读取类别与指标；自动执行动作期间用户点停止时不进入自动等待/续跑。自动模式下 `ToolContext.session_mode` 使工具 schema 去掉 `ask_human` 并把 `create_task`/`start_training` 等动作描述改为“自动批准，不要等待用户确认”，探测/推荐结果附自动模式提示；若模型仍只用文字反问“是否建立全量任务”，`AgentLoop._run` 识别后追加系统提醒并自动继续（最多 2 次），避免没有工具调用时停在 active。新增 `tests/test_agent_auto_mode.py`（9 项）与 `tests/test_video_backend.py` 自动视频续跑用例，覆盖模式 API/持久化、手动回归、自动建任务等待/续跑/导出确认、ask_human 拒绝、内部动作白名单、导出永不自动、训练等待续跑、取消等待、启动恢复与重试上限、视频等待续跑 |
| R78 | 长视频可靠性、分析网格修正与播放代理加固 | **长视频标注（外部 SAM3）**：`sam3-main` 帧加载由全量预载线程改为按需 LRU 帧加载（`AsyncImageFrameLoader` 默认缓存 8 帧，`SAM3_IMAGE_FRAME_CACHE_SIZE` 可调 1~64，仅缓存 CPU fp16 帧；文件名按末尾数字排序支持 `frame_000001.jpg` 与裸序号），避免 1 小时级别视频一次性占用数十 GB 显存；`Sam3TrackerPredictor`/`Sam3TrackerBase`/`Sam3VideoBase` 去除硬编码 `.cuda()` 并传播 `offload_state_to_cpu`，`init_state`/`reset_state` 保留/恢复特征缓存 offload 标记。适配器默认 `async_loading_frames=True`、`offload_video_to_cpu=True`、`offload_state_to_cpu=True`（`worker.video.*` 可配，`frame_cache_size` 通过环境变量传入帧加载器），`start_session` 显式传 offload 标志。分析帧数保护：`worker.video.max_analysis_frames` 默认 6000（0=不限），`worker/video_pull.py` 准备帧前按计划帧数、生成后按实际 manifest 帧数校验并给出中文可操作错误；`/api/config` 返回上限与代理推荐阈值。**分析网格**：`compute_analysis_plan` 以 `max(1, floor(span*fps+0.5))` 与 ffmpeg 实际帧数对齐；`analysis_fps=source` 且超上限时自动降低 fps 保持完整时长（`fps_adjusted=True`），显式 fps 超上限时截断 `end_sec` 到实际覆盖终点（`truncated=True`），返回 `requested_analysis_fps`/`requested_end_sec`/`requested_frame_count`/`coverage_sec`。新增 `POST /api/video-plan-preview` 返回规划网格、是否超限、估算磁盘、代理建议与警告，导入对话框实时展示预计帧数/分辨率/覆盖范围/源时长/估算空间/截断与降帧提示。**播放代理**：`video_media.proxy_recommended` 在源视频不可播、时长 ≥300s 或体积 ≥256MB 时建议代理，`decorate_playback` 返回 `proxy_recommended`/`proxy_recommend_reason`；`_warm_video_media` 在 `proxy_mode=auto` 下按建议触发代理；API 启动 `backfill_recommended_proxies` 为既有长/大视频补排代理（跳过已有代理、失败、`never` 与源缺失）；`VideoStage` 在源视频可播但建议代理时也显示「生成加速代理/重新生成加速代理」，代理就绪从源切到代理时保持播放意图。**播放/定位稳健性**：`VideoStage` 增加 `playingRef`/`pendingSeekRef` 与 `applyVideoSeek`（目标时间限制在媒体时长之前、只在需要时赋值），暂停同步 effect 不在播放/seek 中回写，`onSeeked` 仅认领先的 pending 目标（超时 2s 作废），`onEnded` 不无条件跳最后一帧，`onPause`/`onTimeUpdate` 忽略 seek/pending 过程，`timeToFrame` 用 1e-3 帧容差；`VideoTimeline` 按实际 `analysis_frame_count/analysis_fps` 计算覆盖终点，轨道/播放头百分比 clamp，显示覆盖范围与截断警告并保护末端点击。新增测试覆盖网格修正/fps 自动降级、代理推荐与启动回填、规划预览与 worker 帧数保护、外部懒加载 LRU 帧加载器；全量后端 pytest 472 通过，前端 typecheck/build 通过。部署时需要把修改后的外部 `sam3-main/sam3/model/*.py` 同步到 worker 容器 `/opt/sam3-main/sam3/model/`（或重建镜像），再重启 API 与 worker |
| R79 | 视频多文件选择与任务失败诊断回复 | **创建视频项目多视频选择**：`FolderPickerDialog` 在视频模式下列出当前文件夹的视频文件（单选 radio、名称/大小、点击选择），单个视频自动选中，多个视频必须选中一个后才能点击「选择所选视频」；`FolderPickInfo.file_path` 回传所选文件，`ProjectsPage.loadFolder` 保留该选择并在新建弹窗文件列表同步高亮，`POST /projects` 仍只接受该单文件路径且目录含多视频时不会隐式导入；当前文件夹无直接视频时提示进入子文件夹或选择文件夹递归查找唯一视频。**标注失败诊断**：图片/视频任务摘要新增 `error`（包含首个失败作业错误）、`all_failed`（全部作业失败）与 `job_errors`（失败作业样例含 job/图片或视频 id/stage/error），部分/全部失败收尾时任务 `error` 写入具体作业错误摘要；`services/agent_auto._task_notification` 对 `all_failed`/`failed` 明确要求不得调用 `export_dataset`，必须结合 `error`/`failure_reasons`/`job_errors` 分析根因并给出可执行的排查、修复与重试建议；部分失败区分成功与失败结果，仅成功结果可用时才允许导出，训练失败同样要求分析原因而不声称已切换模型；`AgentLoop` 自动模式上下文、`agent/prompts/system.md`、`video.md` 增加失败汇报规范。前端 `TaskResultCard` 对全部失败/取消显示专用失败卡片（错误、失败原因统计、失败作业样例、无可用新结果提示，以及「让 Agent 分析失败原因」「重试失败任务」按钮），不再显示正常流程的导出/继续按钮；部分失败显示部分失败警告与失败原因并支持让 Agent 分析原因/重试；`AgentPanel` 支持重试后恢复任务轮询。新增 `test_video_browse_lists_files_and_explicit_choice_creates_project`、`test_video_failed_task_summary_and_auto_notification_guide_diagnosis`、`test_auto_mode_failed_task_notifies_root_cause_and_no_export`；全量后端 pytest 475 通过，前端 typecheck/build 通过，Firefox headless 验证多视频弹窗可直接选择第二个视频并回填弹窗 |

### 3.24 无 LLM 时的人工交互标注降级（2026-12-25）

| 编号 | 需求 | 说明 |
|---|---|---|
| R80 | 无 LLM/VLM 时的人工交互标注入口与直接建任务 | **入口条件**：`AgentPanel` 仅在 `/api/agent/health` 返回不可用（`available=false`，如未配置 LLM key）时，在原有「Agent 不可用」与 API 提示下显示「是否进入人工交互流程？」及「进入人工交互流程」按钮；配置齐全但服务不可达（`available=true && reachable=false`）时在既有不可达告警旁提供「改用人工交互流程」按钮；Agent 正常可用时不改变原有对话入口。人工流程状态为 `AgentPanel` 本地 `manualFlow`，不创建 Agent 会话、不写聊天记录；健康检查继续每 4 秒探测，但只用于恢复提示，绝不自动切走表单；期间 Agent 恢复可用时在面板顶部显示不打断编辑的提示与「切回 Agent」按钮，用户手动切回后才恢复/创建 Agent 会话。**人工参数表单**：新增 `ManualAnnotationPanel`（复用 `.plan-*` 字段与视觉样式），进入时调用 `GET /api/projects/{id}` 读取项目类别/图片数/视频元数据并预填已有类别（`name_en` 为空时用类别名兜底），加载失败可重试；图片表单含类别行（类别名、英文提示词、类别级置信度、同义词、负向词）、任务级置信度（默认 0.35）、处理张数上限（留空=全部）、高级 NMS（IoU 0.6/包含度 0.85/跨块合并 0.15）、分块放大、精确边缘，显示已索引图片数与将处理张数，无图片或参数非法时禁用开始；视频表单含类别行、任务级置信度、提示帧（默认取视频工作台当前播放分析帧并夹在 `0..analysis_frame_count-1`）、最小轨道帧数（默认 3）、传播方向（auto/both/forward/backward）、替换已有自动轨道（默认开），显示视频名/时长/分析帧率/规范帧数；明确提示人工模式不做抽样探测/拼图预览（图片用小批量上限试跑，视频分析网格在导入时固定）。**直接建任务**：不新增后端接口，填写后前端构建现有 `TaskSpec`（`intent=annotate`、`images.source=""` 复用项目已索引图片与可选 `limit`、类别、`method` 文本提示/置信度/NMS/tiling/precision、`granularity=mask+polygon`、`verification.enabled=true, level=basic, vlm=false, zero_detection_retry=true`）或视频 `VideoTaskSpec`（`video_ids=[video.id]`、类别、`method` 的提示帧/置信度/最小轨道帧数/传播方向/替换自动轨道），调用现有 `POST /api/projects/{id}/tasks` 并携带表单指纹变化即重置的 `Idempotency-Key`；提交中禁用按钮，错误显示在表单内。**任务进度与结果**：创建成功后进入任务视图，每 2 秒轮询 `GET /api/tasks/{id}` 与终态 `GET /api/tasks/{id}/summary`，可 `POST /api/tasks/{id}/retry` 重试失败作业；抽出共享 `TaskResultCard` 并增加 `mode="manual"`，隐藏所有 Agent 专属动作（「让 Agent 分析失败原因」、满意继续全量、Agent 重试/反馈、让 Agent 检查/清理轨道等），保留结果统计、刷新、失败原因统计/失败作业样例/重试，全部失败时不显示正常导出引导，部分失败保留导出成功结果与重试并给出人工排查说明；成功可跳转复核页（图片）/工作台轨道（视频）/导出页，并提供「调整参数再建一个任务」；人工任务仍出现在工作台任务列表与历史。**布局与范围**：人工面板独立滚动区（`.manual-panel-body`）保证底部「开始标注/开始视频标注」按钮始终可见；`.plan-fields`/`.plan-class-row` 网格使用 `minmax(0, 1fr)` 且输入框 `width:100%/min-width:0`，类别同义词/负向词成组跨列，窄右栏无横向溢出；不实现人工模式抽样探测/拼图预览，不改后端任务创建、worker 与 SAM3 适配器。新增 `tests/test_manual_fallback.py::test_manual_image_task_spec_creates_task_without_agent` 与 `tests/test_video_backend.py::test_manual_video_task_spec_creates_task_without_probe_or_agent` 验证两类人工 spec 直接建任务、图片 `source=""`+`limit` 复用项目图片、视频不要求 probe 且只排队一个 `video_job`、幂等重放不重复建任务、全程不产生 Agent 会话；隔离无 LLM/VLM（`VISION_ENABLED=false`、未配置 key）API+GPU worker+Vite preview 用 Firefox headless 验证图片/视频表单、真实 SAM3 任务执行与结果卡、失败卡、可达性告警入口、Agent 恢复提示保留表单与手动切回、窄视口滚动/按钮可见与无横向溢出 |

### 3.25 导出请求超时与完成提示修复（2026-12-25）

| 编号 | 需求 | 说明 |
|---|---|---|
| R81 | 导出预览/导出请求不再被 10s 超时误杀，完成后有明确提示 | **根因**：前端 `api/client.ts::request` 把 10s `GET_TIMEOUT_MS` 的 AbortController 定时器也套在 POST 请求上，导出预览、导出执行、导出前质量检查等耗时超过 10s 时客户端中断并显示「请求超时（10s）」，但服务端其实继续完成了导出；同时 `api/exports.py::_build_snapshot` 在预览和所有格式导出时都读取每张有标注图片的 mask 文件，慢盘/大项目下预览耗时可达十余秒，进一步触发超时；导出成功后页面缺少全局完成提醒，客户端已超时时也不会展示结果。**修复**：`request` 改为仅 GET 默认 10s 超时 + 最多 3 次重试，非 GET 默认不设总超时，新增 `RequestOptions.timeoutMs` 供个别调用显式覆盖；图片/视频导出预览 POST 显式设置 120s 超时并使用 `AbortController`，选项变化/组件卸载时取消旧预览并忽略 abort 错误，避免过期响应覆盖新预览；导出执行 POST 不设总超时，等待服务端返回真实结果；导出完成在页面右下角固定显示可关闭的「导出完成：<输出目录>」通知（`role=status`/`aria-live=polite`，样式 `.export-done-notice`），结果卡片 `result-box` 同步显示并自动滚入视野，新一次导出开始时清空旧结果/旧通知，历史列表刷新失败不影响成功结果展示；图片导出页与视频导出页/`VideoExportPanel` 同步处理。后端 `_build_snapshot(..., load_masks=True)` 增加开关：预览一律 `load_masks=False`；实际导出仅 `yolo-segment`/`coco` 读取 mask（其余 yolo-detect/voc/labelme 只用框/类别/多边形，不读 mask），保留 `yolo-segment` 的 mask→polygon 回退与 COCO 的 RLE/面积语义。GBA 项目（425 图/274 标注/161 个 mask 文件）实测预览由 14.69s 降至约 0.36s（`_build_snapshot` 0.026s）。**测试**：新增 `tests/test_export_roundtrip.py::test_preview_and_non_mask_formats_skip_mask_reads`（预览与 yolo-detect 导出不调用 `read_masks`，COCO 仍读取并写 RLE）；导出相关回归 38 项通过；前端 typecheck/build 通过；以延迟 12s 的 stub API + Vite preview + Firefox headless 验证预览 ~11.1s 返回、导出 ~12.1s 完成，无「请求超时」，右下角显示「导出完成：<目录>」通知、结果卡显示输出目录且按钮恢复「开始导出」。注意后端 mask 跳过优化需要重启 API 进程后生效；前端超时/通知修复刷新页面即生效 |
### 3.26 Agent 自主性阶段 0：标注修订、反馈与策略账本（2026-12-26）

| 编号 | 需求 | 说明 |
|---|---|---|
| R82 | 标注修订历史、人工反馈与策略实验账本（图片+视频全链路） | **数据表（SQLite v13）**：新增 `annotation_revision`（项目/媒体/目标类型/图片或视频与帧号、`operation`、`actor`、`task_id`、`session_id`、`review_id`、阶段 1 预留 `change_set_id`、`reason_code`/`note`、前后逻辑快照 `before_json`/`after_json`、差异摘要 `diff_json`、`meta_json`）、`annotation_feedback`（按修订+`kind` 聚合，含 `count`、`from_class_id`/`class_id`、`source`、原因和示例）、`strategy_trial`（任务级策略参数、样本指纹、进度/结果、修订与反馈统计）。**修订覆盖**：图片人工整图保存、PATCH、删除/恢复、worker 自动回写、丢弃任务结果、对比采用、导入激活，以及 Agent/质量删除等写入口；视频自动轨道替换、交互新增轨道、逐帧保存、轨道改类/验证/删除/恢复。修订记录与标注变更在同一 SQLite 事务内提交，保留既有 `manual/edited/verified/imported` 保护语义。**语义差异与反馈**：按稳定 id（同一行/track_id）或 bbox IoU≥0.5 贪心匹配生成新增、删除、串类、边界修改、框修改和未变化计数；人工来源（保存/逐帧编辑/删除/恢复/对比采用）派生 `missed_detection`、`false_positive`、`class_confusion`、`boundary_adjust`、`box_adjust` 聚合反馈，自动回写/丢弃任务结果/导入/质量去重默认不派生人工反馈；复核 `accepted/fixed/ignored` 写入 `confirmed/marked_fixed/ignored` 反馈（`source=review`，不伪造内容修订）。标注保存/PATCH/删除/恢复、复核与视频帧编辑/轨道 PATCH/删除/恢复 API 增加可选 `reason_code`/`note`（向后兼容，前端暂不展示）。**策略账本**：任务创建/完成/取消/丢弃/状态轮询时同步 `strategy_trial`，记录规范化策略参数、校验后的样本数量/指纹/视频 id、review 状态统计、修订与反馈统计。**读取与评测**：只提供内部查询函数与 `scripts/annotation_feedback_report.py`（文本/JSON，支持项目/任务/媒体/时间过滤与 `--refresh-trials`），不新增公开 API/前端界面；固定回归评测沿用 `scripts/bench_regression.py`，`scripts/bench_metrics.py::feedback_metrics` 增加修正构成、复核接受率/修正率等口径。**边界**：快照只存逻辑标注（bbox/polygon/source/model/prompt 等），不复制 mask 像素；视频自动轨道替换只存轨道摘要；像素级回滚、规则自动生成和 ChangeSet 留待阶段 1+；导入激活按项目级摘要事件记录（不复制逐图大快照） |

---

## 4. 非目标

- 不做在线图片上传/云盘同步：图片必须在 API 所在机器的允许目录内；
- 不做通用标注平台（不覆盖文本、音频；视频仅支持独立视频项目的目标跟踪/轨道复核/导出，不做图片+视频混合项目、一项目多视频；视频支持轨道级复核与逐帧/关键帧框/多边形/单帧增删的覆盖编辑，第一版不做 tracker 重传播、轨道拆分/合并/关键帧插值、帧级独立类别或帧编辑页 SAM 精修；Agent 视频首版覆盖主流程与轨道复核清理，不包含 VLM 轨道复核；交互拉框/加点仍在前端画面完成）；
- 不替代人工做最终确认：自动标注和视觉结论都只是「证据」；
- 不承诺全自动零复核：低置信/遮挡/边界样本仍需要人看；
- 模型记忆权重管理仍处于离线验证阶段：阶段 0 的模型动物园、项目套件与 oracle
  资产只用于实验和后续阶段验收，不改变生产默认绑定（仍为基座）与推理行为。
- 阶段 1 起项目默认绑定基座并支持手动绑定 delta；默认配置开启自动训练（达到门槛后
  自动入队，仍受冷却/配额/指纹去重约束），自动路由/自动回滚默认关闭，可由 Agent
  调整开关；delta 只接受 safetensors 安全格式，加载失败回退基座。
- 阶段 2 影子路由只产出推荐和指标，不自动修改项目绑定，也不在界面展示；
  自动切换要等阶段 3 的 probe 闸门评审通过后开放。
- 阶段 3 起仅有已复核/导入标签 ≥40 张且 probe 验收集通过的项目才自动绑定
  adopted 非 provisional delta；embedding 只做推荐解释；关闭开关只停止自动
  变更，不自动改回当前模型。
- 阶段 4 训练以图片级确认为准：verified/imported 或含人工标注的整图全类别 bbox
  入训（复核接受的 auto 框算标注，纯 auto 未确认图排除，polygon/RLE 不训练）；
  一次训练一个项目多类 delta，覆盖类别取训练集出现类别、图中缺失类作负样本；
  尊重导入 split 且 test 永不训练，按图片/序列分组防泄漏，单独 gate 验收集；
  项目级已确认图片 ≥100 且开关开启自动排队（默认开启自动触发，也可用开关关闭或
  手动提前），独立 runner 单并发执行；按类别 gate，通过类别绑定同一 model_id，
  未通过/样本不足保持原绑定。
- 阶段 4 模型微调、选择、回滚和自动绑定/训练开关全部通过 Agent 工具完成
  （`get_model_state` / `get_training_status` / `start_training` / `select_model` /
  `rollback_model` / `set_model_automation`）；有副作用的操作必须先生成确认卡片，
  用户确认后才执行，模型 id 只能取 `get_model_state` 返回的可用选项。
  前端不提供手动模型操作按钮/下拉：工作台只通过轻量 `model-display` 接口显示
  当前标注模型与来源，项目列表不再显示全局自动开关；导入统一为一个“导入数据”
  入口：新图+标注一次完成，已有图只导标签，无标注目录只加图片。
- 阶段 4 微调就绪提示：当项目已确认图片数达到可微调条件（`training.can_manual`
  为真，且没有排队/训练中任务、同一数据指纹未训练过）时，工作台模型栏和复核页
  显示“已确认 X 张，已达到模型微调条件，可询问 Agent 开始模型微调”提示；
  数据来自 `GET /api/projects/{id}/training-hint`，不满足条件、训练中或已完成
  同指纹训练时不显示。
- 阶段 4 共享模型需显式授权，目标项目必须用自己的数据按类别重新过 probe 闸门并
  通过数据重叠检测；撤回后所有绑定回退基座；GC 仅删除无引用且超保留期的产物，
  删除前归档审计。
- 视频模型训练仅使用人工确认轨道（`verified/manual/edited/imported`）的帧，
  自动轨道不入训；默认最多抽样 200 帧进入训练，按连续时间段 `video_group_frames`
  分组避免相邻帧泄漏；视频 delta 热切换仅支持单 GPU 视频 predictor，多 GPU
  (`world_size>1`) 报错回退基座；视频项目暂不启用影子路由，跨项目共享视频模型
  仍受媒体匹配与目标项目按类 probe 闸门约束（无视频自动 probe 链路时不会自动绑定）。

---

## 5. 约束与假设

| 约束 | 影响 |
|---|---|
| 数据边界：外部手动、内部 Agent（产品约束） | 跨系统边界的数据交互（导入图片/标签/数据集、导出产物、引入外部模型文件、读写项目根目录之外的文件等）必须由用户在界面显式点击按钮发起并确认，Agent 只提供说明和参数建议，不得自动执行；导出由 Agent 生成确认卡片（只预览不写盘），必须由用户点击卡片确认后才真正写盘。系统内部已有数据（项目图片、标注、复核队列、任务、模型绑定与训练记录）的查询和操作通过 Agent 对话与工具完成，其中有副作用的动作（建任务、删标注、训练、切换/回滚模型、修改自动化设置等）仍须确认卡片由人确认 |
| 自动标注依赖 GPU（SAM3） | API 可以在无 GPU 机器跑，但 worker 必须有 NVIDIA 显卡；视频项目另需 ffmpeg/ffprobe，SAM3 视频预测器显存占用较高，建议单独 GPU/worker，多类别串行传播 |
| 导入 v0.2 为同步接口 | 默认上限 10 万条 / 512MB；超出需拆分或调大 `imports.max_*` |
| 视觉能力依赖第二个 GPU 服务 | embedding + VLM，显存不够时会降级/不可用 |
| SQLite 单机数据库 | 适合中小规模；多写进程会锁 |
| 图片按本地路径索引 | 换机器/换路径要重新索引；网页不能直接上传 |
| 公网部署需要额外门卫 | 代码没有应用层登录，必须由 Caddy/Nginx 做 TLS + 鉴权 |
| 类别名可变但历史任务保留原名 | 改名会同步未完成任务并把旧名留作同义词；已完成任务的 spec/历史记录不回溯改名 |

---

## 6. 验收标准

### 6.1 功能验收

| 场景 | 标准 |
|---|---|
| 端到端 | 建项目 → 索引 → 建任务 → worker 标注 → 读回 → 导出，全链路通过 |
| 人工标注 | 画框/多边形/SAM/精修/撤销/保存均可用 |
| Agent | 能完成探测、计划确认、建任务、进度汇报、复查 |
| 导出 | 5 种格式产物坐标/类别/划分合法 |
| 复核 | 低置信/零检出能进入队列并被人处理 |
| 导入 | COCO/YOLO 标签导入后，类别、bbox、polygon、负样本图统计正确；失败批次不可见 |
| 对比 | Agent 对话发起对比任务，能产出 added/missing/modified/class_changed/unchanged；差异统一进入现有复核队列 |
| 导出检查 | 导出前自动做重复/嵌套检查，发现问题先提醒用户；顶栏无独立“检查重复”入口 |
| 逐实例决策 | 采用新/保留原/两者都留/删原标注均落到正式标注；导出只含最终 active 标注 |
| 完成对比 | 未处理差异按弹窗选择收尾（默认保留原）；候选行与候选 mask 被清理，差异记录和统计保留；回到工作台看到最终标注 |
| 对比决策速度 | 单条决策 1 次请求；「本图全部采用新」100 条 <200ms（2026-11-25 实测 41ms） |
| 视频项目 | 新建视频项目（选文件夹后单选一个视频 + 参数）→ 主页独立视频卡片 → 代理/缩略图/分析帧就绪（不可播源代理生成期间显示生成中、ready 后无需刷新自动可播并可 seek/重试）→ 左轨道/中播放器/右 TaskProgress+Agent 工作台 → 有 LLM 时 Agent 对话探测→计划卡确认→视频任务（多类）；无 LLM 或服务不可达时在 Agent 不可用提示/不可达告警处进入人工交互流程→填写视频参数表单直接建 SAM3 视频任务 → 结果卡统计（人工模式不显示 Agent 动作）→ 轨道查询/确认/改类/删除确认卡/恢复与交互框/点新增 → 三种导出预览/确认执行/历史可见；旧独立添加视频/手动建任务按钮入口仍移除，仅保留降级人工交互入口 |
| 视频导出 | COCO-Video JSON 的 videos/images/annotations 结构与 RLE/polygon 合法且 `split=all`；帧数据集可被现有导出器回读；overlay MP4 可解码；单视频不划分且无 split 字段；预览不写盘、文件名/产物树与实际一致 |
| 视频 Agent | 视频 `folder_stats`/抽样帧 `probe_prompt`（拼图/统计/无分块）→ 无探测 `create_task` 被拒 → 计划卡确认建任务 → 统一任务摘要 → 轨道工具范围校验/删除确认/恢复 → 视频导出确认卡执行/历史字段 → 视频系统提示词与上下文；图片 Agent/导出/工具回归不变 |
| 流式输出 | Agent 文本回复逐段 SSE 增量到达（`delta`），工具阶段事件可见，停止按钮可中断生成，最终落库消息与 `done` 一致 |
| 标注读取优化 | 打开带 mask 图片先出现框/轮廓再补 mask；`/masks` 过滤孤儿且保存后下标正确；Worker 解码与缓存生效、回退可用 |
| 回归评测 | `scripts/bench_regression.py` 能构建固定 2000 张清单（含 LLVIP VOC GT）、跑纯 SAM3 基线、走 Agent 计划确认跑 9 类，并把 9 类指标 + 变更/状态写入 `data/benchmarks/<run_id>/`；2026-12-14 当前 Agent 全量跑通（`20261214-142004_agent`，状态 improved） |
| 续跑与状态 | 中断后用 `--reuse-project --skip-existing` 续跑，任务按「类别 + 图片集」复用；状态含 improved/mixed/ok/regression，精确率降 ≥0.05、修正率升 ≥0.02 也视为 regression |
| 人工修正率 | 按实例匹配 IoU≥0.5、完全正确≥0.9 估算 (补标+删除+微调)/(GT+误检)，作为人工成本上限 |
| 修订与反馈 | 图片人工保存/PATCH/删除恢复、worker 回写、丢弃任务、对比采用、导入激活及视频帧编辑/轨道操作均能查到修订与前后差异；人工保存/帧编辑/复核产生按 kind 聚合的反馈；人工标注保护、任务与导出流程无回归 |

### 6.2 质量基线（历史评测，非回归基线）

> 旧 Cityscapes 评测项目 / gqyyz 实验项目已在固定回归集建立时清理；
> 当前随代码维护的基线见 `docs/spec/benchmarks.md`。

| 数据集 | 指标 | 结果 |
|---|---|---|
| Cityscapes val（6 张、125 个 thing） | micro IoU / precision / recall | 0.8678 / 0.9046 / 0.9552 |
| gqyyz test2「水」（591 张） | micro IoU / precision / recall | 0.9669 / 0.9951 / 0.9715 |

### 6.3 性能基线

- 2080 Ti / fp16：约 3~4 秒/张（standard，未开 tiling）；
- 591 张全量任务：约 35~41 分钟；
- 2 核 2G 云服务器只做门卫，不跑 API/GPU。

---

## 7. 术语

| 术语 | 含义 |
|---|---|
| 项目 | 一个根目录 + 类别 + 标注的集合；`media_type=image`（图片）或 `video`（视频，一视频一项目） |
| 规范分析帧 | 视频导入时确定的统一分析网格（fps/分辨率/时间范围/最大帧数），自动跟踪、交互新增与导出共用 |
| 视频轨道 | 同一目标在多个规范分析帧上的 bbox/mask 序列；自动或手工来源，复核以整条轨道为单位 |
| 任务 | 一次批量标注的 TaskSpec，拆成按图 job |
| 探测（probe） | 抽样几张图试跑，拿统计数字和拼图 |
| 复核 | 系统挑出可疑图片，等人处理 |
| Agent | 用 LLM 编排工具、生成计划、汇报结果的对话层 |
| 视觉能力 | embedding 打分 + VLM 看图，给 Agent 提供文字化证据 |
| 导入批次 | 一次 COCO/YOLO 导入，记录源路径、类别映射与统计 |
| 原标注 / baseline | 导入标签 + 用户后续编辑/手工新增的非 auto 标注 |
| 候选 | 对比任务的新推理输出，未采用前不进入正式标注 |
| 对比任务 | 用选定类别重新推理并与 baseline 逐实例匹配的任务 |
| 疑似漏检 / 疑似误检 | missing / added 的展示文案，表示算法证据而非真值 |
