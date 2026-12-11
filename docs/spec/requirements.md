# Annotate_ag 需求文档

> 版本：0.2.12（2026-12-11）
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
| R18 | 流式输出 | Agent 逐 token 推送；当前是同步返回 + 停止按钮 |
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
| R28 | 固定回归评测集 | 450 张四数据集（Cityscapes 150 / gqyyz 100 / yz_seg 100 / YZ检测 100）、8 个代表类，seed=42 抽样后清单固定；指标：实例召回/精确率@0.5、像素 micro IoU、零检出率、复核命中率/召回率、人工修正率 |
| R29 | 纯 SAM3 基线 + Agent 候选 | 第一次跑纯 SAM3 固定基线（不经过 Agent），写入 `benchmarks/baseline.json`；之后每次改动走 Agent 多轮对话 + 计划确认的完整流程，结果与基线比较并记录到 `docs/spec/benchmarks.md` |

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
| R36 | 模型接口可本地部署 | Agent 的 LLM 层对 OpenAI 兼容服务通用（vLLM / SGLang / LM Studio / ollama `/v1`）：`auth_required` 控制是否校验 key（本地可用 `EMPTY`），`supports_json_mode` 控制是否发 `response_format`，`tool_choice` 与 `extra_body` 可按服务配置；健康检查区分「配置完整」与「服务可达」，Mem0 事实抽取跟随 `llm.default`（可用 `MEMORY_LLM_*` 覆盖）；`smoke_llm.py` 不再以 `has_key` 提前退出 |

### 3.9 按需加载与长会话（2026-12-07）

| 编号 | 需求 | 说明 |
|---|---|---|
| R37 | 模型按需加载 | 默认不在 API 启动、打开 Agent 面板或聚焦输入框时预热 SAM3/VLM；只有真正调用 probe/视觉工具时才加载。纯文本问答不占额外显存；`agent.warmup_on_startup: true` 与 `POST /api/agent/warmup` 保留为显式提前加载入口 |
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
| R47 | 单图耗时可拆解、可比较 | `annotate_image` 记录 `decode/load/encode/text/grounding/postprocess/nms/preprocess/serialize` 各阶段耗时与 `grounding_calls`，随 `job.result_json` 落库；`GET /api/tasks/{id}/timing` 聚合引擎 s/图、墙钟 s/图、p50/p90、阶段占比、encoder 缓存命中率。回归评测把 `s/图` 写进报告与运行历史（旧 run 显示 `—`）。耗时指标只做报告，**不参与** improved/regression 状态判定；不改变任何检出结果 |

### 3.13 逐类别推理参数（2026-12-11）

| 编号 | 需求 | 说明 |
|---|---|---|
| R48 | 每类可独立设置 confidence / NMS | `ClassSpec` 增加可选 `confidence` / `nms_iou` / `nms_containment` / `nms_seam_containment`，`None` 继承 `MethodSpec`；worker 按类解析并传入 `annotate_image`，同义词兜底同样生效；`job.result_json.timings.class_params` 记录每类有效值，worker 额外返回 `class_presence`。Agent/计划卡片逐类可编辑，缺省 confidence 用该类 probe 建议，`method.confidence` 写各类最小值仅作旧消费方兼容；逐类复核校准写入 `classes[].review`，复核分按类计算后取最大值合并、计数信号求和。旧任务/旧 spec 行为不变，对比任务仍使用任务级参数 |

### 3.14 会话/工具/记忆加固与类别改名（2026-12-11）

| 编号 | 需求 | 说明 |
|---|---|---|
| R49 | Agent 会话预算与工具时限 | 单轮会话累计 `prompt+completion` token、工具调用数、墙钟，分别受 `agent.max_tokens` / `max_tool_calls` / `max_seconds` 限制（0=不限）；超限后停止并返回明确原因 `stop_reason`，把当前回复里未执行的 tool_call 全部补成结构化错误，历史保持合法。每次工具调用另受 `agent.tool_deadline_seconds` 整体时限约束；probe/export/VLM 在步骤之间检查 deadline，不杀线程；HTTP 请求有显式 connect/read 超时，worker 不可达时返回结构化 `{ok:false,error}`；VLM 超时返回部分结果并标 `stopped=deadline` |
| R50 | 类别改名全项目同步、导出名可改 | `PATCH /api/projects/{project_id}/classes/{class_id}` 修改名称/英文名/颜色/同义词；同项目类别名唯一，旧名自动进入 `synonyms`，运行中 worker 的旧 `class_name` 仍归到同一类别；pending/running 任务的 `spec_json` 同步替换类别名。工作台图例双击可改名；导出 `ExportIn.class_names` 支持 class_id→输出名覆盖，只影响本次 `classes.txt`/`categories`/各类 writer，不改项目数据 |
| R51 | 幂等 stale-running 回收 | `idempotency.begin()` 读到 `running` 且 `updated_at` 超过 `agent.confirm_stale_seconds`（默认 300s）时，在同一事务内删除并重新占坑；进程 kill -9/重启后同一确认卡片可在 5 分钟内恢复，正常 running 仍返回 409 |
| R52 | 长期记忆的两个安全边界 | 模型调用失败（`out.error` 非空或失败前缀文案）的回合不写 Mem0；`delete_agent_memory` 删除前用当前项目的 `memory_user_id` 校验 `memory_id` 归属，A 项目不能删 B 项目记忆 |

---

## 4. 非目标

- 不做在线图片上传/云盘同步：图片必须在 API 所在机器的允许目录内；
- 不做通用标注平台（不覆盖视频、文本、音频）；
- 不替代人工做最终确认：自动标注和视觉结论都只是「证据」；
- 不承诺全自动零复核：低置信/遮挡/边界样本仍需要人看。

---

## 5. 约束与假设

| 约束 | 影响 |
|---|---|
| 自动标注依赖 GPU（SAM3） | API 可以在无 GPU 机器跑，但 worker 必须有 NVIDIA 显卡 |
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
| 回归评测 | `scripts/bench_regression.py` 能构建固定 450 张清单、跑纯 SAM3 基线、走 Agent 计划确认跑 8 类，并把 8 类指标 + 变更/状态写入 `docs/spec/benchmarks.md`；2026-11-26 首次 Agent 候选已跑通（状态 mixed） |
| 续跑与状态 | 中断后用 `--reuse-project --skip-existing` 续跑，任务按「类别 + 图片集」复用；状态含 improved/mixed/ok/regression，精确率降 ≥0.05、修正率升 ≥0.02 也视为 regression |
| 人工修正率 | 按实例匹配 IoU≥0.5、完全正确≥0.9 估算 (补标+删除+微调)/(GT+误检)，作为人工成本上限 |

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
| 项目 | 一个图片根目录 + 类别 + 标注的集合 |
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
