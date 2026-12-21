# Annotate_ag 功能与测试文档

> 版本：0.2.21（2026-12-21）
> 本文同时回答两个问题：**现在有什么功能**、**怎么验证它没坏**。

---

## 1. 功能总览

| 模块 | 功能 | 入口 | 状态 |
|---|---|---|---|
| 项目 | 创建、索引、重命名、重新索引、删除；卡片显示已处理/总数与有标注数 | 首页项目卡片 | ✅ |
| 图片 | 网格、缩略图、原图、拼图；当前图片只读预览 | 工作台 | ✅ |
| 手动标注 | 框、多边形、改类别、删除/恢复、撤销重做 | 复核页编辑画布 | ✅ |
| SAM 交互 | 点提示、框提示、AI 精修选中 | 复核页画布 / 标注列表 | ✅ |
| 任务完成提醒 | 运行中显示进度条；完成后改为一次性可关闭提醒 | 工作台 | ✅ |
| 批量标注 | 文本提示、tiling、precision、同义词兜底 | 任务 / Agent | ✅ |
| Agent | 自然语言规划、探测、计划卡片、建任务、汇报；LLM 支持 DeepSeek 或本地 OpenAI 兼容服务（vLLM 等） | 工作台右侧 Agent 面板 | ✅ |
| 视觉能力 | embedding 打分、VLM 描述/命名/查验 | Agent 工具 | ✅（需 Vision 服务） |
| 长期记忆 | Mem0 跨会话召回/写入 | Agent 自动 | ✅（可降级） |
| 复核 | 低置信、零检出、极小、异常长宽比 | 复核页 | ✅ |
| 质量 | 重复/嵌套分析、导出前自动检查提醒 | 导出页 / Agent | ✅ |
| 导入标签 | COCO、YOLO detect/segment，类别映射、负样本统计、批次替换 | 工作台「导入标签」 | ✅ |
| 对比复核 | Agent 发起对比任务、逐实例采用/保留/两者都留/删原 | Agent 对话 → 复核队列 | ✅ |
| 导出 | YOLO detect/segment、COCO、VOC、LabelMe | 导出页 | ✅ |
| 多类别 | 任务 spec 支持多个类别，每类独立提示词/同义词/负向词及 confidence/NMS；多类任务复用 image encoder | Agent 计划卡片 / API | ✅（每类需 probe；参数留空继承任务级） |
| 跨任务复用 | 同一项目中同时排队的任务按图片交错执行，同图 job 共享独立 job 特征池；文本 embedding 按 prompt 缓存 | 自动 | ✅（前一个任务已跑完再建的任务不复用） |
| 结果回传流水线 | worker 预认领 1 个 job + 预解码下一张图 + 后台序列化；结果进入有界队列由独立线程异步上传；API 单事务批量落库与任务推进 | 自动（`worker.claim_ahead` 等配置） | ✅（`/health` 可观测队列/上传状态） |
| 标注读取优化 | 元数据先出框/轮廓，稀疏 mask 单独加载（过滤孤儿）；mask 在 Worker 解码并共享 LRU 缓存；相邻图空闲预取 | 自动 | ✅（Worker 不可用时同步兜底） |
| Agent 流式输出 | SSE 逐 token 输出、工具进度事件、停止按钮可中断生成；confirm 流式幂等重放 | Agent 面板 | ✅（旧 JSON 端点保留） |
| WebSocket | 任务进度、Agent 事件 | 前端自动 | ✅ |
| 应用层鉴权 | 用户/角色体系 | — | ❌ 由反向代理 Basic Auth 兜底 |
| 3D 标注 | 点云 3D 框/跟踪 | — | ❌ 调研阶段 |
| 语义分割 | stuff 类 | — | ❌ 未实现 |

---

## 2. 功能说明

### 2.1 项目与图片

- 项目 = 图片根目录 + 类别 + 标注；
- 索引只读元信息，不复制图片；索引线程数自动取 `min(64, max(8, CPU×2))`，
  NTFS/FUSE 上 4500 张约 15~20s（8 线程时代约 70~170s）；
- 选目录时的图片数只做 readdir + 后缀计数，不读图片头，几千张的目录也能秒回；
- 建项目时点进哪个文件夹就选中哪个文件夹；选白名单根目录会二次确认；
- 单次索引上限 `indexing.max_images`（默认 20 万张），超出直接 413，防止误扫整个大盘；
- 缩略图后台预热每批只计新生成（默认 2000，`<=0` 不限），按项目游标续跑，
  每 50 张合并一次 DB 更新；索引/切图/看标注等前台请求时暂停，但 `/internal/*`、
  `GET /thumbnail`、`GET /display` 不算前台活动（滚动图库时预热可继续）；
  派生的缩略图/显示图按路径锁串行并原子写入；`GET /projects/{id}/images?warmup=0`
  可完全跳过预热；
- 删除项目只清数据库/缩略图/mask，不删原图；缩略图并发删除；
- 图片必须在 API 机器的 `paths.allowed_roots` 内。

### 2.2 手动标注（复核页）

- 工作台只做图库 + 当前图片只读预览 + Agent；顶栏按当前状态显示「编辑当前图」或
  「复核队列 (N)」，选中图片时跳到 `/p/<pid>/review?image=<id>`，未选图片时打开复核队列；
- 中央显示的图片在图库中始终有醒目的高亮框（蓝色描边 + 「当前」徽标）；
  切换图片时图库会自动滚动到该缩略图，翻页加载不会把正在浏览的用户拽回去；
- 切图性能：悬停缩略图 400ms 才预取 `/display` 显示 WebP（约 100KB；原图 2~10MB），
  离开即取消排队；全局最多 2 个并发，慢网络/省流量模式跳过；当前图前后各预取一张
  （`requestIdleCallback`，回退 120ms）。画布/分栏/对比页统一用 `/display`；
  `loadImage` 拿到图库行（复核队列项也带尺寸/缩略图 hint）立刻换底图并用缩略图垫底，
  不等 annotations；`annotations?masks=0` 与 `/masks` 并行发出，元数据先回画框/轮廓，
  mask 再补（只返回被引用 mask，稀疏绝对下标）；mask 只按外接框生成 canvas，在
  Web Worker 解码并由共享 LRU（约 64MB）缓存，普通画布/分栏/对比/SAM 预览共用
  （无 Worker 或失败回退主线程同步解码）；
- 服务端读加速：SQLite 只读连接按线程复用；缩略图/显示图进内存 LRU+ETag/304；
  JSON 直接序列化并按需 gzip（SSE 不压缩）；图库页大小 500；
- 只读预览右上角显示当前图片的标注颜色说明（实际出现的类别、色块、数量），
  不列出本图没有的类别；
- 当前图片同时有模型标注和导入标注时，工作台中央自动变成上下两栏：
  上「模型标注」、下「导入标注」，共享缩放/平移并使用同一套类别颜色；
  按 `import_id` 分组，导入标注被人工改过（source=edited）仍留在导入栏；
  只有导入标签时保持原来的整图预览；
- 复核页是占满视口的三栏布局：左侧待复核队列（<1600px 默认折叠）、中间画布、
  右侧「复核 / 标注」属性分页；画布上方是常驻工具栏；
- 工具栏：选择 `V`、画框 `B`、多边形 `G`、SAM 点提示 `S`、SAM 框提示 `Shift+B`；
- 画布：`Ctrl/Cmd+滚轮` 以指针为中心缩放，普通滚轮上下移动，`Shift+滚轮` 左右移动，
  空格+左键或中键拖动平移，`F` 适应窗口（只读预览也可用）；
- `Enter` 采用 SAM 结果、`Esc` 清除；`←/→` 切队列、`Ctrl+S` 保存；
- 拖拽/缩放/拖顶点统一由 Stage 级指针状态机处理；一次手势只产生一个撤销点；
- 多边形整体移动和顶点移动都会同步重算 bbox；指针移出控制点也能继续拖动；
- 有 polygon/mask 的标注也会把检测框画出来：复核页编辑画布、工作台只读预览和
  对比页统一用类别色细虚线画 bbox（不填充、不接收事件），编辑仍以多边形/顶点为准；
  纯框标注按原样显示实线框（auto 为虚线）；
- 普通复核项可编辑后保存；对比项在对比未收尾前保持只读逐实例决策；
- 整图保存是原子操作：`PUT /images/{id}/annotations` 在一个事务里软删旧标注
  并写入全部新标注，任何一步失败都整体回滚，原有标注不会丢；mask 文件在
  事务提交成功后才重建；
- 任意图片都能直接编辑：工作台选中图片后顶栏显示「编辑当前图」，画布右下角
  有「编辑此图」浮动按钮；没被收进复核队列的图片走 `?image=<id>` 直接编辑模式，
  不创建复核项。直接编辑保存后停留当前图，点「完成编辑」回工作台；
- 标注加载中/失败会在画布上显示状态条，失败可点「重试」；同一张图加载失败后
  再点一次缩略图也会重新请求；
- 全站浅色主题，画布为浅灰工作区，不再使用近黑色底。

### 2.3 批量标注

- 建任务前先 probe 抽样，看零检出率、分数分布、框尺寸；
- 任务拆成按图 job，worker 主动拉取；
- 支持 tiling、precision=fast/standard/precise；
- 主提示词零检出时可用 synonyms 兜底；
- 失败 job 可重试，任务可取消；
- 每张图记录阶段耗时（decode / image encoder / text / grounding / mask 后处理 /
  NMS / polygon-RLE），随 `job.result_json` 落库；`GET /api/tasks/{id}/timing`
  返回引擎 s/图、墙钟 s/图、p50/p90、阶段占比、encode/text 缓存命中率与非推理开销；
- 多个任务同时排队时按 `image_id` 交错执行，同图 job 复用独立的 job 特征池；
  文本 embedding 按 prompt 缓存，同图后续 job 复用解码结果；
- 阶段计时不改变检出；`grounding_calls/图` 2026-12-09 起为 1（修复前上游
  `set_text_prompt` 内部一次 + 适配器一次），benchmark 的 `s/图` 只报告不参与门禁。

### 2.4 Agent

26 个工具，分五类：

| 类别 | 工具 |
|---|---|
| 目录/探测 | folder_stats、list_images_sample、read_annotation_file、probe_prompt、compare_tiling、probe_variants、recommend_params |
| 视觉 | name_crop、inspect_image、score_crop、verify_annotation、vlm_review_task |
| 查询/复查 | list_annotations、list_zero_detection_images、list_tasks、get_task_status、analyze_annotations、dedupe_annotations、list_review_queue |
| 对比 | list_imports、create_comparison |
| 动作 | flag_for_review、delete_annotations、create_task、export_dataset、ask_human |

流程：探测（阈值分档 + tiling 开/关对照）→ 计划卡片 → 人工确认 → 建任务 → 进度 → 复查。
`probe_prompt` 的 `thresholds` 与 `compare_tiling`/`recommend_params` 只使用本任务
probe 统计，不按类别写死阈值；`create_task` 自动把复核校准值写进
`verification.review`。`vlm_review_task` 可对已完成任务做有预算的 VLM 抽查。

规划协议由工具层强制（不依赖模型自觉）：

- 没有同一 `(prompt, tiling)` 的 probe 记录时，`create_task` 直接拒绝；
- 开启分块必须已有 `compare_tiling` 的 off/on 两份统计且建议 `enabled=true`，
  否则拒绝并提示先对照；
- `confidence`/`tiling` 留空即采用 probe 推荐值；显式偏离阈值 ≥0.05 时计划卡片
  显示警告，并给出「按建议重置」按钮；
- `compare_tiling` 有「目标已足够大」的否决项：probe 的
  `box_min_side_ratio_p50` ≥ `agent.plan_policy.max_box_ratio_for_tiling`
  （默认 0.15）时不开分块——大区域（水面/道路）分块只会拆成碎片；
- probe 抽样按图像短边分 3 层（固定 seed），同一文件夹的重复 probe 与
  `compare_tiling` 两侧使用同一批图；统计返回 `sample_summary`；
- `probe_variants` 在同一批图上比较 2~4 个说法，按零检出率/每图检出/CLIP margin
  确定性推荐；`negatives`（CLIP 负向词）可出现在 probe 与 `create_task` 里，
  写入 `ClassSpec.negative_en`，只影响 margin 证据与复核补分，不改变 SAM3 检出；
- 多类别可逐类设置 `confidence` / `nms_iou` / `nms_containment` /
  `nms_seam_containment`：显式值 > 任务级默认 > pydantic 默认。`confidence`
  未给时用该类自己的 probe 建议（不再取所有类最小值）；`method.confidence`
  仍写各类最小值，仅用于兼容旧 worker/旧复核。计划卡片每行可编辑，留空表示
  继承任务级值；逐类 probe 校准写入 `classes[].review`。
- 按范围选图：`create_task` 支持 `offset` / `tail` / `limit`（项目图片按 id 升序）；
  「后一半」「最后 N 张」「第 X~Y 张」直接生成计划卡片，卡片展示选取方式并保留
  `offset`/`tail`/`image_ids`，无需枚举图片 id。`list_annotations` 只用于复查标注，
  提示词与工具说明禁止用它翻页枚举图片；`AgentLoop` 对同一查询（忽略 offset/limit）
  的 `list_annotations` / `list_zero_detection_images` 最多执行 3 次，超过以
  `tool_loop` 停止并补齐未执行 tool_call，防止翻页空转耗尽单轮 token 预算。
- 数据边界（外部手动、内部 Agent）：跨系统边界的数据交互（导入图片/标签/数据集、导出、
  读写项目根目录外文件、引入外部模型文件）必须由用户在界面显式点击按钮操作，Agent
  只提供说明与参数建议；项目内已有图片/标注/复核/任务/模型绑定/训练记录由 Agent
  工具查询与操作，其中建任务、删标注、训练、模型切换/回滚、自动化设置等有副作用
  动作仍需确认卡片。Agent 路径类工具（`folder_stats`/`list_images_sample`/
  `read_annotation_file`/`probe_prompt`/`create_task`/视觉工具 `image_path`）仅允许
  访问当前项目 `root_dir` 和已登记来源目录；`probe_prompt`/`create_task` 无显式
  source 时默认使用项目根目录；`export_dataset` 不写文件，只返回导出页入口与
  参数建议（`exported=false`、`requires_manual_action=true`）。

体验与回答：

- Agent 回答按 Markdown 渲染：标题、无序/有序列表、GFM 表格、加粗、代码块、
  引用和段落间距；工具调用轮次产生的空 assistant 消息不再显示「（无文字）」气泡，
  改成一行紧凑的工具调用轨迹；
- 流式输出：发送/确认走 SSE 端点（`/messages/stream`、`/confirm/stream`），模型
  正文逐 token 到达（前端按帧批量显示预格式草稿，完成后仍用 Markdown 渲染落库
  消息），工具开始/返回事件即时更新步骤并刷新落库消息；空闲 15 秒有注释心跳，
  停止按钮通过 `/cancel` 在下一个 chunk 前中断生成（半截不落库）；SSE 期间不轮询，
  流断开时回退 2 秒回读兜底；旧 JSON 端点和 confirm 幂等重放保留；
- 所有确认卡片（提问 / 计划 / 删除）在固定选项之外都有「其他（自己填写）」。
  提交自由意见时**不执行原动作**，后端把它作为工具结果 + 用户消息回灌给模型，
  由模型调整方案后重新出卡片；
- 按需加载：API 启动、打开 Agent 面板、聚焦输入框都**不再**预热 SAM3/VLM/Mem0；
  只有第一次真正调用 probe/视觉工具时才由 worker/vision 懒加载，纯文本问答不占
  额外显存。需要提前加载时可用 `POST /api/agent/warmup`，或设
  `agent.warmup_on_startup: true`。处理中的慢提示只在 probe/视觉工具阶段显示
  「SAM3/VLM 冷加载」，纯文本生成慢显示「模型正在生成回复」；
- Mem0 未就绪时首条消息跳过记忆召回而不是等 30 秒，`start_all.sh` 优先使用
  `.venv-mem0`；提示词要求首次探测优先单次 `probe_prompt`，目标小/零检出率高/
  用户要求时才做 `compare_tiling`，减少首次会话的重复推理；
- 长会话：较早消息在后台压缩成摘要（`agent.history` 可调阈值），最近
  `summary_keep_recent` 条保留原文，Mem0 继续提供长期事实；摘要按 user 消息
  边界切分，不拆开 tool_call/tool 结果；`list_messages` 返回最近 N 条而不是最旧
  N 条。摘要失败保留旧摘要，`_trim_history` 仍作最后防线；
- 工具结果里的拼图会自动露出：`probe_prompt` 的顶层拼图、`compare_tiling` 的
  「全图/分块」两张、`probe_variants` 推荐变体的一张；拼图文件名含
  `full`/`tile` 与参数摘要，off/on 不再互相覆盖；
- 探测拼图在中央区域打开后，`Ctrl/Cmd+滚轮` 缩放、普通滚轮上下移动、
  `Shift+滚轮` 左右移动、拖动平移、`F` 适应窗口，和普通画布一致；
- 对话变长后确认卡片（提问/计划/删除）和任务结果卡片不会再被对话列表压扁：
  对话列表吸收剩余高度并自己滚动，卡片区保持完整高度、超出时整体滚动；
  删除卡片的逐条明细在卡片内单独滚动，「确认删除/取消」始终可见。

### 2.5 复核与质量

- 复核原因：灰区分数（probe 分位）、相对极小目标（probe 框分位/图像比例）、
  异常长宽比、clip 相似度低、零检出（仅当 probe 显示该类别通常存在）、
  检出数远高于 probe 每图均值、同图同类近重复框、Agent 视觉标记；
- 多检信号：`count_high` 在每图检出数 ≥ max(`count_high_factor` × probe 均值,
  probe 均值 + `count_high_min_extra`) 时触发（默认 2.0 / 3）；`dup_pairs` 统计
  同图同类 bbox IoU > `dup_iou`（默认 0.5）或包含度 > 0.9 的对数。两者只抬复核分，
  不改检测结果；旧任务没有 `expected_mean_per_image` 校准值时不触发 `count_high`；
- 分块结果在 worker 内做跨 tile seam 合并：不同 tile、mask 交集 / 较小 mask
  面积 ≥ `method.nms_seam_containment`（默认 0.15）的碎片并成一条，mask 取并集；
  相邻但无像素交集的目标不受影响；
- 普通复核项显示 mask + bbox/polygon；对比项同时显示 baseline/candidate 的
  mask + bbox/polygon（mask 缺失时降级为轮廓）；
- 复核页只展示人类可读的 `reason`（如“1 个灰区分数目标、1 个极小目标”），
  不再展示 `review_score/gray/tiny/zero_suspicious` 等原始 signal 键值；
  VLM 证据压成一句摘要（结论 + 置信度 + 理由），不展示原始字段；
- 任务完成后自动跑有预算的 VLM 抽查（默认 20 条可疑标注 + 5 张零检出图），
  也可用 `POST /api/tasks/{id}/vlm_review` 或 Agent 工具 `vlm_review_task` 触发；
  VLM 的 accept/reject/uncertain、置信度、理由写进复核证据，**不自动删/补标注**；
  送 VLM 前按 `vision.vlm.max_pixels`（默认 2MP）等比缩小，避免 12MP 整图
  产生数万视觉 token、单次查验拖到分钟级；
- 零检出不再无条件入队：`verify.zero_suspicious_absence_rate` 控制；
- `verify.review_score_threshold` 真正参与入队判定；`low_conf` 旧信号已删除
  （adapter 先按阈值过滤，它永远不会触发）；
- 处理结果：accepted / fixed / ignored；
- 重复检查以 mask 为准，人工标注优先保留；
- 顶栏不再提供「检查重复」入口：导出前自动做一次只读重复/嵌套检查，
  发现问题弹窗提醒；Agent 仍可用 `analyze_annotations` 做只读分析；
- 清理动作必须人工确认。

### 2.6 导入已有标签（v0.2）

- 支持 COCO JSON（polygon / 压缩/未压缩 RLE / bbox-only）与 YOLO detect/segment；
- 预览返回匹配图片（含负样本）、类别计数、建议映射、split、跳过原因；
- YOLO 类别文件可自动发现（`classes.txt` / `class.txt` / `names.txt` / `obj.names` /
  `data.yaml` / `.json`），也可在导入框中单独选择；支持显式 ID（`0: ship`、YAML/JSON
  字典）、每行一个名称（0 起行号）和 1 起行号（仅当 0 未出现且最大 ID 等于名称数）；
- 选数据集根目录时，会在子目录里找真正的 YOLO 标签目录（例如 `images/` 与
  `label_image/` 平级）；项目 root_dir 本身就是 `images/` 时，也会自动去同级找
  `labels/` / `label_image/`；靠「整数类别 ID + 归一化坐标」区分 2D 框和
  `label_point/` 里的 3D 点云标签；
- **只有名称列表时先用标注里实际出现的 ID 校验**：最大 ID 超出名称行号范围（例如
  `class.txt` 有 9 个名称、标注 ID 却是 1/9/10/32）就不按行号硬套，只把文件里的名称
  作为候选，要求用户逐个确认；没有类别文件时也只显示源 ID；两种情况都不会生成
  `class_<id>` 名称；
- 预览按源 ID 排序返回 `source_id`、`name_trusted`、候选名称、建议目标、历史映射
  票数/冲突；映射建议按中文名 / name_en / 同义词对齐项目类别，并复用本项目历史导入
  里同一源 ID 的映射和上次确认的源名称（过滤 `class_9` / `unused` 等占位值）；
- 前端目标下拉显示「中文名 · 英文提示词」，源名称与目标名称不一致、目标是占位类别、
  新建类别、源名称未确认都会显式提示；不允许用 `class_<id>` 新建类别，新类别名也会
  先按项目类别语义查重；
- 类别必须显式映射到现有类别 / 新建 / 跳过；
- 导入先 staging 隐藏，成功后单事务激活；失败批次不可见；
- 重导入只替换未编辑的 `source='imported'`，edited 行保留并按 external_id 去重；
- 导入标签 `source='imported'`、image.status=`imported`，可编辑、可导出。

### 2.7 对比复核（v0.2，Agent 入口）

- 用户在 Agent 里说「检查这批标注里是否还有漏掉的船」/「和原标签对比」；
- Agent 先 `list_imports` 确认 active 导入批次与类别，再 `create_comparison`
  生成确认卡片；用户确认后才创建对比任务；
- 普通任务行为不变；对比任务候选写独立表，不覆盖导入标签；
- 匹配类型：unchanged / modified / class_changed / added / missing；
- **没有独立的「新建对比 / 对比复核」页面**：差异条目统一进入现有复核队列；
  每图一条，展开后中央**上下两栏**：上「模型标注（新推理）」、下「导入标注（原）」，
  两栏共享缩放/平移且统一使用类别颜色（虚线只标识导入侧），右侧逐实例操作；
- 对比详情加载时先显示底图，图片可先缩放/拖动；标注详情返回后自动补上，
  失败时显示错误和「重试」。详情只返回当前差异引用到的 mask并重映射下标，
  JSON 过大时按 `Accept-Encoding` gzip；
- 动作：采用新（软删原+插入新）、保留原、两者都留、删原标注、忽略；
- 处理完自动收尾 review_item；对比可取消/重试/重算/收尾/删除；
- **完成对比**：还有未处理差异时弹窗三选一——「全部保留原标注（默认）」
  「全部采用新推理」「取消」；收尾后删除候选行与候选 mask、保留差异记录和
  统计，页面直接回到工作台，顶部提示本次采用了多少条、保留了多少条；
- 「退出筛选」已移除；对比入口由 Agent 结果卡片直接带 `?comparison=<id>`
  进入，处理完最后一条后横幅仍保留，保证「完成对比」随时可达。

### 2.8 导出

| 格式 | 说明 |
|---|---|
| yolo-detect | 归一化框，类别号为连续下标 |
| yolo-segment | 多边形，退化多边形丢弃 |
| coco | COCO JSON，pycocotools 可读 |
| voc | XML |
| labelme | JSON |

支持单文件夹或 train/val/test 划分。

图片处理：`copy` 复制原图、`symlink` 软链接、`none` 只写标注。五种格式共用
同一套落盘逻辑；COCO 的 `file_name` 与 LabelMe 的 `imagePath` 始终指向导出
目录里的真实文件。不同子目录的同名图片（`a/x.png`、`b/x.png`）会去重
（冲突时追加 `image_id`），不会互相覆盖。

---

## 3. 测试体系

### 3.1 单元测试（tests/）

| 文件 | 覆盖 |
|---|---|
| `test_rle.py` | COCO RLE 编解码、Fortran 顺序 |
| `test_split.py` | 小数据集划分、稀有类分层 |
| `test_exporters.py` | YOLO/COCO/VOC/LabelMe 产物与退化/越界/负样本；COCO/LabelMe 图片落盘、`file_name`/`imagePath`、同名图片去重、`image_mode=none` 只写 JSON |
| `test_export_roundtrip.py` | 真实 DB 快照导出回读：活动/软删标注、polygon/bbox/mask、五种格式、split |
| `test_annotation_save.py` | 整图保存原子性：插入中途失败时原标注完整保留；成功替换时旧行仍是软删除 |
| `test_annotations_read.py` | 标注读取拆分：`masks=0` 只返元数据且 fingerprint 一致；`/masks` 只返活动标注引用的绝对下标（过滤孤儿/已删引用）；无 mask 文件返回空；gzip 响应；fingerprint 复用已加载 annotations 不再查库 |
| `test_image_assets.py` | 画布显示 WebP 生成/缓存/ETag 304/mtime 失效；等比缩小；缩略图内存 LRU；本地模型目录完整副本优先与回退；只读连接复用可见新提交；选择性 gzip（只压 JSON，图片/SSE 直通）；缩略图预热 limit 只计新生成并续跑 |
| `test_agent_stream.py` | 流式输出：provider 正文增量与分片 tool_calls/usage 解析、取消提前关流、异常→LLMError；AgentLoop 事件顺序/工具生命周期/取消不落半截；SSE 端点帧/心跳/409 忙/confirm 幂等重放/旧 JSON 兼容 |
| `test_sandbox.py` | 路径沙箱、索引、目录图片计数、超上限拒绝 |
| `test_quality.py` | 重复/嵌套、mask 优先 |
| `test_vision.py` | 视觉客户端、工具降级、annotation_id |
| `test_memory.py` | Mem0 封装、降级、会话 |
| `test_import_lifecycle.py` | 预览、staging 不可见、激活失败清理、重导入保留 edited、批次删除、未关闭对比拦截 |
| `test_import_parsers.py` | COCO 单段/多段 polygon、bbox-only、未压缩/压缩 RLE、iscrowd；YOLO detect/segment、非法行、split、负样本提示、class.txt 自动识别、类别文件缺失/显式 ID/1 起行号、部分名称不按行号猜、历史映射建议、占位类别名拒绝、source_names 写入 external_class |
| `test_comparison_match.py` | 五类差异、同类别优先、mask 优先、阈值上下、空 baseline/候选 |
| `test_comparison_actions.py` | 五种决策、重复/非法动作、stale baseline、批量 resolve-all（多候选一次写入）、finalize（保留原/全部采用新、候选清理、missing 保留）、recompute、cancel/retry/delete、迟到回传 |
| `test_bench_metrics.py` | 回归指标：PRF/IoU、贪心实例匹配、语义连通域、YOLO GT、零检出、复核命中/召回、严重错误图、复核召回@预算、边际精度、修正率；timing 加权合并 |
| `test_annotate_timing.py` | annotate_image 阶段耗时合并：非 tiling / tiling 累加、encoder 命中标记、NMS 计时 |
| `test_adapter_text_grounding.py` | 文本路径只编码不提前 grounding：annotate / annotate_with_boxes / refine（含纯几何）只调用一次 `_grounding`；失败回退库的 `_forward_grounding`（只重跑 grounding、不重复文本编码），回退再失败必须上抛；逐框 append 回退按框累计 grounding 数；空框+空文本返回空 |
| `test_task_timing.py` | 任务级耗时聚合：sum/mean/p50/p90、阶段和、encode/text 缓存命中率、非推理开销、缺失 timings 容忍、墙钟时间；流水线 `decode_prefetched_rate/decode_wait_s/serialize_wait_*/pipeline_overlap_*` 聚合 |
| `test_job_scheduling.py` | claim 按图片交错：同图跨任务 job 相邻、两个任务交替推进；单任务保持图片顺序 |
| `test_cache_pools.py` | job/interactive 特征池隔离与命中、换图清 job 池不影响交互缓存；文本 embedding 按 prompt 缓存/命中 clone/关闭缓存 |
| `test_pull_worker.py` | 单类 job 也使用 job 池与 `image_path#job` 键；同图复用解码（`decode_cached`/`decode_s=0`）、换图清编码缓存；异步上报重试/4xx 不重试/排空、结果队列背压与停止丢弃、预解码命中/等待/异常、解码 LRU、后台序列化与下一 job 推理重叠、序列化失败重试/报错、run 流水线顺序上传与停止时 release lookahead |
| `test_result_write_path.py` | 结果落库合并：批量标注单事务回滚与只清 auto 保留人工、mask 单次读写、类别缺失才新建/修色、`submit_result` 任务收尾与 progress 事件节流、无 mask 不读文件、`release_job` 退回/attempts 回退/幂等、取消任务不被完成覆盖 |
| `test_bench_plan.py` | 回归流程：抽样确定性、Agent 计划校验与回答规则、任务复用按图片集匹配、基线状态比较、复核策略版本/设备差异、历史行、复核按 task 过滤 |
| `test_plan_policy.py` | probe 驱动的阈值/分块/复核校准纯函数（无类别常量）；大目标分块否决、期望每图均值取最近阈值档 |
| `test_probe_tools.py` | probe threshold_scan、compare_tiling、recommend_params、create_task 附带 verification.review；协议强制（无 probe/无 compare_tiling 拒绝、缺省用推荐值、偏离给警告）；多类别计划（逐类 probe、重复类名拒绝、混合分块建议关闭、复核校准聚合、逐类 confidence/NMS 写入与任务级继承）；probe_variants 选优与 negatives |
| `test_class_params.py` | `ClassSpec` 逐类参数回退 method；worker 主调用与同义词兜底都使用逐类值、timings 记录 class_params；`basic_signals_by_class` 单类等价、多类取最大分、逐类灰区/零检出校准 |
| `test_class_rename.py` | 类别改名同步属性/旧名进 synonyms、重名拒绝、pending 任务 spec 同步、PATCH 跨项目 404、导出 class_names 覆盖 preview 与 classes.txt |
| `test_agent_budget.py` | token / 工具调用数 / 墙钟预算触发后停止并给 stop_reason；未执行 tool_call 全部补齐；收尾回复落库且正常最终回复不重复；无 usage 不误触发 token 预算；同一查询翻页超过 3 次触发 `tool_loop` 停止且历史闭合 |
| `test_subset_selection.py` | `list_project_image_ids` 头/尾偏移与 limit、`resolve_image_ids` 的 offset/tail 选图、`TaskSpec.summary` 范围字段、`create_task` 工具 schema 暴露 offset/tail 且 `list_annotations` 说明禁止枚举图片 |
| `test_data_boundary.py` | Agent 外部目录工具（folder_stats/list_images_sample/read_annotation_file）拒绝项目外路径、项目根允许；probe/create_task 拒绝外部 source；`_resolve_image_ref` 拒绝外部 image_path；无显式 source 默认项目根；export_dataset 不写文件只返回导出页人工入口 |
| `test_context_guard.py` | 上下文窗口充足时原样发送（零拷贝/零裁剪）；超窗时旧工具结果占位并保持 tool_call 成对、最近工具结果保留、超长工具结果截断、按完整 user 轮次丢旧历史；AgentLoop 仅在窗口不足时压缩，数据库历史不被修改 |
| `test_tool_deadline.py` | worker 不可达时 probe 返回结构化错误；工具整体 deadline 超时；导出 should_stop 在图片之间中断；VLM deadline 返回部分结果并标 stopped |
| `test_memory_safety.py` | 模型失败回合不写长期记忆；Mem0 delete 校验 user_id，A 项目不能删 B 项目记忆 |
| `test_tiling_postprocess.py` | 跨 tile seam 合并（相邻 tile 碎片合并、同 tile 不合并、无交集不合并）、`_remap` 记录 tile_box、annotate_image 端到端；多类别 tile cache_key 稳定、无 cache_key 时不缓存 |
| `test_storage_sampling.py` | 分层抽样覆盖尺寸两端、n 超出池、极小 n、确定性、旧 `sample_refs` 不变 |
| `test_device_selection.py` | 多卡 auto 选空闲、dtype 回退、exclude、CUDA_VISIBLE_DEVICES 映射、load failover |
| `test_vlm_review.py` | VLM 抽查预算/候选、只写复核证据不删标注、零检出整图检查、幂等/force、Agent 工具 |
| `test_vision_pixels.py` | VLM 输入像素预算：大图等比缩小、小图不动、消息只改图片内容 |
| `test_review_signals.py` | 零检出门控、相对极小目标、灰区分数、入队阈值、数量异常、同图近重复（同类才计数） |
| `test_review_clip.py` | clip 补分、复核重算、已处理项不重开、Vision 不可用降级 |
| `test_agent_comparison.py` | Agent `list_imports` / `create_comparison` 计划、确认后真正建对比任务、类别颜色修复 |
| `test_reliability.py` | 确认幂等键重放、stale running 回收（超时后可重新占坑、未过期仍 409）、pending 原子认领、job 最大尝试次数与手动重试归零、中断的 tool_call 自动补结果且不误伤等待确认的卡片 |
| `test_session_summary.py` | `list_messages` 返回最近 N 条、摘要按 user 边界切窗、合并旧摘要、失败/空回复保留旧摘要、阈值与限频、同会话并发去重、摘要注入顺序、截止点后 tool_call 成对保留 |
| `test_migration.py` | v1 库升级到当前版本（列/索引/新表/数据保留/幂等）、v3 会话补摘要字段、v9 训练任务补 `progress_json`、拒绝更高版本库 |
| `test_llm_provider.py` | 本地 provider 无 key 可用、云端强制 key、JSON 模式开关、tool_choice、extra_body、dict 工具参数、缓存用量解析、探测缓存、Mem0 跟随主 provider |

### 3.2 冒烟与端到端

| 脚本 | 验证内容 | 依赖 |
|---|---|---|
| `scripts/doctor.sh` | 环境、配置、GPU 映射、依赖 | 无 |
| `scripts/debug_walkthrough.py` | 全系统 debug 入口：自动启动/复用 API+worker，建项目→限量索引→建任务→worker 真实 SAM3 标注→读回标注/复核→YOLO 导出；支持 `--mode all/client/up/down`、`--until`、`--pdb`；`--isolated` 用 /tmp 独立 data_root + 18010/19101 端口，不影响现有服务和真实 DB | API + GPU worker |
| `scripts/smoke_agent.py` | 编排循环（假 provider） | 无 |
| `scripts/smoke_tools.py` | 工具层、探测、复核、删除确认 | worker |
| `scripts/smoke_llm.py` | 当前 provider（DeepSeek 或本地 vLLM）连通/function calling/JSON；支持 `--base-url/--model/--api-key` 直连 | key 或本地服务 |
| `scripts/smoke_vision.py` | embedding/VLM 端点 | GPU + Vision |
| `scripts/smoke_memory.py` | Mem0 add/search/delete；`--infer` 用当前 LLM provider 抽取事实 | 本地 embedding + LLM |
| `scripts/smoke_frontend.py` | Vite + /api 代理 + 接口齐备 | Vite dev |
| `scripts/smoke_import_compare.py` | 导入→对比→modified/missing/added→采用/保留/忽略→复核收尾→导出→批次删除 | 无 GPU（隔离临时 DB） |
| `scripts/e2e_test.py` | 建项目→索引→任务→标注→导出 | API + worker |
| `scripts/eval_cityscapes_val.py` | Cityscapes 人工标注评测（历史） | API |
| `scripts/eval_gqyyz_water.py` | gqyyz「水」评测（历史） | API |
| `scripts/bench_regression.py` | 固定回归集 v1：build / 纯 SAM3 baseline / Agent 候选；报告记录引擎/墙钟 s/图 | API + worker + Agent |
| `scripts/profile_annotation.py` | 单图推理耗时拆解：encode/text/grounding/postprocess/NMS/序列化；支持多提示词复用 encoder、缓存池选择、tiling 开/关（含 tile 级缓存命中） | GPU（直接加载 SAM3） |
| `scripts/bench_cross_task.py` | 同项目两个单类任务的 sequential / concurrent 墙钟与跨任务 encode 命中对比 | API + worker |
| `scripts/fixed_sample_eval.py` | 逐步评测：8 类 × 16 张固定抽样，base / tiling（含 seam 前后）/ agent profile；输出 Δpred、marginal precision、重复对、复核召回 | API + worker |

**`debug_walkthrough.py` 断点地图**（脚本每个 stage 也会打印）：

| stage | 进程 | 建议进入的函数 |
|---|---|---|
| startup | client | `ServiceManager.ensure` / `wait_health` |
| startup | API | `main.create_app` / `lifespan`、`config.find_project_root` / `get_config` |
| startup | worker | `worker.server._startup`、`worker.pull.JobPuller.run` |
| project | API | `api.projects.create_project` / `patch_project`、`repository.create_project` / `update_project` |
| index | API | `api.projects.index_project` / `_index_project`、`storage.index_folder` / `_describe_image`、`repository.upsert_images` |
| task | API | `api.tasks.create_task`、`services.tasks.create_annotation_task` / `resolve_image_ids`、`repository.create_task` |
| annotate | worker | `worker.pull.JobPuller.run` → `_claim` → `_execute` → `_run_job`、`annotate_batch.annotate_image` / `serialize_detections`、`Sam3Adapter.annotate` / `_grounding` / `refine` |
| annotate | API | `api.internal.claim` / `submit_result` / `_bump_task`、`repository.claim_job` / `complete_job` / `add_annotation` / `write_masks`、`review_signals.basic_signals_by_class` / `should_enqueue` |
| verify | API | `api.images.list_images`、`api.annotations.get_annotations`、`repository.list_annotations` / `read_masks` / `list_review_items` |
| export | API | `api.exports.run_export` / `_run_export` / `_build_snapshot`、`exporters.base.export_dataset`、`exporters.split.assign_splits`、`repository.set_image_split` |

`--pdb` 只停 client 进程；API/worker 的函数需要在 IDE 里对 `:8010` / `:9101` 子进程 attach，或在 IDE 里单独启动对应服务后用 `--mode client --isolated-root ...` 连上去。

### 3.3 测试矩阵

| 层级 | 命令 | 覆盖 | 最近结果 |
|---|---|---|---|
| 单元 | `.venv-mem0/bin/python -m pytest tests -q`（drop 环境同） | RLE/划分/导出回读/沙箱/质量/视觉/记忆/导入/对比/可靠性/迁移/回归评测/LLM provider/会话摘要/分块后处理/多类别计划/分层抽样/耗时聚合/多来源索引/VOC GT/标注读取拆分/SSE 流式/图像资产加速 | **378 通过 / 0 失败**（2026-12-15；两个环境均通过） |
| 导入对比 | `python scripts/smoke_import_compare.py` | 导入、三类差异、三种决策、复核收尾、候选清理、导出、删除 | 29/29（2026-12-02） |
| 编排 | `HF_HUB_OFFLINE=1 python scripts/smoke_agent.py` | Agent 循环、挂起、确认、取消 | 38/38（2026-12-03，需离线模型缓存） |
| 工具 | `python scripts/smoke_tools.py` | 25 工具、探测、复核、删除、对比工具定义 | 42/42（2026-11-24） |
| 模型 | `python scripts/smoke_llm.py` | 当前 provider 的对话/工具/JSON 能力（本地可 `--base-url` 直连） | 4/4（2026-12-07，本地 Qwen3.5-4B） |
| 视觉 | `python scripts/smoke_vision.py` | 打分/命名/查验/描述 | 需 Vision |
| 记忆 | `python scripts/smoke_memory.py --infer` | Mem0 全链路（含本地 provider 抽取） | **9/9**（2026-12-07） |
| 前端 | `python scripts/smoke_frontend.py` | Vite 代理与接口 | 21/21（2026-12-03，需 dev server） |
| 端到端 | `python scripts/e2e_test.py` | 全链路 | 历史 25/25 |
| 评测 | `python scripts/eval_gqyyz_water.py --project-id ...` | 与官方 mask 对比（历史） | 历史 IoU 0.9669 |
| 回归评测 | `python scripts/bench_regression.py baseline/run` | 2000 张 / 9 类（含 LLVIP VOC GT）；纯 SAM3 基线 + Agent 候选 | 基线 `20261211-215824`；Agent `20261214-142004`（improved）；见 `docs/spec/benchmarks.md` |

### 3.4 原已知失败已清零（2026-12-02）

此前 10 项失败已全部处理（当时全量 `pytest` 为 **187 通过 / 0 失败**）：

| 用例 | 原因 | 处理 |
|---|---|---|
| `test_exporters.py`（7 项） | 夹具 `class_id=1`，但测试类别表 id 是 7/42，导出器按未知类别跳过 | 夹具改为真实类别 id；其余断言全部保留 |
| `test_rle.py::test_fortran_order_not_transposed` | 断言把 6x12 图的前两行当成整行全 True | 改为只断言前 9 列；RLE 实现本身正确 |
| `test_sandbox.py::test_index_folder_finds_images` | 夹具用 `b"x"` 伪 jpg，索引会跳过不可解码文件 | 夹具改用真实 PNG/JPG |
| `test_split.py::test_stratification_keeps_rare_class_in_all_splits` | 5 张稀有类按 80/10/10 取整后 test 为 0 | 增加 `_ensure_class_coverage`：对 ≥3 张图的类别做最小覆盖修正 |
| `test_exporters.py::test_yolo_segment_drops_degenerate_polygon` | 2 点多边形被静默退化成 bbox | 明确 polygon 非空但 <3 点时丢弃并 warning；只有 polygon 为空才 bbox 回退 |

另新增 `test_export_roundtrip.py`：从真实 DB 快照导出 YOLO detect/segment、COCO、
VOC、LabelMe、split，并回读校验类别、坐标、mask、负样本和软删除过滤。

注意：`scripts/smoke_agent.py` 不再等待 Mem0 初始化（未就绪时跳过该轮记忆召回），
但若本地仍触发 embedding 加载，缓存未就绪时在线拉取 `hf-mirror.com` 可能长时间
超时；用 `HF_HUB_OFFLINE=1` 复跑（2026-12-03 结果 38/38）可避免该环境问题。

### 3.5 v0.2 新增功能测试用例（2026-11-24）

| 编号 | 用例 | 预期 | 结果 |
|---|---|---|---|
| IMP-01 | COCO 单段 polygon、bbox-only 导入 | 成为正式标注；polygon 保留，bbox-only 的 polygon 为空；预览不写库 | ✅ |
| IMP-02 | COCO 多段 polygon、未压缩 RLE、pycocotools 压缩 RLE | 存 mask 并正确解码；面积与源 mask 一致 | ✅ |
| IMP-03 | iscrowd、未映射类别、YOLO 非法行列 | 按规则跳过，`skipped` / `skipped_class` 统计正确 | ✅ |
| IMP-04 | YOLO detect 5 列、segment ≥7 列、train/val 划分、无 images 目录 | 几何解析正确；split 写入；提示负样本图无法推断 | ✅ |
| IMP-05 | staging 不可见与激活失败 | 激活前整批不可见；注入失败后批次 failed，无残留标注与暂存目录 | ✅ |
| IMP-06 | 重导入保留人工编辑 | edited 行保留；同图同 `external_id` 不重复导入 | ✅ |
| IMP-07 | 不替换导入、删除批次、未关闭对比 | `replace_existing=false` 冲突；删除只删未编辑 imported 并重算状态；有未关闭对比时替换/删除被拒 | ✅ |
| IMP-08 | YOLO 类别文件自动识别/单独指定/缺失 | `class.txt` 等自动识别且不算标签文件；支持显式 ID、0 起/1 起行号；只有部分名称、ID 超出范围时不猜名称，返回候选并提示；没有类别文件时只显示源 ID；选 `images/` 或数据集根目录时能自动找同级/子级标签目录，并避开点云标签 | ✅ |
| IMP-09 | 导入新建类别的颜色 | 按名称生成稳定颜色；旧批次重复的默认青色自动修复为可区分颜色 | ✅ |
| IMP-10 | 导入类别语义对齐 | 按名称/name_en/同义词建议项目类别；本项目历史批次同一源 ID 的映射、上次确认的源名称作为建议并标注冲突（老批次从 external_class 唯一值反推）；`class_<id>` 占位名被拒绝；用户确认的 source_names 写入 external_class；真实 9 名称 / ID 1,9,10,32 数据集导入后类别分布 261/90/107/189 与源标注一致 | ✅ |
| CMP-06 | Agent 发起对比 | `list_imports` 返回 active 批次/类别；`create_comparison` 生成确认卡片，确认后创建带 `comparison_id` 的任务 | ✅ |
| UI-01 | 顶栏精简与导出检查 | 移除隐藏画布/检查重复/新建对比/对比复核入口；导出前自动检查重复并弹窗提醒 | ✅（构建 + 手工验收） |
| CMP-01 | 五类差异与阈值 | unchanged / modified / class_changed / added / missing 分类正确；IoU 0.6 匹配、0.4 不匹配 | ✅ |
| CMP-02 | 同类别优先、跨类别次轮 | 同类别先配对，剩余候选再跨类；类别变化单独标记 | ✅ |
| CMP-03 | mask 优先于 bbox | 框完全重合但 polygon 不相交时判为 added + missing | ✅ |
| CMP-04 | 空 baseline / 空候选 | 分别退化为全部 added / 全部 missing | ✅ |
| CMP-05 | worker 结果落库 | 候选写独立表；主 annotation 不变；review_item 带 `kind=comparison` | ✅ |
| ACT-01 | 采用新 / 保留原 / 两者都留 | adopt 软删原并插入 edited；keep 保留原；keep_both 两条共存 | ✅ |
| ACT-02 | added 忽略/采用、missing 保留/删除 | 四种组合均按预期修改标注 | ✅ |
| ACT-03 | 非法动作、重复决策、复核收尾 | 非法动作报错；重复决策 409；review 自动 accepted/fixed | ✅ |
| ACT-04 | baseline 已被删除 | keep_original 报 stale；adopt_new 仍可完成 | ✅ |
| ACT-05 | 本图批量决策 | added 映射为 ignored，modified 映射为 keep_original，pending 归零 | ✅ |
| ACT-06 | finalize | 未处理项按保留原收尾；comparison closed；review 收尾 | ✅ |
| ACT-07 | 重复/迟到回传 | 已有决策返回 duplicate 不覆盖；comparison 结束后回传 409 | ✅ |
| ACT-08 | recompute、cancel、retry、delete | 重算保留候选并重建 items；运行中禁止删除；无决策可重试，有决策拒绝重试 | ✅ |
| ACT-09 | 决策后导出 | 采用 + 保留导出 2 条；删除导入批次后仅保留采用结果 1 条 | ✅ |
| ACT-10 | 批量采用多个候选 | 一次 `resolve_all` 插入 3 条标注、写 3 个 mask，状态全部 adopted，review 收尾 fixed | ✅ |
| ACT-11 | 批量中单条 stale | stale 项返回 failed 并回到 pending，其余项正常完成，不整批回滚 | ✅ |
| ACT-12 | finalize 全部采用新 | modified/added 转 adopted、missing 保留原；候选行清理、差异记录保留、候选引用置空 | ✅ |
| MIG-01 | v1 库升级 v2 | 新列/索引/5 张新表就位，旧数据保留，连续两次迁移幂等 | ✅ |
| MIG-02 | 数据库版本高于程序 | 启动被拒绝，避免旧代码写坏新库 | ✅ |
| API-01 | `smoke_import_compare.py` 全链路 | 导入→对比→三类差异→三种决策→复核收尾→候选清理→导出→删除批次，29/29 | ✅ |
| FE-01 | 前端构建与联调 | `typecheck`、`build` 通过；`smoke_frontend.py` 21/21（含 imports/comparisons 接口） | ✅ |
| FE-02 | 启动脚本端口归属 | 5173 被同仓库旧 Vite 占用时自动停止旧前端；当前工作区 Vite 接管 5173，`status` 显示 pid；`smoke_frontend.py` 21/21 | ✅（2026-12-02） |
| FE-03 | 复核页三栏与浅色主题 | 左队列 + 中画布 + 右「复核/标注」；画布占满剩余高度，原 1400px/76vh 限制移除；原始信号隐藏，只显示原因 | ✅（typecheck/build + Firefox headless 截图） |
| FE-04 | 画布交互 | Ctrl+滚轮缩放，普通滚轮上下平移，Shift+滚轮左右平移，空格/中键拖动，`F` 适应窗口；工作台只读画布同规则 | ✅（Firefox headless 中 Ctrl+滚轮 68%→75%；滚轮不改变缩放） |
| FE-05 | 工作台标注颜色说明 | 只读预览右上角列出当前图片实际出现的类别、色块、数量；无标注或未选图时不显示 | ✅（Firefox headless 截图：4 类/13 个标注） |
| FE-06 | Agent 回答可读性 | 长段数字/档位按 Markdown 渲染为标题、列表或表格；关键数字加粗；段落有间距 | ✅（typecheck/build；浏览器手工验收） |
| FE-07 | 工具调用不产生空气泡 | 只有 tool_calls、没有文字的 assistant 消息渲染为一行工具轨迹，不再出现「（无文字）」气泡 | ✅（浏览器手工验收） |
| FE-08 | 确认卡片「其他」 | 提问/计划/删除卡片都有自由输入；提交后不建任务/不删除，意见回灌模型重新规划 | ✅（smoke_agent + 浏览器手工验收） |
| FE-09 | 拼图视口 | 拼图支持 Ctrl+滚轮缩放、滚轮/Shift+滚轮平移、拖动、`F` 适应；模型加载改为按需（见 FE-16） | ✅（typecheck/build；浏览器手工验收） |
| FE-10 | 图库当前图片高亮 | 中央显示的图片在左侧图库有蓝色高亮框和「当前」徽标；切换图片自动滚动到可见区域，翻页不强制回滚 | ✅（typecheck/build + Firefox headless 截图） |
| FE-11 | 上下对照画布 | 对比页：上「模型标注（新推理）」、下「导入标注（原）」，选中项两栏同步高亮；工作台：模型/导入标注同时存在时自动同款上下对照，按 `import_id` 分组并复用同一套类别颜色 | ✅（typecheck/build + Firefox headless 合成数据截图） |
| FE-12 | 图库切图性能 | mask 按外接框渲染（22 个标注：putImageData 9100 万→51 万像素，450ms→6ms）；悬停预取、先换底图 | ✅（Firefox headless 实测 105ms 内显示 22 个标注） |
| FE-13 | 任意图片直接编辑 | 工作台「编辑当前图」/「编辑此图」进入 `?image=` 直接编辑；不创建复核项；保存后停留，完成后回工作台 | ✅（Firefox headless：无 pending 的 000439.png 进入直接编辑模式并显示「完成编辑」） |
| FE-14 | 导出提示与加载优化 | 导出提示去掉 `dry_run/tiling/嵌套`；标注/对比 JSON 支持 gzip；对比详情裁剪未引用 mask 并先显示底图；标注失败可重试 | ✅（`Accept-Encoding: gzip` 实测 47KB→11.7KB；mask 裁剪单测通过；typecheck/build） |
| FE-15 | 长对话中的卡片完整性 | 36 轮对话后待确认/任务结果卡片不再被 flex 压缩；卡片正文、选项和「确认删除/取消」完整可见；明细超长时卡片内滚动 | ✅（typecheck/build + Firefox headless 前后对比截图） |
| FE-16 | 模型按需加载 | API 启动/面板挂载/输入框聚焦都不再调 warmup；纯文本问答不触发 SAM3/VLM；只有 probe/视觉工具才显示冷加载提示 | ✅（2026-12-07：卸载 SAM3 后纯文本「你好」2.2s、无工具调用、SAM3 仍未加载；首次 probe 54s 后 loaded=true） |
| FE-17 | 长会话滚动摘要 | 未摘要消息达到条数/字符阈值后后台生成摘要；最近 20 条保留原文；摘要注入在项目上下文之后、Mem0 之前；失败保留旧摘要 | ✅（15 项单测通过；158 条真实会话首次摘要 13.5s/941 字，滚动更新 14.4s/1049 字；本地预算收紧后 prompt 41.9k→10.1k tokens） |
| FE-18 | 慢请求可定位 | 响应带 `Server-Timing` / `X-Response-Time-ms`；`perf_probe.py` 对比直连/代理/隧道；图库悬停预取限 2 并发；缩略图预热给前台让路 | ✅（本机直连/Vite 代理：项目列表 82/73ms、图片列表 46/44ms、缩略图 26/13ms、标注 JSON 93/66ms；原图 2.2MB 约 33ms。隧道地址需用 `--tunnel` 实测） |
| FE-19 | 工具结果拼图不再丢 | `compare_tiling` 的 off/on 拼图嵌在子对象里，前端现在会提取并分别标为「全图/分块」；拼图文件名加入模式与参数摘要，off/on 不再写同一文件；`probe_variants` 展示推荐变体的拼图 | ✅（typecheck/build；`test_compare_tiling_returns_both_modes` 断言两个 URL 不同；旧会话消息重新渲染后可显示拼图） |
| FE-20 | 计划卡片逐类参数 | 每个类别行可编辑 confidence 与 NMS（留空继承任务级，placeholder 显示继承值）；「用建议」按该 prompt 的 probe 建议填值；全局滑杆在多变类时标为「未单独设置的类别」的默认值；全局与逐类 NMS 都有范围校验 | ✅（typecheck/build；`test_create_task_per_class_confidence_and_nms`、`test_create_task_task_level_nms_inherited`；浏览器待手工验收） |
| FE-21 | 图例改名 | 工作台图例类别名双击就地编辑（Enter/失焦提交、Esc 取消），调用 `PATCH /projects/{id}/classes/{id}` 全项目同步；旧名进入 synonyms，未完成任务 spec 同步改名 | ✅（typecheck/build；`test_class_rename.py` 5 项；浏览器交互待验收） |
| FE-22 | 导出类别名 | 导出页按项目类别列出「导出类别名」，默认原名；改动进入 `ExportIn.class_names`，preview 与最终 `classes.txt`/COCO categories 使用输出名，不改项目数据 | ✅（typecheck/build；`test_export_class_names_override_preview_and_files`） |
| FE-23 | 给已有项目添加图片 | 工作台「添加图片」浏览白名单目录并扫描；root 内目录按项目根生成 rel_path，root 外目录写 `settings.sources` 并用稳定别名做前缀；不复制原图，重复扫描不重复入库；扫描后图库/总数立即刷新 | ✅（typecheck/build；Firefox headless：临时项目 2→4 张，`ext_batch/190001.jpg`，二次扫描 added=0；`test_add_images.py` 3 项） |
| FE-24 | 离开编辑页先保存 | 直接编辑模式下点「完成编辑」或「← 工作台」，有未保存修改时先 PUT 保存，成功才离开；失败留在原图并显示原因（原先会确认后直接丢弃）。Ctrl+S 改为全局保存，焦点在类别下拉/输入框时也生效（原先被按键过滤提前 return） | ✅（Firefox headless：画框→完成编辑后 GET 到 1 条 manual 标注并回到工作台；焦点在类别 SELECT 上按 Ctrl+S 同样 PUT 200） |
| FE-25 | 标注读取与 mask 渲染优化 | 元数据与 masks 并行、元数据先出框/轮廓；Worker 解码 + 共享 LRU；显示图 WebP；相邻图空闲预取；保存重映射不破坏 | ✅（`test_annotations_read.py` 5 项 + `test_image_assets.py` 7 项 + typecheck/build + 真实项目接口对比；浏览器交互待人工验收） |
| FE-26 | Agent SSE 流式输出 | 逐 token 输出按 rAF+字符预算平滑逐字显示（短回答最短展示、积压追平），草稿保留到落库消息原子替换；工具事件刷新、心跳与停止、confirm 幂等重放、旧 JSON 端点兼容 | ✅（`test_agent_stream.py` 10 项 + typecheck/build + 真实 DeepSeek SSE 流式问答 3 delta/1.65s done 验收；浏览器视觉节奏待人工验收） |
| FE-27 | 前端图像/图库加载加速 | `/display` 约 100KB WebP 替代 2MB 原图；画布/对比/预取全切换；复核页 hint 立即切图；元数据+masks 并行；SQLite 只读连接复用、JSON gzip/直接编码；缩略图内存 LRU/续跑预热 | ✅（`test_image_assets.py` 7 项 + 真实项目接口实测：标注元数据 app 7.4ms、masks 9.7ms、缩略图 2.3ms、显示图 107KB app 2.9ms、500 图列表 gzip 16KB app 15.7ms；浏览器交互待人工验收） |
| FE-28 | VLM/embedding 本地 SSD 冷启动优化 | 本地权重副本优先（缺失回退 FUSE）；视觉服务启动后台预加载 VLM；health 显示模型/加载耗时；空闲卸载后从本地盘重载；auto review 使用配置超时 | ✅（本机复制 8.3G/4.0G 权重；实测 VLM 首次本地冷加载 16.4s、空闲卸载后重载 3.7s、冷加载+verify 5.65s；`/health` loaded/load_seconds 正常；`test_vlm_review.py` 超时断言） |

**结论**：v0.2 核心链路（导入 → 对比 → 逐实例决策 → 复核收尾 → 导出 → 删除批次）
已被自动化覆盖并通过；当前全量 378 项单测（含回归评测）全部通过，导入对比冒烟 29/29，
前端 typecheck/build 通过，全量测试未出现新增失败。尚未自动化的是浏览器内对比画布的缩放、点选与视觉叠加，
发布前需按 `smoke_frontend.py` + 手工走一遍导入/对比/决策流程。

### 3.5.1 复核对比体验修复（2026-11-25）

针对 `docs/ops/problem.md` p2_2 的三项问题：

| 编号 | 用例 | 预期 | 结果 |
|---|---|---|---|
| FIX-01 | 完成对比时还有未处理差异 | 弹窗三选一：全部保留原（默认）/ 全部采用新 / 取消；保留原时 added→ignored、modified/missing→kept_original；采用新时 modified/added→adopted、missing→kept_original | ✅ |
| FIX-02 | 收尾后的候选清理 | `comparison_candidate` 行与候选 mask 目录被删除；`comparison_item` 保留、`candidate_id` 置空；`stats` 仍可回看最终采用/保留数量 | ✅ |
| FIX-03 | 批量决策性能 | 100 条 added 一次「本图全部采用新」41.3ms，逐条 resolve 3132.4ms（同一份新代码，旧实现还多 2 次统计和 2 次 HTTP 往返） | ✅ 75.8× |
| FIX-04 | 复核图与标注同步 | 换图先清空 detail；对比画布等图片 `decode()` 完成后才渲染标注层；加载中显示缩略图垫底 + 「图片加载中」遮罩；预取前后各一张复核图 | ✅（typecheck/build；浏览器手工验收建议保留） |
| FIX-05 | 完成对比后的去向 | 删除「退出筛选」；Agent 结果卡直接进 `?comparison=<id>`；完成后自动回工作台，顶部提示采用/保留/忽略/删除条数；已关闭对比显示「对比已完成」且不可重复收尾 | ✅ |

基准方式（隔离临时库，不在仓库内）：同一份新代码，同一张图 100 条 added 差异，
一次 `resolve_all` 41.3ms，逐条 `resolve_item` 3132.4ms。批量路径的收益来自：
一次读候选 mask、一次写项目 mask、一个事务插入/软删/更新、一次复核收尾、一次统计
（旧实现每条还多 2 次统计和 2 次 HTTP 往返，实际差距更大）。

### 3.5.2 可靠性补强（2026-12-04）

| 编号 | 用例 | 预期 | 结果 |
|---|---|---|---|
| REL-01 | 确认请求并发/超时重试 | 同一张卡片只有一个请求能执行；同幂等键完成后重试直接返回第一次的响应；执行中重试返回 409；`/tasks` 与 `/export` 也支持 `Idempotency-Key` | ✅（`test_reliability.py`：pending 原子认领、幂等键 new/running/done、确认/建任务/导出接口重放） |
| REL-02 | 毒任务不会无限重派 | 同一 job 超过 `tasks.job_max_attempts` 后标 failed 并推进任务状态；手动「重试」把 attempts 归零后可重新认领；`0` 表示不限制 | ✅（`test_reliability.py`；`smoke_agent.py` 38/38 回归） |
| REL-03 | 工具执行后进程中断 | 历史里悬空的 tool_call 自动补一条 `interrupted=true` 的 tool 消息并落库，模型知道「结果未记录」；等待用户确认的 pending tool_call 不补 | ✅（`test_reliability.py`） |
| REL-04 | 同一会话不并发执行 | 同一会话已有 Agent 循环时，第二个发送/确认请求直接返回 409，不交错写消息历史 | ✅（`test_reliability.py`：`session_guard` 非阻塞互斥） |

### 3.6 索引与目录浏览性能（2026-11-24）

在 4500 张图片、NTFS/FUSE 数据盘上实测：

| 场景 | 优化前 | 优化后 |
|---|---|---|
| 浏览直接含 3150 张图的目录 | 117.4s | 0.04s |
| 浏览 17 个子目录的根目录 | 2.4s | 0.04s |
| 索引 4500 张（默认 8 线程，冷/热缓存） | 173s / 70s | — |
| 索引 4500 张（自动 64 线程，冷/热缓存） | — | 41s / 16s |
| 新建项目端到端（索引 + 写库） | 约 70~180s | 16.8s（热缓存） |
| 索引进行中的目录浏览 | 数十秒到上百秒 | 0.1~4.5s（I/O 竞争峰值），结束后 0.04s |
| `/health`（多 API 进程抢写锁时） | 4.1s | 0.05s（单进程） |
| `/api/projects`（5 个项目） | 8.8s | 0.12s |
| 误选白名单根目录建项目 | 实际递归扫描整个大盘，界面看似卡死 | 点文件夹即选中；根目录二次确认；后端 20 万张上限 |

原因与修复：

1. 目录浏览复用了 `index_folder`，为了显示图片数把每张图的头都读一遍；改为
   `scandir` 只数目录项，并确认不存在 `Path.is_dir()` 的逐项 stat。
2. 索引默认 8 线程，NTFS/FUSE 单次 open/stat 延迟高；改为自动并发（封顶 64）。
3. 缩略图预热逐张 `UPDATE` 且与索引抢盘；改为批量提交、索引期间暂停、并发删除缩略图。
4. 手工 `kill` 后遗留多个 uvicorn 进程同时持有 SQLite 写锁，导致全站接口变慢；
   已清理。运维重启请用 `./scripts/user_services.sh restart`（脚本会超时强杀）。
5. `Config` 的 `data_root/db_path/subdir/allowed_roots` 改为首次解析并缓存，
   避免每个 DB 连接/缩略图路径都做一次 FUSE `resolve()+mkdir()`。
6. 建项目弹窗原先只有“选这个目录”按钮才更新已选路径；用户点进子目录后，
   界面显示子目录的图片数，实际仍在索引白名单根目录。现在点文件夹即选中，
   选中根目录会警告并二次确认，后端超过 `indexing.max_images` 直接 413。

**结论**：慢的主要原因是“浏览时读全量图片头 + 8 线程 + 多 API 进程抢锁”，不是死锁；
优化后目录浏览基本即时，4500 张项目索引约 16~20s，索引期间接口仍可响应。

### 3.7 固定回归评测（2026-11-25，2026-12-11 扩到 2000 张）

固定 2000 张、5 个数据集（新增 LLVIP）、9 个代表类的回归集；清单
`benchmarks/regression_v1.json`（seed=42），配置 `benchmarks/regression_v1.yaml`。
清单变了以后旧 `baseline.json` 会被判为 `set-changed`，需要重建基线才能继续比较。
指标定义、基线数值和每次运行的变更/状态都记录在 [benchmarks.md](benchmarks.md)。

```bash
# 构建固定清单 + 运行时软链接（只做一次）
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py build

# 第一次：纯 SAM3 固定基线（只允许跑一次，写 benchmarks/baseline.json）
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py baseline \
    --change "初始纯 SAM3 固定基线"

# 之后每次改动：Agent 多轮对话 → 计划确认 → 9 个单类任务
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py run \
    --change "worker NMS 包含度 0.85→0.9"

# 中断后续跑：复用同名项目，只补没跑完的类别（任务复用按「类别 + 图片集」匹配）
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py run \
    --reuse-project --skip-existing --change "…"
```

- 指标：实例召回/精确率@0.5、像素 micro IoU、零检出率、复核命中率、复核召回率、人工修正率；
  按类别、数据集、总体三级汇总。
- 2026-11-26 起新增**报告字段**（v1 门禁不变）：严重错误图、复核召回@10/20/30% 预算、
  thing/stuff 分组、边际精度（Δmatched/Δpred）、`device_mismatch` warning、
  `review_policy_version`；`reevaluate` 会用同一写入函数重写四份产物。
- 可选：`--rescore-clip` 在任务完成后补 clip 分并重算复核；`--vlm-review`
  在任务完成后同步跑有预算的 VLM 抽查；`--require-same-device`
  要求 baseline 与本次 GPU/dtype 一致。
- 初始纯 SAM3 基线（2026-11-25）：实例召回 **0.617**、精确率 0.381、像素 IoU 0.957、
  零检出率 0.016、复核命中率 0.316、复核召回率 **0.083**、修正率 0.915；
  分类别表与完整结果见 [benchmarks.md](benchmarks.md) 和 `data/benchmarks/<run_id>/`。
- 2000 张纯 SAM3 基线（2026-12-11）：召回 0.6608、精确率 0.4324、像素 IoU 0.9552、
  复核召回 0.3736、修正率 0.9215；引擎 0.673 s/图、墙钟 4.437 s/图。
- 当前 Agent（2026-12-14）：召回 0.6609、精确率 0.4294、像素 IoU 0.9553、
  复核召回 0.4890、修正率 0.9224；引擎 0.585 s/图、墙钟 3.622 s/图；状态 **improved**。
  两轮 GPU 不同（均为 A6000 bf16），质量可比，耗时仅作参考。
- 单轮墙钟约 3.4–4.2 小时（2000 张，含 FUSE 解码与 mask 落盘）；
  跑时不要同时跑其他标注任务。分类别质量与耗时表见 [benchmarks.md](benchmarks.md)。
- 每次运行重建「回归集 v1」项目（结果在 `data/benchmarks/<run_id>/`），
  Agent 运行保存完整 transcript 到 `agent/` 子目录。
- 结果与 `benchmarks/baseline.json` 比较，状态 `improved/mixed/ok/regression/partial/fail`：
  召回/复核召回升 ≥0.02、像素 IoU 升 ≥0.01、修正率降 ≥0.02 记 improved；
  召回/复核召回降 ≥0.02、像素 IoU 降 ≥0.01、精确率降 ≥0.05、修正率升 ≥0.02 记 regression；
  两类同时触发记 mixed。

### 3.8 模型记忆阶段 0 验证底座（2026-12-16）

离线资产入口 `scripts/exp_model_memory_stage0.py`，产物在
`data/experiments/model_memory_validation/`（原始结果被 `.gitignore` 忽略，可重建）。
阶段 0 只建测试底座，不改生产代码、不跑生产任务：

- `prepare-suite`：P1~P8 共 44 个文件 manifest 项目，固定 seed=42，按项目/变换
  类型分 router-dev 与 router-test；重复构建 `splits/suite_digest.json` 不变。
- `prepare-zoo` / `train` / `finalize-zoo`：M0~M6 模型动物园；M3 当前是标
  `provisional=true` 的域变换占位，之后用真实跨域 person 数据替换。
- `oracle`：`M0~M4 × 项目` bbox-only 指标（AP50、最佳阈值/F1、默认 0.35 F1、
  零检出率）与逐图 predictions/GT；`replay` 无 GPU 重算核对。
- `verify`：检查套件完整与 dev/test 隔离、训练/评测无同名重叠、P7 注入重复、
  M5 六类故障、oracle 矩阵齐全、M4 在 P1 上确有掉点、历史指标可复现，报告写
  `verify_report.json`。
- 现有回归/单元测试不受影响；阶段 0 不新增生产测试用例。

阶段 1（2026-12-17）：新增模型注册表/绑定/回滚契约测试
`tests/test_model_registry.py` 和 GPU 切换测试 `scripts/exp_model_memory_stage1.py`；
REST 模型接口只做列表/手动绑定/回滚/历史，无前端页面，不自动路由。

阶段 2（2026-12-17）：影子路由只有只读 REST 与后台记录，绑定修改次数必须为 0；
测试覆盖类别过滤/域打分/probe 决策（monkeypatch 视觉与 probe）以及 worker
`/probe` 真实模型调用；离线路由实验脚本 `exp_model_memory_router_test.py`
在 44 个阶段 0 项目上完成（probe 闸门 test 有害采用 0、有益采用 11）。

阶段 3（2026-12-17）：自动绑定/阈值校准/开关/手动覆盖测试 + 隔离 API+worker
端到端（40 张已复核标签自动绑定 M1、阈值 0.65、source=auto）通过；前端项目页
模型卡片和项目列表全局开关通过 `tsc --noEmit`（全局开关随后在阶段 4 收口到
Agent `set_model_automation`）。

阶段 4（2026-12-17，含修正与 Agent 化）：`tests/test_training.py` 17 项覆盖多类
整图确认（接受 auto 框/纯 auto 排除/缺失类负样本）、重复 prompt 拒绝、多类 COCO、
显式 split/分组泄漏、负样本限制、指纹幂等、项目级已确认图片 ≥100 门槛/冷却/配额/
单并发、按类别闸门通过与拒绝/样本不足、同一 model_id 多类绑定与任务解析、
共享授权/脱敏/重叠/撤回/GC、统一导入（新图+标签一次完成/已有图只导标签/纯图片
目录/外部 alias）、API model-state provenance/中文来源/当前模型汇总与轻量
model-display、Agent 模型工具 `get_model_state`/`get_training_status`/
`start_training`/`select_model`/`rollback_model`/`set_model_automation` 的确认卡片
与确认后执行（含 Agent 选择/回滚来源标签）、`training-hint` 阈值/活动任务/同指纹
已训练/404 分支；合成 3 类 30 张导入 COCO 经统一导入 →
多类 runner 1 epoch → safetensors 注册 → 隔离 worker 真实按类 probe 闸门冒烟通过
（3 类均无增益如实拒绝，不绑定）；前端模型栏只展示当前模型+来源、Agent 模型操作
确认卡片与统一导入对话框通过 `tsc --noEmit` 和 `npm run build`。

阶段 4 前端训练进度（2026-12-17 补充）：工作台新增 `TrainingProgress` 面板，
与 `TaskProgress` 共用 `ProgressPanel` 行结构与进度条样式，轮询
`GET /api/projects/{id}/training-runs` 显示 `queued`/`running` 训练的状态、
阶段、轮次、步数与百分比；`training_run` schema v10 增加 `progress_json`，
`exp_sam3_llvip_finetune.train()` 通过回调上报预计算/训练/验证进度，
`process_run` 写入准备/评估/绑定/完成/失败阶段，旧 runner 任务从
`training_runner.log` 解析兜底；Agent 模型确认卡片按钮及确认后措辞同步修正
（工具结果 `confirmed=true`）。`tests/test_training.py` 增加进度落库与日志兜底断言，
`tests/test_migration.py` 增加 v9→v10 `progress_json` 迁移测试；相关 36 项测试及
前端 `tsc`/`build` 通过。

上下文窗口保护（2026-12-18 补充）：新增 `agent/context.py`，`AgentLoop._run()` 在每次
调用模型前估算 `system+tools+messages` token；只有超过
`provider.context_window_tokens × agent.context.compact_ratio − output_reserve_tokens`
时才压缩，未触发时原样返回。压缩顺序为旧工具结果占位符（保留 tool_call_id 和工具名）
→ 截断超长工具结果 → 按完整 user 轮次丢弃最旧历史，始终保留 system、当前轮次和
tool_call/tool_result 成对关系；`configs/llm.yaml` 配置 DeepSeek 64000、本地 65536，
本地旧 `history_max_chars` 关闭。`tests/test_context_guard.py` 5 项覆盖不触发/占位/
截断/丢旧轮次/AgentLoop 集成；与 agent 预算、流式、摘要、provider 相关 51 项测试通过；
重启 API 后 `/api/agent/health` 返回 `context_window_tokens=64000`。

按范围选图与翻页保护（2026-12-18 补充）：定位到「再重新标后一半图片」失败并非上下文保护
未生效（单次 prompt 已在 53k 时压到 18k），而是 Agent 用 `list_annotations(limit=200)`
反复翻页找图片 id，12 轮累计 prompt+completion 超过 300k 单轮预算。现新增
`ImageSelection.offset/tail` 与 `repository.list_project_image_ids`，`create_task` 支持
直接选「后一半/最后 N 张/区间」；提示词与工具说明禁止翻页枚举图片；`AgentLoop` 对同类
翻页查询最多执行 3 次并以 `tool_loop` 干净停止；计划卡片保留/展示选取范围。
`tests/test_subset_selection.py` 4 项、`tests/test_probe_tools.py` 的
`test_create_task_carries_offset_tail_selection`、`tests/test_agent_budget.py` 的
`test_pagination_loop_guard_stops_repeated_queries` 覆盖；前端 `tsc --noEmit` 通过。

数据边界约束（2026-12-21 补充）：需求文档新增「外部手动、内部 Agent」产品约束。
Agent 路径工具增加项目级根目录守卫（`root_dir` + 已登记来源），`probe_prompt`/
`create_task` 缺省回落到项目根目录；`export_dataset` 改为只返回导出页入口与参数建议，
不再直接写文件；系统提示词同步明确导入/导出/外部目录必须由用户点击按钮，内部有
副作用操作仍走确认卡片。`tests/test_data_boundary.py` 5 项覆盖外部目录拒绝、外部
source 拒绝、外部 image_path 拒绝、项目根默认 source、导出不落盘；冒烟脚本项目根
改为被测目录。

---

## 4. 回归清单

改完代码后按影响面选择：

| 改动 | 至少跑 |
|---|---|
| Agent 工具/提示词 | `smoke_agent.py` + `smoke_tools.py` |
| Agent 回答/确认卡片/模型加载/SSE 流式 | `pytest tests/test_agent_stream.py` + `npm run typecheck` + `npm run build` + `smoke_agent.py`；纯文本问答后确认 worker/vision 日志没有 SAM3/VLM 加载；需要预热时 `POST /api/agent/warmup` |
| 长会话/摘要/迁移 | `pytest tests/test_session_summary.py tests/test_migration.py tests/test_reliability.py`；真实长会话对比摘要前后 prompt tokens |
| 图库性能/网络定位 | `python scripts/perf_probe.py`（直连/代理/隧道）+ 浏览器 Network 看 `Server-Timing`/TTFB |
| worker / SAM3 | `smoke_sam3.sh` + `e2e_test.py`（小样本） |
| 视觉工具 | `smoke_vision.py` + `test_vision.py` |
| 导出器 | `pytest tests/test_exporters.py tests/test_split.py` |
| 前端画布/交互/标注读取 | `pytest tests/test_annotations_read.py tests/test_image_assets.py` + `npm run typecheck` + `npm run build` + `smoke_frontend.py` + 手动冒烟 |
| 启动脚本/端口 | `./scripts/start_all.sh status` + 确认 5173 监听进程 cwd 为当前工作区 |
| 部署/网络 | `/health`、`/api/config`、WebSocket、一张自动标注 |
| 数据模型 | `pytest tests/test_quality.py tests/test_rle.py` + e2e |
| 索引/目录浏览 | `pytest tests/test_sandbox.py` + 在一个 1000+ 图目录上测 `/api/browse` 与建项目耗时 |
| 导入解析/批次 | `pytest tests/test_import_lifecycle.py tests/test_import_parsers.py tests/test_migration.py` |
| 对比匹配/决策 | `pytest tests/test_comparison_match.py tests/test_comparison_actions.py` + `smoke_import_compare.py` |
| 对比收尾/候选清理 | `pytest tests/test_comparison_actions.py -k finalize` + 手工「完成对比」三选一 |
| 前端导入/对比 UI | `npm run typecheck` + `npm run build` + 手工走导入→对比→决策→完成对比 |
| worker / 模型 / 提示词 / Agent 改动 | `python scripts/bench_regression.py run --change "…"`（先确认基线已存在；结果在 `data/benchmarks/<run_id>/`） |
| 评测指标口径 | `pytest tests/test_bench_metrics.py` |

---

## 5. 发布标准

- P0 功能（项目/标注/任务/复核/导出）端到端通过；
- `smoke_agent.py`、`smoke_tools.py`、`smoke_import_compare.py` 全绿；
- v0.2 导入/对比：COCO/YOLO 导入、五类差异、五种逐实例动作、导出验证通过；
- 回归评测：基线已记录在 `benchmarks/baseline.json`；改动后 `run` 的状态不是
  `regression`（若是，需在变更说明里记录原因并决定是否接受）；
- 单元测试无**新增**失败；已有失败需有明确记录；
- 前端 `npm run build` 通过；
- 部署环境 `/health`、登录、WebSocket、一张自动标注验证通过。

---

## 6. 文档维护约定

这三份文档（`docs/spec/`）+ 回归基线 `benchmarks.md` 随代码一起维护：

| 变更 | 更新 |
|---|---|
| 新增/修改用户可见功能 | 本文「功能总览/功能说明」 |
| 新增测试/脚本 | 本文「测试矩阵/回归清单」 |
| 组件、数据流、数据模型变化 | `architecture.md` |
| 需求优先级/验收标准变化 | `requirements.md` |
| 每次回归运行 | 完整结果在 `data/benchmarks/<run_id>/`；需要长期对比时更新 `benchmarks.md` 的汇总表 |
| 每次发布 | 更新三份文档顶部的版本/日期与测试结果 |

`docs/ops/` 下的部署手册、部署基础知识、3D 调研属于**本地运维资料**，
不纳入 Git；需要时单独维护。
