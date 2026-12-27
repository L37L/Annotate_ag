# Annotate_ag 功能与测试文档

> 版本：0.2.30（2026-12-26）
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
| Agent 自动模式 | 会话级「手动/自动」切换（默认手动、随会话持久化）；自动模式内部动作（建任务/删除/训练/模型操作/自动化设置）自动批准，`ask_human` 不等待；标注任务/训练完成后后台续跑器唤醒 Agent 汇总并生成导出确认卡片；导出写盘等外部边界仍必须用户点击确认 | Agent 面板标题切换 | ✅（导出/导入等外部边界不自动；等待中可停止；API 重启恢复 auto_running） |
| 视觉能力 | embedding 打分、VLM 描述/命名/查验 | Agent 工具 | ✅（需 Vision 服务） |
| 长期记忆 | Mem0 跨会话召回/写入 | Agent 自动 | ✅（可降级） |
| 复核 | 低置信、零检出、极小、异常长宽比 | 复核页 | ✅ |
| 质量 | 重复/嵌套分析、导出前自动检查提醒 | 导出页 / Agent | ✅ |
| 导入标签 | COCO、YOLO detect/segment，类别映射、负样本统计、批次替换 | 工作台「导入标签」 | ✅ |
| 对比复核 | Agent 发起对比任务、逐实例采用/保留/两者都留/删原 | Agent 对话 → 复核队列 | ✅ |
| 导出 | YOLO detect/segment、COCO、VOC、LabelMe | 导出页 / Agent 导出卡片 | ✅ |
| 视频项目 | 一视频一独立项目（文件夹内单选一个视频 + 分析网格/代理参数）；代理生成中显示占位、就绪后自动播放；播放时框与掩码逐帧同步；工作台 = 左侧轨道复核 + 中间播放器/时间轴 + 右侧 `TaskProgress`/`AgentPanel`；交互框/点新增轨道；有 LLM 时 SAM3 原生视频跟踪任务由 Agent 对话创建，无 LLM/服务不可达时在 Agent 不可用提示/不可达告警进入人工交互流程填写参数直接建视频任务 | 首页视频项目卡片 / 视频工作台 | ✅（轨道级复核 + 逐帧/关键帧复核编辑；不含 tracker 重传播/拆分合并） |
| 人工交互降级（无 LLM/VLM） | Agent 不可用或服务不可达时，在右栏原 API 提示下/不可达告警旁显示「是否进入人工交互流程？」入口；进入后把对话框替换为与计划卡片一致的人工参数表单（图片/视频两套字段，预填项目类别），填写后直接调用现有任务 API 创建普通 SAM3 任务，不创建 Agent 会话、不依赖 LLM/VLM；面板内轮询进度并展示人工模式任务结果/失败卡（无 Agent 专属按钮，失败不引导导出）；Agent 恢复时只提示不自动切走，可手动「切回 Agent」 | 图片/视频工作台右侧 Agent 面板 | ✅（不做抽样探测/拼图预览；图片可用处理张数上限小批量试跑；视频分析网格由导入固定） |
| 修订与反馈（Agent 自主性阶段 0） | 图片/视频全链路的标注修订历史（逻辑前后快照+差异摘要）、人工修改/复核语义反馈（漏检/误检/串类/边界/框调整/确认等）、任务级策略实验账本；可选 `reason_code`/`note` API 字段；内部查询脚本与指标口径 | `services/annotation_history.py`、`scripts/annotation_feedback_report.py`（无公开 API/前端界面） | ✅（图片+视频；自动轨道替换只存轨道摘要；不做自动回滚/规则学习） |
| 视频 Agent | 与图片一致的对话流程：抽样分析帧探测 → 视频计划卡 → 任务/进度/结果 → 轨道查询/筛选/确认/改类/删除恢复 → 导出卡片；复用媒体分派服务与卡片组件 | 视频工作台右侧 Agent 面板 | ✅（VLM 轨道复核不在首版） |
| 视频导出 | 单视频不划分（`split=all`）：COCO-Video JSON、帧图像数据集（复用图片导出器）、叠加预览 MP4；媒体感知 `ExportCard` 预览/执行/历史 | Agent 导出卡片 / 视频导出页 | ✅ |
| 视频模型微调 | 已确认轨道帧构建帧级多类训练集（时间段分组、上限抽样、gate/val 分离）、自动触发训练与按类闸门绑定、视频任务模型/绑定阈值解析、单 GPU 视频 detector delta 热切换与失败回退、工作台模型状态卡/训练进度/提示、Agent 模型工具（确认卡片） | 视频工作台 / Agent | ✅（图片/视频模型按媒体隔离；多 GPU 视频热切换暂不支持） |
| 视频帧级编辑 | 在工作台中间「播放 / 编辑本帧」切换，复用图片编辑内核：选定帧/跳帧、已有轨道单帧框/轮廓覆盖、单帧删除、单帧新增手动轨道、保存状态与 dirty 拦截、乐观锁冲突；确认仍按整条轨道在左侧执行；保存自动进入训练/导出 | 视频工作台「编辑本帧」/ 轨道「帧编辑」 | ✅（不做重传播/拆分合并/帧级独立类别/帧编辑页 SAM 精修） |
| Agent 导出 | 对话生成可编辑导出确认卡片（实时预览），确认后直接导出，结果卡片与历史查询 | Agent 面板 | ✅ |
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
- 新建项目（图片/视频）与添加图片统一通过「选择文件夹」弹窗（`FolderPickerDialog`）浏览服务器白名单目录：根目录快捷入口、上级、当前文件夹图片/视频计数、根目录警告，点击「选择此文件夹」确认；路径框只展示已选文件夹，不需要手动输入；选白名单根目录会二次确认；新建视频项目在选定文件夹后还需从列表单选一个视频文件；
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

38 个工具，分六类（`agent/tools.py::ToolRegistry` 按项目 `media_type` 分派；视频项目拒绝仅图片工具，图片项目行为不变）：

| 类别 | 工具 |
|---|---|
| 目录/探测 | folder_stats、list_images_sample、read_annotation_file、probe_prompt、compare_tiling、probe_variants、recommend_params |
| 视觉 | name_crop、inspect_image、score_crop、verify_annotation、vlm_review_task |
| 查询/复查 | list_annotations、list_zero_detection_images、list_tasks、get_task_status、analyze_annotations、dedupe_annotations、list_review_queue、list_exports |
| 对比 | list_imports、create_comparison |
| 动作 | flag_for_review、delete_annotations、create_task、export_dataset、ask_human |
| 模型记忆 | get_model_state、get_training_status、start_training、select_model、rollback_model、set_model_automation |
| 视频轨道 | list_tracks、verify_tracks、change_track_class、delete_tracks、restore_tracks |

流程：探测（阈值分档 + tiling 开/关对照）→ 计划卡片 → 人工确认 → 建任务 → 进度 → 复查。
Agent 面板在模型服务不可用或会话尚未建立时每 4 秒自动重试健康检查/建会话，并提供「重新检查」「重试」按钮，服务恢复后无需手动刷新即可继续输入。
视频项目流程与图片一致：抽样分析帧探测（`probe_prompt` 无 tiling/精度）→ `VideoPlanCard`
（提示帧/置信度/最小轨道帧数/传播方向/替换自动轨道）→ 确认建视频任务 → 统一
`TaskProgress`/`TaskResultCard` → 轨道查询/确认/改类/删除确认卡/恢复 → 视频 `ExportCard`
（无 split）确认导出；交互拉框/加点仍由工作台画面完成。

**Agent 自动模式（2026-12-22，会话级）**

- 入口与权限：Agent 面板标题提供「手动 / 自动」切换，`PUT /api/agent/sessions/{id}/mode` 持久化到 `agent_session.mode`（默认 `manual`，新会话默认手动）；`auto_running/waiting_task/waiting_training/auto_resume` 期间禁止切换/发新消息。服务端策略 `AUTO_APPROVE_ACTIONS` 自动批准项目内部动作（`create_task` 含图片/视频/对比、`delete_annotations`、`delete_tracks`、`start_training`、`select_model`、`rollback_model`、`set_model_automation`）；`EXTERNAL_CONFIRM_ACTIONS`（`export_dataset` 写盘）与未知动作仍生成确认卡片；自动模式调用 `ask_human` 会被拒绝并提示模型自行采用合理默认值，不挂起。
- 计划与执行：模型先在回复文字中说明计划，再调用 `create_task`；系统自动执行内部动作，把真实执行结果写入 tool 消息并追加系统回执（类别/范围/结果摘要，`role=system`、`name=auto`），发送 `agent_auto_approved` SSE 事件。创建任务/提交训练后会话进入 `waiting_task/waiting_training` 并记录 `auto_wait_json`，不在 LLM/HTTP 线程长时间等待。
- 自动模式提示与防反问：`ToolContext.session_mode=auto` 时工具 schema 移除 `ask_human`，并把 `create_task`/`start_training`/删除/模型操作等描述改为“由系统自动批准、不要等待用户确认”；`probe_prompt`/`compare_tiling`/`probe_variants`/`recommend_params` 的结果 note 也附自动模式提示（用户未指定范围时直接按全量建任务，不传 `limit/offset/tail`）。如果模型仍然只用文字反问“是否建立全量标注任务”等确认问句，`AgentLoop._run` 识别后追加系统提醒并自动继续本轮（最多 2 次），避免因为没有工具调用而停在 active。
- 后台续跑与导出确认：`services/agent_auto.py` daemon 线程按 `agent.auto_poll_seconds`（默认 2s）检查等待会话，用 `media.task_status/summarize_task` 或 `model_training.get_run` 等任务/训练到达终态后，通过会话锁调用 `AgentLoop.continue_auto` 写入系统完成通知并继续自动流程；任务成功完成后模型检查结果并调用 `export_dataset` 生成导出确认卡片（失败/取消时通知明确不导出旧标注、先如实汇报；训练通知摘要读取 `classes_json/metrics_json`，瞬时读取异常下轮重试），**导出确认卡片仍由用户点击确认后才写盘**。用户点击导出确认后现有 `confirm` 流程继续并汇报最终结果；自动模式不自动点击导出卡片。执行期间点停止不进入自动等待/续跑。
- 微调后重新标注：自动模式下 `start_training` 自动执行并进入 `waiting_training`；训练完成通知要求模型先查闸门/当前绑定（必要时自动 `select_model`），再按用户指令 probe + `create_task` 创建重新标注任务，重新标注任务完成后再生成导出确认卡片，不直接导出旧标注；若用户只要求训练则只汇报训练结果。
- 前端与恢复：自动模式后台执行/等待期间 AgentPanel 轮询会话（每 2s），显示自动状态条（等待任务进度/训练/恢复）与「停止自动流程」按钮，输入框禁用、任务卡操作禁用（需先停止自动流程）；恢复/刷新后从 `session.mode/state/task_id` 恢复状态与任务进度。等待态停止调用 `/cancel` 清等待、清取消信号并写系统通知，后台 worker 任务继续运行（可在任务卡单独取消）。API 启动时 `auto_running` 会话转入 `auto_resume`，提示模型先核对任务/标注/导出历史避免重复执行，连续恢复中断超过 2 次则停下提示；手动模式原有确认卡片/幂等/取消/SSE 行为不变。

导出：`export_dataset` 只生成导出确认卡片（与导出页相同的参数、共享预览与导出实现），确认前不写盘；
卡片上可编辑格式、划分比例、种子、图片处理、筛选、类别名覆盖和输出目录名，并实时刷新预览；
用户确认后 `AgentLoop` 才真正执行导出并把结果落入 tool 消息；`list_exports` 只读查询当前项目历史导出。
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
  读写项目根目录外文件、引入外部模型文件）必须由用户在界面显式操作并确认，Agent
  只提供说明与参数建议；项目内已有图片/标注/复核/任务/模型绑定/训练记录由 Agent
  工具查询与操作，其中建任务、删标注、训练、模型切换/回滚、自动化设置等有副作用
  动作仍需确认卡片。Agent 路径类工具（`folder_stats`/`list_images_sample`/
  `read_annotation_file`/`probe_prompt`/`create_task`/视觉工具 `image_path`）仅允许
  访问当前项目 `root_dir` 和已登记来源目录；`probe_prompt`/`create_task` 无显式
  source 时默认使用项目根目录；导出走 `export_dataset` 生成预览确认卡片（不写盘、
  确认前不创建目录），用户点击卡片确认后才由 `AgentLoop._resolve_export_dataset`
  执行导出（卡片确认视为人工确认）。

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
- 探测拼图只出现在相关卡片：计划卡片按 prompt/tiling 恢复匹配探测，`ask_human`
  只附带同一轮刚探测的拼图；导出、删除、对比及跨轮提问不会自动带上历史旧探测拼图；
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

Agent 导出卡片复用同一套 `ExportSpec`、预览与 `execute_export`：卡片上编辑参数后
调用 `/export/preview` 实时刷新数量和警告；确认前不创建目录，确认后才写盘并返回
结果卡片（输出目录、实际数量、警告、产物文件、跳转导出页）。导出结果/历史卡片从
会话 tool 消息解析，刷新后可恢复。`dataset_stats.json` 增加 `project_id`、
`project_name`、`output_name`、`exported_at` 元数据，`/api/exports?project_id=`
支持按项目过滤历史（旧目录缺元数据时全局列表仍可见）。

**导出请求超时与完成提示（修复「请求超时（10s）」且完成无提示）**

- 原因：`api/client.ts::request` 此前无论 GET/POST 都套用 10s 超时定时器，导出预览与导出执行（以及导出前质量检查）一旦超过 10s 就被客户端 abort 显示「请求超时（10s）」，而服务端继续完成导出写盘，前端既拿不到结果也不显示完成提示；同时 `api/exports.py::_build_snapshot` 预览和 yolo-detect 等不需要 mask 的格式也会读取每张有标注图的 mask 文件，在 FUSE/慢盘大项目上预览可超过 10s（GBA 425 图实测 14.7s）。
- 前端超时策略：`request` 仅对幂等 GET 默认应用 10s 超时 + 最多 3 次重试；POST/PUT/PATCH/DELETE 默认不设总超时，新增 `RequestOptions.timeoutMs` 显式覆盖；`previewExport`/`previewVideoExport` 带 `AbortSignal` 并显式 120s 超时，导出页/`VideoExportPanel` 选项变化或卸载时取消旧预览请求并忽略 abort 错误，避免慢响应覆盖新选项；`runExport`/`runVideoExport` 不设 10s 超时，导出中保持「导出中…」并等待真实结果返回。
- 完成反馈：图片导出页与视频导出页导出成功后，在页面右下角固定显示可关闭的绿色通知「导出完成：<输出目录>」（`.notice.export-done-notice`，`role="status"`/`aria-live="polite"`，不随滚动消失），结果卡片 `.result-box` 同步显示并 `scrollIntoView` 到视野内；新导出开始时清空旧结果与旧通知；历史列表刷新失败被单独捕获，不会把已成功的导出覆盖成错误提示。
- 后端预览/导出提速：`_build_snapshot(..., load_masks=True)` 增加开关；`build_export_preview` 固定 `load_masks=False`（预览只统计数量/划分，不读 mask）；`execute_export` 仅对 `yolo-segment` 与 `coco` 读取 mask（保留 yolo-segment 的 mask→多边形回退与 COCO 的 RLE/面积），`yolo-detect`/`voc`/`labelme` 不读 mask。GBA 项目（425 图片/274 标注/161 个 mask 文件）使用新代码实测预览 0.36s（原 14.69s），`_build_snapshot(load_masks=False)` 0.026s。此后端优化需重启 API 进程生效；前端刷新页面即可获得超时与完成提示修复。

### 2.9 视频项目（v0.2.19，2026-12-17）

独立媒体类型 `project.media_type='video'`（schema v5），不把视频塞进图片项目，也没有图片+视频混合项目；图片项目的导入/任务/工作台/导出逻辑保持不变。视频与图片共享 Agent 对话入口与服务分派，仅前端展示与 worker 执行模式不同。

**一视频一项目与导入**

- 首页项目网格中图片项目与视频项目并列；每个视频项目是独立卡片，显示缩略图、文件名、时长/分辨率/分析帧数、代理状态、轨道/任务数（`projects.py::_attach_video_summary` 附带 `project.video` 摘要，并通过 `video_media.decorate_playback` 带齐 `browser_playable`/`playable_source`/`stream_version`）。
- 新建视频项目在 `FolderPickerDialog` 选定文件夹后，从视频文件列表**单选一个**视频（`ProjectsPage`）；默认项目名取视频文件名。`POST /projects` 只接受恰好一个视频文件路径，目录扫描出多个视频、传入多个 `paths`、或对已有视频项目追加/重新扫描发现新增视频均返回 400；`POST /projects/{id}/index` 不再追加视频。
- 导入参数保存为项目 `video_defaults`：`analysis_fps`（原始帧率或 5/10/15 等，0.1~240）、`max_side`（分析长边，0=原始）、`start_sec`/`end_sec`、`max_frames`（分析帧上限，0=不限）、`proxy_mode`（auto/always/never）、`proxy_max_side`。`recursive` 仅用于定位单个目标视频，不收集同目录其他视频。
- 每个视频在导入时固定一套**规范分析帧网格**（`video_media.compute_analysis_plan`），后续自动跟踪、交互新增、前端定位与导出共用同一帧索引/坐标系；分析帧缓存为 JPEG 序列（`ensure_analysis_frames`），缩略图为 WebP，代理为 H.264 yuv420p faststart MP4（`generate_proxy`，CRF 26 + 60 帧 GOP 约 2 秒关键帧，强制偶数尺寸，后台生成并记录 `proxy_state`）。
- 旧版多视频库入口已移除：删除 `AddVideosDialog.tsx`、`VideoTaskDialog.tsx` 及 `client.ts` 中 `listVideos`/`deleteVideo`，工作台不再提供独立的「添加视频」「新建标注任务」按钮；有 LLM 时任务由 Agent 创建，无 LLM 或服务不可达时可通过下方「人工交互降级」入口直接创建视频任务。

**播放与代理（修复新导入视频无法播放）**

- 后端 `api/videos.py::video_stream`（GET/HEAD）每次读取视频最新状态：
  - 代理 `proxy_state='ready'` → 返回代理文件，`Cache-Control: private, max-age=3600`，`X-Video-Source: proxy`；
  - 代理未就绪但源视频 `browser_playable` → 回退源文件，`max-age=300`；
  - 代理未就绪且源编码浏览器不可播（如 HEVC）→ 返回 `409` JSON（含 `proxy_state`/`proxy_error`、`Cache-Control: no-store`、`Retry-After`），不输出不可解码字节，避免坏响应进入浏览器缓存。
  - 支持 HTTP Range/`206`/`416`、`ETag`/`304`（带 Range 的 If-None-Match 请求优先返回 206）、`stream_version`（代理就绪后变为 `proxy-ready-*`）；`POST /api/videos/{id}/proxy` 重新生成代理；`video_media.schedule_proxy` 幂等去重并在启动时 eager 写回 DB pending，`resume_pending_proxies` 在 API 启动时恢复排队。
- 前端 `VideoStage`：
  - 源视频不可播且代理未就绪时不挂载带源地址的 `<video>`，显示缩略图与「正在生成浏览器可播放代理…」占位及 `proxy_error`/「重新生成代理」；
  - `<video>` 以 `${video.id}:${streamVersion}` 作 key、流地址携带版本；代理 pending→ready 或重试后自动重挂载；
  - 代理就绪切换时自动静音播放（浏览器自动播放策略限制有声自动播放），并显示「开启声音」按钮（原生点击取消静音且不中断播放）；手动播放/seek/逐帧正常；
  - 工作台在 `proxy_state=pending` 时轮询 `GET /api/videos/{id}`，就绪后刷新播放器、轨道与当前帧。
- 播放叠层同步：新增 `GET /api/videos/{id}/overlay?start_frame=&end_frame=&mask_max_side=`（最多 120 帧，只返回有标注的帧，字段含 bbox/类别/轨道/`has_mask`/`rle`；`mask_max_side>0` 后端降采样）与 `GET /api/videos/{id}/timing`（`video_media.playback_frame_timing` 按实际播放文件计算分析帧的 `start_times` 起始 PTS 与 `seek_times` 帧中心时间；代理 CFR 按实际帧率，源视频 VFR 读取真实帧 PTS；无播放源返回 409）。`VideoStage` 不再用 `analysis_fps` 直接 seek：暂停/逐帧/时间轴定位用 `seek_times[frame]` 落到目标播放帧中心，`requestVideoFrameCallback` 的 `meta.mediaTime` 对 `start_times` 二分得到分析帧号（无 rVFC 时回退 rAF + `currentTime`），消除分析 fps（29.977198）与代理 fps（30000/1001）差异导致画面慢一帧；保留旧公式作时序接口未返回时的兜底，并在时序到达后自动校准。播放时按约 1 秒帧块预取当前及后续 2 块（请求带 `mask_max_side=320`，后端 `utils/rle.py::downsample` 按中心采样降采样 mask；后段最大块原始约 828KB/gzip 210KB 降至约 158KB/gzip 33KB；LRU 10 块且淘汰保护当前块；暂停定位后立即预取当前/下一块；块请求 6s `AbortController` 超时、失败 800ms 后可重试），逐帧绘制框与掩码；当前帧块缺失或 seek 时清空旧叠层避免残影；以 `presentedFrameRef`（最近 rVFC 呈现帧号）驱动侧栏/帧号回报与暂停校准；rVFC 同步链可自愈：`consume` 异常捕获不终止循环、播放中 seek 通过 `playbackEpoch` 重建链、500ms rAF 看门狗在回调被浏览器丢弃时重挂并按 `currentTime` 补画，避免播到一半标注永久消失；暂停叠层仅在父组件 `annotationsFrame === frameIndex` 时绘制，加载中保留上一帧画面叠层。播放 mask 通过 `decodeMaskPixelsScaled` 按最长边 320 采样解码、裁剪外接框，复用单个离屏 scratch canvas 写入（后段大面积/高段数噪声 mask 单帧解码从约 30ms 降到约 5–8ms），暂停后恢复按 `/video-tracks/{id}/frames/{frame}/mask` 加载全分辨率单帧 mask；`overlayRevision` 在轨道/标注刷新后清空播放缓存并重新预取；播放中仍不回写 `currentTime`，帧号回报限速约 10 次/秒。
- 播放平滑：`VideoStage` 播放中不再按回流帧号回写 `currentTime`（避免反复 seek 卡顿）；`VideoWorkspacePage` 播放期间不再轮询当前帧 annotations（播放叠层由 `/overlay` 分块逐帧驱动，原先约 300ms 一次的父级请求已移除；暂停/结束/定位后立即拉取精确当前帧），减少远程访问时的请求队列与重渲染；`AgentPanel`/`TaskProgress` 使用 `memo` 避免播放帧更新触发重渲染；视频流分块 256KB。时间轴点击定位：`VideoTimeline` 量出轨道区纵向滚动条占宽同步给刻度尺行，刻度尺/轨道条/播放头严格同宽，点击刻度、空白 lane 或轨道条都按 x 像素映射到精确帧（轨道条只负责选中、不再把点击强制跳到轨道首帧）；点击左侧轨道标签才跳到首帧。正在播放时 seek 从目标位置继续播放（`VideoStageHandle.seekFrame(frame, keepPlaying)`），逐帧/定位仍暂停；暂停时点击时间轴后按播放从该位置起播。
- 远程/SSH 链路容错：`api/client.ts::request` 对幂等 GET 做 10s 超时 + 最多 3 次尝试（网络错误或 502/503/504 退避 300/600ms 重试；外部 signal 主动 abort 时立即停止且不重试；POST/PATCH/DELETE 不重试且默认不设总超时，导出预览 POST 显式 120s 超时可取消）；任务轮询加 `tasksLoadingRef` 防止慢请求叠加并跳过隐藏标签页；当前帧 annotations 切换时 abort 上一请求；`OVERLAY_INFLIGHT_LIMIT=2` 限制叠层并发，给视频流与轮询保留连接槽。生产预览 `vite preview` 已配置 `/api`/`/ws` 代理（默认 5174，`API_PORT` 指向隔离 API）以替代 dev 逐模块加载。
- Agent 流式与播放互不阻塞：流式草稿拆为独立 `AgentStreamDraft` 组件（仅重绘气泡自身、约 20fps 节流），历史 `ChatBubble` memo 化，消息列表/任务卡/导出卡不随 token 重渲染；实测 200+ 字流式回复期间视频循环播放无丢帧；播放中当前帧标注由 `/overlay` 分块驱动，父级 annotations 轮询已移除。
- 探测拼图加载失败自动带缓存破除参数重试两次并提供「重新加载拼图」；中央 `SheetViewer` 顶栏可换行，视频项目关闭按钮显示「返回视频」（Esc 同样可返回，打开时自动暂停视频）。
- 项目卡片和视频信息条显示代理生成中/失败原因/可播放状态。

**视频工作台（与图片工作台一致的左/中/右布局）**

- 左侧 `video-tracks-panel`：交互新增类别与「框选新增/点选新增」切换、当前帧目标列表；轨道搜索/类别与状态筛选/包含已删除；轨道行可定位、确认/取消确认、改类别、删除/恢复（软删除）；`source` 徽标区分自动/人工/已确认。交互新增通过 `POST /api/videos/{vid}/tracks/prompt` 创建独立 `video_job(kind=add_track)`，worker 双向传播后生成 `source=manual` 轨道，不覆盖自动轨道。
- 中间 `VideoStage` + `VideoTimeline`：原生 `<video>` 与叠加 Canvas；框/类别/轨道号常显，暂停时按需加载当前帧 RLE mask（`GET /api/video-tracks/{id}/frames/{frame}/mask`），播放时按帧块 `GET /api/videos/{id}/overlay` 并用 `requestVideoFrameCallback` + `/api/videos/{id}/timing` 对齐呈现帧逐帧绘制框和 mask；暂停/逐帧/时间轴定位均按 `/timing` 的 `seek_times` 精确对齐目标视频帧；播放/暂停、逐帧、倍速、时间轴点击定位、空格/左右键；时间轴显示每条轨道起止跨度条。探测拼图通过 `SheetViewer` 覆盖查看。
- 右侧 `TaskProgress`（单视频任务显示中文阶段如「准备/检测/跟踪」+ 运行中 job 真实百分比，不再显示「视频 0/1（0%）」，0% 等待阶段用不定进度条；错误/取消/重试保留）+ `AgentPanel mediaType="video"`；顶栏仅保留返回/项目名与导出入口。
- 三栏宽度均可调节：左侧轨道栏与中间播放器、中间播放器与右侧 Agent/任务栏之间各有一条可拖拽 `.splitter`（最小/最大宽度限制并保证中间至少 320px），宽度写入 `localStorage`（`annotate.video.workspace.leftWidth/rightWidth`），双击分隔条恢复默认宽度。

**视频 Agent 对话（复用图片标注流程）**

- 后端公共层 `services/media.py` 按 `project.media_type` 分派任务创建/状态/取消/重试/摘要与导出预览/执行/历史；`agent/tools.py` 的 `ToolRegistry` 按媒体分派，图片工具行为不变，视频新增轨道工具。`agent/loop.py` 的 `_resolve_create_task`/`_resolve_export_dataset` 按媒体校验 spec 并调用统一服务，新增 `_resolve_delete_tracks`；`agent/prompts/video.md` 提供视频指引。
- 统一流程与工具（工具总数 32）：
  - `folder_stats`/项目概览：返回唯一视频的路径、时长、fps、分辨率、规范分析帧数、代理状态、类别、轨道/任务数；
  - `probe_prompt`：`video_media.extract_frame_jpeg` 抽样最多 8 个规范分析帧，调用 worker `/annotate`，复用图片探测的统计/阈值档位扫描/拼图与缓存（键含视频媒体），返回 `media_type="video"`、`mean_per_frame`、`sampled_frames`；拒绝 `tiling`/`compare_tiling`/`precision` 等图片专属参数；拼图经共享的 `/api/sheets/{name}` 提供给前端确认卡片；
  - `create_task`：必须先有同一 prompt 的视频探测记录；计划卡 `VideoPlanCard` 展示类别行（提示词/继承置信度/同义词/负向词）、抽样统计/拼图/建议阈值、`prompt_frame`（0..分析帧数-1）、`confidence`、`min_track_frames`、`propagation_direction`（auto/both/forward/backward）、`replace_auto`，确认提交 `VideoTaskSpec`（无 tiling/precision/NMS/图片选择）；视频任务替换旧自动轨道时保留人工/已确认/已修改轨道；
  - `get_task_status`/`list_tasks`：`video_tasks.summarize` 输出 `task_kind`/`media_type='video'`、进度、视频/轨道/帧级标注/已确认/待复核/失败统计与样本；`TaskResultCard` 视频分支显示这些统计、轨道样本与「去导出数据集/在工作台查看轨道/让 Agent 检查清理轨道」；
  - 轨道工具：`list_tracks`（类别/确认状态/来源/分数/含删除/排序/limit）、`verify_tracks`、`change_track_class`、`delete_tracks`（生成待确认 `DeleteCard`，确认后软删除，可恢复）、`restore_tracks`；`_project_track` 补齐类别名并校验项目范围；操作后刷新工作台轨道面板；
  - `export_dataset`：按媒体构造 `VideoExportSpec`（`kind=coco-video|frame-dataset|overlay-mp4`、帧范围/步长/仅标注帧、`only_verified`/`include_empty`、`video_mode`、`segmentation_format`/`materialize_frames`、帧尺寸、叠加选项、输出名、类别名覆盖），固定不划分；`ExportCard` 复用媒体感知外壳，视频分支 `VideoExportCard` 实时预览视频/帧/轨道/标注统计与产物树并确认导出；`list_exports` 显示 `media_type`/`export_kind`；
  - 未探测直接 `create_task` 被拒绝，导出传入 split 字段被拒绝。
- 前端 `AgentPanel` 保持图片/视频共用 SSE/confirm/幂等/卡片；视频对话提示与结果反馈为视频语义。

**SAM3 原生视频跟踪（非抽帧图片标注）**

- `Sam3VideoAdapter` 使用本地 `sam3-main` 的 `build_sam3_video_predictor`，输入是规范分析帧目录，不是把每帧当图片逐张调用图片适配器；`worker.video.enabled` 开启时在 `worker/server.py` 注册 `sam3_video`。
- 每个类别单独 `reset_session → add_prompt(text) → propagate_in_video`，按提示帧向两侧或指定方向传播，置信度/最小轨道帧数过滤，类别完成即上传部分结果（按 task/video/class 替换旧 auto 轨道），最终聚合为 `video_track` + `video_track_frame`；bbox/polygon 存原视频像素，mask 为分析分辨率 RLE（zlib 压缩，API 返回解码 RLE）。
- 交互框提示在适配器内转换为框中心正点，走 `Sam3VideoInferenceWithInstanceInteractivity` 的 tracker point 路径（`points` + `point_labels` 1/0，`rel_coordinates=True`）；前端 1/-1 归一化为 1/0。
- Worker `VideoJobRunner` 独立拉取 `/internal/video/*` 作业，心跳/续租/取消标志/进度/部分结果/最终结果；适配器加载在 runtime 推理锁与 OOM 保护内，建议视频模型使用独立 GPU/worker（`worker.video.*`）。

**视频模型记忆与微调（2026-12-21，与图片模型记忆同步）**

- 训练数据（`services/video_training_data.py` + `services/training_data.py::select_project_dataset`）：仅人工确认轨道（`verified/manual/edited/imported`，纯 `auto` 排除）的轨道帧入训；按帧去重多轨合并，bbox 从源视频像素换算到规范分析帧坐标，缺失覆盖类作负样本；多类 prompt 取 `name_en`（缺失回退中文名并 warning，重复拒绝）；最多抽样 `model_memory.training.max_video_frames`（默认 200）帧，按连续时间段 `video_group_frames`（默认 8）组划分 train/val/gate 且整组不跨集合；`build_video_dataset` 从分析帧缓存硬链接/复制实际帧并写 `media_type=video` manifest。`training_state`/`training_hint` 与 Agent 工具返回 `confirmed_frames/confirmed_tracks/confirmed_unit/max_video_frames`，提示文案用“帧”。
- 触发与绑定：轨道确认/改类/删除/恢复/人工新增后调用 `video_tasks.notify_track_change` → `model_training.maybe_enqueue_on_labels`；项目可微调/自动触发条件与图片一致（已确认帧数达到门槛、无活动任务、数据指纹未训练、冷却/配额/开关）。训练产物 `source/manifest/metrics` 带 `media_type`，`model_options` 禁用跨媒体模型；共享模型只匹配同媒体并以视频 sha1/路径做重叠检测；影子路由暂只支持图片项目。训练完成按类 gate 通过后按现有 `auto_route` 规则绑定。
- 任务执行：`video_tasks._resolve_task_model` 按“显式 `method.model_id` > 全部类别同绑模型 > 基座”解析，命中类别绑定且请求未显式给阈值时采用绑定阈值并标 `threshold_source=binding`；写 `task.model_id` 与 spec/payload；混合绑定回退基座。交互 `add_track` 按目标类别绑定写 `job.spec_json.model_id`。`worker/adapters/sam3_video_adapter.py::switch_model` 在单 GPU 主进程 detector 上加载并校验 safetensors delta（兼容 `detector.` 前缀、拒绝 `backbone.*` 与形状不符、保存/恢复 CPU 基座快照），多 GPU (`world_size>1`) 不支持并回退基座；`VideoJobRunner._switch_model` 切换失败自动回基座并记录 `model_fallback/model_fallback_reason`。
- 工作台与 Agent：视频工作台显示 `ModelStateCard` 与 `TrainingProgress`，模型操作确认卡片/进度面板按视频显示“帧”、已确认轨道与最多抽样帧数；`prompts/video.md` 增加视频模型微调/选择/回滚流程；Agent 模型工具在视频项目可用（确认卡片、模型 id 仅取 `get_model_state` 选项、媒体匹配限制）。

**视频帧级编辑（单工作台，2026-12-21）**

- 数据与 API：不新增表，直接覆盖 `video_track_frame` 并维护 `video_track` 统计。`video_store.frame_editor_payload` 返回当前帧编辑器数据（坐标统一为规范分析帧像素，服务端与源像素 bbox/polygon 互转，mask 为分析分辨率 RLE）；`video_store.replace_frame_annotations` 在单个 immediate 事务内按 `track_id` 做整帧 diff：未出现旧观测删除、几何/类别变更更新当前帧、无 `track_id` 的新标注创建单帧 `source=manual` 轨道（`prompt='manual:frame'`）；原 `auto` 轨道被帧级修改转 `edited`，其他来源保留并在 `meta_json.frame_edits` 记录帧号/次数；改类别仍作用于整条轨道；删除帧后重算起止/帧数/面积/置信度，无帧轨道软删除；几何未改保留 mask，多边形 ≥3 点由 `utils.polygons.polygon_to_mask` + `utils/rle.encode` 重生成分析 RLE 并保存源像素 polygon，仅改框清空 polygon/mask。帧指纹含 `video_id/frame_index` 与观测内容，PUT 不一致返回 409；保存成功发 `video_track_updated`/`video_track_deleted` 并调用 `video_tasks.notify_track_change`，训练集与导出自动使用新几何/来源。新增 API：`GET /videos/{id}/frames/{fi}/image`（分析帧 JPEG，缓存命中只读 manifest+stat，生成按缓存目录加锁）、`GET/PUT /videos/{id}/frames/{fi}/editor`；独立复核队列端点已移除。
- 前端：不设独立视频复核页；旧 `/p/:projectId/review` 视频项目链接重定向回工作台。`VideoWorkspacePage` 中间在「播放 / 编辑本帧」间切换：进入编辑暂停视频并按当前帧 `loadVideoFrame`，复用 `EditorToolbar` + `AnnotationCanvas`；左侧保留轨道列表（改类/确认/取消确认/删除/恢复，确认仍为轨道级），编辑模式当前帧标注复用 `AnnotationList`，类别管理弹窗复用 `ClassPanel`；支持上一帧/下一帧/跳帧、时间轴切帧、dirty 保存/取消确认、离开页面提醒，分析帧加载失败显示错误与「重新加载当前帧」；轨道行「定位」「帧编辑」进入对应帧并选中轨道，保存后刷新轨道/时间轴/播放叠层。`editorStore` 以 `mediaKind/docKey/videoId/frameIndex/displayUrl/thumbnailUrl/refineEnabled/docMeta` 区分图片与视频帧后端，新增 `loadVideoFrame` 与视频帧保存分支，图片路径保持原行为；视频帧模式隐藏 SAM 点/框与 AI 精修。第一版不做 tracker 重传播、拆分/合并/插值、帧级独立类别和帧编辑页 SAM 精修。

**视频导出（单视频不划分）**

| 类型 | 产物 |
|---|---|
| COCO-Video JSON | YouTube-VIS 风格 `annotations/instances_all.json`（`split='all'`，不再生成多 split）、`classes.txt`、`dataset_stats.json`；顶层 `videos/images/annotations/categories`，帧元数据引用唯一视频与规范帧号，`segmentation` 支持 RLE 或 polygon，坐标按目标帧分辨率缩放 |
| 帧图像数据集 | 选 YOLO detect/segment、COCO、VOC、LabelMe 之一；按帧选择抽帧落盘（`<video_stem>_<frame>.jpg/png`），轨道几何缩放后复用图片导出器（`SplitOptions(mode="none")`）写入 |
| 叠加预览 MP4 | `previews/<video_stem>_overlay.mp4`（H.264 yuv420p faststart），绘制 mask 轮廓/填充、框、类别名、轨道号与可选分数，仅供人工检查 |

- 公共参数：`frame_start/frame_end/frame_stride/only_annotated_frames`、`only_verified/include_empty`、`video_mode=symlink|copy|none`（帧数据集仅用 copy/none）、`materialize_frames`、`image_format`、`overlay_fps/burn_score`、`output_name/class_names`。
- `VideoExportSpec` 移除了 split 划分字段/选项，后端校验拒绝 split/ratio/stratified 字段与多 `video_ids`；`VideoExportPanel` 页面同步移除切分设置；导出预览不创建目录，执行复用共享幂等键/快照/安全输出目录；`video_export.py` 已清理旧的 split 统计死代码，`dataset_stats.json` 与 `/api/exports` 历史带 `media_type/export_kind`。
- 第一阶段限制：支持逐帧/关键帧框/多边形覆盖与单帧增删（复用帧编辑页），但第一版不做 tracker 重传播、已有轨道拆分/合并/关键帧插值、帧级独立类别、图片+视频混合项目、音频/字幕/跨视频重识别、VLM 轨道复核；自动任务每类仅在一个提示帧检测后传播，后出现目标用交互新增轨道处理。

**长视频稳定性、分析网格与播放代理修复（2026-12-24）**

- **长视频标注显存（SAM3 懒加载与 offload）**：外部 `sam3-main` 的 `AsyncImageFrameLoader` 由启动即全量解码预载（3600 帧 fp16 约 22GB，导致 `images.cuda()` 处 `Tried to allocate 20.44 GiB` OOM）改为按需 LRU 帧加载器：构造只读取首帧头拿尺寸，不做后台预载；缓存键为帧号、按 LRU 淘汰，默认 8 帧（`SAM3_IMAGE_FRAME_CACHE_SIZE` 可设 1~64），缓存张量留在 CPU fp16，`offload_video_to_cpu=True` 时 `__getitem__` 返回 CPU 张量，否则返回 CUDA 副本；`load_video_frames_from_image_folder` 按文件名末尾数字排序（兼容 `frame_000001.jpg` 与裸序号，无法提取数字时回退字典序并 warning）。`Sam3TrackerPredictor` 特征未命中/取缓存后统一 `.to(self.device)`，`pred_masks` 不再硬编码 `.cuda()`；`Sam3TrackerBase` 的 memory 特征按 `device` 搬运；`Sam3VideoInference.init_state`/`reset_state` 保留并恢复 `feature_cache.offload_state_to_cpu`，`Sam3VideoBase` 传给 tracker `init_state`。`Sam3VideoAdapter` 默认 `async_loading_frames=True`、`offload_video_to_cpu=True`、`offload_state_to_cpu=True`、`frame_cache_size=8`（`worker.video.*` 可配），`load()` 设置帧缓存环境变量，`_start` 的 `start_session` 显式传 offload 标志；`worker/video_pull.py::_prepare` 在生成分析帧前按计划帧数、生成后按实际 manifest 帧数校验 `worker.video.max_analysis_frames`（默认 6000，0=不限），超限抛出中文可操作错误，避免把超长任务送入 GPU。
- **分析网格与导入预览**：`video_media.compute_analysis_plan` 的帧数公式改为 `max(1, floor(span*fps + 0.5))`，与 ffmpeg 实际输出帧数一致。`analysis_fps=source` 且超过 `max_frames`/安全上限时自动降低 `analysis_fps` 以保留完整时长并标 `fps_adjusted=True`；显式 fps 超过上限时把 `end_sec` 缩短到实际覆盖终点并标 `truncated=True`（不再出现 `end_sec` 与 `analysis_frame_count` 覆盖范围不一致）；返回值含 `requested_analysis_fps/requested_end_sec/requested_frame_count/coverage_sec`。新增 `POST /api/video-plan-preview` 返回预览网格、`max_analysis_frames`/`exceeds_limit`、估算分析帧缓存磁盘、`proxy_recommended`/`proxy_recommend_reason` 与 `warnings`；导入对话框 `VideoOptionsFields` 防抖调用并实时显示预计帧数、分析 fps/分辨率、覆盖范围、源时长/fps/大小、估算空间、自动降帧/截断警告与代理建议，`/api/config` 返回上限与推荐阈值。
- **播放代理推荐与回填**：`video_media.proxy_recommended` 在源视频浏览器不可播、时长 ≥300s 或体积 ≥256MB 时为真，`decorate_playback` 返回 `proxy_recommended`/`proxy_recommend_reason`（项目视频摘要与视频详情一致）；`_warm_video_media` 在 `proxy_mode=auto` 下按推荐而非仅不可播触发代理；API 启动调用 `video_media.backfill_recommended_proxies` 为既有长/大视频补排代理（`always` 或 `auto`+推荐，跳过已有代理、失败、`never` 与源文件缺失）。`VideoStage` 在源视频可播但建议代理且尚无代理时显示「生成加速代理/重新生成加速代理」按钮（title 显示原因），代理生成中显示状态；源切代理时若原本在播放或原本不可播则自动静音续播。
- **播放/定位边界保护**：`VideoStage` 增加 `playingRef`/`pendingSeekRef`/`applyVideoSeek`，程序化 seek 把目标时间限制在媒体结束前（按 fps 留 guard），只在时间变化时赋值，并在 `seeked`/`ended`/`pause`/`timeupdate`/rVFC 回调中识别 pending 目标（2s 过期）；暂停同步 effect 在播放或 seek 中不回写；`onEnded` 不再无条件跳到最后一帧，避免末端自锁；`timeToFrame` 对下界/探测边界使用 1e-3 帧容差；播放中 seek 保持播放。`VideoTimeline` 以 `analysis_frame_count/analysis_fps` 计算真实覆盖终点（不再假设到源视频末尾），轨道条/播放头/点击位置均 clamp 到范围内，并显示「分析网格 N 帧 @ fps · 覆盖 start–end」及截断警告。
- **部署注意**：外部 `sam3-main` 不在本仓库内，worker 部署到 `/opt/sam3-main` 时需同步修改后的 `sam3/model/{io_utils,sam3_tracking_predictor,sam3_video_inference,sam3_video_base,sam3_tracker_base}.py` 或重建镜像；重启 API 后启动回填会为既有长视频排队代理（也可 `curl -X POST /api/videos/{id}/proxy` 手动触发）。既有项目的旧分析网格不会自动迁移，如需完整覆盖/修正范围请按新参数重新导入项目。

**视频多文件选择与标注失败诊断（2026-12-24）**

- **多视频选择**：`FolderPickerDialog` 在视频模式下列出当前文件夹的视频文件（radio、文件名、大小）；单个视频自动选中，多个视频必须选中一个后「选择所选视频」按钮才可用，未选时禁用并提示；确认通过 `FolderPickInfo.file_path` 回传选择结果，`ProjectsPage.loadFolder(path, media, preferredFile)` 保留该文件并在新建弹窗文件列表中高亮。当前文件夹没有直接视频时提示进入子文件夹或选择文件夹让后端递归查找唯一视频；后端 `POST /projects` 仍只接受该单文件路径，不会隐式导入目录中的其他视频。
- **失败摘要与 Agent 诊断**：图片/视频任务摘要增加 `error`（任务收尾包含首个失败作业错误摘要）、`all_failed`（所有作业失败）和 `job_errors`（失败作业样例：job_id/image_id 或 video_id/stage/error）；`services/agent_auto.py::_task_notification` 区分成功、部分失败（有成功结果）、全部失败/失败与取消：全部失败时明确「不要调用 export_dataset、不要用正常结果卡片代替说明」，要求结合 `error`/`failure_reasons`/`job_errors` 分析根因并给出排查/重试建议；训练失败也要求分析原因且不得声称已切换模型。`AgentLoop` 自动模式上下文、`system.md`、`video.md` 同步失败汇报规范。
- **前端失败卡片**：`TaskResultCard` 对全部失败/取消显示专用失败区域：错误摘要、失败原因统计、失败作业样例、无可用新结果提示，以及「让 Agent 分析失败原因」（发送带任务状态/成功失败数与摘要分析请求的消息）和「重试失败任务」（调用 `/api/tasks/{id}/retry` 并恢复任务轮询）；不再显示「去导出数据集/满意继续全量」等正常完成流程按钮。部分失败显示警告、失败原因和错误摘要，主按钮改为「导出已成功的结果」并提供「让 Agent 分析失败原因」；手动/自动模式均生效。

### 2.10 无 LLM 时的人工交互标注降级（v0.2.28，2026-12-25）

没有配置 LLM 或 LLM 服务不可达时，网页端仍可只靠 API + SAM3 worker 完成从参数设置到建任务、看进度/结果、复核和导出的完整主流程。

**入口与状态**

- `AgentPanel` 在 `/api/agent/health` 返回 `available=false`（未配置 key、provider 缺配置等）时，保留原有「Agent 不可用」标题、API 提示与「重新检查」按钮，并在其下新增「是否进入人工交互流程？」说明与主按钮「进入人工交互流程」；
- `available=true` 但 `reachable=false`（配置齐全、服务没起）时，在既有「模型服务暂时不可达」告警旁新增「改用人工交互流程」按钮，不替换原对话输入框；
- Agent 正常可用时界面与原有对话完全一致，不显示人工入口；人工流程由 `AgentPanel` 本地状态 `manualFlow` 控制，进入后不创建/恢复 `agent_session`，也不写聊天消息；
- 人工流程期间健康检查仍每 4 秒执行：若 Agent 恢复可用，`ManualAnnotationPanel` 顶部显示「Agent 模型服务已恢复，当前人工参数不会丢失；可点击「切回 Agent」回到对话」与「切回 Agent」按钮，**不会自动把正在编辑的表单切走**；用户点击「切回 Agent」后才退出人工流程并按原逻辑创建/恢复会话；
- 「返回」按钮可随时退出人工面板回到 Agent 离线/对话界面；人工任务创建后仍进入工作台任务列表/任务面板，与 Agent 任务使用同一套任务 API 和 worker。

**参数表单（`ManualAnnotationPanel`）**

- 进入时请求 `GET /api/projects/{id}`，读取项目名称、`classes`、`coverage.total`、`video`；类别行默认按已有类别预填（`name_en` 为空时用类别名作为提示词，同义词从 `synonyms_json` 展开），项目没有类别时保留一行空表单；加载失败显示错误与「重试」/「返回」；顶部「刷新项目信息」可重新读取项目计数/类别元数据（不覆盖正在编辑的字段，`重置参数` 才恢复默认值）。
- 图片表单字段与计划卡片保持一致：
  - 类别行：类别名、英文提示词、类别级置信度（留空继承任务级）、同义词、负向词；支持添加/删除类别（至少一行，非法行禁用开始并提示）；
  - 任务级：置信度阈值滑杆（默认 0.35）、处理张数上限（留空=全部）、高级 NMS（IoU 0.6 / 包含度 0.85 / 跨块合并 0.15）、分块放大（默认关）、精确边缘（默认标准）；
  - 显示项目名、已索引图片数、将处理张数；无图片、张数非正整数或参数超出范围时禁用「开始标注」并显示原因；提示人工模式不做抽样探测，建议用张数上限先小批量试跑。
- 视频表单字段与视频计划卡片保持一致：
  - 类别行同图片；任务级置信度（默认 0.35）、提示帧（默认取 `VideoWorkspacePage` 当前播放的安全帧号并夹到 `0..analysis_frame_count-1`）、最小轨道帧数（默认 3）、传播方向（auto/both/forward/backward）、替换已有自动轨道（默认开）；
  - 显示视频文件名、时长、分析帧率、规范分析帧数与提示帧；无视频/无分析帧/提示帧越界/最小轨道帧数非法时禁用「开始视频标注」；提示人工模式不做抽样探测/拼图预览，分析帧率与分辨率在导入时已固定。
- 人工表单不做 SAM3 抽样探测与拼图预览；视频提示帧初始值来自视频工作台当前帧，便于在画面上看到目标后进入人工流程。

**建任务、进度与结果**

- 点击开始后前端构建现有任务 spec 并调用 `POST /api/projects/{id}/tasks`，携带随表单指纹变化重置的 `Idempotency-Key`（提交期间禁用按钮，失败错误显示在表单内，网络重试不重复建任务）：
  - 图片 spec：`intent=annotate`、`images.source=""`（复用项目已索引图片，不重新扫描目录）+ 可选 `limit`、类别数组、`method`（`type=text_prompt`、首个类别提示词、置信度、NMS、tiling、precision、`smooth_level=medium`、`max_polygon_points=200`）、`granularity=mask+polygon`、`verification={enabled:true, level:'basic', vlm:false, zero_detection_retry:true}`；不调用 probe/compare_tiling，也不带 review 校准；
  - 视频 spec：`intent=annotate`、`video_ids=[video.id]`、类别数组、`method`（`prompt`、`prompt_frame`、`confidence`、`min_track_frames`、`propagation_direction`、`replace_auto`）；后端不要求 probe 缓存，直接创建普通视频任务。
- 提交成功后切换到任务视图，每 2 秒轮询 `GET /api/tasks/{id}`，终态后取 `GET /api/tasks/{id}/summary`；任务视图可「调整参数再建一个任务」（任务未终态时禁用）保留上次参数回到表单。
- 结果卡片复用抽出的 `TaskResultCard` 并启用 `mode="manual"`：隐藏「让 Agent 分析失败原因」「满意，继续全量」「让 Agent 检查/清理轨道」等 Agent 专属动作，保留统计、刷新、失败原因/失败作业样例/失败任务重试、部分失败重试与导出入口；成功可去导出数据集、在工作台查看本批图片/视频轨道、跳到复核页；全部失败/取消时只显示错误、失败原因统计、失败作业样例与人工排查说明及重试/刷新/调整参数，不显示正常导出引导；部分失败保留导出成功结果并提示先重试失败作业。
- 复用现有任务 API、幂等键与 worker pull 流程，后端任务创建/worker/SAM3 适配器均未改动；人工创建的任务仍出现在工作台任务面板与历史记录中。

**布局**

- 人工面板有独立纵向滚动区（`.manual-panel-body`），底部「开始标注/开始视频标注」「重置参数」「刷新项目信息」固定不随内容滚走；视频与图片工作台窄右栏（约 350–400px）下均可用。
- `.plan-fields` / `.plan-class-row` 网格使用 `minmax(0, 1fr)`，输入框/下拉框 `width: 100%; min-width: 0`，类别行的同义词与负向词放在跨 3 列的 `.plan-class-extra` 中，避免窄栏横向裁切；修复同时适用于 Agent 计划卡片且不改变字段含义。

**2026-12-17 验证（隔离配置/数据目录、独立 API 8011/worker 9103/Vite 5174，未触碰原仓库/原 DB/线上服务）**

- 真实 GPU（A6000，cuda:2）：40 帧 640×360 10fps 示例视频，文本 `person` 自动任务 4 条轨道 × 20 分析帧，模型加载约 25s、传播约 9.4s，最大显存分配约 6.5GB；共享负载较高的 2080 Ti 22GB 同配置 OOM，说明视频模型建议独立卡/worker。
- 交互新增：框选与正负点在中间帧（frame 10）均生成 20 帧 manual 轨道，单次约 10~12s；验证了框→中心正点与 1/-1 归一化。
- 播放修复：导入 HEVC 源视频后代理 pending 阶段 API 返回 409 `no-store`、页面显示缩略图占位「正在生成浏览器可播放代理…」；代理就绪后轮询刷新、`<video>` 自动重挂载并以版本 URL 自动静音播放，点击「开启声音」后 `muted=false` 且继续播放，原生播放/逐帧/seek 正常；Range 206、`X-Video-Source: proxy`、`max-age=3600`、`stream_version=proxy-ready-*` 验证通过。
- 单视频导入：首页独立视频卡片显示缩略图/时长/分辨率/分析帧数/代理状态/轨道数；新建视频项目为单选文件列表；文件夹含多视频/多路径/追加索引均被拒。
- 工作台无视频库/添加视频/新建标注任务入口；左侧轨道复核、中间 `VideoStage`+`VideoTimeline`、右侧 `TaskProgress`+`AgentPanel` 正常。
- Agent 端到端（隔离环境使用确定性 OpenAI 兼容 mock LLM 驱动真实 Agent 工具/SSE/确认流程 + 真实 SAM3 worker）：抽样探测返回拼图与统计 → `VideoPlanCard` 渲染并确认 → 创建视频任务、`TaskProgress` 显示 pending/running/done 阶段 → `TaskResultCard` 视频统计；在含 6 条轨道的冒烟项目上验证 `list_tracks` → `delete_tracks` 确认卡 → 确认软删除后轨道面板刷新为 5 条 → `ExportCard` 视频预览（1 视频/20 帧/5 轨道/100 标注，无切分项）→ 确认导出 `instances_all.json`（`split=all`），`ExportResultCard` 显示视频计数。测试轨道已恢复。
- 三种导出产物与预览统计一致（COCO 1 视频/20 帧/6 轨/120 标注，帧数据集 20 图 20 标签，overlay 4s MP4）；导出页 `VideoExportPanel` 无切分设置。
- 清理后 `npm run typecheck`、`npm run build` 通过；后端全量 pytest 见第 4 节结果；图片项目既有页面/导出/Worker 流程未改动。
- **2026-12-21 远程/网络优化验证**：`/overlay` 新增 `mask_max_side` 服务端降采样（`rle.downsample` 与前端 `decodeMaskPixelsScaled` 中心采样网格一致）；实测 video 3 帧 1800–1829 块 gzip 210.3KB→33.2KB（约 6.3×），帧 1500–1529 块 41.8KB→7.4KB，服务端耗时约 +50ms/块；Firefox headless 播放帧 1220→1298 期间父级 `/frames/*/annotations` 请求 0 次（此前约每 300ms 一次），叠层 `/overlay` 请求全部带 `mask_max_side=320`，canvas mask 像素持续非零；暂停后立即请求当前帧 annotations 与全分辨率 track mask 并重绘。`tests/test_rle.py` 与 `tests/test_video_backend.py` 21 项通过，全量 pytest 406 项通过，`npm run typecheck` / `npm run build` 通过；生产预览（`vite preview` 默认 5174）`/p/<project>` SPA 回退、静态 `dist` 与 `/api` 代理（含 `mask_max_side=320` 返回 200）验证通过，可用于 SSH 远程访问替代 dev 逐模块加载。本机对 preview 代理 91 次并发轮询 + keep-alive 6.2s 空闲复用全部成功；浏览器模拟连续两次 fetch 失败后 annotations 第 3 次成功（3 次请求，canvas mask 非零），验证 GET 重试生效。SSH 远程场景若 DevTools 出现 `初始连接` 数十秒或 `ERR_EMPTY_RESPONSE` 而 API 日志全 200，说明是本地端口转发/网络链路问题而非应用请求失败，需改用独立 `ssh -L` 转发或排查本地代理/VPN。另以 1600×900 与 1180×760 非全屏视口 headless 验证 11 轨道时刻度尺与轨道 lane 宽度一致（726px/306px）、点击轨道条不再跳回 0 帧，ruler 与 lane 同一 x 比例定位到同一帧（50%→985，80%→1574/1571，差异仅像素取整）。
- **2026-12-18 播放叠层验证**：隔离项目 `13627879afe5`（video 3，11 轨道，船 #7 / 人 #8）Firefox headless：主页首次加载资源 57→28 项、传输约 4.5MB→2.3MB、项目卡片 0.2–0.5s 出现；视频页首屏约 0.3s、Agent 面板懒加载正常；播放后段 frame 1733→1863（船 mask 为约 1280×720/8600 段噪点 mask）期间 132 帧仅丢 1 帧，canvas 非透明/半透明 mask 像素持续变化且截图可见 mask 与框；`requestVideoFrameCallback` 的 `mediaTime` 回调与呈现帧一致（约 29 帧/秒），暂停后仍显示全分辨率当前帧 mask；此前 frame 590→750 早期区间与 `/overlay` 30 帧块（15–54ms）验证保持通过。`test_video_backend.py` 11 项通过，全量 pytest 404 通过，typecheck/build 通过。
- **2026-12-18 播放帧时序同步修复验证**：确认根因是 `analysis_fps=29.977198` 与实际代理流 fps=`30000/1001≈29.97003` 的差异——按分析 fps 计算的 seek 时间在帧 1615 为 53.874s，落在上一帧（1614，区间起点 53.8538s）内，暂停/逐帧/拖动时间轴时画面比标注/帧号慢一帧，后段误差可达近半帧。新增 `/api/videos/3/timing` 返回 1971 个分析帧的 `start_times`（PTS 0→65.732333，对应代理 1972 帧）与 `seek_times`（帧中心 0.016683→65.749017）。Firefox headless 回归：时间轴定位到高运动帧 1949/1947/1948、轨道定位与逐帧 ±1 时实际视频帧与帧号/叠加框帧完全一致；从 0.82 定位后立即播放及播放中跳到 0.5 时，叠层帧在帧块到位后与实际呈现帧一致（`/timing` 帧号匹配），旧帧残留已清除、暂停后（如 1033/1689/1826）实际帧=帧号=叠层帧；侧栏帧号回报改由 rVFC 呈现帧驱动（10Hz 节流），暂停叠层不再先画旧帧标注。后端新增 `/timing` 409/数组单调/seek 落在对应帧区间断言，全量 pytest 404 项通过，`npm run typecheck` 与 `npm run build` 通过。
### 2.11 Agent 自主性阶段 0：修订历史、人工反馈与策略账本（v0.2.30，2026-12-26）

这一阶段只建立可信的数据底座，不改变现有标注行为、Agent 决策、Workflow 与导出。
需求背景与后续阶段见 `docs/ops/agent_autonomy_roadmap.md`。

**记录范围**

- 新表（SQLite v13，`db.init_db` 自动创建）：
  - `annotation_revision`：项目/媒体/目标类型、`image_id`/`video_id`/`frame_index`、`operation`、`actor`、`task_id`/`session_id`/`review_id`、预留 `change_set_id`、可选 `reason_code`/`note`、前后逻辑快照 `before_json`/`after_json`、差异摘要 `diff_json`、`meta_json`；
  - `annotation_feedback`：按修订 + `kind` 聚合，含 `count`、`from_class_id`/`class_id`、`source`、原因、`payload_json`（示例）；
  - `strategy_trial`：任务级策略参数（规范化 classes/method/verification/model/threshold_source）、样本数量/指纹、进度/结果、review/修订/反馈统计。
- 图片全链路写入点：`repository.replace_annotations`（人工整图保存）、`update_annotation`（PATCH）、`soft_delete_annotation`/`restore_annotation`（删除/恢复，含 API/Agent/质量入口）、`persist_auto_annotations`（worker 结果）、`discard_task_results`、`comparison._resolve_items`（逐实例采用/保留/两者都留/删原）、`import_store.activate_import`（项目级摘要）、`clip_review` 补分（只记修订不派生反馈）；
- 视频全链路写入点：`video_store.replace_auto_tracks`（轨道摘要）、`insert_manual_track`（交互新增）、`replace_frame_annotations`（帧级观测）、`update_track`/`verify_track`（改类/验证）、`soft_delete_track`/`restore_track`、内部 `add_track` 结果；
- 修订与原有标注写入在**同一 SQLite 事务**内提交；事务失败时修订一起回滚；`annotation`/`video_track` 的人工来源保护语义不变。

**差异与反馈规则**

- `services/annotation_history.py::diff_instances`：先按稳定 id（同一行/`track_id`）配对，再按 bbox IoU≥0.5 贪心配对；输出 `added_count`/`removed_count`/`class_changed_count`/`boundary_changed_count`/`box_changed_count`/`unchanged_count` 及截断示例（`mask_index` 重排不算边界修改，分数单独变化不算几何修改）。
- `diff_tracks`：按 `track_key`（其次 id）比较轨道摘要，输出新增/删除/串类/起止帧变化/来源变化。
- 人工来源（人工保存、PATCH、删除/恢复、逐帧编辑、轨道删除/改类/验证、对比采用）派生反馈：新增→`missed_detection`、删除→`false_positive`、同位置换类→`class_confusion`、polygon/面积变化→`boundary_adjust`、bbox 变化→`box_adjust`；轨道验证写入 `confirmed`；复核 `POST /api/review/{id}/resolve` 写 `confirmed`/`marked_fixed`/`ignored`（`source=review`，不伪造内容修订）。
- worker 自动回写、丢弃任务结果、导入激活、质量去重默认只记修订不派生人工反馈，避免把自动结果当成人纠正。
- 可选原因字段：`PUT /api/images/{id}/annotations`（`ReplaceIn`）、`PATCH /api/annotations/{id}`（`PatchIn`）、`DELETE`/`POST restore` query、`POST /api/review/{id}/resolve`（`ResolveIn`）、`PUT /api/videos/{id}/frames/{fi}/editor`（`VideoFrameEditIn`）、`PATCH/DELETE/restore /api/video-tracks/{id}` 均支持可选 `reason_code`/`note`；现有前端不传，行为不变。
- 修订/反馈关联任务：人工操作未显式给 `task_id` 时通过最近 `review_item.task_id` 或 `job`/`video_job` 关联最近任务。

**策略账本与查询**

- `annotation_history.sync_strategy_trial` 在任务创建、完成、取消、丢弃、状态轮询与视频作业完成时同步；`strategy_trial` 记录样本指纹（图片 id 排序 SHA1、预览前 10 个；视频 id 列表）、规范化策略、review 状态计数、修订操作计数、反馈 kind 计数。阶段 1 试点可扩展 `trial_kind`。
- 只提供内部函数：`list_revisions`、`get_revision`、`list_feedback`、`feedback_summary`、`get_strategy_trial`、`list_strategy_trials`、`sync_project_strategy_trials`。
- 内部查询脚本（无公开 API、无前端）：
  - `python scripts/annotation_feedback_report.py --project-id <pid>`
  - `python scripts/annotation_feedback_report.py --project-id <pid> --json --refresh-trials --task-id <tid> --since 2026-12-26`
  输出修订/反馈汇总、修正构成、复核率与策略账本；脚本直接读当前配置的 SQLite。

**评测口径（复用固定回归集）**

- 沿用 `scripts/bench_regression.py` 的 2000 张固定集与现有质量指标，不改动基线判定；新增 `scripts/bench_metrics.py::feedback_metrics(by_kind)` 输出人工修正数、五类修正构成 `correction_mix`、复核动作数、`review_accept_rate`/`review_fix_rate`，供阶段 1+ 的 A/B 与项目纵向实验使用（详见 `docs/spec/benchmarks.md` §5）。
- 阶段 1 起实验必须区分真实验证集与用于选参的样本；本阶段不产生自动替换，因此不改变现有导出与模型训练数据。

**限制**

- 快照只存逻辑标注/轨道摘要/帧观测，不复制原始 mask 像素；视频自动轨道替换不保存逐帧 RLE；导入激活只记录项目级摘要（old/new import_id 与数量、统计），不逐图复制大快照；像素级回滚与 ChangeSet 留待阶段 1；
- 阶段 0 不自动生成规则、不写 Mem0、不改变 Agent 提示词/工具行为；反馈数据只记录和统计。

**验证（2026-12-26）**

- 新增/更新测试：`tests/test_annotation_history.py`（图片保存/PATCH/删除恢复/复核/worker/丢弃/导入/策略账本/报告脚本）、`tests/test_video_frame_edit.py::test_video_revision_and_feedback`（视频自动替换/帧编辑/验证/删除恢复/账本）、`tests/test_comparison_actions.py::test_adopt_records_annotation_revision_and_feedback`、`tests/test_migration.py`（v13 新表迁移）、`tests/test_bench_metrics.py::test_feedback_metrics_mix_and_review_rates`；
- 全量后端测试 `.venv-mem0/bin/python -m pytest tests -q`：**487 passed**（2026-12-26，39.19s）；`ruff check` 对改动/新增文件通过；本次无前端改动，未运行前端构建。

---

---

## 3. 测试体系

### 3.1 单元测试（tests/）

| 文件 | 覆盖 |
|---|---|
| `test_rle.py` | COCO RLE 编解码、Fortran 顺序 |
| `test_split.py` | 小数据集划分、稀有类分层 |
| `test_exporters.py` | YOLO/COCO/VOC/LabelMe 产物与退化/越界/负样本；COCO/LabelMe 图片落盘、`file_name`/`imagePath`、同名图片去重、`image_mode=none` 只写 JSON |
| `test_export_roundtrip.py` | 真实 DB 快照导出回读：活动/软删标注、polygon/bbox/mask、五种格式、split；`test_preview_and_non_mask_formats_skip_mask_reads` 验证导出预览与 yolo-detect 导出不调用 `repo.read_masks`，COCO 导出仍读取 mask 写 RLE/面积 |
| `test_annotation_save.py` | 整图保存原子性：插入中途失败时原标注完整保留；成功替换时旧行仍是软删除 |
| `test_annotation_history.py` | 阶段 0 修订/反馈/策略账本：图片人工保存的漏检/误检/串类/边界/框差异与原因传播、PATCH/删除/恢复、复核结论反馈、worker 自动修订不派生反馈、丢弃任务修订、导入激活项目级修订、策略账本同步与样本指纹、报告脚本汇总与 --since 解析、API reason 字段可选 |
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
| `test_comparison_actions.py` | 五种决策、重复/非法动作、stale baseline、批量 resolve-all（多候选一次写入）、finalize（保留原/全部采用新、候选清理、missing 保留）、recompute、cancel/retry/delete、迟到回传；对比采用写 `comparison_adopt` 修订与反馈 |
| `test_bench_metrics.py` | 回归指标：PRF/IoU、贪心实例匹配、语义连通域、YOLO GT、零检出、复核命中/召回、严重错误图、复核召回@预算、边际精度、修正率；timing 加权合并；`feedback_metrics` 修正构成与复核接受/修正率 |
| `test_annotate_timing.py` | annotate_image 阶段耗时合并：非 tiling / tiling 累加、encoder 命中标记、NMS 计时 |
| `test_adapter_text_grounding.py` | 文本路径只编码不提前 grounding：annotate / annotate_with_boxes / refine（含纯几何）只调用一次 `_grounding`；失败回退库的 `_forward_grounding`（只重跑 grounding、不重复文本编码），回退再失败必须上抛；逐框 append 回退按框累计 grounding 数；空框+空文本返回空 |
| `test_task_timing.py` | 任务级耗时聚合：sum/mean/p50/p90、阶段和、encode/text 缓存命中率、非推理开销、缺失 timings 容忍、墙钟时间；流水线 `decode_prefetched_rate/decode_wait_s/serialize_wait_*/pipeline_overlap_*` 聚合 |
| `test_job_scheduling.py` | claim 按图片交错：同图跨任务 job 相邻、两个任务交替推进；单任务保持图片顺序 |
| `test_cache_pools.py` | job/interactive 特征池隔离与命中、换图清 job 池不影响交互缓存；文本 embedding 按 prompt 缓存/命中 clone/关闭缓存 |
| `test_pull_worker.py` | 单类 job 也使用 job 池与 `image_path#job` 键；同图复用解码（`decode_cached`/`decode_s=0`）、换图清编码缓存；异步上报重试/4xx 不重试/排空、结果队列背压与停止丢弃、预解码命中/等待/异常、解码 LRU、后台序列化与下一 job 推理重叠、序列化失败重试/报错、run 流水线顺序上传与停止时 release lookahead |
| `test_result_write_path.py` | 结果落库合并：批量标注单事务回滚与只清 auto 保留人工、mask 单次读写、类别缺失才新建/修色、`submit_result` 任务收尾与 progress 事件节流、无 mask 不读文件、`release_job` 退回/attempts 回退/幂等、取消任务不被完成覆盖 |
| `test_bench_plan.py` | 回归流程：抽样确定性、Agent 计划校验与回答规则、任务复用按图片集匹配、基线状态比较、复核策略版本/设备差异、历史行、复核按 task 过滤 |
| `test_plan_policy.py` | probe 驱动的阈值/分块/复核校准纯函数（无类别常量）；大目标分块否决、期望每图均值取最近阈值档 |
| `test_video_backend.py` | 一视频一项目创建/单视频校验/多视频与追加索引 400/项目视频摘要、导入参数校验、分析帧缓存与网格、播放流状态（待代理/失败 409 no-store、可播源回退、Range/HEAD/416、代理 schedule 去重与恢复、`stream_version`）、播放区间叠层（`/overlay` bbox+RLE、`include_masks=0` 与缺失帧）、视频任务创建/worker claim/心跳/结果回传/取消/重试/幂等、统一任务摘要、轨道 API（改类别/确认/软删除/恢复）、交互 `add_track` 操作、单视频三种导出（COCO-Video `instances_all.json` `split=all`/帧数据集/overlay）与 split 拒绝、视频 Agent 流程（`folder_stats`/抽样帧探测/无探测拒绝/计划卡 spec/确认建任务/轨道工具与删除确认卡/恢复/导出确认卡执行/历史字段/视频提示词）、fake predictor 多类别会话/坐标缩放/RLE 与适配器框→中心正点/点标签归一化；视频任务自动模式等待续跑到视频导出确认卡片；分析网格覆盖范围/source fps 自动降级、代理推荐与启动回填、规划预览与 worker 帧数保护、外部 SAM3 懒加载帧加载器 LRU（缺外部仓库/torch 时跳过）与适配器 async/offload 参数断言；browse 返回多视频文件列表与显式选择第二个视频创建项目；视频全部失败摘要（error/all_failed/failure_reasons/job_errors）与自动续跑通知禁止导出并要求分析诊断；人工视频 spec 无需 probe 直接建任务（`test_manual_video_task_spec_creates_task_without_probe_or_agent`：`video_ids`、`prompt_frame`、传播方向、替换自动轨道、类别置信度、唯一排队 `video_job`、无 Agent 会话） |
| `test_video_training.py` | 视频模型微调：自动轨道排除、确认轨道帧计数/每类计数、源像素→分析帧坐标换算、缺失类负样本、按连续时间段分组不泄漏、上限抽样与指纹变化、确认/取消 auto 轨道触发自动训练、`build_dataset` 实际帧/多类 COCO/gate 文件；`training_state`/`training_hint`/Agent 模型工具帧口径与确认卡；patch verify 触发 `label_growth` 自动训练；假 trainer+gate 注册视频模型/绑定 person、模型 API provenance/选项、跨媒体禁用、视频任务 `model_id` 与绑定阈值、混合绑定回退基座、交互 prompt 带 `model_id`；真实 torch 小 detector 的 safetensors delta 切换/恢复/backbone 不变/坏形状拒绝，`VideoJobRunner._switch_model` 失败回退基座标记 |
| `test_video_frame_edit.py` | 视频帧级编辑：分析帧 editor payload/mask/坐标换算、帧图像端点、修改单帧 bbox 只影响该帧并清 mask、保留其他帧与未改 mask、多边形编辑生成源像素 polygon 与分析 RLE、auto→edited 审计且进入已确认统计、无变化 no-op；指纹冲突 409、未知轨道 400、删除单帧重算轨道统计并触发 `notify_track_change`、删空软删除、新增框/多边形生成单帧 manual 轨道、训练集选择/指纹变化与导出预览联动；视频修订/反馈：自动轨道替换只记 worker 修订、帧编辑派生漏检/误检/串类/框修正、轨道验证 confirmed、删除/恢复与策略账本 |
| `test_probe_tools.py` | probe threshold_scan、compare_tiling、recommend_params、create_task 附带 verification.review；协议强制（无 probe/无 compare_tiling 拒绝、缺省用推荐值、偏离给警告）；多类别计划（逐类 probe、重复类名拒绝、混合分块建议关闭、复核校准聚合、逐类 confidence/NMS 写入与任务级继承）；probe_variants 选优与 negatives |
| `test_class_params.py` | `ClassSpec` 逐类参数回退 method；worker 主调用与同义词兜底都使用逐类值、timings 记录 class_params；`basic_signals_by_class` 单类等价、多类取最大分、逐类灰区/零检出校准 |
| `test_class_rename.py` | 类别改名同步属性/旧名进 synonyms、重名拒绝、pending 任务 spec 同步、PATCH 跨项目 404、导出 class_names 覆盖 preview 与 classes.txt |
| `test_agent_budget.py` | token / 工具调用数 / 墙钟预算触发后停止并给 stop_reason；未执行 tool_call 全部补齐；收尾回复落库且正常最终回复不重复；无 usage 不误触发 token 预算；同一查询翻页超过 3 次触发 `tool_loop` 停止且历史闭合 |
| `test_agent_auto_mode.py` | 会话级自动模式：默认手动/切换持久化/等待态拒绝消息与切换；手动模式仍挂起计划卡；自动模式工具 schema 去掉 ask_human 且 create_task/training/export 描述改为自动模式语义；纯文字“是否建立全量任务”反问触发最多 2 次自动纠偏并继续执行；create_task 不挂起直接建任务并进入 waiting_task、系统回执与 tool_call 闭合、模型上下文注入自动模式规则；任务 pending 不唤醒、done 后 runner 续跑生成导出确认卡片（确认前不写盘）、确认后导出并回到 active；ask_human 被拒绝继续、内部删除自动执行并写系统回执；AUTO_APPROVE_ACTIONS 全部分派且 export_dataset 永不自动；训练 waiting_training 终态续跑；取消等待清 auto_wait 回 active；auto_running 启动恢复 auto_resume 与连续中断重试上限 |
| `test_subset_selection.py` | `list_project_image_ids` 头/尾偏移与 limit、`resolve_image_ids` 的 offset/tail 选图、`TaskSpec.summary` 范围字段、`create_task` 工具 schema 暴露 offset/tail 且 `list_annotations` 说明禁止枚举图片 |
| `test_data_boundary.py` | Agent 外部目录工具（folder_stats/list_images_sample/read_annotation_file）拒绝项目外路径、项目根允许；probe/create_task 拒绝外部 source；`_resolve_image_ref` 拒绝外部 image_path；无显式 source 默认项目根；export_dataset 生成确认卡片时不写盘，确认后才导出 |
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
| `test_agent_export.py` | Agent 导出确认卡片/预览无写盘/参数校验；确认按编辑后的 spec 执行并与导出 API 统计一致；取消/反馈不导出；确认结果落库、重复确认被拒；HTTP 全流程（对话 → 卡片 → 编辑预览 → 确认 → 结果 → 历史）；`list_exports` 项目过滤与旧目录兼容；`dataset_stats.json` 项目元数据 |
| `test_agent_probe_context.py` | 待确认卡片的探测拼图上下文：ask_human / 导出 / 删除 / 对比卡片不继承历史旧拼图；计划卡片仍按 prompt/tiling 恢复匹配拼图；同一轮探测后的 ask_human 保留本轮拼图；API 读取旧 pending 时清理不相关拼图字段并移除内部标记 |
| `test_reliability.py` | 确认幂等键重放、stale running 回收（超时后可重新占坑、未过期仍 409）、pending 原子认领、job 最大尝试次数与手动重试归零、中断的 tool_call 自动补结果且不误伤等待确认的卡片 |
| `test_session_summary.py` | `list_messages` 返回最近 N 条、摘要按 user 边界切窗、合并旧摘要、失败/空回复保留旧摘要、阈值与限频、同会话并发去重、摘要注入顺序、截止点后 tool_call 成对保留 |
| `test_migration.py` | v1 库升级到当前版本（列/索引/新表/数据保留/幂等）、v3 会话补摘要字段与 v12 `mode/auto_wait_json` 默认值、v9 训练任务补 `progress_json`、v13 修订/反馈/策略账本表、拒绝更高版本库 |
| `test_llm_provider.py` | 本地 provider 无 key 可用、云端强制 key、JSON 模式开关、tool_choice、extra_body、`<PROVIDER>_EXTRA_BODY` 环境合并、YAML 布尔占位符展开、dict 工具参数、缓存用量解析、探测缓存、Mem0 跟随主 provider |
| `test_manual_fallback.py` | 无 LLM 人工交互降级：用人工图片 spec（`images.source=""`、`limit=2`、类别/方法/verification、无 review 校准）直接调用任务创建 API，断言任务总数/状态/spec/类别正确、同 `Idempotency-Key` 重放返回同一任务且不重复建任务、全程不产生 Agent 会话 |

### 3.2 冒烟与端到端

| 脚本 | 验证内容 | 依赖 |
|---|---|---|
| `scripts/doctor.sh` | 环境、配置、GPU 映射、依赖 | 无 |
| `scripts/quickstart.py` | 首次配置：生成/更新最小 `.env`、自动探测 API/Worker/Vision Python 解释器并写 `API_PY`/`WORKER_PY`/`VISION_PY`、生成 `configs/local.yaml`（data_root / allowed_roots / SAM3 路径 / 缓存 / 模型注册表）；支持 `--provider deepseek|local`、`--api-key`、`--local-url/--local-model/--local-context-window/--local-max-tokens/--local-thinking/--local-extra-body`、`--dry-run`、`--check` | 无 |
| `scripts/load_env.sh` | 启动/自检脚本共用的 `.env` 读取函数 `load_env_file`；支持 `KEY=VALUE`/`export`/注释/单双引号，已存在的 shell 变量优先（与 `config.load_dotenv` 一致） | 无 |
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
| export | API | `api.exports.run_export` / `_run_export` / `_build_snapshot` / `build_export_preview` / `execute_export` / `list_export_records`、`agent.tools.ToolRegistry._export_dataset` / `_list_exports`、`agent.loop.AgentLoop._resolve_export_dataset`、`exporters.base.export_dataset`、`exporters.split.assign_splits`、`repository.set_image_split` |

`--pdb` 只停 client 进程；API/worker 的函数需要在 IDE 里对 `:8010` / `:9101` 子进程 attach，或在 IDE 里单独启动对应服务后用 `--mode client --isolated-root ...` 连上去。

### 3.3 测试矩阵

| 层级 | 命令 | 覆盖 | 最近结果 |
|---|---|---|---|
| 单元 | `.venv-mem0/bin/python -m pytest tests -q`（drop 环境同；当前用 `PYTHONPATH=backend /home/ddc/miniconda3/envs/drop/bin/python -m pytest -q` 在仓库根目录运行） | RLE/划分/导出回读/沙箱/质量/视觉/记忆/导入/对比/可靠性/迁移/回归评测/LLM provider/会话摘要/分块后处理/多类别计划/分层抽样/耗时聚合/多来源索引/VOC GT/标注读取拆分/SSE 流式/图像资产加速/Agent 导出卡片/卡片探测拼图隔离/Agent 自动模式/视频一视频一项目/播放状态与代理/视频项目与 SAM3 视频适配器/单视频导出/视频 Agent 全流程/视频逐帧编辑/无 LLM 人工交互降级/导出预览跳过 mask 读取/阶段 0 修订反馈与策略账本 | **487 通过 / 0 失败**（2026-12-26 复跑；`.venv-mem0/bin/python -m pytest tests -q`，39.19s；新增阶段 0 修订/反馈/策略账本、视频修订、对比采用修订、v13 迁移与反馈指标测试） |
| 导入对比 | `python scripts/smoke_import_compare.py` | 导入、三类差异、三种决策、复核收尾、候选清理、导出、删除 | 29/29（2026-12-02） |
| 编排 | `HF_HUB_OFFLINE=1 python scripts/smoke_agent.py` | Agent 循环、挂起、确认、取消 | 38/38（2026-12-03，需离线模型缓存） |
| 工具 | `python scripts/smoke_tools.py` | 32 工具（当前）、探测、复核、删除、对比工具定义 | 42/42（2026-11-24 历史记录；2026-12-17 工具 schema 断言 32 个通过 `test_vlm_review.py`） |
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
| FE-29 | Agent 导出确认卡片 | 对话调用 `export_dataset` 显示可编辑导出卡片，修改格式/划分/筛选/类别名/输出目录后防抖刷新预览；确认前不写盘，确认后直接导出并显示结果卡片；历史查询卡片与刷新恢复 | ✅（`test_agent_export.py` 8 项 + typecheck/build；浏览器交互待人工验收） |
| FE-30 | 视频播放叠层同步与前端加载/解码优化 | 新增 `/api/videos/{id}/overlay` 区间帧叠层与 `/api/videos/{id}/timing` 播放帧时序映射；`VideoStage` 用 `seek_times` 精确 seek、对 `start_times` 二分映射 `requestVideoFrameCallback` 的 `mediaTime`，逐帧同步框与降采样 mask（longest side 320、scratch canvas、暂停立即预取、缺失块清旧叠层、暂停按 `annotationsFrame` 门控），解决分析 fps 与代理 fps 差异造成画面/标注慢一帧及后段大 mask 卡顿；rVFC 链自愈（异常捕获、播放中 seek 重建、500ms 看门狗重挂）、块超时/快速重试/淘汰保护当前块，防止播到一半叠层消失；播放期停用父级 annotations 轮询、`/overlay` 支持 `mask_max_side=320` 后端降采样（后段块 gzip 210KB→33KB），减轻 SSH/远程访问带宽与请求队列压力；`App` 路由懒加载、视频页 `AgentPanel` 懒加载，主页不再加载 Konva/AgentPanel | ✅（Firefox headless：暂停/逐帧/轨道定位/播放/播放中跳转实际视频帧=叠层帧，已修复慢一帧；整段/分段/2x/4x 播放仅偶发单块加载瞬时空白且自动恢复，未复现叠层永久消失；模拟丢弃 rVFC 回调后看门狗 500ms 内重挂并恢复绘制，模拟绘制异常后下一帧恢复；播放期 annotations 轮询 0 次、overlay 全带 `mask_max_side=320`，后段块 gzip 210KB→33KB；后端 `/timing` 与 `rle.downsample` 单测 + 前端 typecheck/build 通过） |

**结论**：v0.2 核心链路（导入 → 对比 → 逐实例决策 → 复核收尾 → 导出 → 删除批次）
已被自动化覆盖并通过；当前全量 393 项单测（含回归评测）全部通过，导入对比冒烟 29/29，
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
  复核召回 0.3736、修正率 0.9215；引擎 0.673 s/类别-图、墙钟 4.437 s/类别-图。
- 2000 张 Agent（2026-12-14，历史整轮）：召回 0.6609、精确率 0.4294、像素 IoU 0.9553、
  复核召回 0.4890、修正率 0.9224；引擎 0.585 s/类别-图、墙钟 3.622 s/类别-图；状态 **improved**。
  两轮 GPU 不同（均为 A6000 bf16），质量可比；整轮历史墙钟约 3.4–4.2 小时。
- **实例精确率为什么低**：实例精确率是逐实例一对一 IoU@0.5，不是像素精度；当前 Agent 像素
  precision 0.990、pixel recall 0.965、micro IoU 0.9553，但 Cityscapes 语义 GT 按连通域拆实例、
  SAM3 对同一目标输出多个碎片/重叠 mask，除一个匹配外都算 FP（Cityscapes 未匹配预测 8468，
  占总体 FP 9267 的 91.4%；如 GT 4 辆车→31 预测、匹配 1，但像素 IoU 0.966）。详见
  [benchmarks.md](benchmarks.md) §2.3。
- **当前可达耗时（2026-12-15 干净流水线复测，100 张 car+person，A6000 bf16，关自动 VLM 抽查）**：
  顺序聚合 142.50 s = **0.7125 s/类别-图**（双类唯一图 1.425 s）；并发 98.16 s =
  **0.4908 s/类别-图**（双类唯一图 0.982 s）；单任务引擎 0.70 s/图、并发 0.41–0.56 s/图；
  预解码 0.99、序列化等待 1–18 ms。全量 2000 张（3352 类别-图）未用当前代码重跑，按单任务
  顺序线性估算约 39 分钟（仅参考）；历史 3.622 s/类别-图不可再当作当前吞吐。分类别质量与
  耗时表见 [benchmarks.md](benchmarks.md)。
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
阶段、轮次、步数与百分比；`training_run` schema v11 增加 `progress_json`，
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
`create_task` 缺省回落到项目根目录；导出采用导出确认卡片（预览不写盘，用户点击
卡片确认后才执行，卡片确认视为人工确认），与导出页共用同一预览/执行链路；系统提示词
同步明确导入/导出/外部目录必须由用户显式操作并确认，内部有副作用操作仍走确认卡片。
`tests/test_data_boundary.py` 覆盖外部目录拒绝、外部 source 拒绝、外部 image_path 拒绝、
项目根默认 source、导出预览不落盘；冒烟脚本项目根改为被测目录。

视频模型微调同步（2026-12-21）：新增 `tests/test_video_training.py` 3 项覆盖视频确认轨道帧训练集
（自动轨道排除、分组防泄漏、上限抽样、坐标换算、实际帧与多类 COCO/gate 构建）、训练状态/hint
与 Agent `get_model_state`/`start_training` 帧口径及确认卡、轨道确认触发自动训练、假 trainer+gate
注册视频模型并绑定 person、视频模型 API provenance/跨媒体禁用、视频任务 `model_id`/绑定阈值/混合
绑定回退基座/交互 prompt 绑定、真实 torch 小 detector 的 delta 热切换/恢复/backbone 不变/坏形状
拒绝以及 `VideoJobRunner._switch_model` 失败回退基座；全量后端 pytest `454 passed`，前端
`tsc --noEmit` 与 `npm run build` 通过。真实 GPU 视频 predictor delta 加载与完整训练 runner 尚未在
本次自动化中执行（专项测试使用假 trainer/gate/detector 与真实 safetensors 参数切换）。

Agent 自动模式（2026-12-22，2026-12-24 补充防文字反问修复）：`tests/test_agent_auto_mode.py` 9 项与 `tests/test_video_backend.py::test_video_auto_mode_resumes_waiting_task_to_export_card`；覆盖会话模式 API/持久化、手动回归、自动模式工具 schema 语义、纯文字确认反问自动纠偏、自动建任务→waiting_task→runner 续跑→导出确认卡片、确认前不写盘与确认后导出、ask_human 拒绝、内部动作白名单与导出永不自动、训练 training wait 续跑、等待取消/启动恢复与重试上限、视频任务续跑；后端全量 pytest `468 passed`（2026-12-24 复跑含修复：训练通知读取 `classes_json/metrics_json`、失败/取消不导出提示、执行中停止不进入自动等待、自动模式工具描述/探测提示去除等待用户确认语义并识别纯文字确认反问后自动继续，最多 2 次；顺手清理 `api/agent` 等待取消后的取消信号），前端 `tsc --noEmit` 与 `npx vite build` 通过（2026-12-23）。未启动真实 GPU 手工走浏览器自动模式端到端。当前全仓 `ruff check backend worker tests` 仍有 36 项未使用变量/导入告警（不在本次自动模式改动文件内，本轮未处理）。

配置简化与本地模型适配（2026-12-24）：新增 `scripts/quickstart.py` 自动生成/更新最小 `.env`、探测 `API_PY`/`WORKER_PY`/`VISION_PY` 并生成 `configs/local.yaml`（`data_root`/`allowed_roots`/SAM3 路径/缓存/模型注册表；优先级高于 default/models/llm，已加入 `.gitignore`；仅当 `default.yaml` 的 `paths.project_root` 与当前仓库一致时复用旧绝对路径）；`start_api.sh`/`start_worker.sh`/`start_vision.sh`/`start_all.sh`/`doctor.sh` 支持 `.venv`、`.venv-mem0`、`.venv-worker` 与常见 conda 路径自动探测，并统一通过新增的 `scripts/load_env.sh` 读取 `.env`（支持引号/注释/`export`，与 `config.load_dotenv` 一致地保留 shell 已导出变量优先；此前直接 `source .env` 会覆盖 shell 变量）；`start_worker.sh` 不再提前写死 `HF_HOME`/`TORCH_HOME`，改由 `apply_runtime_env()` 从配置（含 `local.yaml`）设置；`configs/llm.yaml` 的 `local_llm`/`local_qwen` 增加 `LOCAL_LLM_*/LOCAL_QWEN_*` 环境参数（base_url/model/上下文窗口/max_tokens/JSON 模式/thinking/auth/温度/超时/重试），`OpenAICompatProvider` 支持 `<PROVIDER>_EXTRA_BODY` JSON 递归合并覆盖 `extra_body`，并把 `chat_template_kwargs.enable_thinking` 的字符串布尔值归一化为布尔；`config.py::_expand_env` 对整段 `${VAR:-true|false}` 占位符展开为 bool，修复 `VISION_ENABLED=false` 被 `bool("false")` 当作启用的旧问题；`.env.example` 精简为最小 LLM 配置模板，README 重写为简介 / 快速开始 / 使用 / 更换模型。`tests/test_llm_provider.py` 增加环境变量 `extra_body` 合并与布尔占位符展开断言。

脚本目录清理（2026-12-24）：删除被 `quickstart.py`/`doctor.sh` 取代或只适用于作者本机的一次性脚本（`setup_api_env.sh`、`setup_worker_env.sh`、`diagnose_env.sh`、`diagnose_drop_env.sh`、`health.sh`、`diagnose_sam3_dtype.py`、`eval_cityscapes_metrics.py`、`quickstart.sh` 包装脚本）及 `__pycache__`；`install_mem0_env.sh`、`run_tests.sh`、`smoke_sam3.sh`、`user_services.sh` 改用 `scripts/load_env.sh` 并按 `.venv`/`.venv-mem0`/`.venv-worker`/conda 自动探测解释器；`smoke_sam3.sh` 不再内置作者本机图片路径，改为 `<图片> [提示词]` 参数或 `IMG` 环境变量；`pyproject.toml` 的记忆依赖说明同步更新。保留 benchmark、评测与模型记忆实验脚本。验证：`bash -n` 全部 shell 脚本、`py_compile`、`quickstart.py --dry-run` 与临时目录写入、`smoke_sam3.sh` 参数校验通过；`./scripts/doctor.sh` 通过（全量离线 pytest **466 passed**，2026-12-24）。

视频帧级编辑（单工作台整合，2026-12-21）：独立 `VideoReviewPage` 与前端/后端 review-queue
链路已移除，旧视频 `/review` 路由重定向回工作台；帧编辑模式、轨道确认、类别管理、dirty 守卫与
错误重试统一在 `VideoWorkspacePage` 内复用 `EditorToolbar`/`AnnotationCanvas`/`AnnotationList`/
`ClassPanel`/`editorStore`。新增 `tests/test_video_frame_edit.py` 2 项覆盖分析帧 editor/图像端点、
坐标换算与 mask RLE、单帧 bbox 覆盖/清空 mask/保留其他帧、多边形编辑生成 RLE、auto→edited 与
`frame_edits` 审计、无变化 no-op、指纹冲突 409、未知轨道 400、删除单帧/删空软删、新增单帧 manual
轨道、训练选择指纹变化与导出预览、`notify_track_change` 触发；全量后端 pytest `456 passed`，
前端 `tsc --noEmit` 与 `npm run build` 通过。未在自动化中启动真实 GPU/浏览器做手工逐帧拖动冒烟。

长视频稳定性与分析网格/代理修复（2026-12-24）：`tests/test_video_backend.py` 新增 4 项分别覆盖（1）`compute_analysis_plan` 的 ffmpeg 对齐帧数、显式 fps 截断 `end_sec` 与 source fps 超过 `max_frames` 自动降 fps 保留完整时长；（2）`proxy_recommended` 按不可播/300s/256MB 判定、`decorate_playback` 字段与 `backfill_recommended_proxies` 对既有行补排/跳过规则；（3）`POST /api/video-plan-preview` 返回估算/警告，以及 `VideoJobRunner._prepare` 在计划/实际帧数超过 `worker.video.max_analysis_frames` 时拒绝执行；（4）外部 `sam3-main` `AsyncImageFrameLoader` 构造不预载、CPU fp16 形状、数字文件名排序、LRU 容量淘汰与 `copy_data_to_device` 在 offload 时返回 loader；原有适配器测试补充断言 factory 收到 `async_loading_frames=True`、`start_session` 带 `offload_video_to_cpu/offload_state_to_cpu=True`。全量后端 pytest **472 passed**（2026-12-24，`.venv-mem0/bin/python -m pytest tests -q`），前端 `node_modules/.bin/tsc --noEmit` 与 `npx vite build` 通过。本轮未在真实 GPU/部署环境复跑超长视频 OOM 任务与浏览器播放手工冒烟；已提供外部 SAM3 补丁同步说明与既有视频代理回填/手动 `POST /api/videos/{id}/proxy` 验证方式。

视频多文件选择与失败诊断（2026-12-24）：`tests/test_video_backend.py` 新增 `test_video_browse_lists_files_and_explicit_choice_creates_project`（browse 返回目录内两个视频文件，显式选择 `clip_b.mp4` 可创建唯一视频项目）、`test_video_failed_task_summary_and_auto_notification_guide_diagnosis`（视频任务全失败后任务状态 `partial`、`error` 带具体 OOM 信息，摘要 `all_failed/error/failure_reasons/job_errors` 完整，自动续跑通知包含「不要调用 export_dataset」与根因且不含成功导出指令）；`tests/test_agent_auto_mode.py` 新增 `test_auto_mode_failed_task_notifies_root_cause_and_no_export`（图片任务失败自动续跑时通知/模型上下文带根因与失败字段，模型输出失败分析建议，会话回 active、无导出确认卡片）。全量后端 pytest **475 passed**（2026-12-24）；前端 `tsc --noEmit` 与 `npx vite build` 通过；以 stub API + Vite preview + Firefox headless 验证文件夹弹窗在包含两个视频时展示两份可选项、未选时禁用确认、选择第二个视频后按钮变为「选择所选视频」并回填新建弹窗选中 `b.mp4`。

无 LLM 人工交互标注降级（2026-12-25）：`tests/test_manual_fallback.py::test_manual_image_task_spec_creates_task_without_agent`（人工图片 spec `images.source=""`+`limit=2` 直接建任务、幂等重放同一任务、只建一任务、无 Agent 会话）与 `tests/test_video_backend.py::test_manual_video_task_spec_creates_task_without_probe_or_agent`（人工视频 spec 不要求 probe、`prompt_frame=2`/`propagation_direction=both`/`replace_auto=false`/类别置信度 0.45、唯一排队 `video_job`、无 Agent 会话）通过；`test_video_backend.py` 其余回归 19 项 + `test_manual_fallback.py` 共 20 项通过；全量后端 pytest **477 passed**（`.venv-mem0/bin/python -m pytest tests -q`，89.53s），`ruff check backend worker tests` All checks passed，前端 `npm run typecheck` 与 `npm run build` 通过。隔离完整系统（`ANNOTATE_AG_CONFIG_ROOT=/tmp/annotate_manual_e2e`，API 8011、独立 GPU worker 9111 绑 RTX 2080 Ti GPU1、Vite preview 5188，`VISION_ENABLED=false` 且未配置 LLM key）用 Firefox headless 验证：
- 图片项目 3 图 2 类（卡车/truck、人/person）：右栏显示「Agent 不可用」及 API 提示 + 「是否进入人工交互流程？」，进入后表单预填类别、默认置信度 0.35；将处理张数上限改为 2 后开始标注→任务「小批量任务」完成 2/2，结果卡显示「导出当前结果」「在左侧查看本批图片」「调整参数再建一个任务」，无任何「让 Agent」按钮，项目 `agent/sessions` 始终为空；再添加空类别行时开始按钮禁用并提示类别/提示词校验。
- 视频项目 `truck_small.mp4`（6 分析帧 @5fps）：先在播放器用「帧 ▶」切到当前帧 2，再进入人工流程，表单提示帧默认自动取 2、类别预填卡车/truck、视频元信息与人工模式无探测提示显示；把提示帧改为 99 时开始按钮禁用并提示 0–5 越界；改回 2 开始视频标注→SAM3 视频任务完成 1/1，结果 1 视频/1 轨道/6 帧级标注/待复核 1，轨道样例「#1 卡车 auto 帧 0–5 分数 0.875」，结果卡提供「去导出数据集」「在工作台查看轨道」，无 Agent 动作。
- 失败任务（项目图片文件被移走）：创建后任务全失败，人工结果卡显示「没有任何作业成功完成」、FileNotFoundError 错误、失败原因统计、失败作业样例和人工排查说明，仅有「重试失败任务」「刷新」「调整参数再建一个任务」，无「让 Agent 分析失败原因」、无正常导出按钮。
- Agent 恢复：人工表单编辑中把临时配置切到本地 stub LLM（`available=true, reachable=true`）并重启 API，前端健康轮询后显示「Agent 模型服务已恢复，当前人工参数不会丢失；可点击「切回 Agent」回到对话」与「切回 Agent」，表单中已填的张数上限 3 保留、未自动切走且 `agent/sessions` 仍为空；点击「切回 Agent」后回到对话输入框并创建会话。
- 不可达入口：临时配置指向未监听的本地服务（`available=true, reachable=false`），右栏显示「模型服务暂时不可达」告警和「改用人工交互流程」按钮，点击后正常进入人工表单。
- 窄视口（1024×700 浏览器视口，实际内容高 626、右栏宽 351/361px）：图片/视频人工表单 `.manual-panel-body` 为 `overflow-y:auto` 可滚动（图片 scrollHeight 697 > clientHeight 416，视频 531 > 416），底部开始按钮 bottom=616 始终在视口内，所有输入框/下拉框无横向裁切（clippedInputs=0），页面无横向溢出；首轮 1440 宽截图中发现的类别行网格换列裁切已通过 `minmax(0,1fr)` + 输入框 `width:100%;min-width:0` + `.plan-class-extra` 跨列修复并复测通过，Agent 计划卡片共用同一网格样式。

导出请求超时与完成提示修复验证（2026-12-25）：新增 `tests/test_export_roundtrip.py::test_preview_and_non_mask_formats_skip_mask_reads` 通过（预览与 yolo-detect 导出不调用 `repo.read_masks`，COCO 导出仍读取 mask）；导出相关回归 `tests/test_export_roundtrip.py tests/test_exporters.py tests/test_agent_export.py tests/test_class_rename.py` **38 passed**；全量后端 pytest **478 passed**（`.venv-mem0/bin/python -m pytest tests -q`，55.50s）；`ruff check backend worker tests` All checks passed；前端 `npm run typecheck` 与 `npm run build` 通过。对 GBA 项目（`b0329fbbb341`，425 图片/274 标注/161 个 mask 文件）用新代码直接测 `_build_snapshot(load_masks=False)` 0.026s、`build_export_preview` 0.36s（旧代码经 API 实测 14.69s）。以延迟 12s 的 stub API（`/export/preview` 与 `/export` 均延迟 12s）+ Vite preview + Firefox headless 验证导出页：预览 11.1s 后正常显示 425 张图片/274 条标注、无「请求超时」错误；点击「开始导出」12.1s 后完成，右下角固定通知显示「导出完成：/tmp/export_fix_e2e/data/exports/GBA_yolo-detect」并可点「知道了」关闭，结果卡显示输出目录/实际写入/产物文件，按钮恢复「开始导出」且无错误条。说明：后端 mask 跳过优化需重启当前运行中的 API（8010）进程后生效；前端超时与完成通知刷新页面即生效。

---

## 4. 回归清单

改完代码后按影响面选择：

| 改动 | 至少跑 |
|---|---|
| Agent 工具/提示词 | `smoke_agent.py` + `smoke_tools.py` |
| Agent 回答/确认卡片/模型加载/SSE 流式 | `pytest tests/test_agent_stream.py` + `npm run typecheck` + `npm run build` + `smoke_agent.py`；纯文本问答后确认 worker/vision 日志没有 SAM3/VLM 加载；需要预热时 `POST /api/agent/warmup` |
| Agent 自动模式/后台续跑 | `pytest tests/test_agent_auto_mode.py tests/test_agent_export.py tests/test_video_backend.py -k "auto_mode or agent or export"` + `npm run typecheck` + `npm run build` + 隔离 API/worker/Vite 下切自动模式下达指令：自动计划/建任务→等待完成→生成导出确认卡片→确认前无导出目录→确认后导出；检查停止等待、刷新恢复、手动模式回归 |
| 无 LLM 人工交互降级 | `pytest tests/test_manual_fallback.py tests/test_video_backend.py -k "manual or lazy"` + `npm run typecheck` + `npm run build` + 隔离无 LLM/VLM API（未配置 key、`VISION_ENABLED=false`）+ worker + Vite preview 下验证：图片/视频项目右栏显示「是否进入人工交互流程？」→进入表单预填类别/视频提示帧取当前帧→修改张数上限或提示帧后直接建任务→真实 SAM3 图片/视频任务完成、结果卡无 Agent 动作→失败任务显示失败卡且无导出引导→在表单编辑期间恢复 Agent 可用只显示恢复横幅且参数保留、点击「切回 Agent」才切走→窄右栏表单可滚动、底部按钮可见且输入框无横向裁切；`available=true/reachable=false` 时「改用人工交互流程」入口可用 |
| Agent 导出/导出卡片 | `pytest tests/test_agent_export.py tests/test_exporters.py tests/test_export_roundtrip.py` + `npm run typecheck` + `npm run build` + 手工走导出卡片编辑/预览/确认/历史 |
| 导出页请求超时/完成提示/预览性能 | `pytest tests/test_export_roundtrip.py tests/test_exporters.py tests/test_agent_export.py tests/test_class_rename.py` + `npm run typecheck` + `npm run build` + 慢接口回归（stub 延迟 >10s）：打开导出页确认预览无「请求超时（10s）」并正常显示统计；开始导出等待 >10s 后仍成功完成，右下角出现「导出完成：<输出目录>」固定通知、结果卡显示输出目录/文件，按钮恢复「开始导出」；切换选项时旧预览被取消且不覆盖新结果；图片/视频导出页均验证 |
| 视频项目/视频导出/视频 Agent/视频模型微调/帧编辑 | `pytest tests/test_video_backend.py tests/test_video_training.py tests/test_video_frame_edit.py tests/test_training.py tests/test_model_registry.py tests/test_vlm_review.py` + `npm run typecheck` + `npm run build` + 隔离 API/worker/Vite 下走单选视频导入→待代理占位/就绪自动播放→工作台左侧轨道/中间播放器/右侧 Agent→「编辑本帧」改框/改多边形/新增/删除/保存/确认轨道→Agent 探测/计划卡/确认任务→轨道清理确认→视频导出确认卡/产物；真实 GPU 用短视频冒烟 SAM3 视频模型加载/传播/交互（确认无 OOM、不干扰图片 worker）；改长视频/帧加载/分析网格/代理时额外验证：导入预览帧数与覆盖范围符合预期、超 `worker.video.max_analysis_frames` 明确报错、长视频 SAM3 任务显存随缓存帧数受控（无全量帧 OOM）、启动后既有长视频代理回填/手动 `POST /api/videos/{id}/proxy`、源视频切换代理时不卡顿且末端定位不自锁；改多视频导入/失败处理时额外验证：含两个视频的文件夹在文件夹弹窗/新建弹窗都能明确选择目标视频并只导入一个、任务失败/部分失败时前端显示失败原因与建议而非正常导出/继续按钮、自动模式失败续跑只分析原因不生成导出卡 |
| 长会话/摘要/迁移 | `pytest tests/test_session_summary.py tests/test_migration.py tests/test_reliability.py`；真实长会话对比摘要前后 prompt tokens |
| 图库性能/网络定位 | `python scripts/perf_probe.py`（直连/代理/隧道）+ 浏览器 Network 看 `Server-Timing`/TTFB |
| worker / SAM3 | `smoke_sam3.sh` + `e2e_test.py`（小样本） |
| 视觉工具 | `smoke_vision.py` + `test_vision.py` |
| 导出器 | `pytest tests/test_exporters.py tests/test_split.py` |
| 前端画布/交互/标注读取 | `pytest tests/test_annotations_read.py tests/test_image_assets.py` + `npm run typecheck` + `npm run build` + `smoke_frontend.py` + 手动冒烟 |
| 启动脚本/端口 | `./scripts/start_all.sh status` + 确认 5173 监听进程 cwd 为当前工作区；端口环境变量与运行中 API/Worker/Vision 监听端口不一致时 `start_all.sh` 应立即报错并提示 `unset` 而不是等待超时（回归：`env API_PORT=8011 WORKER_PORT=9103 ./scripts/start_all.sh`） |
| 部署/网络 | `/health`、`/api/config`、WebSocket、一张自动标注 |
| 数据模型 | `pytest tests/test_quality.py tests/test_rle.py` + e2e |
| 修订/反馈/策略账本 | `pytest tests/test_annotation_history.py tests/test_comparison_actions.py tests/test_video_frame_edit.py tests/test_migration.py tests/test_bench_metrics.py` + `python scripts/annotation_feedback_report.py --project-id <pid> --refresh-trials`；改动断言已有标注/轨道行为与人工保护不变 |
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
- 视频功能改动需额外通过 `test_video_backend.py` 与一次真实 GPU 短视频冒烟（加载/文本跟踪/交互新增/导出至少各一次）；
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

文档中的代码引用只写**文件 + 符号名**（如 `services/video_media.py` 的 `compute_analysis_plan`），不写行号；代码改动后做一次漂移检查：对文档提到的关键文件/符号执行 `grep -n "<symbol>" <file>`（或 `test -f`）确认仍存在，必要时用 `grep -rn "<symbol>"` 找新位置并同步文档。

`docs/ops/` 下的部署手册、部署基础知识、3D 调研属于**本地运维资料**，
不纳入 Git；需要时单独维护。
