# Annotate_ag

视觉标注 Agent —— 用自然语言驱动 SAM3 完成目标检测/分割标注，自我查验，并按需导出
YOLO / COCO / VOC / LabelMe 数据集。

## 文档

- [需求文档](docs/spec/requirements.md)
- [技术架构](docs/spec/architecture.md)
- [功能与测试](docs/spec/features_and_testing.md)

---

## 现在能做什么

对着对话框说「把 /path/imgs 里的船只标出来」，Agent 会：

1. 解析需求 → 生成 `TaskSpec`；
2. 抽样探测几张图，拿到**统计数字**（检出数、分数分布、零检出率）；
3. 生成一张**探测拼图**，连同可编辑的计划卡片一起给人确认；
4. 人点头后，拆成按图的任务下发给 GPU worker 并行标注；
5. 结果落库，低置信/零检出/极小目标的图进入**复核队列**；
6. 按需导出（单文件夹或 train/val/test 划分；5 种格式；可选复制或软链接原图）；
   Agent 可在对话里生成可编辑的导出确认卡片，实时预览后确认直接导出，并查询导出历史。

Agent 还支持：重复/嵌套标注分析与清理（人工标注优先保留）、主提示词零检出时用同义词
兜底、以及逐检出裁剪放大的「精确边缘」模式（更慢，但 mask 更贴合）。

对话体验：

- 回答按 Markdown 渲染（标题、列表、表格、加粗、段落间距），长数字/档位不再是一大段；
- 只有工具调用、没有文字的轮次显示成一行工具轨迹，不再出现「（无文字）」气泡；
- 回答通过 SSE 流式输出（发送/确认均逐 token 推送；前端按 rAF+字符预算平滑逐字
  显示，短回答也有最短展示时间、输出很急时加速追平，草稿保留到落库 Markdown 消息
  原子替换；工具进度事件即时刷新；停止按钮在下一个 chunk 前中断生成；流断开时
  回退 2 秒回读兜底）；
- 提问 / 计划 / 删除确认卡片在固定选项之外都有「其他（自己填写）」；提交意见时
  不会执行原动作，而是把意见交给 Agent 重新规划；
- 导出确认卡片与导出页共用参数、预览和导出实现：可改标签名称、导出位置（输出
  目录名）、导出格式/方法、划分方式、图片写入方式、筛选条件并实时刷新预览，
  确认前不写盘，确认后才导出；结果卡片从会话记录恢复，另有只读导出历史卡片；
- 对话变长也不会压扁确认卡片：对话列表自己滚动，卡片保持完整高度、按钮始终可见，
  删除明细在卡片内单独滚动；
- 建任务 / 删除的确认卡片只会执行一次：pending 原子取走，超时重试带同一幂等键时
  直接返回第一次的结果，不会建出两个任务；导出接口同样支持 `Idempotency-Key`；
  毒任务超过尝试上限会标失败并停下，可以手动重试；同一会话不会并发跑两轮；
  进程在工具执行与消息落库之间中断时，下一轮会补一条「工具结果未记录」的提示，
  模型先核对现状再决定是否重跑；
- 中央区域的探测拼图支持 `Ctrl/Cmd+滚轮` 缩放、普通滚轮上下移动、`Shift+滚轮`
  左右移动、拖动平移、`F` 适应窗口；
- **模型按需加载**：API 启动、打开 Agent 面板、聚焦输入框都不会预热 SAM3；VLM 由
  独立 Vision 服务启动后台预加载（权重优先读本地 SSD 副本，避免 FUSE 读盘卡数分钟），
  并在空闲后卸载、下次请求从本地盘重载；纯文本问答不占额外显存。需要 API 侧提前
  加载 SAM3 时用 `POST /api/agent/warmup`，或设 `agent.warmup_on_startup: true`；
  处理中的「SAM3/VLM 冷加载」提示只在 probe/视觉工具阶段出现；
- **长会话滚动摘要**：较早消息在后台压缩成摘要，最近若干条保留原文，Mem0 继续存
  长期事实；`agent.history.summary_enabled: false` 可关闭。`list_messages` 已改为
  返回最近 N 条（旧实现超过 200 条会丢掉最新消息）；
- **慢请求可定位**：所有 HTTP 响应带 `Server-Timing` / `X-Response-Time-ms`；
  `python scripts/perf_probe.py` 可对比直连 API、Vite 代理和隧道的服务端/网络耗时。

### 视频项目（SAM3 视频跟踪）

首页新建项目可切换为「视频项目」，与图片项目完全独立（`project.media_type='video'`，不把视频抽帧塞进图片项目）：

- **导入（一视频一项目）**：通过「选择文件夹」弹窗浏览白名单目录，选定后从视频文件列表**单选一个视频**创建独立项目（`ProjectIn.paths` 恰好一个，只索引不复制源文件；多视频目录/追加视频会被拒绝），主页每个视频项目像图片数据集一样独立卡片，显示缩略图、文件名、时长/分辨率/分析帧数、代理与轨道状态。可配置分析帧率（原始或 5/10/15 等）、分析分辨率长边、起始/结束时间、最大分析帧数、浏览器代理模式（自动/总是/从不）与代理长边；导入时固定规范分析帧网格，自动跟踪、采样探测、交互新增与导出共用。
- **播放**：后台异步生成 H.264 yuv420p faststart 代理；源视频浏览器不可播（如 HEVC）且代理未就绪时 API 返回 409 `no-store`、播放器显示缩略图与「正在生成浏览器可播放代理…」及失败原因/重新生成按钮；代理就绪后轮询刷新并自动静音起播（提供「开启声音」按钮），流 URL 携带版本避免复用旧缓存，支持播放/逐帧/倍速/seek 与 Range 206。
- **工作台与 Agent**：与图片工作台一致的左/中/右布局——左侧轨道复核（当前帧目标、筛选/搜索/含已删除、定位/改类别/确认/删除恢复、交互框/点新增），中间原生 `<video>` + 对齐叠加 Canvas + 轨道时间轴（暂停按单帧加载全分辨率 mask；播放时按帧块 `GET /api/videos/{id}/overlay` 携带 `mask_max_side=320` 预取、后端降采样掩码以减少 SSH/远程链路传输，并用 `requestVideoFrameCallback` 跟随实际呈现帧逐帧同步框与掩码；播放期间不再轮询当前帧 annotations；暂停/逐帧/时间轴定位通过 `GET /api/videos/{id}/timing` 的实际帧时序映射精确对齐目标视频帧，修复分析 fps 与代理 fps 不一致导致慢一帧；路由与 Agent 面板懒加载），右侧共享 `TaskProgress` 与 `AgentPanel`（旧视频库、添加视频、新建标注任务弹窗已移除）。Agent 对话与图片共用同一套流程：抽样分析帧探测（复用 SAM3 检测统计与拼图）→ 视频计划卡（提示帧/置信度/最小轨道帧数/传播方向/替换自动轨道）→ 确认创建视频任务 → 结果统计 → 轨道查询/筛选/确认/改类/删除确认/恢复 → 导出确认卡片；交互拉框/加点仍在画面完成。
- **SAM3 原生视频跟踪**：`Sam3VideoAdapter` 调用本地 SAM3 视频预测器（不是逐帧图片推理），每个类别独立重置会话后做文本检测并跨帧传播；任务按视频拆作业、可取消/重试并显示视频级进度。交互新增：暂停在任意帧拉框或点正/负点，SAM3 双向传播生成 `manual` 轨道，补足提示帧之后才出现或首次漏检的目标（第一阶段按轨道复核，不做逐帧手绘/轨道精修/拆分合并）。本地 SAM3 视频接口的视觉框提示路径未接线，适配器将框转为中心正点走 tracker point 路径。
- **导出（单视频不划分）**：Agent 导出卡片与视频导出页支持三种产物——**COCO-Video JSON**（YouTube-VIS 风格，`videos/images/annotations`，固定 `split=all` / `annotations/instances_all.json`，RLE 或 polygon mask）、**帧图像数据集**（按帧抽取图片，复用 YOLO/COCO/VOC/LabelMe 导出器）、**叠加预览 MP4**（mask/框/类别/轨道号，仅供人工检查）；不划分 train/val/test，预览不写盘，执行结果显示产物树与历史。
- 视频模型显存占用较高，配置 `worker.video.enabled/vram_estimate_gb`，建议单独 GPU/worker；视频任务依赖 ffmpeg/ffprobe。

### 数据集已有标签导入与对比复核（v0.2）

工作台顶栏「导入标签」支持 COCO JSON 与 YOLO detect/segment：

- 预览会返回匹配图片（含负样本）、类别计数、split、跳过原因，以及每个源类别的
  `source_id`、名称可信度、候选名称、建议项目类别和历史映射；
- **不会按 class.txt 行号硬猜语义**：真实数据集里 `class.txt` 可能只有 9 个名称，
  标注 ID 却是 1/9/10/32；此时界面只显示源 ID，文件里的名称作为候选，要求逐个确认；
  没有类别文件时也只显示源 ID；
- 直接选数据集根目录也可以；如果项目根目录本身就是 `images/`，会自动去同级找
  `labels/` 或 `label_image/`，并通过「整数类别 ID + 归一化坐标」避开
  `label_point/` 这类点云/标定文件；
- 类别目标统一显示「中文名 · 英文提示词」，源名称与目标不一致、目标是占位类别、
  新建类别都会提示；本项目以前导入过同一源 ID 时，会沿用当时的映射并标出冲突；
- 不允许用 `class_<id>` 占位名新建类别，避免导入后与模型推理类别对不上；
- 标签作为正式标注导入（`source='imported'`），可编辑、可导出；
- 导入先写 staging，成功后一次性激活；失败/进行中的批次不会出现在工作台或导出里；
- 重导入只替换未编辑的旧标签，人工改过的标注会保留。

对比不再有独立的顶栏入口：在 Agent 里说「检查这批标注里是否还有漏掉的船」，
Agent 会先确认导入批次，再生成对比计划；确认后重新推理，结果只写成候选，
不覆盖导入标签。跑完后统一进入现有复核队列：每图一条对比项，中央**上下两栏**
分别是「模型标注（新推理）」与「导入标注（原）」，两栏共享缩放/平移、同一套
类别颜色；右侧逐实例选择 **采用新 / 保留原 / 两者都留**；
新增候选可忽略、缺失原标注可删除。处理完自动收尾；导出只包含最终 active 标注。

点「完成对比」时如果还有未处理差异，会弹窗三选一：**全部保留原标注（默认）/
全部采用新推理 / 取消**。收尾后删除候选行与候选 mask、保留差异记录和统计，
页面直接回到工作台并提示本次采用/保留了多少条；工作台看到的就是最终标注。
「本图全部采用新」在后端一次事务、一次 mask 写入完成，100 条差异约 41ms
（逐条旧实现约 3.1s）。

顶栏已移除「隐藏画布 / 检查重复 / 新建对比」；重复检查改为导出前自动执行，
提示直接说明“有多少条重复/贴边/极小目标、建议怎么处理”，不再使用 dry_run、
tiling 这类内部术语。发现问题时弹窗提醒，导出结果上方也会保留一句检查结论。

```bash
# 无 GPU 的端到端验收（隔离临时 DB，不碰生产队列）
python scripts/smoke_import_compare.py
```

### Agent 长期记忆（Mem0）

对话原文仍存 SQLite（`agent_session` / `agent_message`），保证界面重放与断点续聊；
跨会话有用的长期事实/偏好交给 **Mem0**：每轮结束自动抽取入库，下一轮按当前输入
召回并拼进系统提示词。Mem0 不可用时自动降级为空实现，不影响标注主流程。

```bash
# 安装（复用 worker 环境的 torch，只补 mem0 及新增依赖）
./scripts/install_mem0_env.sh
API_PY=.venv-mem0/bin/python ./scripts/start_api.sh

# 真后端验收
python scripts/smoke_memory.py
```

配置见 `configs/default.yaml` 的 `memory:` 段：本地 qdrant（path 模式，无需起服务）、
默认 embedding `BAAI/bge-small-zh-v1.5`（首次从 hf-mirror 下载）、事实抽取跟随当前 LLM provider（可用 `MEMORY_LLM_*` 单独指定）。
记忆按项目隔离（`user_id = annotate_ag:<project_id>`），可用
`GET /api/projects/{id}/agent/memories` 查看。

### 长对话与上下文

长会话的历史不再整段塞给模型：

- 每轮结束后检查未摘要消息；达到 `agent.history.summary_after_messages`（默认 24 条）
  或 `summary_after_chars`（默认 30000 字符）就在后台压缩旧消息；
- 最近 `summary_keep_recent`（默认 20 条）保留原文，摘要放在系统提示词里
  （项目上下文之后、Mem0 之前）；更早原文仍完整存在数据库里；
- 摘要按 user 消息边界切分，不会把 assistant 的 `tool_call` 和 tool 结果拆开；
  生成失败保留旧摘要，`_trim_history` 仍是最后防线；
- 想换更便宜的摘要模型可设 `agent.history.summary_provider`，或完全关闭
  `summary_enabled`。阈值都在 `configs/default.yaml` 的 `agent.history` 段。

单轮 Agent 会话还有预算：`agent.max_tokens`（默认 12 万）、`agent.max_tool_calls`
（40）、`agent.max_seconds`（900 秒）；超限会停止并返回明确原因，未执行的工具调用
补成结构化错误。单次工具另受 `agent.tool_deadline_seconds`（900 秒）约束，
probe/export/VLM 在步骤之间检查，不杀线程。全部设为 0 可关闭限制。

```bash
# 单测
pytest tests/test_session_summary.py tests/test_migration.py -q
```

### 视觉能力（方案 D：embedding 常开 + VLM 按需，启动后台预加载）

Agent 现在能通过本地视觉栈获取**文字化的视觉证据**：

| 工具 | 作用 | 成本 |
|---|---|---|
| `score_crop` | Qwen3-VL-Embedding 裁剪-文本相似度（余弦） | 最便宜，常开 |
| `name_crop` | Qwen3-VL 看裁剪框，给出类别中英文名 | 按需 VLM |
| `inspect_image` | VLM 看整图/裁剪并回答问题 | 按需 VLM |
| `verify_annotation` | VLM + embedding 判断一条标注；传 `annotation_id` 自动带框/类别/mask，`view=full` 查漏标 | 按需 VLM |
| `vlm_review_task` | 对已完成任务做有预算的 VLM 抽查（默认 20 条可疑标注 + 5 张零检出图），结论写复核证据 | 按需 VLM |
| `list_annotations` | 按分数/面积检索标注，拿 `annotation_id` 去复查 | 纯数据库 |
| `list_zero_detection_images` | 列出零检出图片，用于查漏标 | 纯数据库 |
| `list_review_queue` | 查看复核队列各状态条数与待复核项 | 纯数据库 |
| `flag_for_review` | 把可疑标注/图片加入复核队列（同图会更新已有项，不重复建） | 纯数据库 |
| `delete_annotations` | 删除标注，必须经用户确认卡片（软删除） | 纯数据库 |

`create_task` 支持 `image_ids=[...]`，可以只对个别漏标图片补跑，不必重跑全量。
`analyze_annotations` 新增 `scan_all`（默认 true）和 `low_confidence`，
返回的 `scope.images_scanned` 才是真实扫描范围。

`probe_prompt` 会自动给每条检出打 embedding 分数（`clip_score_median` /
`clip_margin_median` / `low_clip_margin_count`），探测从「只有 SAM3 分数」变成
「SAM3 分数 + 裁剪-概念相似度」，低 margin 的样本更适合交给 `verify_annotation`。

`probe_prompt` 支持 `thresholds=[...]`：一次推理后按分数分档统计检出数/零检出率，
不额外跑模型。只要考虑分块，先用 `compare_tiling(prompt, thresholds=[...])`
在同一批图上开/关各跑一次；`recommend_params` 会基于本任务 probe 分布给出
confidence/tiling 和复核校准值（零检出率、框尺寸分位、分数分位），
不按类别写死阈值。`create_task` 自动把这些校准值写进 `verification.review`。

任务完成后会自动跑一次**有预算的 VLM 抽查**：挑最可疑的 20 条标注 + 5 张
零检出图，让 Qwen3-VL 判断，把 accept/reject/uncertain、置信度、理由写进
复核队列；**只加证据，不自动删/补标注**。也可以手动
`POST /api/tasks/{id}/vlm_review` 或让 Agent 调 `vlm_review_task`。

任务跑完后的复查流程：`list_zero_detection_images` 找零检出 →
`inspect_image` 判断真漏还是真没有 → 漏标的用 `create_task(image_ids=[...])` 补跑；
`list_annotations(order_by="score_asc")` 找最低分 → `verify_annotation(annotation_id=...)`
判断误标 → `flag_for_review` 送复核，用户确认后才 `delete_annotations`。

> 实测提醒：crop 级 VLM 对湿岩石、倒影、阴影这类「水状纹理」容易判成水
> （6 条低分标注只判对 1 条）。**不要凭一次 verify 就删除**；判断漏标要用
> `view="full"` 看整图 + mask 覆盖。

```bash
# 单独启动视觉服务（默认 :9102；加载时自动选空闲卡，embedding 常开、VLM 空闲卸载）
./scripts/start_vision.sh

# 或与 API/worker/前端一起启动（start_all 已包含）
./scripts/start_all.sh

# 验收
python scripts/smoke_vision.py
```

配置在 `.env` 的 `VISION_*` 与 `configs/llm.yaml` 的 `vision:` 段：
embedding 默认 `Qwen3-VL-Embedding-2B`，VLM 默认 `Qwen3-VL-4B-Instruct`。
`VISION_DEVICE` / `VISION_EMBED_DEVICE` / `VISION_VLM_DEVICE` 默认 `auto`：
加载时按空闲显存选卡，bf16 优先 Ampere、Turing 自动回退 fp16；VLM OOM 会换卡重试。
VLM 输入按 `VISION_VLM_MAX_PIXELS`（默认 2MP）等比缩小，加载/生成时显式设置
当前卡，避免线程池跨卡 staging 把单次查验拖到几十秒。权重默认优先使用本地 SSD
副本（`VISION_VLM_LOCAL_MODEL` / `VISION_EMBED_LOCAL_MODEL`，默认
`/home/ddc/models/Qwen3-VL-*`；存在完整权重才生效，否则回退 `VISION_*_MODEL`）；
视觉服务启动后后台预加载 VLM（`VISION_VLM_WARMUP_ON_STARTUP`，默认 true），
`/health` 返回实际 `model`、`loaded/loading/load_seconds`。
视觉服务不可用时，工具返回 `available=false` + 建议，Agent 继续走 probe + 人工确认。

也可以完全不用 Agent：手动框选、画多边形、改类别、导出。

**编辑入口已统一到复核页**：工作台只保留图库、当前图片只读预览（mask + bbox +
polygon）和 Agent 对话。中央显示的图片在左侧图库中有蓝色高亮框和「当前」徽标，
切换图片会自动滚动到对应缩略图；画布/对比页/预取统一使用服务端缓存的 `/display`
WebP（约 100KB，原图 2~10MB），悬停缩略图预取它，切图时先换底图再用缩略图垫底、
等标注；复核页队列项自带尺寸/缩略图立刻切图。
顶栏按钮会根据当前是否选中图片显示「编辑当前图」或「复核队列 (N)」；选中图片时
直接打开 `/p/<pid>/review?image=<id>`，未选图片时打开复核队列。画布右下角还有
「编辑此图」浮动按钮。**没有待复核项的图片同样可以直接编辑**：直接编辑模式不创建
复核项，保存后停留在当前图方便连续修改，点「完成编辑」再回工作台。标注加载中或
失败会在画布上显示状态并提供「重试」。只读预览右上角会列出当前图片实际出现的
类别颜色和数量，方便对照画布上的框/多边形。当前图同时有模型标注和导入标注时，
中央自动切成上下两栏——上「模型标注」、下「导入标注」，两栏共享缩放/平移并使用
同一套类别颜色；只有导入标签时保持整图预览。对比复核详情加载时先显示底图，
标注返回后自动补上；对比详情只传当前差异用到的 mask，重的 JSON 响应按需 gzip。

复核页是占满视口的浅色三栏工作区：左侧待复核队列（窄屏默认折叠）、中间大画布、
右侧「复核 / 标注」分页；画布上方常驻工具、类别、撤销/重做和保存。右侧只显示
中文复核原因，不再罗列 `review_score/gray/tiny` 这类内部参数。

手动标注常用操作：

- `V` 选择/编辑，`B` 画框，`G` 画多边形；
- 框可整体拖动、8 个手柄缩放；多边形可整体拖动、拖顶点，bbox 会跟着重算；
- `S` SAM 点提示（左键正样本，Shift+左键负样本），`Shift+B` SAM 框提示；
  `Enter` 采用 SAM 结果，`Esc` 清除；
- `Ctrl/Cmd + 滚轮` 缩放，普通滚轮上下移动，`Shift + 滚轮` 左右移动；
  空格 + 左键或中键拖动平移，`F` 适应窗口；
- `←` / `→` 切复核队列（有未保存修改会先自动保存），`Ctrl+S` 保存；
  直接编辑模式下点「完成编辑」或「← 工作台」也会先保存，失败则留在当前图并提示原因；
- 右侧「本图标注」选中一条后可点「AI 精修选中」，用原框重新分割以贴合边缘。

任务运行中在右侧显示进度条；完成后进度条消失，只出现一次可关闭的完成提醒。
全站已切换为白底浅灰的标注工作区主题。

首页项目卡片支持打开、重命名、重新索引和删除（删除会清理该项目的标注/mask/缩略图，
不会删除原始图片文件）。卡片进度按「已处理 / 总数」计算（无检出、导入过的图都算处理过），
并额外显示实际有标注的图片数；不再把 imported/empty 漏掉。

工作台顶栏「添加图片」可以把另一个目录加入已有项目：项目根内的目录按相对路径入库，
根外目录作为额外来源（rel_path 带稳定别名前缀），不复制原图，重复扫描不会产生重复图片；
扫描项目根本身可发现后来放进目录的新图。

---

## 快速开始

```bash
cd /media/ddc/新加卷/hys/ljf/Annotate_ag

# 0) 配置环境变量（至少填入 DEEPSEEK_API_KEY）
cp .env.example .env
$EDITOR .env

# 1) 自检（先看缺什么）
./scripts/doctor.sh

# 2) 一键启动 API + worker + 视觉服务 + 训练 runner + 前端
./scripts/start_all.sh

# 停止 / 查看状态
./scripts/start_all.sh stop
./scripts/start_all.sh status
```

`start_all.sh` 会校验 5173 的监听进程归属：如果端口被同一仓库其它工作区（例如
practice/u1）的旧 Vite 占用，会自动停止旧前端并由当前工作区接管；完全未知的
进程不会被误杀，会提示先处理端口或改用 `WEB_PORT=5174 ./scripts/start_all.sh`。
`status` 会显示当前前端 pid。存在 `.venv-mem0`（当前工作区或同仓库旧检出）时
脚本会优先用它启动 API，避免长期记忆因回退到 worker 环境而静默降级。

如果更习惯分开调试，也可以分别运行：

```bash
./scripts/start_worker.sh --device 2080      # GPU worker，端口 9101
./scripts/start_api.sh                       # API，端口 8010
cd frontend && npm run dev                   # http://localhost:5173
```

通过 SSH 远程访问、在本地浏览器操作时，dev 模式会逐模块加载上百个请求，RTT 高时首屏和交互会明显变慢。可在构建后改用生产预览（静态 `dist` + `/api` 代理，默认端口 5174，可用 `ANNOTATE_AG_PREVIEW_PORT` 指定，API 端口同样读取 `API_PORT`）：

```bash
cd frontend && npm run build && npm run preview
```

`.env` 会被 API、worker 与 `scripts/*.sh` 自动加载（已 export 的同名变量优先），
常用项包括 `DEEPSEEK_API_KEY`、`LLM_PROVIDER`、`HF_ENDPOINT`、`WORKER_DEVICE`，
完整列表见 [.env.example](.env.example)。

用 Agent 功能需要模型服务。默认走 DeepSeek，也可以指向本地 vLLM / SGLang
等 OpenAI 兼容服务：

```bash
# 推荐：写进 .env（重启 API 后生效）
DEEPSEEK_API_KEY=sk-...

# 或临时 export（优先级高于 .env）
export DEEPSEEK_API_KEY=sk-...
```

```bash
# 本地模型：先启动服务（注意 PCI 顺序，卡号才与 nvidia-smi 一致）
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  vllm serve /path/to/Qwen3.5-4B --served-model-name Qwen3.5-4B \
  --host 127.0.0.1 --port 8000 --max-model-len 65536 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml

# .env
LLM_PROVIDER=local_llm
LOCAL_LLM_BASE_URL=http://127.0.0.1:8000/v1
LOCAL_LLM_MODEL=Qwen3.5-4B
```

本地服务通常不校验 key（配置里已设 `auth_required: false`）；如果服务不支持
`response_format`，设 `LOCAL_LLM_JSON_MODE=false`。没配 key 或服务不可达时
Agent 面板会明确提示，**纯人工标注完全不受影响**。

> **安全边界**：API/worker 默认只监听 `127.0.0.1`，且没有应用层鉴权。
> 远程使用时请用 SSH 端口转发（例如 `ssh -L 5173:127.0.0.1:5173 ...`），
> 不要把 8010/9101 直接暴露到公网。删除项目、清理重复标注等接口没有登录保护。

---

## 验证脚本

每个脚本都是可独立运行的验收测试，出问题时能快速定位到哪一层坏了。

| 命令 | 验证内容 | 是否需要 GPU | 上次结果 |
|---|---|---|---|
| `./scripts/doctor.sh` | 环境、配置、GPU 映射、依赖 | 否 | 13 通过 |
| `./scripts/run_tests.sh` | 单测 + 导出回读：RLE / 划分 / YOLO/COCO/VOC/LabelMe（含图片落盘与重名去重） / 标注保存原子性 / 路径沙箱 / 幂等与重试 / LLM provider / 会话摘要 / 分块后处理 / 分层抽样 / 耗时聚合 / 视频项目/播放/导出/Agent | 否 | **404 通过 / 0 失败**（2026-12-17，drop 环境全量 pytest） |
| `./scripts/smoke_sam3.sh` | SAM3 真实推理，产出叠加图供肉眼确认 | **是** | 通过 |
| `./scripts/smoke_sam3.sh <图> <词> --via-worker` | 走 worker HTTP 的推理 + RLE 往返 | **是** | 通过 |
| `./scripts/smoke_tools.py` | Agent 工具层（32 工具、标注检索、复核、删除确认、视频轨道工具） | 探测需要 | **42/42**（历史记录；2026-12-17 工具 schema 计数 32 通过） |
| `./scripts/smoke_agent.py` | Agent 编排循环（假 provider，不联网） | 否 | **38/38** |
| `./scripts/smoke_vision.py` | 视觉服务：embedding 打分 / 命名 / 查验 / 描述 | **是（A6000）** | 新增 |
| `./scripts/smoke_memory.py` | Mem0：add/search/get_all/delete/reset（含 infer=True，跟随当前 LLM provider） | 否（本地 embedding） | **9/9**（2026-12-07） |
| `./scripts/smoke_llm.py` | 当前 provider 的连通性、function calling、JSON 模式；`--base-url` 可直连本地服务 | 否 | 见下 |
| `./scripts/smoke_frontend.py` | Vite 服务 + /api 代理 + 接口齐备 | 否 | **21/21** |
| `python scripts/perf_probe.py` | 图库接口在直连 / Vite 代理 / 隧道下的 TTFB、总耗时、`Server-Timing` | 否 | 新增 |
| `scripts/smoke_import_compare.py` | 导入→对比→决策→收尾→候选清理→导出 | 否（隔离临时库） | **29/29** |
| `scripts/bench_regression.py` | 固定回归集 2000 张 / 9 类：纯 SAM3 基线或 Agent 候选 | **是** | 见 [benchmarks.md](docs/spec/benchmarks.md) |
| `scripts/fixed_sample_eval.py` | 8 类 × 16 张固定抽样，逐步比较改动前后的 pred / 精确率 / 边际精度 / 重复对 / 复核召回 / s/图 | **是** | 见 `data/benchmarks/fixed_samples/` |
| `scripts/profile_annotation.py` | 单图推理耗时拆解（encode / text / grounding / 后处理 / NMS / 序列化），支持多提示词/缓存池复用 encoder | **是** | 见 [benchmarks.md](docs/spec/benchmarks.md) |
| `scripts/bench_cross_task.py` | 同一项目两个单类任务的 sequential / concurrent 墙钟与跨任务 encode 命中对比 | **是** | 见 [benchmarks.md](docs/spec/benchmarks.md) |
| `./scripts/e2e_test.py` | 端到端：索引→标注→复核→导出 | **是** | **25/25** |

端到端那一条是最有说服力的：它指向一个真实文件夹（LLVIP 3463 张），跑完整的
MVP 链路，并校验导出产物的坐标、类别号、划分结果是否合法。

### 固定回归评测（regression v1）

2000 张、5 个数据集、9 个代表类的固定回归集（seed=42），用于比较每次
worker / 模型 / 提示词 / Agent 改动的收益。指标定义与基线/Agent 汇总表见
[docs/spec/benchmarks.md](docs/spec/benchmarks.md)，每轮完整产物在
`data/benchmarks/<run_id>/`。清单变化后旧基线会被判为 `set-changed`，
需要在新清单上重建 baseline。脚本用 worker 环境（drop）跑：

```bash
# 构建固定清单 + 软链接（只做一次）
python scripts/bench_regression.py build

# 第一次：纯 SAM3 固定基线（只允许跑一次）
python scripts/bench_regression.py baseline --change "初始基线"

# 之后每次改动：Agent 多轮对话 + 计划确认 + 9 个单类任务
python scripts/bench_regression.py run --change "改了什么"
```

输出：实例召回/精确率@0.5、像素 micro IoU、零检出率、复核命中率/召回率、
人工修正率；按类别 / 数据集 / 总体汇总，并与 `benchmarks/baseline.json` 比较状态。
2026-11-26 起新增报告字段（v1 门禁不变）：严重错误图、复核召回@10/20/30% 预算、
thing/stuff 分组、边际精度（Δmatched/Δpred）、设备差异 warning、
复核策略版本；`--rescore-clip` 可选补 clip 分，`--require-same-device` 要求
baseline 与本次 GPU/dtype 一致。状态判定仍用原来的 tolerances；复核策略版本
不一致时复核召回不参与判定。

初始纯 SAM3 基线（2026-11-25）：实例召回 **0.617**、精确率 0.381、像素 IoU 0.957、
零检出率 0.016、复核命中率 0.316、复核召回率 **0.083**、人工修正率 0.915。
首次 Agent 候选（2026-11-26）：召回 **0.651**、精确率 0.296、像素 IoU 0.958、
复核命中率 0.632、复核召回率 0.211、修正率 0.932，状态 **mixed**——Agent 给
Cityscapes 和 buoy 开了 tiling，召回 +0.034 但预测数 +36%、精确率 −0.085，
buoy 的修正率从 0.669 涨到 0.897。
完整分类别表与每轮完整结果（`data/benchmarks/<run_id>/`）见
[docs/spec/benchmarks.md](docs/spec/benchmarks.md)。

> **指标读数（2026-12-18 整理）**：这里的「精确率」是**逐实例一对一 IoU@0.5**，不是像素
> 精度。当前 Agent 的像素 precision 0.990、micro IoU 0.955，但实例精确率只有 0.429：
> Cityscapes 语义 GT 按连通域取实例，而 SAM3 对同一目标输出多个碎片/重叠 mask（例如
> 4 辆 GT 车 → 31 个预测，仅 1 个匹配，但像素 IoU 0.966）；Cityscapes 4 类贡献 8468 个
> 未匹配预测，占总体 FP 9267 的 91.4%。其余数据集精确率 0.74–0.98。
> **当前耗时口径**：2026-12-15 干净流水线实测（100 张 Cityscapes、car+person，A6000 bf16、
> 关自动 VLM 抽查）顺序 142.5 s = **0.7125 s/类别-图**（双类唯一图 1.425 s），并发 98.16 s =
> **0.4908 s/类别-图**（双类唯一图 0.982 s），单任务引擎约 0.70 s/图；2000 张历史整轮
> 3.622 s/类别-图（约 3.4–4.2 小时）只作历史记录，按当前顺序吞吐线性估算约 39 分钟（未复测）。

worker 的跨任务复用、流水线与墙钟相关配置在 `configs/default.yaml` 的 `worker:` 段：
`job_feature_cache_size`（批量任务独立特征池，默认 12；设 0 关闭）、
`text_cache_size`（prompt 文本 embedding 缓存，默认 32；设 0 关闭）、
`pull_idle_interval`（队列为空时的轮询间隔，默认 5s；有任务时立即取下一个）。
多个任务同时排队时 worker 按 `image_id` 交错执行，同一张图的 car/person 任务
共享 backbone 编码；不再有 `pull_poll_interval` 的固定等待。

结果回传与流水线：`result_queue_size`（异步上传有界队列，默认 4）、
`result_retry_attempts`（网络/5xx 重试次数，默认 2，4xx 不重试）、
`result_retry_backoff`（退避基数，默认 1.0s）、`shutdown_drain_timeout`
（停止时排空队列超时，默认 30s）；`claim_ahead`（预认领 1 个 job，默认 true）、
`decode_prefetch` / `decode_cache_size`（后台预解码下一张图与 LRU，默认 true/2）、
`heartbeat_interval`（心跳周期，0=自动）。`/health` 的 `pull` 显示队列深度、
上传中 job、`upload_failed` 与 `claim_ahead`。

前端标注读取：`/api/images/{id}/annotations?masks=0` 与 `/masks` 并行请求，元数据
先画框/轮廓；`/masks` 只返回被当前标注引用的 mask（绝对下标稀疏 map，过滤孤儿）；
mask 在 Web Worker 解码并走共享 LRU 缓存（不支持时回退主线程）。画布显示用
`/api/images/{id}/display` WebP（首次生成缓存到 `data/display/`），缩略图/显示图带
内存 LRU + ETag；SQLite 只读连接按线程复用，图片列表/复核 JSON gzip（500 图列表
约 243KB→16KB）。Agent 对话通过 `/api/agent/sessions/{id}/messages/stream` 与
`/confirm/stream` 提供 SSE 逐 token / 工具事件流式输出（旧 JSON 端点保留），
前端按平滑节奏显示草稿并支持停止与断流兜底。

跨任务与流水线墙钟对比用：
`scripts/bench_cross_task.py --project-id <pid> --mode sequential|concurrent`。

### 逐步固定抽样评测（2026-12-08）

每改一个会影响标注行为的步骤，都在同一批 **8 类 × 16 张**（按短边分 3 层、seed=2026）
上比较，重点看多检：pred、pred/GT、precision、边际精度（Δmatched/Δpred）、
重复对和复核召回。清单只建一次，之后不再变化：

```bash
# 只建一次固定清单
python scripts/fixed_sample_eval.py build

# 每步改动前后（直接建任务，不走 Agent）
python scripts/fixed_sample_eval.py run --label step0_base --profile base
python scripts/fixed_sample_eval.py run --label step2_after --profile tiling
python scripts/fixed_sample_eval.py compare --old step0_base --new step3_after
```

profile：`base`（全部类别，conf 0.35 / tiling 关）、`tiling`（water/boat/buoy，
tiling 开 + 跨 tile seam 合并）、`tiling_before`（同 tiling，seam 关，用于前后对照）、
`agent`（Agent 对话决定参数）。非 agent profile 会先跑一次 probe 生成复核校准值，
让复核信号也可测。结果 JSON 写到 `data/benchmarks/fixed_samples/`。

### Cityscapes val 人工标注评测（2026-10-27，历史）

> 历史评测；旧评测项目已在固定回归集建立时清理，当前回归入口见
> [docs/spec/benchmarks.md](docs/spec/benchmarks.md)。

用 `cityscapes_cleaned/images/val` 的 6 张代表图、125 个 thing 连通域，模拟人工
操作员走系统 API 完成点/框 SAM 辅助标注，再和官方语义 mask 逐像素对比：

```bash
# 标注（走 /api/images/{id}/refine 与 /api/images/{id}/annotations）
python scripts/eval_cityscapes_val.py
# 评测 + 生成可视化差异图
python scripts/eval_cityscapes_metrics.py
```

最终系统（小框自动外扩、提示结果校验/裁剪、点框择优）结果：**micro IoU 0.8678，
precision 0.9046，recall 0.9552，GT 实例覆盖@0.5 97.6%**。完整分类别指标、四轮
迭代对比和差异图在 `data/eval_cityscapes/`（运行时目录，不进入 Git）。

---

## 架构

```
┌──────────────────────────────────────────────────────────┐
│ 前端 React+TS (Vite) :5173                                │
│  图片工作台 / 视频工作台(时间轴+轨道) / 复核 / 导出 / Agent │
└──────────────┬───────────────────────────────────────────┘
               │ REST + WebSocket（vite 代理 /api → 8010）
┌──────────────▼───────────────────────────────────────────┐
│ API (FastAPI, 无 torch) :8010                             │
│  项目/图片/视频/标注 · 任务队列(SQLite) · 导出 · 复核       │
│  Agent: planner / tools / loop → DeepSeek 或本地 LLM（纯文本）│
└──────────────┬───────────────────────────────────────────┘
               │ worker 主动 pull（/internal/claim、/internal/video/claim）
┌──────────────▼───────────────────────────────────────────┐
│ GPU Worker (conda `drop`) :9101                           │
│  SAM3 图片/视频跟踪 (fp16/bf16) · 特征 LRU · 空闲自动卸载   │
└──────────────────────────────────────────────────────────┘
```

### 为什么 API 与 worker 分离

worker 是**主动拉取**任务的：可随时启停、API 重启不影响在跑的任务、
加卡只是启动参数问题（`--device A6000 --port 9102`）。

### 为什么 Agent 用自研编排而不是 LangGraph

LLM 只在三个固定点介入（规划、探测评述、汇报），逐图判定全是确定性代码。
这种「确定性为主」的场景引框架只增加抽象层和版本风险。核心循环百来行，
且**用假 provider 就能完整测试**（见 `smoke_agent.py`）。

### 最关键的约束：模型看不到图

规划模型（DeepSeek 或本地的纯文本 Qwen）没有视觉能力。所以探测这一步被拆成两路：

- **统计数字 → 给模型**：它据此判断提示词是否有效、阈值是否该调；
- **探测拼图 → 给人**：确认卡片里显示，人眼判断「框的是不是目标」。

两者互补：只给模型数字会漏掉「分数高但框错了」，只给人图则模型无法自动调参。

---

## 目录

```
Annotate_ag/
├── .env.example        环境变量模板（cp 为 .env 后填写，自动加载）
├── configs/            default.yaml（路径/GPU/阈值）、llm.yaml（模型）
├── scripts/            doctor / setup_* / start_* / smoke_* / e2e_test
├── backend/annotate_ag/
│   ├── config.py db.py schemas.py main.py     配置、表结构、TaskSpec、应用装配
│   ├── api/            projects images videos annotations tasks exports review agent internal internal_video ws
│   ├── agent/          llm（provider）tools（32个工具，按媒体分派）loop（编排）prompts/（含 video.md）
│   ├── services/       storage repository tasks media（媒体分派）exporters/ video_media video_store video_tasks video_export
│   └── utils/          rle polygons imageio
├── worker/
│   ├── device.py       按名称/UUID 选卡 + 多卡故障转移
│   ├── runtime.py      模型常驻、显存预检、空闲卸载
│   ├── adapters/       sam3_adapter sam3_video_adapter
│   ├── ops/            标注执行（含分块放大 + NMS）
│   ├── pull.py         任务拉取线程
│   ├── video_pull.py   视频作业拉取线程（VideoJobRunner）
│   └── server.py       内部 HTTP 服务
├── frontend/src/
│   ├── api/            client.ts types.ts
│   ├── store/          editorStore（画布状态 + 撤销栈）
│   ├── components/     Canvas/（Konva + viewport）EditorToolbar ImageGrid AgentPanel ClassPanel VideoStage VideoTimeline VideoExportPanel ...
│   ├── pages/          Projects Workspace VideoWorkspace Review Export
│   └── utils/          rle（COCO RLE 解码）format
└── data/               DB、缩略图/显示图、拼图、mask、导出物（全在大盘上）
```

---

## 关键设计决策与踩过的坑

这些都是**实测跑出来的**，不是预想的。留在这里避免以后重复踩。

### 环境

1. **`cuda:0` 不是 2080 Ti**。CUDA 默认按「最快的排前面」，本机 `torch:cuda:0`
   实际是 A6000。所以配置里按**名称子串**选卡（`device: "2080"`），
   并在 import torch 前强制 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。

2. **`sam3` 环境不可用**：里面 `sam3` 包是指向别人项目的 editable 安装，
   且 pycocotools 与 numpy 2.x 的 ABI 不匹配。改用 `drop` 环境。

3. **`pkg_resources` 在新版 setuptools 里被移除**，而 `sam3/model_builder.py`
   顶层就 import 它。适配器内置了最小替身，不必降级 setuptools。

4. **共享显卡会随时被占满**。worker 加载前做显存预检，首选卡不够时
   **自动切到有空闲的卡**（安全边界不变：每张卡都要求同样的余量，
   找不到就明确报错，绝不 OOM 影响别人）。

### SAM3 的坑

5. **`_setup_device_and_mode` 只在 `device == "cuda"` 时才搬模型**。
   传 `"cuda:0"` 会被忽略，模型留在 CPU，然后报成
   `Input type (HalfTensor) and weight type (FloatTensor)`——
   用 dtype 的措辞描述设备不一致，极难定位。必须传精确的 `"cuda"`。

6. **`state["masks"]` 是 `(N,1,H,W)` 不是 `(N,H,W)`**（interpolate 前 unsqueeze 过）。

7. **`set_image` 带 `@torch.inference_mode()`**，产出的 `backbone_out` 是推理张量；
   在开启 autograd 的上下文里用会报 `Inference tensors cannot be saved for backward`。

8. **`load_from_HF` 默认 True**，会尝试联网下载权重。本机不通 huggingface.co，
   必须显式传本地路径 + `load_from_HF=False`。

9. **推理不需要激活检查点**。它是训练用的显存优化，推理只有额外开销。

- **视频配置文件里的 `paths.sam3_bpe` 可能不存在**：`Sam3VideoAdapter` 在路径无效时传 `None`，由 `sam3.model_builder` 回退包内 `assets/bpe_simple_vocab_16e6.txt.gz`；不必额外放 BPE 文件。
- **本地 SAM3 视频的框提示路径未接线**：`Sam3VideoInference.add_prompt` 的 `bounding_boxes`/visual prompt 在模型实现里未被消费，实测返回空轨道；适配器把框转成中心正点，走 `Sam3VideoInferenceWithInstanceInteractivity` 的 tracker points（`points` + `point_labels` 1/0，`rel_coordinates=True`），点标签在适配器内把 1/-1 归一化为 1/0。
- **视频代理必须强制偶数尺寸**：libx264 对奇数宽高直接失败（例如只缩一边出现 51 高）；`generate_proxy` 先等比缩再 `scale=trunc(iw/2)*2:trunc(ih/2)*2`。
- **视频任务不要与图片 SAM3 并发抢显存**：`VideoJobRunner` 在 runtime 推理锁/OOM 保护内加载 `sam3_video`，多类别串行传播；共享负载高的 22GB 2080 Ti 上 640×360/20 帧曾 OOM，建议单独空闲卡/worker。

### 数据与导出

10. **小数据集划分会把 val 饿死**。6 张图按 0.7/0.15/0.15：
    「向下取整 + 余数全给 train」得到 4/0/2，**val 是空集**。
    改用最大余数法得到 4/1/1。

11. **过滤要在划分之前做完**。否则会出现「报告说 train 2424 张、
    实际只写出 4 张」的自相矛盾。

12. **mask 存未压缩 RLE**（`counts` 为整数列表）。COCO 规范允许，
    pycocotools 能读，**浏览器里几十行 JS 就能解码**——
   于是 API 进程不需要 pycocotools，前端也不需要额外依赖。

13. **拼图里检测坐标必须跟着缩略图缩放**。先 `thumbnail()` 再画框，
    坐标还停在原图尺度，所有框会画到画布外，看起来像「一个框都没检出」。

14. **字体要有中文**。DejaVu 不含 CJK 字形，界面文案会全渲染成方框。

另外两条容易踩的坑：**整图保存**必须把「软删旧标注 + 插入新标注」放在一个
事务里，否则中途失败会让用户丢标注；**导出 COCO/LabelMe** 时 `copy`/`symlink`
必须真的把图片落盘，并对不同子目录的同名文件去重，否则数据集缺图或互相覆盖。
Agent 导出与导出页共用同一套预览/执行逻辑；导出元数据（项目、输出名、时间）写入
`dataset_stats.json`，`/api/exports?project_id=` 可按项目查历史（旧目录仍可在全局
列表看到）。

### Agent

15. **`llm.yaml` 的顶层必须包一层 `llm:`**，代码读的是 `llm.providers.*`。
    结构对不上时 provider 恒为空、Agent 完全不可用。

16. **`ask_human` 挂起对象必须带 `action` 字段**，否则 `loop.confirm()`
    匹配不到分支，会把用户的回答丢掉、回一句「未知的待确认动作」。

17. **拖拽期间不能每帧压撤销栈**，否则「撤销」一次只回退一个像素。
    用 `beginTransient` / `endTransient` 把一次连续操作合并成一个撤销点。

18. **`folder_stats` 成功后要把路径记进会话草稿**。否则模型确认了路径，
    下一步探测仍会报「还不知道要标注哪个文件夹」。

### 环境杂项

19. **端口 8000 被别的项目占用**，本服务用 8010。
20. **`pkill -f "pattern"` 会匹配到自己的命令行**并杀掉自身 shell。
    用 `pkill -f "uvicorn annotate[_]ag"` 之类的写法避开。

21. **`threading.Thread` 子类里不能定义 `self._stop` 属性**。`Thread` 内部有一个
    `_stop()` 方法，线程结束后 `is_alive()` 会调用它；用同名 `Event` 覆盖后，
    `/health` 一调 `is_alive()` 就抛 `TypeError: 'Event' object is not callable`。
    `JobPuller` 已改名为 `_stop_event`。另外，worker 启动时 API 可能还没起来，
    拉取线程现在会**一直等**到 API 就绪，而不是重试 60 秒后永久退出——否则按
    README 的顺序先起 worker 再起 API，任务会永远排着没人认领。

22. **`ImageOps.exif_transpose()` 会完整解码图片**。它在“不需要转正”时走
    `image.copy()`，而 `copy()` 会加载全部像素。索引 4500 张 1920×1080 从
    约 160 秒变为 28 秒（8 线程并行）：读尺寸只需读 Orientation 标签，
    5~8 表示旋转 90°/270°，把宽高互换即可。

23. **`db.execute()` 返回的是 lastrowid，DELETE 语句恒为 0**。`delete_project`
    / `delete_class` 曾用它判断影响行数，结果是「数据删掉了、接口却回 404」。
    判断删除是否生效要看 `cursor.rowcount`。

24. **Agent 面板按项目恢复最近一个非空会话**。工作台不再承载标注编辑，
    只保留图库、当前图片只读预览和 Agent；Agent 面板切页/刷新后不应重新
    挂载丢对话。

25. **确认卡片要原子取走 pending，并带幂等键**。先读 pending、执行、
    最后才清状态，并发或超时重试会让「确认建任务」执行两次。改成
    `BEGIN IMMEDIATE` 事务里「读 + 清」，并用 `idempotency_key` 表重放
    第一次响应；前端带 pending 的 `tool_call_id`，同一张卡片重试天然同键。
    直连的 `/tasks`、`/export` 也接受 `Idempotency-Key`，导出页在失败后
    原样重试时复用同一个键，避免两个请求同时清理/写入目标目录。

26. **job 必须有最大尝试次数**。租约过期无条件回收会把毒任务无限重派：
    worker 一崩、租约到期、又被认领。`tasks.job_max_attempts`（默认 3）
    到上限后标 failed 并推进任务收尾；手动「重试」要把 attempts 清零，
    否则放回队列会立刻再次判超限。

27. **assistant 的 tool_calls 先落库，tool 结果后落库**。进程在两者之间
    退出会留下永远闭不上的 tool_call，下一轮发给模型直接非法。组装历史时
    补一条 `interrupted=true` 的 tool 消息并落库，明确告诉模型「结果没有
    记录、不要假设成功」；`awaiting_confirm` 里的 pending tool_call 是正常
    未闭合状态，修复时必须排除，否则会绕过确认卡片。

---

## 尚未完成

| 项 | 说明 |
|---|---|
| Agent 的真实模型验证 | 需要 `DEEPSEEK_API_KEY`；编排逻辑已用假 provider 全量测过（38/38），真实模型亦已跑通 |
| 视觉打分 | 已接入：`Qwen3-VL-Embedding-2B` 常开，probe 自动打分 + `score_crop` 工具 |
| VLM 查验 | 已接入：`inspect_image` / `name_crop` / `verify_annotation`；任务完成后自动 `vlm_review_task`（20+5 预算，只写复核证据）；三视图叠加可继续扩展 |
| TTA 自一致性、零检出二遍 | 复核管线目前只落了结构性检查 |
| 导出端到端验证 | 已覆盖：`test_export_roundtrip.py` 从真实 DB 快照回读 YOLO/COCO/VOC/LabelMe/split |
| 多类别的逐类阈值 | 已支持：计划卡片每行可设 `confidence`/`nms_*`，留空继承任务级；未显式给 confidence 时用该类 probe 建议。tiling 仍是任务级 |
| 类别名称修改 | 已支持：工作台图例双击改名（全项目同步，旧名留作 synonyms，未完成任务 spec 同步）；导出页可另设输出类别名，不改项目数据 |
| Agent 预算与工具超时 | 已支持：`agent.max_tokens/max_tool_calls/max_seconds` 限制单轮会话；`agent.tool_deadline_seconds` 约束单次工具，长任务在图片/条目之间检查；worker 不可达返回结构化错误。配置为 0 表示不限制 |
| 视频高级编辑 | 已支持一视频一独立项目的导入参数/代理播放修复/播放器叠加/时间轴/轨道复核/SAM3 文本跟踪与框点新增/Agent 对话探测计划任务轨道清理与导出/三形态无划分导出；逐帧手绘 mask、已有轨道精修/拆分合并、多锚点重检测、VLM 视频轨道复核、图片+视频混合项目及一项目多视频留作后续 |
| stuff/语义类标注 | 数据模型是实例式的；道路/建筑/天空只能当大实例画，没有语义分割专用模式 |
| 应用层鉴权 | API 只监听 127.0.0.1；远程请走 SSH 隧道，见上方安全边界 |
