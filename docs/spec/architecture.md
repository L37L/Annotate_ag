# Annotate_ag 技术架构方案

> 版本：0.2.30（2026-12-26）
> 目标：讲清楚系统由哪些部分组成、请求怎么流动、为什么这样设计。

---

## 1. 总览

```text
┌──────────────────────────────────────────────┐
│ 前端 React + TS + Vite (:5173 开发 / 静态部署) │
│  项目列表 / 图片工作台 / 视频工作台 / 复核 / 导出 │
│  Agent 对话面板                               │
└───────────────┬──────────────────────────────┘
                │ REST + SSE + WebSocket
┌───────────────▼──────────────────────────────┐
│ API (FastAPI, 无 torch) :8010                 │
│  项目/图片/视频/标注/任务/复核/导出/质量       │
│  Agent: llm + tools + loop → DeepSeek/本地 LLM │
│  SQLite(WAL/只读复用)+缩略图/显示图/拼图/导出  │
└───────────────┬──────────────────────────────┘
                │ worker 主动 pull（/internal/claim）
┌───────────────▼──────────────────────────────┐
│ GPU Worker (conda drop) :9101                 │
│  SAM3 图片 / 视频跟踪 (fp16/bf16) · tiling · NMS│
│  特征 LRU 缓存 · 显存预检 · 空闲卸载           │
└──────────────────────────────────────────────┘

可选：
┌──────────────────────────────────────────────┐
│ Vision Service :9102                          │
│  Qwen3-VL-Embedding-2B（常开）                │
│  Qwen3-VL-4B-Instruct（本地SSD/启动预热/空闲卸）│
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
| 请求 | 原生 fetch 封装；幂等 GET 10s 超时 + 最多 3 次尝试（网络错误/504/503/502 退避重试；外部 AbortSignal 主动取消时立即停止且不重试；POST/PATCH/DELETE 不重试），避免 SSH/远程链路瞬时断连时请求永久占住浏览器连接 | `frontend/src/api/client.ts` |
| Markdown | react-markdown + remark-gfm | Agent 回答渲染（GFM 表格/列表） |
| 路由 | react-router-dom | 6 |
| API | FastAPI + Uvicorn | Python 3.11 |
| 校验 | Pydantic | TaskSpec 等 |
| 数据库 | SQLite（WAL） | `data/annotate.db` |
| 存储 | 本地文件 | 图片、缩略图、显示 WebP、mask、导出 |
| 标注模型 | SAM3 | 本地权重，GPU |
| 视觉模型 | Qwen3-VL-Embedding-2B / Qwen3-VL-4B | 可选服务 |
| LLM | DeepSeek Chat / 本地 OpenAI 兼容服务（vLLM 等） | function calling、JSON 模式 |
| 长期记忆 | Mem0 + 本地 qdrant | 可降级为空实现 |
| 部署 | Caddy + SSH 反向隧道 | 云服务器做门卫，GPU 机器做执行 |

---

## 3. 组件职责

### 3.1 前端

| 模块 | 职责 |
|---|---|
| `ProjectsPage` | 项目卡片与新建项目（`App` 路由懒加载工作台/导出/复核页，主页不预拉 Konva/AgentPanel 等重型模块）：图片/视频项目并列；视频项目独立卡片展示唯一视频缩略图、文件名、时长/分辨率/分析帧数、代理与轨道状态；新建视频项目通过 `FolderPickerDialog` 选文件夹后**单选一个视频文件**（`ProjectIn.paths` 单路径），不再提供追加/重新扫描视频；文件夹选择器视频模式直接列出当前目录视频文件并单选（多视频必须点选后才能确认），`FolderPickInfo.file_path` 回传选择结果，主弹窗保留高亮并随路径提交 |
| `WorkspacePage` | 图库 + 当前图片只读预览 + Agent 对话；顶栏按是否选中图片显示「编辑当前图」/「复核队列」，画布右下角有「编辑此图」；模型与导入标注同时存在时中央自动上下对照 |
| `ImageGrid` | 行虚拟化图库；当前显示图片带高亮框 + 「当前」徽标，切换图片自动滚动到可见区域；悬停 400ms 预取 `/display` 显示 WebP（约 100KB，全局限 2 并发、离开取消） |
| `ReviewPage` | 三栏编辑器：待复核队列 + 画布 + 复核/标注属性；手动/SAM 标注、接受/忽略/修正；支持 `?image=<id>` 直接编辑 |
| `ExportPage` | 按项目媒体类型分流：图片项目选格式、划分、导出（与 Agent 导出卡片共用 `ExportSpec`、预览与导出接口）；视频项目渲染 `VideoExportPanel`；导出预览请求带 `AbortController`（选项变化/卸载取消旧请求、忽略 abort 错误）与 120s 超时，导出执行 POST 不设 10s 客户端超时；导出开始清空旧结果，成功后在右下角固定显示可关闭的「导出完成：<输出目录>」通知并把结果卡滚入视野，导出历史刷新失败不覆盖成功结果 |
| `VideoWorkspacePage` | 独立视频工作台（左/中/右 + TaskProgress + AgentPanel；`AgentPanel` 懒加载）：左侧轨道面板（交互新增、当前帧目标/编辑模式下复用 `AnnotationList`、筛选/改类/确认/删除/恢复、类别管理弹窗复用 `ClassPanel`），中间在「播放」与「编辑本帧」间切换（播放用 `VideoStage`，编辑复用 `EditorToolbar` + `AnnotationCanvas`，时间轴/帧导航切帧并做 dirty 保存确认），右侧 `TaskProgress` + `AgentPanel(mediaType=video)`；轨道行「定位」「帧编辑」与 `?frame=` 定位，确认仍按整条轨道执行；两条 `.splitter` 宽度持久化；拼图查看暂停视频并传 `closeLabel="返回视频"` |
| `VideoStage` | 原生 `<video>` + 对齐的叠加 Canvas：当前帧框/类别/轨道号常显；挂载/代理就绪后拉取 `GET /api/videos/{id}/timing`（实际播放文件的 `start_times`/`seek_times`），暂停 seek 用 `seek_times[frame]`（帧中心，避免帧边界歧义），播放时 `timeToFrame` 对 `start_times` 二分找对应分析帧，不再假设 `analysis_fps` 与实际播放 fps 一致；`requestVideoFrameCallback` 的 `mediaTime` 用该映射逐帧绘制框与降采样 mask（无 rVFC 时回退 rAF），并以最近呈现帧号（`presentedFrameRef`）驱动侧栏/帧号回报与暂停校准；播放同步链可自愈：绘制异常被捕获不中断循环，播放中 seek 通过 `playbackEpoch` 重建 rVFC 链，500ms rAF 看门狗检测回调丢失后重挂并按 `currentTime` 补画；暂停时按需加载当前帧 RLE mask 并做 LRU 缓存；播放时按约 1 秒帧块调用 `GET /api/videos/{id}/overlay` 预取后续 2 块（请求带 `mask_max_side=320` 由后端按前端绘制分辨率降采样 RLE，单块含逐帧 bbox + RLE；LRU 10 块且淘汰保护当前块；`OVERLAY_INFLIGHT_LIMIT=2` 限制分块并发为 2 以给视频流/轮询留出 HTTP/1.1 连接；暂停定位后立即预取当前/下一块），单次块请求 6s 超时中止、失败 800ms 后可重试；当前帧块未到达时先清空旧叠层避免残影，seek 时清理旧帧画布；暂停叠层用父组件传入的 `annotationsFrame` 门控，等当前帧标注返回后再绘制；播放 mask 按最长边 320 降采样采样解码并裁剪外接框，复用单个离屏 scratch canvas（避免大面积噪点 mask 每帧全分辨率解码阻塞主线程），暂停仍用全分辨率 mask；播放期间父组件不再轮询当前帧 annotations（由叠层分块驱动，暂停/结束/定位后立即拉取精确当前帧）；支持拉框/点选交互新增提示、播放/暂停、逐帧、倍速与代理/原视频标识；播放中不回写 `currentTime`，时间轴 seek 传 `keepPlaying` 从目标位置继续播放。不可播源（如 HEVC）在代理未就绪时不挂载 `<video>`，显示缩略图与生成中/失败原因/重新生成按钮；流 URL 带 `stream_version` 与重试 nonce，代理 `pending → ready` 自动重挂载并静音起播（提供「开启声音」），重试不复用旧缓存 |
| `VideoTimeline` | 时间标尺、播放头、每轨道的起止跨度条与行标签；轨道区出现纵向滚动条时量出滚动条占宽并同步为刻度尺行右内边距（`scrollbar-gutter: stable`），保证刻度尺与轨道条/播放头 x 轴严格对齐；点击刻度、空白轨道区或轨道条均按点击 x 位置精确 seek（点轨道条同时选中该轨道），点击左侧轨道标签跳到轨道首帧；空轨道提示引导通过右侧 Agent 对话创建任务或交互新增 |
| `FolderPickerDialog` | 服务器端文件夹选择器（portal 弹窗）：只浏览 `paths.allowed_roots` 内目录，支持根目录快捷入口、上级、当前目录图片/视频计数与根目录警告；新建项目/添加图片统一通过它「选择文件夹」，无需手动输入路径；`media=video` 时请求并展示当前目录视频文件单选列表（单文件自动选中，多文件未选时禁用确认并提示），确认回传 `file_path` |
| `VideoExportPanel` | 视频导出表单（COCO-Video JSON / 帧图像数据集 / 叠加预览 MP4）、实时预览、产物树、导出结果与历史；一视频一项目不划分 train/val/test（移除 split 表单/预览）；视频预览同样可取消/120s 超时、导出 POST 无 10s 超时，成功后显示「导出完成：<输出目录>」固定通知与结果卡 |
| `EditorToolbar` | 画布上方常驻工具栏：工具、类别、撤销/重做、保存；按 `editorStore.refineEnabled` 隐藏视频帧不支持的 SAM 点/框提示；复核页专用 |
| `AnnotationCanvas` | Konva 画布：框、多边形、Stage 级拖拽/缩放、SAM 提示；Ctrl+滚轮缩放、滚轮平移；`readOnly` 供工作台复用；`showLegend` 显示当前图类别颜色/数量；底图/缩略图读 store 的 `displayUrl`/`thumbnailUrl`（图片或视频分析帧），mask 按 `docKey` 命名并在 Web Worker 解码/共享 LRU 缓存（无 Worker 时回退主线程）；`refineEnabled=false`（视频帧）时禁用 SAM 点/框与精修 |
| `SplitCanvas` | 通用上下两栏只读画布：同一底图、共享缩放/平移，逐栏传 masks + 形状；两栏统一用调用方给的类别颜色；mask 与普通画布共用 Worker 解码/缓存，先出框/轮廓后补 mask |
| `CompareCanvas` | 对比适配层：上模型标注（新推理）、下导入标注（原标签），按 `ComparisonItemView` 生成两栏形状；虚线只标识导入侧 |
| `WorkspaceSplitCanvas` | 工作台适配层：按 `import_id` 拆分模型 / 导入标注；两边都有时用 `SplitCanvas` 上下对照，只有导入标签时回退整图预览 |
| `AddImagesDialog` | 往已有项目追加图片目录：浏览白名单目录、递归开关、扫描后刷新图库；root 外目录作为额外来源 |
| `editorStore` | 当前文档的标注状态、选中项、撤销/重做；`mediaKind` 区分图片（`loadImage`/`replaceAnnotations`）与视频帧（`loadVideoFrame`/`saveVideoFrameEditor`），带 `docKey`/`videoId`/`frameIndex`/`displayUrl`/`thumbnailUrl`/`refineEnabled`/`docMeta`；图片元数据与稀疏 mask 并行请求，元数据先回立即画框/轮廓、mask 回来再补（`masksLoading`，失败不阻塞编辑）；复核队列项带底图 hint 可立即切图；视频帧保存带乐观锁指纹 |
| `AgentPanel` | 对话（Markdown 渲染 + SSE 流式草稿）、工具轨迹、确认卡片（含「其他」自由输入）、任务进度；支持 `mediaType=image/video`：视频项目复用同一面板并按媒体分派 `VideoPlanCard`（类别/提示帧/置信度/最小轨道帧数/传播方向/替换自动轨道 + 抽样帧探测摘要与拼图，无 tiling/precision/NMS）、`DeleteCard(action=delete_tracks)`、`TaskResultCard` 视频轨道/帧统计、`ExportCard` 视频实时预览（无 split）；草稿按 rAF + 字符预算平滑逐字显示，事件驱动刷新/流断开回退轮询；卡片区 `.agent-cards` 不参与压缩；导出结果/历史卡片由落库 tool 消息恢复并显示视频计数/类型。会话级「手动/自动」模式切换（`api.setSessionMode`，自动执行/等待中禁用），自动模式后台续跑期间轮询 `getSession` 更新消息/导出卡片、显示自动状态条（等待任务进度/训练/恢复）与停止按钮、渲染 `role=system` 自动回执为紧凑记录；导出确认卡片绝不自动点击；`TaskResultCard` 对全部失败/取消显示专用失败卡片（错误/失败原因/失败作业样例 + 让 Agent 分析失败原因/重试失败任务），部分失败显示警告与原因，不再使用正常完成流程按钮；无 LLM 时保留「Agent 不可用」API 提示并在其下提供「是否进入人工交互流程？」入口（`manualFlow` 状态）；配置齐全但服务不可达时在不可达告警旁提供「改用人工交互流程」；人工流程期间健康检查持续轮询但不创建/恢复 Agent 会话，仅在服务恢复时显示提示与「切回 Agent」按钮；健康恢复不自动丢弃人工表单。`VideoWorkspacePage` 向 `AgentPanel` 传 `initialFrame` 作为人工视频表单提示帧默认值 |
| `ManualAnnotationPanel` | 无 LLM/VLM 时的人工交互标注面板（`AgentPanel` 在人工流程分支渲染）：读取 `GET /api/projects/{id}` 预填项目类别、图片数或视频元数据；图片/视频两套表单复用 `.plan-*` 样式（类别名/英文提示词/类别级置信度/同义词/负向词、图片任务级置信度/处理张数上限/高级 NMS/分块/精确边缘；视频置信度/提示帧/最小轨道帧数/传播方向/替换自动轨道），字段校验不通过禁用「开始标注/开始视频标注」；不做抽样探测/拼图预览，视频分析网格由导入时固定。提交时构建现有 `TaskSpec`（`images.source=""` + 可选 `limit` 复用项目已索引图片）或 `VideoTaskSpec`，通过 `api.createTask` 带表单指纹幂等键直接调用 `POST /api/projects/{id}/tasks`，不创建 Agent 会话/消息；成功后每 2 秒轮询 `GET /api/tasks/{id}` 与终态 `GET /api/tasks/{id}/summary`，支持 `POST /api/tasks/{id}/retry`，用 `TaskResultCard mode="manual"` 展示进度/失败/结果并跳转复核、工作台或导出页；顶部在 Agent 恢复时提示并允许手动切回对话（保留当前表单）。面板独立滚动区保证底部动作区始终可见 |
| `TaskResultCard` | 从 `AgentPanel` 抽出的共享任务进度/结果/失败卡片：保留 Agent 侧全部原行为，增加 `mode?: 'agent' | 'manual'`；`manual` 模式隐藏所有 Agent 专属按钮/引导（让 Agent 分析失败原因、满意继续全量、Agent 重试/反馈、轨道清理等），保留统计、刷新、失败原因/失败作业样例/失败作业重试、部分失败重试与导出入口；全部失败时不显示正常导出引导并给人工排查说明 |
| `SheetViewer` | 中央区域查看探测拼图；Ctrl+滚轮缩放、滚轮/Shift+滚轮平移、拖动、`F` 适应窗口；顶栏自动换行并支持 `closeLabel`（视频工作台显示「返回视频」） |

### 3.2 API（FastAPI）

| 模块 | 职责 |
|---|---|
| `api/projects.py` | 项目、类别、索引、文件夹统计、路径浏览 |
| `api/images.py` | 图片列表（gzip JSON）、原图、缩略图（内存 LRU+ETag）、`/display` 画布 WebP、拼图 |
| `api/annotations.py` | 标注读写、软删除、恢复；`/annotations?masks=0` 只返元数据，`/images/{id}/masks` 只返被引用 mask 的稀疏绝对下标 map |
| `api/tasks.py` | 任务创建、进度、取消、重试、汇总、预览 |
| `api/internal.py` | worker 专用：claim/heartbeat/release/progress/result；结果落库合并（单事务批量写 + 类别映射去重 + 任务推进） |
| `api/review.py` | 复核队列与处理结果 |
| `api/quality.py` | 重复/嵌套分析与清理预览 |
| `api/exports.py` | 导出预览、执行与历史读取共享核心：`build_export_preview` / `execute_export` / `resolve_export_target` / `list_export_records`，导出路由与 Agent 共用；预览不创建目录；`_build_snapshot(..., load_masks=...)` 支持跳过 mask 读取：预览一律不读 mask，实际导出仅 `yolo-segment`/`coco` 读取 RLE（`yolo-detect`/`voc`/`labelme` 仅用框/类别/多边形），避免慢盘大项目预览/导出无谓 IO；视频项目分流到 `services/video_export.py`（单视频不划分），并在导出历史/统计中保留 `media_type`/`export_kind` |
| `api/videos.py` | 视频列表/详情/删除、Range 流与缩略图、代理重新生成、播放时序映射（`GET /api/videos/{id}/timing`，无可用播放源返回 409）、轨道列表/PATCH/软删/恢复、当前帧标注、按需 RLE mask、批量播放叠层（`GET /api/videos/{id}/overlay?start_frame=&end_frame=&mask_max_side=`，最多 120 帧，返回各帧 bbox 与解码 RLE mask；`mask_max_side>0` 时服务端先按中心采样降采样 mask，前端播放传 320，后段最大块 gzip 约 210KB→33KB）、逐帧编辑器 `GET /api/videos/{id}/frames/{fi}/image` + `GET/PUT /api/videos/{id}/frames/{fi}/editor`（409 乐观锁冲突、保存后发事件并 `notify_track_change`）、交互新增轨道与操作查询；视频行统一补 `browser_playable`/`playable_source`/`stream_version`；`/stream` 支持 HEAD/Range/206/416，代理就绪后优先代理，不可播源在代理未就绪/失败时返回 409 JSON + `Cache-Control: no-store`（不返回坏字节）；`POST /api/videos/{id}/proxy` 手动重建代理；`POST /api/video-plan-preview`（`VideoPlanPreviewIn`）在导入前按同一 `compute_analysis_plan` 返回预览网格、`max_analysis_frames`/`exceeds_limit`、估算分析帧缓存磁盘、`proxy_recommended`/`proxy_recommend_reason` 与 `warnings` |
| `api/internal_video.py` | worker 视频作业内部接口：`/internal/video/claim / release / heartbeat / progress / partial_result / result` |
| `api/imports.py` | COCO/YOLO 标签预览、导入、批次列表/删除 |
| `api/comparisons.py` | 对比任务创建、进度、逐实例决策、收尾 |
| `api/agent.py` | Agent 会话、消息、确认、记忆管理、健康检查；`/messages/stream` 与 `/confirm/stream` 通过 SSE 推送增量/工具事件/最终结果，旧 JSON 端点兼容；`_clean_pending_for_client` 在读取会话时清理旧的/不相关卡片的探测拼图字段；视频计划卡沿用同一 pending/幂等/会话恢复机制；新增 `PUT /api/agent/sessions/{id}/mode`（自动执行/等待态 409）、自动态会话拒绝新消息（409）、`/cancel` 在等待态清除 `auto_wait` 回到 active 并追加系统通知（不取消 worker 任务） |
| `api/ws.py` | 任务进度、Agent 事件 WebSocket |
| `api/http.py` | JSON 直接 `json.dumps`（不可序列化时回退 `jsonable_encoder`）并按需 gzip；`SelectiveGZipMiddleware` 只压缩 JSON（图片/文件/SSE 直通）；不压缩图片 |

### 3.3 服务层

| 模块 | 职责 |
|---|---|
| `services/tasks.py` | TaskSpec 解析、图片选择、拆 job、建任务；`summarize` 输出 `error`/`all_failed`/`failure_reasons`/`job_errors` 供 Agent 与失败卡片诊断 |
| `services/storage.py` | 路径沙箱、索引、缩略图、显示图、拼图、目录；派生文件按路径锁串行并原子替换 |
| `services/repository.py` | 所有 SQL 读写、软删除、复核、会话 |
| `services/annotation_history.py` | 标注修订/人工反馈/策略实验账本：`snapshot_image_rows`/`snapshot_frame_rows`/`snapshot_track_rows` 逻辑快照，`diff_instances`/`diff_tracks` 实例与轨道差异（稳定 id 或 bbox IoU≥0.5 匹配），`record_image_revision_conn`/`record_video_frame_revision_conn`/`record_video_track_revision_conn`/`record_project_revision`/`record_review_feedback` 写入，`list_revisions`/`list_feedback`/`feedback_summary`/`sync_strategy_trial`/`list_strategy_trials` 查询 |
| `services/quality.py` | 重复/嵌套/贴边/极小/低置信分析 |
| `services/exporters/` | YOLO/COCO/VOC/LabelMe 导出与划分 |
| `services/memory.py` | Mem0 封装、NullMemory 降级、记忆格式化 |
| `services/vision.py` | 视觉服务 HTTP 客户端，失败返回 `available=false` |
| `services/label_import.py` | COCO/YOLO 解析、图片/类别匹配、staging 与激活 |
| `services/import_store.py` | 导入批次/批次图片/staging 标注的 SQL |
| `services/comparison.py` | 对比创建、IoU 匹配、逐实例决策、状态机 |
| `services/comparison_store.py` | comparison/candidate/item 的 SQL |
| `services/video_media.py` | 视频导入参数归一化与规范分析帧网格（`compute_analysis_plan`）、ffprobe/OpenCV 元数据、缩略图、H.264 代理异步生成与进程内在途去重（`schedule_proxy` 立即写 pending，`proxy_active`/`resume_pending_proxies` 支持重启恢复 pending）、分析帧缓存与 JPEG 解码（`analysis_frame_file` 返回规范分析帧路径，缓存命中只读 manifest+stat 目标帧；`ensure_analysis_frames` 按缓存目录加锁避免复核页并发缩略图同时触发整段重解码）、播放时序映射（`playback_frame_timing`：按实际播放文件帧率/帧 PTS 计算分析帧对应播放帧的 `start_times`/`seek_times`，CFR 代理直接按帧率，VFR 源读取帧 PTS，结果按文件 stat 缓存）；`browser_playable` 决定源视频是否可直放；`proxy_recommended`/`proxy_recommend_reason` 对不可播、时长 ≥`PROXY_RECOMMEND_DURATION_SEC`(300s) 或体积 ≥`PROXY_RECOMMEND_SIZE_BYTES`(256MB) 的源建议代理（`decorate_playback` 附带字段）；`max_analysis_frames(cfg)` 读取 `worker.video.max_analysis_frames`（默认 6000，0=不限）；`compute_analysis_plan` 用 `_planned_frame_count`（`floor(span*fps+0.5)`）对齐 ffmpeg 实际帧数，source fps 超限时自动降低分析 fps 保留完整时长（`fps_adjusted`），显式 fps 超限时缩短 `end_sec` 到实际覆盖终点（`truncated`），返回 `requested_*`/`coverage_sec`；`backfill_recommended_proxies` 在 API 启动时为既有长/大视频在 `always` 或 `auto+recommended` 下补排代理（跳过已有代理/失败/never/源缺失） |
| `services/video_store.py` | 视频项目数据：视频/轨道/轨道帧/视频作业 CRUD、租约 claim/heartbeat/结果落库、部分结果替换自动轨道、手动轨道与软删除、RLE zlib 压缩存储、帧标注/mask 查询、`get_overlay_range` 区间批量叠层查询（支持 `mask_max_side` 调用 `utils/rle.py::downsample` 服务端降采样）；逐帧编辑 `frame_editor_payload`/`frame_editor_fingerprint`/`replace_frame_annotations`（分析帧↔源像素换算、整帧 diff、单帧 manual 轨道、polygon RLE 生成、仅改框清 mask、轨道统计重算/删空软删、乐观锁指纹） |
| `services/video_tasks.py` | 单一视频任务创建校验（项目唯一视频、类别/方法校验）与幂等、拆一个 `video_job`、任务进度/取消/重试、统一形状 `summarize`（`task_kind=media_type=video`，`results` 含 videos/tracks/frames/verified_tracks/review_pending/source_counts/sample 供共享结果卡渲染，并返回 `error`/`all_failed`/`failure_reasons`/`job_errors` 失败诊断）、交互 `add_track` 操作创建 |
| `services/video_training_data.py` | 视频模型训练数据：`confirmed_video_counts` / `select_video_dataset` / `build_video_dataset` 从人工确认轨道帧构建帧级多类 COCO（按帧去重、源像素→分析帧坐标换算、缺失覆盖类作负样本、`max_video_frames` 均匀抽样、按 `video_group_frames` 连续时间段分组划分 train/val/gate、硬链接/复制分析帧缓存、写 `media_type=video` manifest/dataset_manifest）；由 `services/training_data.py` 按项目媒体类型分派 |
| `services/video_export.py` | 单视频导出快照/预览/执行：COCO-Video JSON（`annotations/instances_all.json`，`split=all`）、抽帧复用现有图片导出器（`SplitOptions(mode="none")`）、叠加预览 MP4、统计与元数据；一视频一项目不划分 train/val/test（`VideoExportSpec` 移除 split 字段） |
| `services/media.py` | 媒体分派门面（Agent/工具与共享入口复用）：按项目 `media_type` 分派 `create_task_for_project` / `task_status` / `cancel_task` / `retry_task` / `summarize_task` / `list_project_tasks` / `preview_export_for_project` / `execute_export_for_project` / `project_video`，图片与视频底层实现保持独立 |
| `video_schemas.py` | `VideoImportOptions`、`VideoTaskSpec`、`VideoMethodSpec`、`VideoExportSpec`/`VideoExportIn`、`VideoPromptIn`、`VideoIndexIn`、`VideoTrackPatch`、`VideoFrameAnnotationIn`/`VideoFrameEditIn`、`VideoPlanPreviewIn` |

### 3.4 GPU Worker

| 模块 | 职责 |
|---|---|
| `worker/device.py` | `auto`/名称/UUID 选卡、显存预检、dtype 回退、故障转移 |
| `worker/runtime.py` | 模型加载/卸载、OOM 保护、空闲卸载 |
| `worker/adapters/sam3_adapter.py` | SAM3 文本/点/框推理 |
| `worker/ops/annotate_batch.py` | 批量标注、tiling、NMS、mask 合并 |
| `worker/pull.py` | 主动拉任务、心跳、预认领（claim-ahead）、预解码、后台序列化、有界结果队列异步上传 |
| `worker/adapters/sam3_video_adapter.py` | SAM3 原生视频预测器：多类别各自 reset+add_prompt+propagate；交互点/框新增轨道（框转为中心正点）并双向传播；输出缩放至原视频像素并编码 RLE；`switch_model` 在单 GPU 主进程 detector 上校验并热切换 registry delta（key 兼容 `detector.` 前缀、拒绝 `backbone.*`、保存 CPU 基座快照用于恢复/回退，`world_size>1` 报错回退基座），`annotate_video`/`health` 返回实际模型；构造参数 `async_loading_frames`/`offload_video_to_cpu`/`offload_state_to_cpu`/`frame_cache_size`（来自 `worker.video.*`），`load()` 通过 `SAM3_IMAGE_FRAME_CACHE_SIZE` 设置外部懒加载帧缓存，`_start` 在 `start_session` 传 offload 标志 |
| `worker/video_pull.py` | `VideoJobRunner`：拉取视频 annotate/add_track 作业，准备分析帧缓存、心跳/进度/取消、类别级部分结果上传、结果落库；在 runtime 推理锁/OOM 保护内加载适配器，避免与图片 SAM3 冲突；`_switch_model` 按作业 spec 的 `model_id` 切换视频 detector delta，失败/不支持时恢复基座并在结果或 meta 记录 `model_fallback`/`model_fallback_reason`；`_prepare` 在生成分析帧前按计划帧数、生成后按实际 manifest 帧数校验 `video_media.max_analysis_frames()`，超限抛出中文可操作错误并避免把超长视频送入 GPU |
| `worker/server.py` | 内部 HTTP：annotate/refine/load/unload/health；配置启用视频时注册 `sam3_video` 适配器，并传入 `worker.video.async_loading_frames/offload_video_to_cpu/offload_state_to_cpu/frame_cache_size` |
| `worker/vision_server.py` | embedding 打分、VLM 描述/命名/查验；本地 SSD 权重优先、启动后台预加载 VLM、加载时自动选空闲卡 |

**自动选卡**：`worker.devices` / `vision.device` / `vision.embedding.device` /
`vision.vlm.device` 都支持 `auto`。加载前用 `select_idle_gpu` 按“空闲显存 −
需求 − 余量”筛卡，bf16 优先 Ampere，Turing 自动回退 fp16；VLM 加载 OOM 时
换下一张卡重试（最多 `max_load_attempts`）。找不到卡时返回结构化错误，不裸 OOM。
`CUDA_VISIBLE_DEVICES` 若在外部设置，只在其可见范围内选择。

**VLM 输入缩图**：送 Qwen3-VL 前按 `vision.vlm.max_pixels`（默认 2MP）等比缩小，
只缩小不放大。模型预处理器默认允许 16MP，一张 12MP 整图约 4.9 万视觉 token，
4B 单次查验会从秒级涨到分钟级；任务级抽查（20 条 + 5 张）和 Agent 的
`verify_annotation` 会互相排队，客户端容易超时。

**当前卡必须显式设置**：VLM 的加载和每次生成都在 FastAPI 线程池线程里执行，
线程的当前 CUDA 卡默认是 `cuda:0`。往选中的 `cuda:N` 做 `.to()` 而不先
`torch.cuda.set_device(N)` 会走跨卡 staging：8GB 模型加载从几秒变成几十秒，
单次生成也会慢约 10 倍。加载时设置一次，并在每次 `_vlm_generate` 里再设置，
保证线程池里任意线程都命中同一张卡。

**权重本地化与启动预加载**：VLM/embedding 默认权重在 FUSE 挂载盘上，冷读 8.3GB
曾占满挂载盘 I/O 数分钟（日志实测 5 分 31 秒），与 API 的 SQLite/图片读取争抢。
`config.resolve_local_model_dir` 优先使用 `vision.*.local_model`（默认
`/home/ddc/models/Qwen3-VL-4B-Instruct`、`Qwen3-VL-Embedding-2B`；要求
`config.json` + 非空权重文件才视为完整副本，否则回退 `vision.*.model`）。
视觉服务 lifespan 先加载 embedding，再由后台线程 `_preload_vlm` 预加载 VLM
（`vision.vlm.warmup_on_startup`，默认 true），不阻塞 HTTP 服务启动；`/health`
返回解析后的 `model`、`loading`、`load_seconds`。实测本地 SSD 首次冷加载
16.4s、空闲卸载后热加载 3.7s（冷加载+一次 verify 合计 5.65s）。

### 3.5 Agent

| 模块 | 职责 |
|---|---|
| `agent/llm.py` | OpenAI 兼容 provider（DeepSeek / 本地 vLLM / SGLang）、function calling、JSON 模式、`chat_stream` 增量正文与分片 tool_calls 解析/取消、`auth_required` / `supports_json_mode` / `tool_choice` / `extra_body`、可达性探测 |
| `agent/tools.py` | 38 个确定性工具（图片探测/视觉/VLM 抽查/标注工具 + 模型状态/训练/选择/回滚/自动化工具 + 视频轨道复核工具 + 共用任务/导出工具）；按项目 `media_type` 分派并拒绝跨媒体工具：视频 `folder_stats`/`list_images_sample` 返回唯一视频/抽样分析帧，`probe_prompt` 抽取抽样分析帧复用图片 SAM3 探测内核（拒绝 tiling/compare_tiling/probe_variants，缓存键含 `media_type=video`），`create_task` 生成视频计划卡（要求先对同一 prompt 探测），新增 `list_tracks`/`verify_tracks`/`change_track_class`/`delete_tracks`（确认卡）/`restore_tracks`，`export_dataset` 生成视频导出卡（拒绝 split_mode/ratios，无 split 字段），`list_exports` 带 `media_type`/`export_kind`；`export_dataset` 只生成预览确认卡片，不写盘；`ToolContext.session_mode=auto` 时工具 schema 去掉 `ask_human`、把 `create_task`/`start_training`/删除/模型操作/导出描述改为自动模式语义，并在 `probe_prompt`/`compare_tiling`/`probe_variants`/`recommend_params` 的结果 note 附“直接调用工具、不要询问用户确认”的提示 |
| `agent/loop.py` | 工具轮次、挂起/确认（含自由意见回灌）、取消（流式下个 chunk 前生效）、`on_event` 流式事件、记忆召回/写入、摘要注入；按项目媒体类型组装系统提示词与上下文（视频用 `video_system_prompt()` + 唯一视频/分析网格/代理状态/类别/轨道与最近任务），`_resolve_create_task` 区分 `TaskSpec`/`VideoTaskSpec` 并调用 `services/media.py`，`_resolve_export_dataset` 视频走 `_resolve_video_export_dataset`（`VideoExportIn`/`execute_video_export`），`_resolve_delete_tracks` 确认后软删除项目内轨道；探测拼图只挂到按 prompt/tiling 匹配的计划卡片或同一轮探测后的 `ask_human`，不向导出/删除/对比等卡片或跨轮历史回查。自动模式：`AUTO_APPROVE_ACTIONS` / `EXTERNAL_CONFIRM_ACTIONS` 服务端白名单，`_execute_pending` 供 `confirm()` 与自动执行共用；`_run` 自动执行内部动作并写回真实 tool 结果 + `role=system` 回执、发 `agent_auto_approved` 事件，`export_dataset` 仍挂起 `awaiting_confirm`，`ask_human` 拒绝并回灌提示；`create_task`/`start_training` 进入 `waiting_task`/`waiting_training` 与 `auto_wait_json` 并结束本轮（执行期间收到停止信号则不进入自动等待/续跑并写系统通知）；`continue_auto` 在后台任务完成通知后恢复；`_system_with_context` 末尾按会话 `mode` 注入自动模式规则，`_build_messages` 还原持久化 system 通知并在中断时修复悬空 tool_call；自动模式下若模型只输出文字反问“是否建立全量任务”等确认问句，`_run` 经 `_auto_confirmation_question` 识别后追加系统提醒并自动继续（`MAX_AUTO_NUDGES=2`），避免停在没有工具调用的 active 状态 |
| `agent/prompts/system.md`、`agent/prompts/video.md` | 图片系统提示词；视频系统提示词覆盖唯一视频、抽样分析帧探测（无分块/精度选项，最多 3 轮提示词）、计划卡参数、任务进度、轨道查询/确认/改类/删除确认/恢复、交互新增由前端完成、单视频三形态导出不划分、Markdown 回答风格；顶部声明默认手动确认模式，自动模式规则由会话上下文末尾注入并优先 |
| `services/agent_auto.py` | 自动模式后台续跑器：daemon 线程按 `agent.auto_poll_seconds` 轮询 `mode=auto` 的 `waiting_task/waiting_training/auto_resume` 会话；`media.task_status/summarize_task` 或 `model_training.get_run` 判定终态后用 `session_guard` 调用 `AgentLoop.continue_auto` 唤醒模型；通知按终态给出指令（成功/可用的部分结果提示生成导出确认卡片；全部失败/失败/取消明确禁止调用 `export_dataset`，要求结合 `error`/`failure_reasons`/`job_errors` 分析根因并给出排查/重试建议；训练失败要求分析原因且不得声称已切换模型），训练摘要使用 `classes_json/metrics_json`，瞬时读取异常下轮重试不误报缺失；API 启动 `resume_pending` 将 `auto_running` 转入 `auto_resume`（提示先核对现状、最多 2 次恢复）并启动线程；单会话异常回 active 并写系统错误通知 |
| `services/session_summary.py` | 滚动会话摘要：按 user 边界取旧消息、后台调用 LLM、失败保留旧摘要 |
| `services/warmup.py` | 可选的显式预热（`POST /api/agent/warmup` 或 `agent.warmup_on_startup: true`）；默认不随 API 启动加载 SAM3/VLM |

---

## 4. 三条主流程

### 4.1 手动标注

手动标注统一在复核页完成；工作台只做图库、只读预览和 Agent 对话。

复核页是占满视口的三栏布局：左侧待复核队列（<1600px 默认折叠）、中间画布、
右侧「复核 / 标注」属性栏。画布上方是常驻 `EditorToolbar`，工具、当前类别、
撤销/重做、保存都不依赖右侧分页；右侧只保留人类可读的复核原因，不展示
`review_score/gray/tiny/zero_suspicious` 等原始 signal 键值。

```text
复核页 AnnotationCanvas（框/多边形/SAM）
  → PUT /api/images/{id}/annotations
  → API 校验并写 annotation + mask
  → 前端更新 editorStore / 撤销栈
  → 该图 pending 的非对比复核项自动标为 fixed
```

读数与显示（`editorStore.loadImage` + `api/annotations.py`）：
```text
GET /images/{id}/annotations?masks=0  与  GET /images/{id}/masks 并行发出
  → 元数据先回：立即渲染 image/annotations/classes/fingerprint（框/多边形/侧栏先出现）
  → masks 只取当前未删除标注引用的 mask（key=绝对下标，孤儿/已删不传，磁盘文件不变）
  → 写入稀疏 masks 数组；fingerprint 不一致且未编辑时自动重载元数据
GET /images/{id}/display
  → 画布/对比页/预取的底图：data/display/<id>.webp（约 100KB；原图 2~10MB）
  → 首次生成后按 mtime 复用；内存 LRU + ETag；标注坐标仍按原图宽高换算
GET /images/{id}/thumbnail
  → 256px WebP；首次生成后复用，API 内存 LRU + ETag + 一周浏览器缓存
AnnotationCanvas / SplitCanvas
  → mask 解码提交 Web Worker（OffscreenCanvas → ImageBitmap，或 RGBA buffer 回主线程）
  → 全局 LRU 按字节上限缓存；无 Worker/失败时回退同步 maskToCanvas
保存：PUT /annotations 仍由后端按提交的 annotations 压缩 mask 并重映射下标
```

**API 读延迟**：SQLite 只读查询复用线程内连接（FUSE 上每次 `sqlite3.connect`+PRAGMA
约 8.5ms，复用后单条 SELECT 约 0.1ms；写连接仍是短连接+事务）；JSON 响应跳过
`jsonable_encoder` 直接 `json.dumps`（约省 5ms），大列表用 gzip（500 张图片列表
243KB→16KB）。

画布交互对齐 x-AnyLabeling/LabelMe：

- `Ctrl/Cmd + 滚轮`：以指针为中心缩放；
- 普通滚轮：上下平移；`Shift + 滚轮` 或触控板横向：左右平移；
- 空格 + 左键、或中键拖动：平移；
- `F`：适应窗口（只读预览也可用）。

形状拖拽/缩放不再用 Konva 节点的 `draggable`：形状只上报 pointerdown，画布在
window 级监听指针移动，统一算 bbox/polygon 并 clamp 到图像内。这样不会出现
「节点位置复位到 0 + React 重设坐标」互相打架导致的漂移。滚轮缩放/平移的
纯函数在 `frontend/src/components/Canvas/viewport.ts`，普通画布和对比画布共用。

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
  → worker 认领当前 job 后立即预认领 1 个 lookahead job（claim-ahead；停止时 /internal/release 退回）
  → API 按 image_id, job.id 返回 job（带租约；心跳线程覆盖当前 job、lookahead 与上传中的 job）
  → worker 解码当前图（LRU 2；lookahead 图在后台预解码）→ /annotate 推理（job 特征池复用）
  → 推理结果交给后台序列化线程（轮廓/RLE，不持 GPU 锁）；主线程继续下一 job 推理
  → 上一 job 的序列化结果进入有界结果队列（背压）；上报线程异步 POST /internal/result
  → API 单事务批量写 annotation/mask（同图 locked_image）+ 更新 job/task 进度
  → 达到条件写 review_item；task_progress 事件节流，完成事件立即发
```

多个任务同时排队时，`claim_job` 按 `image_id` 优先认领：同一张图的 job 连续执行，
后一个任务命中前一个任务留在 job 特征池里的 backbone 编码；交互式精修/probe 使用
独立的 `feature_cache`，不会被批量任务挤掉。代价是多个任务的进度会交错推进，
单任务墙钟可能变长；衡量吞吐应看多个任务从首个 job 开始到最后一个 job 结束的聚合墙钟。

流水线把墙钟关键路径拆成三段并行：GPU 推理（主线程）→ 轮廓/RLE 序列化（后台线程）
→ HTTP 回传/落库（上报线程 + API）；下一张图的解码在上一张图推理期间由独立解码线程完成。
所有阶段的有界队列/LRU 保证内存不随任务量增长；上传失败按临时错误退避重试、4xx 不重试。
前端标注读取已拆成「元数据先出框 + 稀疏 mask 后台补 + Worker 解码/LRU」，
切图邻居预取在空闲时触发（见 4.1）。

为什么 worker 主动拉：

- GPU 机器不需要公网入站；
- API 重启不影响正在跑的任务；
- 加卡只是多起一个 worker。

### 4.3 导入已有标签 + 对比复核（v0.2）

```text
导入预览 POST /api/projects/{id}/imports/preview
  → 解析 COCO/YOLO、匹配项目图片（含负样本）
  → 校验类别文件与源 ID 的对应关系：显式 ID 精确映射；纯名称列表在
    max(ID) >= 名称数 时不按行号猜，只返回候选
  → 按 名称/name_en/同义词 + 本项目历史导入建议目标类别

导入 POST /api/projects/{id}/imports
  → staging：annotation.deleted_at 隐藏 + RLE 写 imports/<id>/masks
  → 合并 mask → 单事务激活 → source='imported'，旧批次 replaced

对比（Agent 发起）
  → 用户说「检查这批标注有没有漏标」→ Agent 调 list_imports
  → Agent 调 create_comparison 生成确认卡片 → 用户确认
  → POST /api/projects/{id}/comparisons（内部接口，不再有独立顶栏入口）
  → comparison + task（task.comparison_id）
  → worker 结果 submit_result 分叉：候选写 comparison_candidate，
    mask 写 comparisons/<id>/masks，不碰正式 annotation
  → 匹配：同类别优先、跨类别次轮，输出 comparison_item
  → 每图一条 review_item（signals.kind='comparison'）

复核队列（普通项与对比项统一）
  → adopt_new / keep_original / keep_both / delete_baseline / ignore
  → 单条与「本图全部采用新」都走同一个批量内核：
      一次读候选 mask + 一次读项目 mask → 一个事务插入/软删/更新
      → 一次写 mask → 一次复核收尾 → 一次统计
  → 前端用接口返回值更新局部状态，不再重拉整页详情和 500 条队列
  → 全部处理完自动收尾 review_item；导出只含最终 active 标注

完成对比 POST /api/comparisons/{id}/finalize { pending_action }
  → 还有未处理差异时前端弹窗：全部保留原（默认）/ 全部采用新 / 取消
  → 逐图批量收尾（missing 在 adopt_new 下保留原标注）
  → 删除 comparison_candidate 行 + comparisons/<id>/ 候选 mask
  → comparison_item 保留、candidate_id 置空，stats 记录最终采用/保留数
  → state=closed；前端回工作台并提示本次结果
```

### 4.4 Agent 对话

```text
API 启动 / 打开 Agent 面板 / 聚焦输入框
  → 不做任何模型预热（纯文本问答不占显存）
  → 需要提前加载时显式 POST /api/agent/warmup 或 agent.warmup_on_startup: true

用户消息 → POST /api/agent/sessions/{id}/messages
  → loop 组装系统提示词：系统提示词 → 项目上下文 → 会话摘要 → Mem0 记忆
  → 只加载 summary_upto_id 之后的最近原文（最旧 200 条不再重复发送）
  → 每次调用模型前只做轻量 token 估算：未接近 provider.context_window_tokens
    （窗口×compact_ratio−输出预留）时原样发送；达到阈值才压缩：
    旧工具结果→占位符 → 超长工具结果截断 → 按完整 user 轮次丢最旧历史，
    始终保留 system、当前任务和成对 tool_call/tool_result（不改数据库原文）
  → 当前 LLM provider（DeepSeek / 本地服务）选择工具
  → 顺序执行工具（folder_stats / probe_prompt / compare_tiling / recommend_params / ...）
       probe 的 threshold_scan 只做分数后过滤，不额外跑模型；
       compare_tiling 用同一批图开/关各跑一次，由 plan_policy 给确定性建议；
       SAM3 在第一次真正需要时由 worker 懒加载；VLM 由视觉服务启动后
       后台预加载（本地 SSD 权重优先，空闲自动卸载）；
  → 若 create_task / create_comparison / delete_annotations / export_dataset / ask_human：
       写 pending，会话挂起 awaiting_confirm
        create_task 会把最近一次 probe 的复核校准值写入 verification.review
        （计划卡片的探测拼图按 spec 的 prompt/tiling 从当前轮或已落库探测恢复；
          ask_human 只展示本轮刚探测的拼图；导出/删除/对比卡片不附带探测拼图）
        export_dataset 只调用 build_export_preview 返回可编辑卡片（ExportSpec、
        output_name、class_names、预览统计与覆盖警告），确认前不落盘
  → 用户确认 POST /confirm
       确认卡片固定选项 + 「其他」自由输入；
       自由输入不执行原动作，作为 tool 结果 + user 消息回灌给模型重新规划
       export_dataset 确认后 _resolve_export_dataset 调 execute_export 写盘，
       结果落入 tool 消息供前端结果卡片恢复；list_exports 只读项目历史
  → 真正建任务 / 删除 / 导出 / 继续
  → 回复用户（前端按 Markdown 渲染）；后台写入 Mem0
  → 本轮结束后检查未摘要消息：达到条数/字符阈值就起后台线程压缩旧历史，
    最近 summary_keep_recent 条保留原文；失败保留旧摘要，下轮再试
```

自动模式（`agent_session.mode='auto'`，会话级持久化）：

```text
用户消息（自动模式）→ AgentLoop._run 先给出计划文字 → 工具返回 needs_confirmation
  → 动作在 AUTO_APPROVE_ACTIONS 且非外部边界：
       _execute_pending 立即执行 → 写真实 tool 结果 + role=system 自动回执 + agent_auto_approved 事件
       同步动作（删除/模型切换等）继续同一轮
       异步动作：create_task/create_comparison/视频任务/start_training
         → 会话置 waiting_task / waiting_training + auto_wait_json，闭合 tool_call，结束本轮
  → export_dataset：仍写 pending，state=awaiting_confirm，生成导出确认卡片（不写盘）
  → ask_human：拒绝并返回自动模式提示，不挂起
后台 agent_auto runner（每 agent.auto_poll_seconds 秒）：
  → media.task_status/summarize_task 或 model_training.get_run 轮询终态
  → 任务 done/partial/failed/cancelled 或训练 done/failed
  → 取得会话锁 → AgentLoop.continue_auto：写 system 完成通知（模型上下文加【系统通知】前缀）
       → 继续 _run：成功/可用的部分结果 → 汇总并调用 export_dataset 生成导出确认卡片 → awaiting_confirm 停住
       → 失败/取消 → 通知明确不导出旧标注，先如实汇报；训练通知带闸门/绑定/classes_json/metrics_json
用户点击导出确认卡片 → 现有 confirm/stream → 执行导出并继续自动流程（成功只汇报）
等待态用户点停止 → POST /cancel 清 auto_wait、置 active 并写系统通知；worker 任务保持运行
自动动作执行中用户点停止 → 不进入自动等待/续跑，写系统通知（已建后台任务继续运行）
API 重启 → resume_pending：waiting_* 继续轮询；auto_running 转 auto_resume 提示核对现状后续跑（最多 2 次）
```

SSE 流式（`AgentLoop(on_event=...)` → `api/agent.py` → 前端）：

```text
POST /api/agent/sessions/{id}/messages/stream  （或 /confirm/stream）
  → 先非阻塞取得会话锁（忙则 409）；后台线程跑 AgentLoop.send/confirm
  → provider.chat_stream(stream=True)：正文 delta 逐 chunk 回调；tool_calls 按 index
    累积 id/name/arguments 分片；should_stop() 为真时关闭流返回 cancelled
  → 事件队列 → SSE 帧：
       event: assistant_start {round}
       event: delta {text}*
       event: assistant_done {content, tool_calls}
       event: tool_start {tool} / tool_result {tool, ok}
       event: auto_approved {action, receipt, ok}（自动模式内部动作）
       event: done <与同步 /messages 相同 payload> 或 event: error {error}
       空闲 15s 发注释心跳 `: ping`
  → confirm/stream 保留 pending 原子认领与幂等键重放（done 重放一条 done 帧）
  → 客户端断开后台线程继续落库；/cancel 在下一个 chunk 前停止生成（半截不落库）
  → 前端 fetch + ReadableStream 解析 SSE；delta 写入草稿目标文本，rAF 按字符预算
    逐字显示（短回答最短展示约 0.4~1.6s，积压时加速追平；不再一收到 assistant_done
    就清草稿）；工具/落库事件先等草稿放完再刷新切换，最终消息仍用 Markdown 渲染
```

同步 `/messages`、`/confirm` JSON 端点保留兼容。工具结果逐步落库，界面显示
「正在执行 probe_prompt / 已完成 …」，而不是只有一个静止计时器（SSE 事件驱动；
流断开时回退到 2 秒轮询兜底）。只有 probe/视觉类工具阶段才提示「SAM3/VLM 冷加载」；
纯文本生成慢显示「模型正在生成回复」，避免误导。探测拼图在中央 `SheetViewer` 打开，
交互与普通画布一致（Ctrl+滚轮缩放、滚轮/Shift+滚轮平移、拖动、`F` 适应窗口）。

长会话由 `services/session_summary.py` 压缩：数据库保留全部原文，
`agent_session.summary_text/summary_upto_id/summary_updated_at` 记录摘要
与截止位置。摘要从 `summary_upto_id` 之后取消息，按 user 边界切出
「最近 `summary_keep_recent` 条之前」的一段（单次输入上限
`summary_max_input_chars`），合并已有摘要后调用当前 provider（或
`summary_provider`）生成。若一整段长工具循环里没有新的 user 边界，保留条数
按 20 → 10 → 5 → 2 降级，仍以 user 边界切分，避免永远无法压缩。
更早的尾巴不在一轮里硬压，由 Mem0 长期事实覆盖。
`repository.list_messages` 已修正为返回最近 N 条（此前是最旧 N 条）。

首次消息也不能被 Mem0 初始化阻塞：`build_memory` 首次加载本地 embedding
约 30 秒；`AgentLoop` 只取已就绪的实例（`get_memory_if_ready`），预热未完成
就跳过该轮记忆，预热结束后后续轮次自动恢复。API 启动时 `start_all.sh` 优先
使用 `.venv-mem0`，避免回退到不带 mem0 的 worker 环境导致长期记忆静默降级。

复核信号（api/internal.py → services/review_signals.py）：
```text
worker 回传 detections
  → gray：score < probe 的灰区分位（不是 score < task threshold）
  → tiny：框短边 < probe 框分位 / 图像短边比例
  → zero：仅当 probe 的 expected_absence_rate < verify.zero_suspicious_absence_rate
  → clip_low：可选 rescore_clip 补分后统计
  → review_score >= verify.review_score_threshold 才入队
```
`services/clip_review.py` 的 `POST /api/tasks/{id}/rescore_clip` 是显式补分，
Vision 不可用时不改数据；`reopen=False` 不重开已处理项。

VLM 抽查（`services/vlm_review.py`）：
```text
任务完成（_bump_task） / POST /tasks/{id}/vlm_review / Agent vlm_review_task
  → 选候选：灰区分数 > clip 低 > 极小目标；每任务最多 20 条
  → 零检出图：probe expected_absence_rate 低才查；每任务最多 5 张
  → VisionClient.verify(crop / full_image)
  → review_item.signals_json 合并 vlm_verdict/confidence/reason/coverage_issues
  → reject/uncertain 抬复核分；accept 不降低原分
  → 不删除、不新增标注；已处理项 reopen=False
```
自动抽查在 daemon 线程跑；同一任务有 per-task 锁和 `stats_json.vlm_review`
状态，避免重复。`VisionClient.verify` 支持超时参数，抽查使用
`verify.vlm_review.timeout_seconds`（默认 300s，覆盖冷加载/排队）；VLM 不可用/超时
只记错误，不影响任务完成。

### 4.5 固定回归评测（v1）

```text
build（一次性）
  → 按 seed=42 从 5 个数据集 val/test 抽样 2000 张（含 LLVIP VOC 行人框）
  → benchmarks/regression_v1.json（固定清单）
  → data/regression_v1/images/<dataset>/ 软链接树

run（每次改动）
  → 删除并重建「回归集 v1」项目（root=回归图片树，9 个代表类）
  → 9 个（数据集, 类别）各开一轮 Agent 会话：
       固定消息（文件夹/类别/提示词）→ Agent 调 folder_stats / probe_prompt
       → 计划卡片 → 脚本校验（强制文件夹/类别/全部图片，保留 Agent 的
         confidence/tiling/precision/prompt）→ POST /confirm
  → worker 执行单类任务 → 复核项按 task_id 过滤
  → 可选 --vlm-review：同步调用任务 VLM 抽查后再评测
  → bench_metrics：实例匹配 / 像素 IoU / 零检出 / 复核命中/召回 / 修正率
       + 严重错误图 / 复核召回@预算 / thing-stuff 分组 / 边际精度
  → GET /api/tasks/{id}/timing：引擎 s/图、墙钟 s/图、阶段占比（只报告，不参与门禁）
  → data/benchmarks/<run_id>/（metrics/per_image/report/agent transcript）
  → 与 benchmarks/baseline.json 比较 → 状态（improved/mixed/ok/regression）
       manifest_sha1 不一致（固定集换过）→ set-changed，跳过回归判定；
       review_policy_version 不一致时复核召回不参与状态判定；
       GPU/dtype 不一致写 device_mismatch warning
  → 完整结果写 data/benchmarks/<run_id>/；benchmarks.md 只保留指标口径与汇总表
  → 中断后用 --reuse-project --skip-existing 续跑
  → reevaluate 用同一个 write_run 重写四份产物，避免状态不一致

baseline（仅第一次）
  → 同样的 9 个单类任务，但直接 POST /api/projects/{id}/tasks，不经过 Agent
  → 写 benchmarks/baseline.json
```

逐步评测（`scripts/fixed_sample_eval.py`，2026-12-08）：

```text
build（一次性）
  → 8 个代表类 × 16 张，按项目图片短边分 3 层、seed=2026
  → benchmarks/fixed_sample_v1.json（清单固定，不再变化）
  → 项目「固定抽样 v1」（索引同一棵回归图片树）

run（每步改动前后）
  → base / tiling / tiling_before / agent profile
  → 非 agent profile 先跑一次 probe 生成复核校准（与 Agent 建任务同源）
  → 每个类只对清单里的 16 张建任务，参数来自 profile（不走 Agent 规划）
  → compare：Δpred、pred/GT、precision、marginal precision（Δmatched/Δpred）、
    重复对、复核召回@10/20/30% 预算
  → data/benchmarks/fixed_samples/<label>.json
```

### 4.6 模型记忆离线验证底座（阶段 0，2026-12-16）

`scripts/exp_model_memory_stage0.py` + `scripts/model_memory_validation/` 是纯离线
资产生成与评测入口，不注册到 API/worker、不改主链路，结果写在
`data/experiments/model_memory_validation/`：

- 模型动物园 M0~M6（真实基座/delta、临时 M3、坏模型、损坏 artifact、合成 registry）；
- P1~P8 文件 manifest 虚拟项目及 router-dev/test 划分；
- oracle 矩阵：复用 `exp_sam3_llvip_finetune` 的 bbox-only 推理/NMS/AP50，
  predictions 与 GT 落盘，`replay` 可无 GPU 重算；
- 训练/评测只通过实验脚本入口调用。

阶段 1 已接入模型生命周期：`services/model_registry.py` 管不可变 manifest、
safetensors delta 与绑定/回滚；项目默认绑定 `base-sam3`，任务 spec 解析后带
`model_id`，worker 用单基座 + 单激活 delta 热切换并在标注中记录实际模型版本。
自动路由/训练/回滚开关仍为 false，输出默认与基座一致。

阶段 2 增加影子路由（`services/model_router.py` + `routing_run/routing_candidate`）：
建项目后后台算类别过滤、embedding 域分数和 worker `/probe` 实测，只把推荐、
理由和指标写入 DB，通过只读 REST 查询；前端暂不展示。

阶段 3 启用有限自动绑定：校准/验收集分开、至少 40 张已复核标签，probe 闸门
通过才自动切换 adopted 非 provisional 模型并原子写入校准阈值；有全局/项目
开关（关闭只停自动变更，保留当前模型）；模型状态接口对外提供当前绑定，
模型手动操作入口在阶段 4 收口到 Agent。

阶段 4 增加自动训练与共享模型池：`services/training_data.py` 以图片级确认构建
项目级**多类** COCO（status verified/imported 或含人工标注的整图入训，含复核
接受的 auto 框；纯 auto 图排除；覆盖类别取训练集出现类别，图中缺失类作为负样本；
导入 split 优先且 test 永不训练、按序列分组防泄漏、单独 gate 验收集、纯空图负
样本 ≤20%）；`services/model_training.py` 管项目级队列（已确认图片 ≥100 自动触发）、
按类别 gate（val 校准、gate AP50/F1 ≥+0.02 且 F1 降 ≤0.01，通过类绑定同一
model_id，样本不足/未通过保持原绑定）、注册后自动绑定；`scripts/model_training_runner.py`
独立进程单并发消费队列并复用多类微调脚本（`exp_sam3_llvip_finetune.py` 按
find_text_batch 缓存文本特征、val 按类评估取 macro AP50）；`model_registry.py`
增加授权共享、目标项目重新 probe + 数据重叠检测、撤回回退基座与归档 GC；
`services/dataset_import.py` 统一“导入数据”编排（新图索引 + 标注导入一次完成，
已有图只导标签，无标注目录只加图）。模型状态接口返回中文来源/provenance 与
可选模型列表；模型微调、选择、回滚与自动化开关全部交给 Agent 工具
（`get_model_state` / `get_training_status` / `start_training` /
`select_model` / `rollback_model` / `set_model_automation`），有副作用的操作
先返回确认卡片，用户确认后才执行。前端不再提供手动模型操作按钮/下拉，工作台只
通过轻量 `GET /api/projects/{id}/model-display` 显示当前标注模型与来源（含来源
标签 Agent 选择/Agent 回滚/自动闸门/项目默认基座等）。另提供
`GET /api/projects/{id}/training-hint`：按训练数据/验证集/gate 条件与数据指纹
判断是否达到可微调条件（无活动任务、未训练过同指纹），前端工作台模型栏和复核页
轮询该接口，就绪时显示询问 Agent 发起微调的提示。

模型训练进度与标注任务共用前端 `ProgressPanel`（`.task-panel` / `.task-row` /
`.progress-bar` 等样式）：工作台 `TrainingProgress` 每 3 秒轮询
`GET /api/projects/{id}/training-runs`，仅展示 `queued`/`running` 的记录，
显示状态、进度条、轮次/步数与阶段文案（无百分比时用不定进度动画）；标注
`TaskProgress` 也改为复用同一个 `ProgressPanel`。后端 schema v11 为
`training_run` 增加 `progress_json`，`exp_sam3_llvip_finetune.train()` 通过
`progress_callback` 回报特征预计算（5%~20%）、训练步数（20%~92%）、验证评估，
`process_run` 再写入准备/注册闸门/绑定/完成/失败阶段与百分比（写入节流
1.5s，失败不影响训练）；对没有 `progress_json` 的旧 runner 在途任务，从
`data/logs/training_runner.log` 解析最新 `[precompute]` / `[epoch E i/n]` 行兜底。
Agent 模型操作确认卡片（训练/选择/回滚/自动化）由前端直接渲染确认/取消/
其他意见按钮；确认后的工具结果带 `confirmed=true`，系统提示要求模型确认后直接
汇报已提交/已执行，不再要求二次确认。

---
### 4.7 视频项目（独立媒体类型，一视频一项目 + Agent 统一流程）

```text
建项目（media_type=video，一视频一项目）
  → 主页「新建项目」选视频项目 → FolderPickerDialog 选择文件夹 → 单选一个视频文件
  → 导入参数：analysis_fps / max_side / start_sec / end_sec / max_frames /
     proxy_mode / proxy_max_side
  → 后端只索引该单个文件（ProjectIn.paths 恰好一个；目录扫描出多个/追加/重扫均拒绝 400）
  → ffprobe 读取元数据，写入唯一 video 行及规范分析帧网格
  → 后台生成缩略图与 H.264 代理（schedule_proxy 先去重并在 DB 写 pending；
     重启时 resume_pending_proxies 恢复 pending）
  → 分析帧缓存按网格解码为 JPEG 帧目录（任务/交互/探测共享，缓存键=视频+网格）

播放（浏览器）
  → GET /api/videos/{id} 返回 browser_playable / playable_source / stream_version
  → 代理 ready → /stream?src=proxy&v=...（Range/HEAD/206/416，max-age=3600）
  → 源浏览器可播 → 直接流原视频（max-age=300）
  → 源不可播且代理 pending/failed → /stream 返回 409 JSON + no-store，
     前端 VideoStage 不挂载 <video>，显示缩略图/状态/失败原因/重新生成代理
  → 工作台 1.5s 轮询代理状态；pending → ready 时更新 stream_version，
     <video key> 自动重挂载并静音起播（提供「开启声音」），无需刷新页面
  → 暂停时按当前帧 GET /frames/{n}/annotations + /video-tracks/{t}/frames/{n}/mask
  → 播放中 rAF 读取 video.currentTime → timeToFrame，按帧块 GET /overlay?start_frame&end_frame
     （约 1s/块，预取后 2 块）→ 逐帧绘制框与 mask（离屏 mask canvas LRU）

Agent 对话（与图片同一套 AgentPanel / 工具协议 / 待确认卡片 / SSE / 幂等）
  → 用户说「探测 person 并给我视频标注计划」
  → probe_prompt：抽取最多 8 个规范分析帧 → 复用图片 SAM3 /annotate 探测内核
     → per-frame 统计、threshold_scan、拼图（明确为抽样分析帧预览）；拒绝 tiling
  → create_task：要求同一 prompt 已有 video probe 缓存 → 返回计划卡
     （media_type=video、唯一 video_id、类别、prompt_frame/confidence/
      min_track_frames/propagation_direction/replace_auto、探测摘要/拼图）
  → 用户确认（可改参数）→ AgentLoop._resolve_create_task → services/media.py
     → video_tasks.create_video_task → 一个 video_job(kind=annotate)
  → GPU Worker VideoJobRunner claim → 准备分析帧 → Sam3VideoAdapter.annotate_video
  → 每个类别独立 reset_session → add_prompt(text) → propagate_in_video
  → 类别完成后上传 partial_result（按 task/video/class 替换旧自动轨道，保留人工/已确认）
  → 全部完成 result：聚合为 video_track + video_track_frame（bbox 原图像素、
     压缩 RLE mask），推进任务；get_task_status / list_tasks 返回统一摘要形状
  → 任务结果卡（TaskResultCard 视频分支）+ 工作台右栏 TaskProgress 显示视频/轨道/帧统计

轨道复核与清理（单工作台统一播放与帧编辑）
  → 前端左侧轨道面板：定位、改类别、确认/取消确认、软删除/恢复、交互框/点新增；
     暂停在当前帧拉框或点正/负点 → POST /videos/{vid}/tracks/prompt
     → 独立 video_job(kind=add_track) → worker 双向传播 → source=manual 轨道
  → 工作台中间切换「播放 / 编辑本帧」（旧 /p/:projectId/review 视频项目重定向回工作台）：
     进入编辑：暂停视频 → GET /videos/{vid}/frames/{fi}/editor（分析帧坐标 + RLE mask + 指纹）
       中间复用 EditorToolbar + AnnotationCanvas，左栏本帧标注复用 AnnotationList
       用户改框/改多边形/删单帧/新增单帧 → PUT /frames/{fi}/editor（整帧 diff，
         auto→edited、meta_json.frame_edits 审计、新标注 → 单帧 manual 轨道）
       切帧/退出/离开先处理 dirty 保存或取消；保存后刷新轨道/时间轴/叠层
       确认/改类仍走左侧轨道面板 → PATCH /video-tracks/{id}（整条轨道生效）
       → emit video_track_updated/deleted + notify_track_change → 训练/导出链路
  → 类别管理弹窗复用 ClassPanel；帧坐标统一为规范分析帧像素
  → Agent 工具（同一流程）：list_tracks（筛选/排序/分页/含删除）、verify_tracks、
     change_track_class、delete_tracks（生成 action=delete_tracks 确认卡，确认后
     AgentLoop._resolve_delete_tracks 软删除并刷新工作台）、restore_tracks；
     不允许跨项目轨道操作

导出（与图片共用 Agent 导出卡片流程，单视频固定不划分）
  → Agent export_dataset（或导出页 VideoExportPanel）只生成确认卡/预览，不写盘
  → kind 三选一：coco-video / frame-dataset / overlay-mp4；参数含帧范围/步长/仅标注帧、
     only_verified/include_empty、video_mode、segmentation_format、frame_size/
     frame_max_side、image_format、overlay_fps/burn_score、materialize_frames、
     output_name、class_names
  → 确认后 AgentLoop._resolve_export_dataset → execute_video_export
     coco-video：YouTube-VIS 风格 JSON，固定 annotations/instances_all.json、
                 split="all"、videos/images/annotations/categories
     frame-dataset：按帧抽取图片，复用 YOLO/COCO/VOC/LabelMe 导出器
                 （SplitOptions(mode="none")，全部输出）
     overlay-mp4：OpenCV 绘制 mask 轮廓/框/类别/轨道号 → ffmpeg H.264 yuv420p
  → 一视频一项目不做 train/val/test 划分；dataset_stats.json 与导出历史带
     media_type/export_kind
```

**播放与代理故障处理**：`video_media.browser_playable` 依据编码/容器判断浏览器能否
直接解码（HEVC 等判定为不可播）；`video_media.schedule_proxy` 维护进程内在途表并
立即写 `proxy_state=pending`，`generate_proxy`（libx264 yuv420p faststart，偶数尺寸）
完成后写 ready/failed 与 `updated_at`；`resume_pending_proxies` 在 API 启动时把崩溃/
重启遗留的 pending 重新排入队列；失败时前端显示 `proxy_error` 并可调用
`POST /api/videos/{id}/proxy` 重建；`stream_version` 由代理来源/状态/更新时间组成，
URL 带版本查询参数避免浏览器复用旧的不可播或旧代理缓存。`proxy_recommended` 在不可播、
时长 ≥300s 或体积 ≥256MB 时为真（`proxy_recommend_reason` 说明原因），`proxy_mode=auto`
的导入/启动回填据此为长视频排队生成代理；源视频即使可播，只要建议代理且代理未就绪，
`VideoStage` 也提供「生成加速代理/重新生成加速代理」入口，代理就绪从源切到代理时保持
原播放意图。源/目标代理切换、暂停同步、定位和自然播放结束都通过 `pendingSeekRef`/
`playingRef`/`applyVideoSeek` 区分程序化 seek 与浏览器 `seeked`/`ended` 事件，避免
末端自锁和旧事件把画面拉回最后一帧；`VideoTimeline` 以 `analysis_frame_count/analysis_fps`
计算真实覆盖终点并显示截断警告。

**长视频 SAM3 帧加载（外部 `sam3-main` 补丁）**：外部仓库不在本仓库内，部署到 worker
容器 `/opt/sam3-main` 时必须同步以下修改（或重建镜像）：
`sam3/model/io_utils.py::AsyncImageFrameLoader` 改为按需 LRU（CPU fp16 缓存，
`SAM3_IMAGE_FRAME_CACHE_SIZE` 默认 8，构造只读首帧尺寸，不启动预载线程；
`load_video_frames_from_image_folder` 按文件名末尾数字排序）；`sam3/model/sam3_tracking_predictor.py`
在缓存未命中/取特征时把图像与 `pred_masks` 转到 `self.device` 而非硬编码 CUDA；
`sam3/model/sam3_video_inference.py` 在 `init_state`/`reset_state` 保留并恢复
`feature_cache.offload_state_to_cpu`；`sam3/model/sam3_video_base.py` 把 offload 状态传给
tracker `init_state`；`sam3/model/sam3_tracker_base.py` 用 `.to(device)` 加载 memory 特征。
适配器默认开启异步帧加载与视频/状态 CPU offload，使 GPU 显存只随缓存帧数增长而不随
视频总帧数增长。

**坐标与帧网格**：所有任务/交互共用视频行上的规范分析网格
（`analysis_fps/analysis_width/analysis_height/analysis_frame_count/start_sec`）；
分析帧索引到原视频时间/帧号由 `video_media.frame_timestamp` 与
`orig_frame_index` 映射。bbox/polygon 存原视频像素坐标，mask 以分析分辨率 RLE
zlib 存储，导出或前端按目标分辨率缩放。逐帧编辑器对外统一使用规范分析帧像素：
`video_store.frame_editor_payload` 把源像素 bbox/polygon 缩放到分析帧，
`replace_frame_annotations` 再把提交几何换算回源像素落库；多边形 ≥3 点由
`utils.polygons.polygon_to_mask` 生成分析分辨率 mask 并经 `utils/rle.encode`
存入 `mask_rle_z`，仅改框时清空 polygon/mask 避免与新框不一致。帧级保存的
乐观锁指纹包含 `video_id/frame_index` 与当前帧观测内容，冲突返回 409。

**播放帧时序映射**：`analysis_fps` 来自源视频 avg_frame_rate，可能与实际播放文件
（尤其 ffmpeg 重编码 CFR 代理）的帧率/时间戳不同（例如分析 29.977198fps、代理
30000/1001≈29.97003fps）；直接用 `frame_index / analysis_fps` seek 会让时间落在上一
播放帧区间，导致暂停/逐帧/时间轴定位时画面比标注慢一帧。`video_media.playback_frame_timing`
从当前播放文件（代理优先，否则可播源）计算每个分析帧对应的播放帧：`start_times[i]`
为该播放帧起始 PTS（前端对 `mediaTime` 二分得到分析帧号），`seek_times[i]` 为该帧中心
时间（seek 落在目标帧内部）；CFR 代理按帧率推算，VFR/不规则源读取真实帧 PTS，结果按
文件 stat 缓存。`GET /api/videos/{id}/timing` 返回这两组数组，`VideoStage` 在播放源或
`stream_version` 变化时拉取并用于 seek、`requestVideoFrameCallback` 帧号映射、暂停校准
与侧栏帧号回报。

**视频模型微调同步（2026-12-21）**：

```text
轨道确认/改类/删除/恢复/人工新增 → video_tasks.notify_track_change
  → model_training.maybe_enqueue_on_labels
  → 项目已确认轨道帧 ≥ training.min_images 且开关/冷却/配额/指纹通过
  → training_run(config_json.media_type=video) → model_training_runner
  → training_data.select_project_dataset → video_training_data.select_video_dataset
  → build_video_dataset：ensure_analysis_frames → 硬链接/复制帧 → 多类 COCO train/val + gate
  → exp_sam3_llvip_finetune train → safetensors delta（source/metrics.media_type=video）
  → 按类 gate（val 校准、gate AP50/F1）→ auto_route 开启时按通过类绑定
视频任务
  → create_video_task / create_prompt_operation → _resolve_task_model（显式 model_id >
     全部类别同绑 delta > 基座；命中绑定且未显式给阈值时用绑定阈值）
  → task.model_id + spec/payload model_id
  → VideoJobRunner._switch_model → Sam3VideoAdapter.switch_model（单 GPU detector delta）
     失败/多 GPU → 恢复基座并记录 model_fallback
  → 视频工作台 ModelStateCard/TrainingProgress + Agent 模型工具与确认卡片（帧口径）
```

- 训练数据（`services/video_training_data.py`）：仅人工确认轨道（`verified/manual/edited/imported`，
  纯 `auto` 排除）的帧入训；按帧去重多轨合并，bbox 从源视频像素换算到规范分析帧坐标；
  帧上缺失的覆盖类别作负样本；多类 COCO prompt 取 `name_en`（缺失回退中文名并 warning，
  重复 prompt 拒绝）；最多 `max_video_frames`（默认 200）帧均匀抽样；以连续时间段
  `video_group_frames`（默认 8）为组整组划分 train/val/gate，gate/val 至少满足
  `min_gate_images`/`min_val_images` 帧；`manifest.json`/`dataset_manifest.json` 带
  `media_type=video`、轨道/视频/帧号/分组。`services/training_data.py::project_media_type`
  按项目媒体类型分派图片/视频选择与构建，训练状态、hint 与 Agent 工具统一用帧/张单位。
- 媒体隔离与共享：delta `source`、manifest/metrics、API provenance 带 `media_type`；
  `api/models.py::_model_options` 对媒体不一致模型禁用并说明；共享匹配只允许同媒体，
  视频项目以 `video.sha1` 与 `video:{path}` 做重叠检测，脱敏视图保留 `media_type`；
  `services/model_router.py` 影子路由暂只支持图片项目（视频项目跳过）。
- 任务解析：`services/video_tasks.py::_resolve_task_model` 按“显式 `method.model_id` >
  全部类别绑定同一 delta > 基座”解析；命中类别绑定时写入绑定阈值并标
  `threshold_source=binding`；混合绑定/异常回退基座；`task.model_id`、spec/payload
  `model_id` 落库，交互 `add_track` 按目标类绑定写 `job.spec_json.model_id`。
- Worker：`worker/adapters/sam3_video_adapter.py::switch_model` 从 registry 加载并校验
  base manifest 与 safetensors delta，映射 key（兼容 `detector.` 前缀、拒绝 `backbone.*`、
  形状不符拒绝），单 GPU 下作用于 `Sam3ImageOnVideoMultiGPU` 非 backbone 参数并保存 CPU
  基座快照，失败恢复基座；多 GPU (`world_size>1`) 不支持热切换并回退基座；
  `worker/server.py` 仅在 `model_memory.enabled` 时传 `registry_root`；
  `worker/video_pull.py::VideoJobRunner._switch_model` 在 annotate/add_track 执行前切换，
  失败回退基座并记录 `model_fallback/model_fallback_reason`。
- 前端/Agent：视频工作台渲染 `ModelStateCard` 与 `TrainingProgress`；模型操作确认卡片、
  训练提示与进度按视频显示“帧/已确认帧/已确认轨道/最多抽样帧数”；`agent/prompts/video.md`
  增加视频模型微调/选择/回滚与确认卡片说明；模型工具在视频项目可用，`get_model_state`/
  `start_training` 返回视频帧口径字段。

**SAM3 视频接口现状**：本地 `sam3-main` 的 `Sam3VideoInference` 视觉框提示路径
未接线（`visual_prompt_embed`/`per_frame_visual_prompt` 未被消费），因此交互框
模式在适配器内转为框中心正点，走 `Sam3VideoInferenceWithInstanceInteractivity`
的 tracker point 路径（`points` + `point_labels` 1/0，`rel_coordinates=True`）；
前端发送 1/-1，适配器归一化为 1/0。每个类别必须单独重置会话后再
`add_prompt(text)` 与传播。`paths.sam3_bpe` 配置路径不存在时传 `None`，由
`sam3.model_builder` 回退包内 `assets/bpe_simple_vocab_16e6.txt.gz`。

---

### 4.8 无 LLM 时的人工交互标注降级（2026-12-25）

```text
无 LLM / LLM 服务不可达
  → AgentPanel 调 GET /api/agent/health
  → available=false：在「Agent 不可用」+ API key 提示下显示
     「是否进入人工交互流程？」→「进入人工交互流程」
     available=true && reachable=false：在「模型服务暂时不可达」告警旁显示
     「改用人工交互流程」
  → 用户点击 → AgentPanel.manualFlow=true → 渲染 ManualAnnotationPanel
     （不创建 agent_session / agent_message；原 Agent 正常流程不变）

人工参数表单
  → GET /api/projects/{id} → classes / coverage / video
  → 图片：类别行（名/提示词/类别置信度/同义词/负向词）+ 任务置信度 +
     处理张数上限 + 高级 NMS + 分块放大 + 精确边缘
  → 视频：类别行 + 置信度 + 提示帧（初始值取 VideoWorkspacePage 当前安全帧并夹到网格范围）+
     最小轨道帧数 + 传播方向 + 替换自动轨道
  → 前端校验后构建现有 TaskSpec / VideoTaskSpec：
     图片 images.source=""（resolve_image_ids 走已索引项目图片，不重新 index）+ 可选 limit；
     视频 video_ids=[video.id]、method.prompt_frame/confidence/min_track_frames/
     propagation_direction/replace_auto；不要求 probe
  → POST /api/projects/{id}/tasks（Idempotency-Key 按表单指纹变化重置）
  → 现有服务层 services/tasks.py 或 services/video_tasks.py 创建普通 task / video_job
  → GPU worker 正常 pull/claim 执行 SAM3 图片或视频跟踪（与 Agent 创建的任务完全同路径）

任务进度 / 结果（无 Agent 工具）
  → ManualAnnotationPanel 每 2 秒 GET /api/tasks/{id}
  → 终态后 GET /api/tasks/{id}/summary
  → TaskResultCard mode="manual"：
       成功/部分失败：统计、导出/复核/工作台入口、失败作业重试、刷新；
       全部失败：错误/失败原因统计/失败作业样例/人工排查提示/重试，不显示正常导出引导；
       Agent 专属动作（分析失败原因、继续全量、轨道清理等）全部隐藏
  → POST /api/tasks/{id}/retry 重试失败作业；「调整参数再建一个任务」回到表单

健康恢复
  → manualFlow 期间每 4 秒继续 health 探测（不创建会话）
  → Agent 恢复 available=true && reachable!=false：
       只显示横幅「Agent 模型服务已恢复，当前人工参数不会丢失」与「切回 Agent」
  → 用户点击「切回 Agent」才设置 manualFlow=false，恢复/创建 Agent 会话；
     否则保留当前人工表单与参数
```

设计边界：不新增后端 API、不改 worker/SAM3 适配器；人工模式不做抽样探测/拼图预览，
图片以「处理张数上限」小批量试跑，视频分析网格由导入参数固定；`POST /tasks` 仍走既有
校验、幂等与任务归类，人工任务同样出现在工作台任务面板/历史中。表单样式复用
`.plan-fields`/`.plan-class-row` 并修正窄栏网格与输入宽度（`minmax(0, 1fr)`、`min-width: 0`、
`width: 100%`，同义词/负向词置于跨列 `.plan-class-extra`），不影响 Agent 计划卡片字段语义。

---

### 4.9 导出请求超时、预览 IO 与完成反馈（2026-12-25）

```text
导出页选项变化
  → 200ms 防抖 → AbortController + POST /api/projects/{id}/export/preview
  → 前端 request: GET 默认 10s/3 次；非 GET 默认无总超时；预览显式 120s
  → 后端 build_export_preview → _build_snapshot(load_masks=False)
      只读 DB 图片/标注元数据（不打开 mask 文件）→ 划分/统计/产物树
  → 成功 setPreview；abort/过期响应直接丢弃；旧预览被新请求取消，不覆盖新选项

点击「开始导出」
  → 质量检查 POST（失败不阻断，非 GET 不再被 10s 超时误杀）
  → POST /api/projects/{id}/export + Idempotency-Key（前端不设总超时）
  → 后端 execute_export → _build_snapshot(load_masks=format in ("yolo-segment","coco"))
      yolo-detect / voc / labelme 不读取 mask；COCO 读 RLE/面积；yolo-segment 保留 mask→polygon 回退
  → 写盘并返回 ExportResult → 前端 setResult + 右下角固定通知
     「导出完成：<输出目录>」（role=status，可关闭），result-box 自动滚入视野
  → 历史列表刷新失败被隔离，不把成功导出显示成错误；新导出开始时清空旧结果/通知
```

排查结论：旧实现把 `GET_TIMEOUT_MS=10000` 的定时器无条件应用在 POST 上，长耗时导出/预览
客户侧 10s 即被 abort，而服务端继续执行并写盘，导致页面报「请求超时（10s）」且完成时无提示。
修复后图片导出页与 `VideoExportPanel` 共用同一 `api/client.ts::request` 策略；长时间导出保持
「导出中…」并在真实返回后提示。后端 `_build_snapshot` 跳过 mask 读取后，GBA 项目（425 图/
274 标注）预览实测从 14.69s 降至约 0.36s；该后端优化需重启 API 生效，前端超时与完成通知
刷新页面即生效。

### 4.10 标注修订、反馈与策略账本（阶段 0，2026-12-26）

```text
图片写入口
  人工 PUT /images/{id}/annotations（整图保存）、PATCH /annotations/{id}、DELETE/restore
  worker /internal/result → persist_auto_annotations
  POST /tasks/{id}/discard → discard_task_results
  对比采用 comparison._resolve_items；导入激活 import_store.activate_import
  Agent/质量删除 → soft_delete_annotation（带 operation/actor）
  视频写入口
  自动轨道替换 replace_auto_tracks、交互新增 insert_manual_track
  PUT /videos/{id}/frames/{fi}/editor → replace_frame_annotations
  PATCH/DELETE/restore /video-tracks/{id} 与 Agent 轨道操作
        │
        ▼
同一 SQLite 事务内：
  读取 before 逻辑快照 → 执行原有标注/轨道写操作 → 读取 after 逻辑快照
  → diff_instances / diff_tracks（id 或 bbox IoU 匹配；新增/删除/串类/边界/框/区间变化）
  → annotation_revision(before/after/diff/meta, operation, actor, task/review, reason)
  → 人工来源派生 annotation_feedback（missed_detection / false_positive /
     class_confusion / boundary_adjust / box_adjust，按 kind 聚合 count+examples）
  → 复核 API resolve 单独写 feedback(source=review, confirmed/marked_fixed/ignored)

任务生命周期（创建/完成/取消/丢弃/状态轮询）
  → annotation_history.sync_strategy_trial(task_id)
  → strategy_trial（规范化策略参数、样本数量/指纹、review/修订/反馈统计）

读取（无公开 API/前端）
  → services.annotation_history.list_revisions / list_feedback / feedback_summary /
    list_strategy_trials
  → scripts/annotation_feedback_report.py（文本/JSON；--refresh-trials）
  → scripts/bench_metrics.py::feedback_metrics（修正构成/复核接受率等口径）
```

关键取舍：

- **修订与标注写入同事务**：避免出现「标注已改但历史丢失」；保存失败时两者一起回滚。
- **人工/自动来源分离**：worker 自动回写、丢弃任务结果、导入激活、质量去重默认只记修订，
  不生成人工反馈，避免把自动结果当成人纠正；人工保存/PATCH/删除恢复、逐帧编辑、
  轨道删除/改类/确认和对比采用按 diff 或显式反馈派生。
- **视频快照粒度**：帧编辑保存前后帧内观测（track_id/类别/bbox/polygon/面积/分数/来源/
  是否有 mask）；自动轨道替换与按轨操作存轨道摘要（轨道字段/起止帧/帧数/面积/分数）；
  不复制逐帧 RLE，阶段 0 只做可审计记录，不做像素级回滚。
- **导入按项目级事件**：激活批次记录 old/new import_id 与标注数、图片数与导入统计；
  旧导入标注行仍为软删，可按 `import_id` 追溯，不逐图复制大快照。
- **原因字段预留**：图片保存/PATCH、复核、视频帧编辑/轨道 PATCH/删除/恢复接受可选
  `reason_code`/`note` 并写入修订/反馈；现有前端不传也不受影响。

---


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
| 视觉方案 D（embedding 常开 + VLM 启动预加载/空闲卸载） | 兼顾成本、响应速度和能力；VLM 显存占用大但空闲可释放 | 需要独立视觉服务 |
| Mem0 + NullMemory 降级 | 跨会话记忆；不可用不影响主流程 | 额外 CPU/模型依赖 |
| 计划卡片必须人工确认 | 建任务代价高，提示词错会浪费 GPU 小时 | 多一步点击 |
| 复核优先于追求全自动 | 模型不可能全对，挑出可疑样本更有价值 | 需要人工处理队列 |
| 导入先 staging 再激活 | 失败/进行中的批次不能污染工作台/导出 | 多一次 mask 合并 |
| 候选独立表 + 独立 mask | 不覆盖导入标签，可逐实例决策 | 多两张表与一组文件 |
| 多边形导入不生成 mask | 体积小、导入快；匹配时按需 rasterize | 匹配有少量 CPU 开销 |
| `task.comparison_id` 分叉 | 避免 TaskSpec 注入与 worker 抢跑窗口 | 任务表多一列 |
| 对比复用复核队列 | 不新增对比页面；Agent 发起对比任务，差异条目直接进现有复核队列 | ReviewPage 需分支渲染 |
| 导入类别不按行号硬猜 | 源标注 ID 可能是全局编号（真实例子：`class.txt` 9 个名称，标注 ID 为 1/9/10/32）；按行号会把 boat 错标成 pontoon、把其余叫成 class_9。解析时先用实际 ID 校验名称文件，对不上就只给候选；映射建议按名称/同义词 + 本项目历史导入，并拒绝 `class_<id>` 占位名 | 用户需要为每个源 ID 确认一次；标准 YOLO 数据集仍自动匹配 |
| LLM 只依赖 OpenAI 兼容协议 | DeepSeek 与 vLLM/SGLang 共用一份 provider；本地部署只需换 base_url/model，不写第二套客户端 | 各家差异（是否校验 key、是否支持 JSON/`tool_choice`、请求体扩展字段）需要配置开关 |
| 对比决策批量化 | 10~100 条差异逐条 resolve 会重复读 mask、重复统计、重复收尾；改为单事务批量后 100 条从 3.1s 降到 41ms | 单条失败需要显式回退 pending，事务内要逐条判 rowcount |
| 整图保存单事务 | 旧实现先软删旧标注、再逐条插入（每条独立事务），中途失败会让用户丢标注；改为「软删 + 全部插入 + 状态更新」一个事务，失败整体回滚，mask 文件在提交后才重建 | 保存期间持有图片写锁，单图耗时略增（毫秒级） |
| 导出图片跟随 image_mode | COCO/LabelMe 以前只写 JSON；现在 `copy`/`symlink` 时真正落盘并用 `unique_stems` 去重（同名图片追加 `image_id`），`file_name`/`imagePath` 指向导出目录内的真实文件 | 平铺导出可能多占磁盘（copy）或依赖原图路径（symlink） |
| 完成对比删候选留记录 | 候选行 + mask 是临时推理产物；收尾时删除可释放磁盘，`comparison_item` 保留最终状态与统计供回看 | 已关闭对比不能再展开候选几何 |
| 完成对比三选一 | 未处理差异不能静默丢；默认保留原标注最安全，也允许用户一次全部采用新推理 | 多一个弹窗 |
| 顶栏只保留高频入口 | 隐藏画布、检查重复、新建对比都不再是独立按钮；检查在导出时自动做 | 功能仍保留在 Agent/导出流程里 |
| 编辑统一到复核页 | 工作台只做图库/只读预览/Agent；所有手动与 SAM 标注在复核页完成，保存即收尾复核项 | 工作台不再是编辑入口，需通过「编辑当前图」/「编辑此图」进入 |
| 任意图片可直接编辑 | `?image=<id>` 不要求存在 pending 复核项，直接编辑模式不创建 review_item；保存后停留当前图，点「完成编辑」/「← 工作台」时先保存再离开（失败留在原图） | 退出动作多一次保存往返 |
| 复核页三栏 + 常驻工具栏 | 左队列、中画布、右属性；工具/类别/保存不随「复核/标注」分页切换，画布占用视口剩余空间 | 左栏在 <1600px 默认折叠；右侧内容需要独立滚动 |
| 画布用 Stage 级拖拽状态机 | 形状不再使用 Konva `draggable`，避免节点位置与 React 坐标互相覆盖；多边形同步 bbox | 形状组件只上报 pointerdown，交互逻辑集中在 AnnotationCanvas |
| 不换第三方标注前端 | CVAT/Label Studio/Annotorious 无法直接覆盖 SAM mask、导入对比和复核收尾；Konva 已提供稳定的画布能力 | 需要自己维护拖拽/缩放状态机（已集中到共享画布） |
| 全站浅色主题 | 参考 AnyLabeling/Label Studio 的白底标注工作区；浅灰画布、白色面板，长时间标注更易读 | 需要调整画布草稿色、类别调色板和 mask/标签对比度 |
| 复核页不展示原始信号 | `review_score/gray/tiny/zero_suspicious` 等是内部判定参数，用户只需要人类可读的复核原因 | 排障时需查看 API 或日志；VLM 证据压成一句摘要 |
| 启动脚本校验端口归属 | 仅凭 curl 会把其它工作区的旧 Vite 当成自己的；按监听 PID 的 cwd/命令行判断，只清理同仓库 Vite | 未知进程不会被自动停止，需要用户处理端口 |
| 任务完成改为一次性提醒 | 进度区只保留 pending/running；终态从进度条移除，改为可关闭提醒，避免一排 100% 进度条长期占位 | 用户需在提醒里进入结果；历史任务不再自动展开 |
| 重 JSON 按需 gzip | 标注和对比详情里有大量未压缩 RLE 整数数组，gzip 压缩率高；只压 `application/json` 的这两个接口，不碰图片 FileResponse | 客户端需带 `Accept-Encoding: gzip`；不支持时返回原文 |
| 对比详情裁剪 mask | 项目/候选 mask 文件里可能残留大量未参与当前差异的历史 mask；详情只保留 item 引用的下标并重映射，决策仍读完整文件 | 裁剪只适用于只读详情，不能用于决策写入 |
| 对比页先出图后出标注 | 详情请求较大时，等详情返回才显示画布会让用户以为卡死；先用当前图片尺寸渲染底图并允许缩放，详情返回后补标注 | 加载中会出现一张无标注图片，需要明确的加载提示 |
| 复核页同时显示 mask 与轮廓 | 普通项复用 annotations+masks；对比项由 comparison detail 附带 baseline/candidate mask | mask 数据较大，只加载当前图并按 mask_index 缓存 |
| 对比画布上下分栏 | 模型标注与导入标注并排叠加时互相遮挡，难以判断差异；改成上下两图、同一视角，并统一使用类别颜色 | 上下两栏各占一半高度，小图可用空间略小；隐藏某侧时该栏保留底图 |
| mask 只渲染外接框 | 原实现为每条 mask 分配整图 ImageData（1920×1080≈8MB）；22 个目标切图时写 9100 万像素、阻塞主线程约 450ms。改成只分配 mask 外接框大小的 canvas，再按原图坐标贴回 | `maskToCanvas` 需要先扫描一次外接框；空 mask 返回 1×1 占位 |
| 切图先换底图 + 预取显示图 | 图库/复核队列项已给出尺寸/缩略图，`loadImage(id, imageRow)` 立刻切换底图并用缩略图垫底，不等待 annotations；画布/对比页/预取统一用 `/display` WebP（约 100KB，原图 2~10MB）；悬停 400ms 才预取，全局最多 2 并发，离开取消；相邻图按 idle 预取各一张；慢网络/省流量模式跳过 | 首次访问某张图需服务端生成 WebP（约 0.15~0.3s，之后复用）；原图尺寸变化不影响标注坐标（按 DB 宽高缩放） |
| Agent 回答用 Markdown | 长段数字/档位/类别结果需要标题、列表、表格和段落间距才能扫读；前端用 react-markdown + remark-gfm，禁止原始 HTML | 增加两个前端依赖，气泡样式要单独维护 |
| 确认卡片始终有「其他」 | 固定选项来自 probe 档位，但用户常要改提示词、换类别或只跑部分图；自由输入不执行原动作，作为反馈回灌模型重新规划 | 需要前后端同时支持 answer 反馈字段 |
| 模型按需加载 + VLM 后台预加载 | 纯文本问答不需要 SAM3；去掉 API 启动、面板挂载、输入框聚焦的预热，SAM3 第一次 probe 时由 worker 懒加载。VLM 由视觉服务启动后后台预加载（本地 SSD 权重优先），避免首次视觉工具/FUSE 冷读卡数分钟；空闲自动卸载，下次请求从本地盘重载 | 视觉服务启动占显存（空闲 600s 后卸载）；需要 API 侧提前加载 SAM3 时可手动 `POST /api/agent/warmup` 或设 `agent.warmup_on_startup: true` |
| 滚动摘要 + 最近原文 + Mem0 | 长会话的旧工具 JSON 会挤爆本地 4B 上下文；后台按阈值压缩旧消息，最近消息保留原文，Mem0 存长期事实 | 摘要调用会占一次 LLM；跨轮旧历史由摘要覆盖 |
| 上下文窗口保护按需触发 | 每次调用模型前只估算 system+tools+messages token，超过 `window×compact_ratio−output_reserve` 才压缩：旧工具结果占位→超长工具结果截断→按 user 边界丢旧轮次，保留 system/当前任务/tool 对；未触发时零拷贝不裁剪 | 估算基于字符启发式略保守；窗口不足时当前轮较早的工具结果也会被占位，需要时模型要重新调用工具 |
| 按范围选图直接下推到任务服务 | 「后一半/最后 N 张/区间重标」不需要 Agent 枚举图片：`ImageSelection.offset/tail` + `limit` 由 `repository.list_project_image_ids` 在 SQL 中按 id 升序切片（tail 从末尾偏移），`create_task` 预览与建任务共用 `resolve_image_ids`；提示词与工具说明禁止用 `list_annotations` 翻页凑 image_ids；AgentLoop 对同条件翻页查询最多执行 3 次，超出以 `tool_loop` 干净停止 | 按 id 顺序而非文件名排序；同一查询 3 次限制只针对分页类只读工具，其他工具仍由单轮预算/轮次上限兜底 |
| 数据边界：外部手动、内部 Agent | 跨系统边界的数据交互（导入图片/标签/数据集、导出、读写项目根外目录、引入外部模型文件）必须由用户在界面显式操作并确认。Agent 工具的项目级路径守卫只允许访问项目 `root_dir` 与已登记额外来源目录；`folder_stats`/`list_images_sample`/`read_annotation_file`/`image_path`/`probe_prompt`/`create_task` 的目录参数都在项目范围内校验，缺失 source 时回落到项目根目录；`export_dataset` 生成只预览、不写盘的导出确认卡片，用户点击卡片确认后才由 `AgentLoop._resolve_export_dataset` 执行导出（卡片确认视为人工确认）。项目内已有数据仍由 Agent 工具查询/操作，内部有副作用动作保留确认卡片 | 项目外样本必须先由用户通过「导入数据」按钮入库；导出必须经用户在确认卡片/导出页点击确认；单测中不存在的合成项目跳过项目级守卫，仍受全局 allowed_roots 约束 |
| 拼图复用画布视口语义 | 拼图很宽，固定「适应/原始大小」看不清框；复用 viewport 纯函数，Ctrl+滚轮缩放、滚轮平移、拖动 | SheetViewer 从 `<img>` 改为 transform 视口 |
| 固定回归集 + 双模式 | 同一 2000 张清单上：第一次纯 SAM3 基线，之后每次走 Agent 计划确认；指标可跨改动比较（换清单时 manifest 指纹不一致，自动跳过回归判定） | Agent 非确定性；候选与基线差异是综合影响 |
| 子目录任务的 rel_path 相对项目根 | `index_folder(rel_root=项目根)`，避免 Agent 预览/子目录任务把同一文件再插一行 | 多一个参数，但修复了重复图片行 |
| 目录浏览与索引分离 | 浏览只 readdir + 后缀计数，不读图片头；索引才读尺寸/EXIF | 浏览显示的是“目录内图片数”，不是完整元信息 |
| 索引并发自适应 | `indexing.workers=0` 时按 CPU 自动放大并封顶 64；NTFS/FUSE 单文件延迟高，必须靠并发掩盖 | 本地机械盘可手动调回 16 |
| 缩略图预热续跑 + 批量写库 | 每批只计新生成的缩略图（`storage.thumbnail_warmup_limit` 默认 2000，`<=0` 不限）；游标按项目持久化，重复打开继续往后补；索引/切图/看标注等前台请求时暂停让路，但 `/internal/*`、`GET /thumbnail`、`GET /display` 不计入 activity（滚动图库时预热仍可推进）；每 50 张合并一次 DB 更新；派生文件按路径锁串行并原子替换 | 预热完成前首次滚动仍可能按需生成；每个项目单线程后台预热，FUSE 仍有顺序读开销 |
| 选中目录 = 当前目录 + 索引上限 | 避免“看着子目录、实际扫根目录”；后端 20 万张封顶 | 超大目录需先拆分子目录或调大 `indexing.max_images` |
| 已有项目追加图片 = 多来源索引 | 不复制原图：root 内目录按项目根生成 rel_path（子目录扫描也不会重复），root 外目录登记为 `settings.sources` 并用稳定别名做 rel_path 前缀；按 abs_path 去重 | 项目存在 root 之外的图片；别名的来源目录被移动后需重新添加 |
| 确认卡片原子认领 + 幂等键 | 先读 pending、干活、最后清状态，在并发/超时重试时会执行两次（最贵的是建任务）；改为 IMMEDIATE 事务原子取走 pending，并用 `idempotency_key` 重放第一次响应；`/tasks`、`/export` 也接受 `Idempotency-Key` | 会话在确认执行期间提前变为 active；进程中途崩溃时该卡片不能再重试，需要重新规划 |
| 同一会话单轮互斥 | 一轮 Agent 可能跑几十秒，重复点发送/确认会让两个循环交错写消息历史；进程内非阻塞锁在第二个请求时直接回 409 | 多进程部署时进程内锁不够，需要换成数据库租约 |
| job 尝试次数上限 | 租约过期无条件回收会让毒任务无限重派；达到 `job_max_attempts` 后标 failed 并收尾任务，手动重试清零 attempts | 正常的超长任务必须按时心跳，否则可能被计为一次失败尝试 |
| 中断的 tool_call 补结果 | assistant tool_calls 与 tool 结果分两步落库；中断后补 `interrupted=true` 的 tool 消息，既让历史合法，也告诉模型“不知道成功与否” | awaiting_confirm 的 pending tool_call 是正常未闭合状态，修复时必须排除 |
| 计划协议在工具层强制 | 本地小模型会跳过 probe 直接编造统计建任务；把「先 probe、开分块先 compare_tiling」做成 `create_task` 的硬校验，比只写在提示词里可靠；缺省参数取 probe 推荐值，偏离给警告 | 不 probe 的模型无法建任务（有意取舍：宁可不建，也不建无依据任务） |
| 分块只对小目标、并做跨 tile 合并 | 大区域开分块会把一块水面拆成 2~4 条（gqyyz/water 精确率 .97→.31）；probe 用「框短边/图像短边」否决大目标，worker 用跨 tile mask 交集合并碎片（同 tile 或 mask 无交集不合并） | 合并阈值需按场景调；密集小目标可能依赖默认 0.15 |
| 复核加数量与重复信号 | 城市类误检分数常在 0.9+，灰区信号抓不到；每图检出数相对 probe 均值、同图近重复框是更直接的多检证据。只改复核分，不改检测 | 需要 probe 校准值；旧任务或没有 probe 的任务不会触发数量信号 |
| 推理阶段计时随 job 落库 | 不建新表：适配器把 load/encode/text/grounding/postprocess 写进 `timings`，worker 补充 decode/serialize 后经 `/internal/result` 存入 `job.result_json`；任务级由只读 `GET /api/tasks/{id}/timing` 聚合 | 每图 `result_json` 多十几个数；旧 job 没有阶段键，聚合按 0/None 处理 |
| benchmark 记录 s/图但不参与门禁 | 引擎耗时取 `timings.total` 均值，墙钟取 `task.started_at/finished_at`；共享 GPU 上墙钟波动大，只用于报告，不改变 improved/regression 判定 | 旧 run 没有计时，表中显示 `—` |
| 文本路径只编码、不提前 grounding | `Sam3Processor.set_text_prompt` 内部会跑一次 `_forward_grounding`，适配器随后再跑一次拿 presence，第一次结果被覆盖；改为 `_encode_text`（只跑 `forward_text`）+ `_grounding`，每次标注只 grounding 一次。自实现失败时先设阈值、再直接调库的 `_forward_grounding`（文本特征已编码好，不重复编码），回退再失败则向上抛（OOM 不能被吞成「成功但 0 检出」） | 依赖上游 `backbone.forward_text` 与 `_forward_grounding` 接口；回退路径只重跑 grounding（仅异常时） |
| 多类别计划走独立 `classes` 数组 | `create_task` 支持单类 `prompt/class_name` 与多类 `classes` 二选一；每个类别都必须有 probe，开分块时每类都要有 `compare_tiling`；`ClassSpec` 可选 `confidence`/`nms_*`，`None` 继承 `MethodSpec`，worker 按类解析并传给 `annotate_image`（含同义词兜底）；未显式给 confidence 时用该类 probe 建议，`method.confidence` 写各类最小值仅作兼容；复核校准逐类写入 `classes[].review`，复核分按类计算后取最大值合并、计数求和，spec 仍是一个 job 多类、每条 detection 带 `class_name` | 逐类阈值让不同分数分布的类别各用各的松紧；旧任务无逐类字段时自动回退；tiling/precision 仍为任务级，对比任务不在本次范围 |
| 多类别 tiling 按 tile 复用编码 | `annotate_image` 的 tiling 分支把 `cache_key` 扩成 `#tile{x0}_{y0}_{x1}_{y1}` 传给 `adapter.annotate`；同一张图的多类任务首类编码每个 tile，后续类别命中 LRU | 默认 `feature_cache_size: 12` 覆盖 2×2/3×3；4×4+ 会 LRU 抖动 |
| 项目内跨任务特征复用（image-major 调度） | `claim_job` 按 `image_id, job.id` 排序，使同一张图在不同任务里的 job 相邻；所有 job 统一带 `image_path#job` 缓存键并走独立的 job 特征池，换图时清空。只对同时在队列中的任务复用，不持久化特征；交互式缓存与 job 池分开，互不淘汰 | 多个任务进度交错，单任务墙钟可能变长；`job_feature_cache_size` 可设 0 关闭；前一个任务跑完再建的后一个任务不复用 |
| 文本 embedding 按 prompt 缓存 | `forward_text` 只依赖文本和 device；适配器用 `_text_cache` 按精确 prompt 缓存 `language_*` 输出，命中时 clone 后写回，避免 grounding 原地修改污染缓存；`text_calls/text_hits` 随 job 落库并聚合为 `text_cache_hit_rate` | 缓存随模型卸载清空；同一项目反复使用固定类别提示词收益最大 |
| 去掉 job 间固定等待与被遮挡的墙钟 | 删除 `worker.pull_poll_interval`：完成后立即认领下一个 job，只有空队列才等 `pull_idle_interval`；同图第二个 job 复用解码结果并跳过 `decode_s`；`GET /api/tasks/{id}/timing` 增加 `text_cache_hit_rate` 与 `overhead_per_image_s`（wall − engine − decode） | 非推理开销仍含 HTTP/落库/排队；多任务交错时单任务 overhead 含等待时间 |
| 结果异步上传 + 有界队列 | worker 完成后只入队，由独立上报线程 POST `/internal/result`；网络/5xx 退避重试，4xx 视为终态不重试；队列满时主循环背压；停止时等待队列排空（超时后放弃，租约回收） | 单张结果落库与下一张推理重叠；需要跟踪上传中的 job 心跳与 `upload_failed` 观测 |
| 结果落库合并 | `/internal/result` 同一图写锁内完成 mask 单次读改写 + 一个事务「清旧 auto + 批量插入 + 图状态」；类别一次 SELECT 只建缺失；`complete_job_and_advance` 单事务推进 job/task；`task_progress` 事件最小间隔节流 | 同图并发写入串行化；结果顺序变化安全（按类清理 + 同图锁）；复核项更新暂时仍是独立小事务 |
| claim-ahead + 预解码 + 后台序列化 | worker 维持当前 + 1 个 lookahead job；lookahead 图在当前图推理时后台解码（LRU 2）；`serialize_detections` 放独立线程、与下一 job 推理重叠；序列化失败保留 raw detections 重试，不丢 mask | `worker.claim_ahead` 为 true 时 worker 崩溃/停止最多多占 1 个 job（停止走 `/internal/release`，崩溃靠租约回收）；多 worker 时需可关闭该开关；流水线深度固定为 1 |
| 幂等占坑可回收 | `begin()` 用 `BEGIN IMMEDIATE` 完成「TTL 清理 → 回读 running → 超过 `agent.confirm_stale_seconds` 删除并重占」；删除条件带 `updated_at`，避免误删并发重建的活记录 | 只回收 running，`done` 仍原样重放；stale=0 可关闭回收 |
| 元数据与稀疏 mask 分开加载 | `/annotations?masks=0` 先画出框/轮廓；`/images/{id}/masks` 只返回被当前未删除标注引用的 mask 并保留磁盘绝对下标（不重映射、不改文件），保存仍由后端统一压缩重映射；前端稀疏数组按原下标取 | 多一次请求；mask 加载期间只有轮廓没有填充；孤儿 mask 被过滤但文件仍留到保存/清理时压缩 |
| mask 解码放 Web Worker + 共享 LRU | RLE 扫描和 ImageData 写入移出 React 主线程（OffscreenCanvas→ImageBitmap，降级 RGBA buffer/同步兜底）；按图片版本/下标/颜色/透明度缓存，上限约 64MB；普通画布/分栏/对比共用 | 需要 Worker 模块与 OffscreenCanvas 特性检测；缓存 key 必须含数据版本避免换图下标撞车 |
| Agent SSE 流式输出 | OpenAI 兼容 provider 流式累积正文与分片 tool_calls；loop 发事件，API 用 SSE 推送；`/confirm/stream` 复用 pending 幂等与 409 互斥；旧 JSON 端点保留；前端草稿用 rAF 字符预算平滑逐字显示并保留到落库消息原子替换 | 每个并发流占一个后台线程；客户端断开不杀执行线程（结果仍落库，需 /cancel 主动停）；半截内容不落库 |
| 画布显示图 WebP + 内存 LRU | `/images/{id}/display` 生成 2048px 级 WebP（默认 q82/method2，约 100KB vs 原图 2.3MB），缓存 `data/display/<id>.webp`，按源文件 mtime 失效；缩略图/显示图端点用内存 LRU + ETag/304 + 浏览器一周缓存；画布/对比/预取全部替换原图 | 首次生成有 0.15~0.3s 编码开销；磁盘多一份约 100KB/图派生文件；显示图超过 `display_max_side`（2560）会等比缩小 |
| SQLite 只读连接线程复用 | `db.connect(readonly=True)` 按线程+库路径复用连接；FUSE 上每次新连接+PRAGMA 约 8.5ms，复用后 SELECT 约 0.1ms；写连接仍短连接+显式事务 | 线程池每线程保留一个只读连接；库路径变化时自动关闭重建；写操作仍靠 WAL 可见性 |
| 列表/复核 JSON gzip + 直接编码 | `gzip_json_response` 直接 `json.dumps`（失败才回退 `jsonable_encoder`），省约 5ms/次；500 张图片列表 243KB→16KB；`list_images`/`list_review` 走 `gzip_json_response`，其余大 JSON 由 `SelectiveGZipMiddleware` 压缩（只压 JSON，图片/文件/事件流直通） | 压缩消耗少量 CPU；客户端需支持 gzip（浏览器/fetch 自带） |
| VLM 本地 SSD 权重 + 启动预加载 | `resolve_local_model_dir` 优先本地完整副本，否则回退配置路径；embedding 常开、VLM 启动后台线程预加载（`warmup_on_startup`），空闲卸载后按需从本地盘重载；抽查 verify 使用配置超时 300s | 本地副本需部署时同步（本机已放 `/home/ddc/models/`），未复制时自动回退 FUSE；预加载占一张空闲卡约 10GB 显存 |
| 会话预算与工具 deadline 分层 | 会话层累计 token/工具数/墙钟，超限停止并补齐未执行 tool_call；预算/失败/中断产生的收尾回复作为 assistant 消息落库（正常最终回复不重复写），保证前端刷新会话仍能看到反馈；工具层每次调用设置 `ToolContext.deadline`，probe/export/VLM 在图片/条目之间检查；单次 HTTP 另有 connect/read 超时 | 不杀线程（Python 线程无法安全终止）；单次 VLM/HTTP 由 client timeout 兜底；补历史保证下一次模型请求合法 |
| 记忆写入与删除都带边界 | 失败回合（`out.error` 非空/失败前缀）不写 Mem0；删除前 `get_all(user_id)` 校验 id 归属；`reset` 逐条删指定 user，不用 Mem0 全局 reset | `get_all` 有 1000 条上限；更老记忆会拒绝删除，可先提高上限或分页 |
| 类别改名以 synonyms 兼容在跑任务 | `update_class` 改 `class_label.name`，把旧名追加进 `synonyms_json`，并同步 pending/running 任务的 `spec_json`；worker 旧 `class_name` 经 `find_or_create_class` 的同义词匹配回到同一行 | 已完成任务保留原 spec/历史；导出名覆盖只在 `ExportIn.class_names`，不回写项目 |
| Agent 导出复用导出页链路 | `export_dataset` 只构建 `ExportIn`/`ExportSpec` 并调用共享预览，返回待确认卡片；确认后 `AgentLoop._resolve_export_dataset` 调共享 `execute_export`，参数与导出页一致；`list_exports` 复用历史读取 | 卡片只开放 `none`/`ratios` 等导出页范围；预览不创建目录；旧导出缺少项目元数据时项目过滤不命中，全局列表仍可见 |
| 视频项目独立 `media_type` + 一视频一项目 | 图片与视频的导入、任务队列、工作台、导出语义差异大；独立的 `video*` 表/API/导出分支让图片链路零回归，任务 `task.media_type` 区分；一视频一项目使视频卡片/工作台/唯一视频校验、单视频导出不划分与 Agent 上下文都无歧义 | 不支持图片+视频混在一个项目，也不支持一个项目多个视频；每个视频需独立项目与类别配置 |
| 规范分析帧网格 | 同一视频的自动跟踪、交互新增、导出引用同一帧索引/坐标系；导入时固定 fps/分辨率/时间范围/最大帧数，避免各任务坐标不一致 | 导入后再改网格需重建分析缓存/重新标注；长视频靠 `max_frames` 截断 |
| 每类别独立会话 reset+propagate | SAM3 视频切换文本提示必须重置会话；逐类隔离避免轨迹串类别，也允许类别级部分结果先落库 | 多类别重复编码/传播，耗时随类别数增加 |
| 视频框提示转中心正点 | 本地 SAM3 视频 `Sam3VideoInference` 的 box/visual prompt 路径未接线，实测返回空轨道；`Sam3VideoInferenceWithInstanceInteractivity` 的 tracker point 双向传播可用 | 框只决定目标中心，不能表达框的精确范围；需要框提示精度时等上游修复 |
| 代理异步生成 + 状态机 + 帧缓存可重建 | 源视频不复制；浏览器播放优先 H.264 代理（libx264 yuv420p faststart，偶数尺寸），不可播源在代理未就绪时返回 409 no-store 而不是坏字节；代理状态变化通过 `stream_version` 触发前端自动重挂载与静音起播；代理/缓存都是派生数据可清理重建，pending 支持重启恢复与手动重建 | 首次播放/首次任务有 ffmpeg 生成开销；自动播放受浏览器策略限制时静音起播并提供「开启声音」；源不可播且代理失败需用户重试 |
| 单视频导出不划分 | 一视频一项目不存在多视频泄漏；固定 `split=all`（COCO `instances_all.json`，帧数据集 `SplitOptions(mode="none")`），移除导出表单/预览/schema 的 split 字段，减少无意义配置 | 不能在一个视频项目内直接生成 train/val/test；需要划分时在后续训练管线按帧/外部工具处理 |
| 交互新增独立 `add_track` 作业 | 交互补漏不需要建任务/走任务状态机，复用同一视频队列/租约/取消；结果为 manual 轨道且不覆盖同视频其它轨道 | 操作需轮询/C 状态；每条新轨道一次模型会话，耗时秒级 |
| 轨道级复核 + 软删除 | 第一阶段不做逐帧手绘/轨道拆分合并，复核以整条轨道为单位；改类别/确认/删除/恢复足够清理自动结果 | 局部错误只能删整轨后交互补轨；无轨道精修 |
| 视频导出保留视频语义 | COCO-Video JSON 以 videos/images/annotations + RLE/polygon 表达轨道，帧数据集只在需要训练图片时抽帧复用既有导出器，overlay 只作人工检查；Agent 导出卡与导出页共用 `VideoExportIn`/预览/执行，确认前不写盘 | 视频导出与图片导出参数/预览分支不同，测试需分别覆盖 |
| 视频复用图片 Agent 协议而非另起一套 | 视频与图片共用 `AgentPanel`/SSE/确认卡片/幂等/待确认恢复/导出确认流程；后端用 `services/media.py` 按媒体分派任务/导出，`probe_prompt` 复用图片 SAM3 探测内核与拼图，前端按 `media_type` 分派 VideoPlanCard/ExportCard/DeleteCard/TaskResultCard；仅视频特有的轨道复核工具、提示词与视频导出形态单独扩展 | 需要维护媒体感知的卡片分支与工具描述；抽样帧探测只代表预览，真正跨帧跟踪由视频任务执行 |
| 无 LLM 降级走现有任务 API 而非嵌入 Agent | `ManualAnnotationPanel` 直接构建 `TaskSpec`/`VideoTaskSpec` 调用现有 `POST /projects/{id}/tasks`，不创建 Agent 会话、不依赖工具/LLM/VLM；任务进度/结果复用抽出的 `TaskResultCard mode="manual"`，健康恢复只提示不自动切走 | 人工模式无 probe/拼图推荐，默认阈值较保守；后续若要人工探测预览需另加无 Agent 的探测入口 |
| 客户端超时按方法区分 | 仅幂等 GET 默认 10s 超时 + 重试；非 GET 默认不设总超时，避免长耗时导出/预览/导入被客户端误杀；需要限制的只读预览用 120s 超时 + AbortController 取消旧请求 | 真正卡死的写请求不会自动超时，需用户取消/刷新；导出依赖服务端同步返回结果，不支持断线后自动恢复提示 |
| 修订/反馈嵌入写事务而非旁路事件 | 每个写入口在事务内抓取前后逻辑快照并写 `annotation_revision`/`annotation_feedback`，保证审计与标注一致；自动来源不派生人工反馈，人工来源按 diff 或显式 reason 派生 | 每个写操作多一次快照读取与 JSON 序列化；大图上标注多时快照体积增加 |
| 阶段 0 只记录不改行为 | 不实现规则注入、自动回滚、ChangeSet 或公开读取 API；只建立可信数据底座和内部报告脚本，避免在数据口径未稳定前引入自动修改风险 | 需要后续阶段把记录转成 Playbook/ChangeSet；视频像素级回滚暂不可用 |
| 策略账本从任务派生而非另立实验系统 | `strategy_trial` 由 `task`/`job`/`video_job`/review/revision/feedback 同步，复用现有任务和固定回归评测；阶段 1 试点只需扩展 `trial_kind` 与参数 | 账本依赖任务收尾/丢弃/状态轮询触发同步，离线报告可用 `--refresh-trials` 补齐 |

---

## 6. 数据模型

| 表 | 关键字段 | 说明 |
|---|---|---|
| `project` | id, name, root_dir, settings_json, media_type | 一个根目录；`media_type=image / video`（默认 image，v5） |
| `class_label` | id, project_id, name, name_en, color | 类别 |
| `image` | id, project_id, rel_path, abs_path, width/height, sha1, thumb_path, split, status | 图片索引 |
| `annotation` | id, image_id, class_id, bbox, polygon_json, mask_index, score, clip_score, source, import_id, external_id, external_class, version, deleted_at | 一条标注 |
| `task` | id, project_id, spec_json, state, total/done/failed, stats_json, comparison_id, media_type, model_id | 一次批量任务；视频任务 `media_type=video`，spec 为 `VideoTaskSpec`，`model_id` 记录解析后的视频任务模型 |
| `job` | id, task_id, image_id, state, worker_id, attempts, lease_until, result_json | 单图作业；attempts 用于尝试上限 |
| `review_item` | id, image_id, task_id, reason, score, signals_json, state | 复核项 |
| `agent_session` | id, project_id, task_id, state, mode, auto_wait_json, pending_json, spec_json, summary_text, summary_upto_id, summary_updated_at | 对话会话（v4 增加滚动摘要；v12 增加 `mode=manual|auto` 与 `auto_wait_json`，state 扩展 `auto_running/waiting_task/waiting_training/auto_resume`） |
| `agent_message` | session_id, role, content, tool_calls_json, usage | 对话消息（自动模式的 system 回执/后台完成通知也落此表，name=auto/auto_recovery） |
| `idempotency_key` | key, scope, status, response_json | 确认等副作用请求的幂等记录；重试返回第一次响应 |
| `feature_cache` | cache_key, features, pool | SAM3 特征缓存（进程内 LRU；interactive 与 job 两个池，另有按 prompt 的文本 embedding 缓存） |
| `event` | 任务/Agent 事件 | WebSocket 推送 |
| `label_import` | id, project_id, format, source_path, class_map_json, stats_json, state | 一次导入批次 |
| `label_import_image` | import_id, image_id, has_annotations | 批次覆盖图片（含负样本） |
| `comparison` | id, project_id, import_id, task_id, scope, class_ids_json, match_iou, unchanged_iou, state, stats_json | 一次对比任务 |
| `comparison_candidate` | id, comparison_id, image_id, class_id, bbox, polygon_json, mask_index, score | 新推理候选 |
| `comparison_item` | id, comparison_id, image_id, diff_type, iou, baseline_*, candidate_id, state | 逐实例差异 |
| `video` | id, project_id, rel_path, abs_path, width/height/fps/duration/frame_count/rotation/codec/container/size_bytes/mtime/sha1, analysis_fps/analysis_width/analysis_height/analysis_frame_count/start_sec/end_sec/max_frames, proxy_path/proxy_state/proxy_error, thumb_path, status, split | 视频索引与规范分析网格（v5） |
| `video_track` | id, video_id, class_id, track_key, task_id, source, prompt, model, prompt_frame, score, start_frame, end_frame, frame_count, area_avg, version, deleted_at, meta_json | 轨道级实体；source=auto/manual/edited/verified/imported |
| `video_track_frame` | track_id, frame_index, orig_frame_index, timestamp, bbox_x1/y1/x2/y2, area, score, polygon_json, mask_rle_z | 轨道在规范分析帧上的观测；mask 为 zlib 压缩 RLE |
| `video_job` | id, task_id, video_id, kind, state, worker_id, attempts, lease_until, stage, progress, progress_json, spec_json, result_json, error | 视频专用作业队列；kind=annotate/add_track，task_id 可空（交互新增） |
| `annotation_revision` | id, project_id, media_type, target_type, image_id/video_id/frame_index, operation, actor, task_id, session_id, review_id, change_set_id, reason_code, note, before_json, after_json, diff_json, meta_json, created_at | 标注/轨道修订历史（v13）：逻辑前后快照 + 差异摘要；视频自动轨道替换为摘要级 |
| `annotation_feedback` | id, project_id, media_type, target_type, image_id/video_id/frame_index, revision_id, task_id, review_id, class_id/from_class_id, kind, count, source, reason_code, note, payload_json, created_at | 人工修改与复核语义反馈（v13）；按修订+kind 聚合，`count` 为实例数 |
| `strategy_trial` | task_id, project_id, media_type, trial_kind, intent, name, model_id, threshold_source, spec_json, strategy_json, sample_json, state, total/done/failed, stats_json, revision_stats_json, feedback_stats_json, error, started_at/finished_at | 策略实验账本（v13）；任务创建/完成/取消/丢弃/状态轮询同步 |

mask 文件按图片存：`data/projects/<project_id>/masks/<image_id>.json`；
缩略图存 `data/thumbs/<image_id>.webp`，画布显示图存 `data/display/<image_id>.webp`。
删除项目只删数据库/缩略图/显示图/mask，不删原始图片。
视频项目的派生文件按视频存：`data/projects/<project_id>/videos/<video_id>/`（缩略图、代理、
分析帧缓存）；删除视频/项目时级联清理 `video_track/video_track_frame/video_job` 与派生目录，
不删源视频。

---

## 7. API 分组

| 前缀 | 分组 |
|---|---|
| `/api/projects` | 项目、类别、索引、文件夹统计 |
| `/api/images` | 列表、原图、缩略图、显示 WebP（`/display`）、拼图 |
| `/api/annotations`、`/api/images/{id}/annotations`、`/api/images/{id}/masks` | 标注读写/软删除；元数据（`masks=0`）与稀疏引用 mask |
| `/api/tasks` | 任务创建、进度、取消、重试、汇总、耗时聚合（`/timing`）、`rescore_clip`、`vlm_review` |
| `/api/review` | 复核队列 |
| `/api/projects/{id}/annotations/analyze|dedupe` | 质量分析 |
| `/api/projects/{id}/export`、`/api/exports` | 导出预览/执行（幂等）；导出历史（`/api/exports` 支持可选 `project_id`/`limit` 与项目元数据过滤） |
| `/api/videos`、`/api/video-tracks`、`/api/video-operations` | 视频列表/详情/删除、Range/HEAD 流（代理优先，不可播未就绪 409 no-store，版本化缓存）、缩略图、`POST /api/videos/{id}/proxy` 重建代理、`GET /api/videos/{id}/overlay` 区间帧叠层（bbox+RLE）、轨道读写/确认/软删恢复、帧标注、按需 mask、交互新增轨道与操作查询 |
| `/api/projects/{id}/imports` | 标签预览/导入/批次列表/删除 |
| `/api/projects/{id}/comparisons`、`/api/comparisons/*` | 对比创建、详情、逐实例决策、收尾 |
| `/api/agent` | Agent 会话、会话模式 `PUT /api/agent/sessions/{id}/mode`、确认（含自由意见）、`/messages/stream`、`/confirm/stream` SSE、等待态 `/cancel`、记忆、健康、手动模型预热 |
| `/internal/*` | worker 专用（图片 claim/heartbeat/progress/result；视频 `/internal/video/claim / release / heartbeat / progress / partial_result / result`） |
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
- 配置读取：`config.py` 按 `default.yaml → models.yaml → llm.yaml → local.yaml` 合并，
  `.env` 由 `config.py` 与 `scripts/load_env.sh` 以同一语义加载（shell 已导出的变量
  优先）；YAML 中整值为 `${VAR:-true|false}` 的占位符展开后转成布尔，避免
  `bool("false")` 为真的问题；
- 本机开发前端由 `scripts/start_all.sh` 管理；脚本按监听 PID 的 cwd/命令行
  校验 5173 归属，发现同仓库其它工作区的旧 Vite 会先停止再由当前工作区接管，
  未知进程不会被误杀；API/Worker/Vision 启动前也会校验已有 PID 的监听端口与
  cwd：若 shell 遗留的 `API_PORT`/`WORKER_PORT`/`VISION_PORT` 与正在运行的
  本地服务端口不一致，立即报错并提示 `unset`（不再进入 120 秒等待超时）；
- 生产环境 Caddy 必须服务 `frontend/dist`（不是 Vite dev server），
  开启 gzip/br 与 hashed assets 长缓存；不要通过隧道直接暴露 5173；
- 所有 HTTP 响应带 `Server-Timing: app;dur=<ms>` 与 `X-Response-Time-ms`。
  `scripts/perf_probe.py` 可对直连 API、Vite 代理和隧道地址做只读对比：
  `total - server` 大是网络/隧道，`server` 本身就大才继续查代码；
- 部署细节见本地 `docs/ops/`（不纳入版本管理）。

---

## 9. 目录结构

```text
Annotate_ag/
├── backend/annotate_ag/
│   ├── api/            REST/WS 路由
│   ├── agent/          llm / tools / loop / prompts（video.md 视频系统提示词）
│   ├── services/       任务、媒体分派 media.py、存储、仓储、质量、导出、记忆、摘要、视觉、导入、对比
│   └── utils/          RLE、多边形、图像 IO
├── worker/             SAM3 worker、视觉服务、设备/运行时
├── frontend/src/       React 页面、组件、画布、store
├── configs/            default.yaml / llm.yaml / models.yaml / local.yaml（本机覆盖，不入 Git）
├── scripts/            quickstart.py（首次配置）、load_env.sh（.env 读取，保留 shell 变量优先）、启动、冒烟、评测（含 bench_regression）、部署辅助
├── benchmarks/         固定回归集配置/清单/基线（regression_v1.*）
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
- 新增导入格式：在 `services/label_import.py` 增加 parser 分支；
- 新增对比匹配策略：在 `services/comparison.match_image` 增加分类/阈值；
- 新增媒体类型/视频交互能力：在 `project.media_type` 分支、`api/videos.py`、`VideoWorkspacePage` 扩展；
- 3D：新增帧/点云/3D 框表，worker 加检测/跟踪，前端加点云查看器。

**当前限制**

- 单机 SQLite，不适合多 API 写进程；
- 没有应用层鉴权，公网必须由反向代理保护；
- 多类别 UI/计划卡片仍以单类为主；
- stuff/语义分割、3D 尚未实现；
- 视频项目固定一视频一项目、不做图片+视频混合；不做逐帧手绘 mask、已有轨道精修/拆分/合并、跨视频重识别、VLM 视频轨道复核；自动任务每类仅在一个提示帧检测后传播，后出现目标用交互新增；Agent 视频能力覆盖主流程与轨道复核清理（探测/计划/任务/查询确认改类删除恢复/导出），交互拉框/加点仍在前端画面完成；
- 无 LLM/VLM 时的人工交互流程只提供保守默认参数与直接建任务，不做抽样探测/拼图预览，也不能让 Agent 分析失败原因或检查/清理轨道；这些操作需人工查看失败原因/工作台轨道或恢复 LLM 后切回 Agent；
- 视频任务依赖 ffmpeg/ffprobe 与 GPU 显存（SAM3 视频预测器），多类别串行，长视频受 `max_frames` 限制；
- 导入 v0.2 同步执行，默认 10 万条 / 512MB 上限；
- 导入仍在前端对话框完成；对比由 Agent 发起（`list_imports` → `create_comparison`），
  没有独立对比入口；完成对比会删除候选几何，已关闭对比不能再展开候选。
- 阶段 0 的修订/反馈只落库和内部脚本读取，无公开 API/前端历史面板；视频自动轨道替换仅记录轨道摘要、导入激活仅记录项目级摘要，尚不支持像素级回滚或自动规则学习；修订/反馈不会自动改变 Agent 决策（留待阶段 1+）。
