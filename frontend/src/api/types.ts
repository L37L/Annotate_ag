// 后端数据结构的类型定义。
// 与 backend/annotate_ag 里的 pydantic 模型 / SQLite 表保持一致；
// 后端改了字段这里也要跟着改（没有自动生成，属于有意为之的显式契约）。

export type ImageStatus =
  | 'unlabeled'   // 还没标注
  | 'auto'        // 模型自动标过
  | 'manual'      // 人工改过
  | 'verified'    // 人工确认无误
  | 'needs_review'// 需要复核
  | 'empty'       // 跑过但没有检出
  | 'imported'    // 从数据集已有标签导入

export type AnnotationSource = 'auto' | 'manual' | 'edited' | 'verified' | 'imported'

export interface ClassLabel {
  id: number
  project_id: string
  name: string
  name_en: string
  color: string
  synonyms_json: string[]
  order_index: number
}

export interface VideoImportOptions {
  recursive: boolean
  analysis_fps: number | 'source'
  max_side: number
  start_sec: number
  end_sec: number | null
  max_frames: number
  proxy_mode: 'auto' | 'always' | 'never'
  proxy_max_side: number
}

export const DEFAULT_VIDEO_IMPORT_OPTIONS: VideoImportOptions = {
  recursive: true,
  analysis_fps: 'source',
  max_side: 1280,
  start_sec: 0,
  end_sec: null,
  max_frames: 0,
  proxy_mode: 'auto',
  proxy_max_side: 1280,
}

export interface Project {
  id: string
  name: string
  root_dir: string
  description: string
  media_type?: 'image' | 'video'
  settings_json: Record<string, unknown>
  created_at: number
  updated_at: number
  classes?: ClassLabel[]
  image_counts?: Record<string, number>
  video_counts?: Record<string, number>
  /** 视频项目唯一视频摘要 */
  video?: VideoRow | null
  /** 项目进度：total / processed（非 unlabeled）/ annotated（至少一条有效标注） */
  coverage?: { total: number; processed: number; annotated: number }
  review_counts?: Record<string, number>
  indexed?: number
  index_error?: string
}

export interface VideoRow {
  id: number
  project_id: string
  rel_path: string
  abs_path: string
  width: number
  height: number
  fps: number
  duration: number
  frame_count: number
  rotation: number
  codec: string
  container: string
  size_bytes: number
  mtime: number
  analysis_fps: number
  analysis_width: number
  analysis_height: number
  analysis_frame_count: number
  start_sec: number
  end_sec: number | null
  max_frames: number
  proxy_path: string
  proxy_state: string
  proxy_error: string
  thumb_path: string
  browser_playable?: boolean
  playable_source?: 'proxy' | 'source' | ''
  stream_version?: string
  proxy_recommended?: boolean
  proxy_recommend_reason?: string
  updated_at?: number
  status: string
  split: string
  error: string
  track_counts?: { total: number; verified: number; manual: number; edited: number; auto: number }
  has_thumbnail?: boolean
}

export interface VideoPlaybackTiming {
  video_id?: number
  source: 'proxy' | 'source' | string
  fps: number
  frame_count: number
  analysis_frame_count: number
  /** 分析帧 i 对应播放帧的起始 PTS（用于 mediaTime -> 帧号） */
  start_times: number[]
  /** 分析帧 i 对应播放帧的中心时间（用于 seek，避免帧边界歧义） */
  seek_times: number[]
}

export interface VideoPlanPreview {
  path: string
  probe: {
    width: number
    height: number
    fps: number
    duration: number
    frame_count: number
    rotation?: number
    codec?: string
    container?: string
    size_bytes: number
  }
  plan: {
    analysis_fps: number
    analysis_width: number
    analysis_height: number
    analysis_frame_count: number
    start_sec: number
    end_sec: number | null
    max_frames: number
    requested_analysis_fps: number
    requested_end_sec: number | null
    requested_frame_count: number
    coverage_sec: number
    truncated: boolean
    fps_adjusted: boolean
  }
  max_analysis_frames: number
  exceeds_limit: boolean
  estimated_frame_bytes: number
  estimated_disk_bytes: number
  proxy_recommended: boolean
  proxy_recommend_reason: string
  warnings: string[]
}

export interface VideoTrack {
  id: number
  video_id: number
  class_id: number
  track_key: string
  task_id: string | null
  source: string
  prompt: string
  model: string
  prompt_frame: number
  score: number
  start_frame: number
  end_frame: number
  frame_count: number
  area_avg: number
  version: number
  deleted_at?: number | null
  meta_json?: Record<string, unknown>
  class_name?: string
  class_color?: string
}

export interface VideoFrameAnnotation {
  track_id: number
  frame_index: number
  orig_frame_index: number
  timestamp: number
  bbox: [number, number, number, number]
  bbox_x1: number
  bbox_y1: number
  bbox_x2: number
  bbox_y2: number
  area: number
  score: number
  polygon_json: number[][]
  mask_width: number
  mask_height: number
  class_id: number
  class_name?: string
  class_color?: string
  source: string
  track_key: string
  has_mask: boolean
}

export interface VideoFrameEditorAnnotation {
  id: number
  track_id: number
  class_id: number
  class_name?: string
  class_color?: string
  bbox: [number, number, number, number]
  polygon: number[][]
  mask_index: number
  score: number
  source: AnnotationSource
  verified?: boolean
  version?: number
  track_start_frame?: number
  track_end_frame?: number
  track_frame_count?: number
  track_prompt?: string
  track_key?: string
}

export interface VideoFrameEditorPayload {
  video_id: number
  project_id: string
  frame_index: number
  timestamp: number
  orig_frame_index: number
  frame_count: number
  width: number
  height: number
  source_width: number
  source_height: number
  image_url: string
  classes: ClassLabel[]
  annotations: VideoFrameEditorAnnotation[]
  masks: Record<string, Rle>
  fingerprint: string
}

export interface VideoFrameEditResult {
  ok: boolean
  changed: boolean
  unchanged?: boolean
  updated: number
  created: number
  deleted: number
  created_track_ids?: number[]
  changed_track_ids?: number[]
  emptied_track_ids?: number[]
  fingerprint: string
}

export interface VideoOverlayAnnotation {
  track_id: number
  frame_index: number
  class_id: number
  class_name?: string
  class_color?: string
  source?: string
  score?: number
  bbox: [number, number, number, number]
  mask_width: number
  mask_height: number
  has_mask: boolean
  rle?: Rle | null
}

export interface VideoOperation {
  id: number
  task_id?: string | null
  video_id: number
  kind: string
  state: string
  stage?: string
  progress?: number
  progress_json?: Record<string, unknown>
  spec_json?: Record<string, unknown>
  result_json?: Record<string, unknown>
  error?: string
}

export interface VideoJob {
  id: number
  task_id: string | null
  video_id: number
  kind: string
  state: string
  stage?: string
  progress?: number
  progress_json?: Record<string, unknown>
  error?: string
  video_rel_path?: string
  video_status?: string
}

export interface TrainingHint {
  project_id: string
  media_type?: 'image' | 'video'
  confirmed_unit?: string
  ready: boolean
  confirmed_images: number
  confirmed_frames?: number
  confirmed_tracks?: number
  min_manual_images: number
  min_images: number
  max_video_frames?: number
  covered_classes: string[]
  can_manual: boolean
  already_trained: boolean
  active_run: { id: number; state: string } | null
  message: string
  reason: string
}

export interface TrainingProgress {
  phase?: string
  /** 0~100 的总进度 */
  percent?: number
  message?: string
  step?: number
  total_steps?: number
  epoch?: number
  epochs?: number
  precompute_done?: number
  precompute_total?: number
  val_ap50?: number
  updated_at?: number
  source?: string
}

export interface TrainingRun {
  id: number
  project_id: string
  class_name?: string
  classes_json?: string[]
  state: 'queued' | 'running' | 'done' | 'failed'
  trigger?: string
  data_fingerprint?: string
  config_json?: {
    epochs?: number
    classes?: string[]
    selection_counts?: Record<string, number>
    counts?: Record<string, number>
  } & Record<string, unknown>
  metrics_json?: Record<string, unknown>
  model_id?: string
  gate_passed?: number
  error?: string
  created_at: number
  started_at?: number | null
  finished_at?: number | null
  progress?: TrainingProgress
  progress_json?: TrainingProgress
}

export interface ImageRow {
  id: number
  project_id: string
  rel_path: string
  abs_path: string
  width: number
  height: number
  thumb_path: string
  split: string
  status: ImageStatus
  review_score: number
  annotation_count?: number
}

/** 后端存的未压缩 COCO RLE（counts 是整数列表，Fortran 序） */
export interface Rle {
  size: [number, number]
  counts: number[]
}

export interface Annotation {
  id: number
  image_id: number
  class_id: number
  bbox_x1: number
  bbox_y1: number
  bbox_x2: number
  bbox_y2: number
  polygon_json: number[][]
  mask_index: number
  area: number
  score: number
  clip_score: number
  source: AnnotationSource
  version: number
  /** 导入批次/源标注 id（v2） */
  import_id?: string | null
  external_id?: string | null
  external_class?: string | null
  /** 后端附带的展示字段 */
  class_name?: string
  color?: string
}

/** 画布上正在编辑的标注（可能与后端不同步，保存时才回写） */
export interface EditAnnotation {
  /**
   * 前端内部的稳定标识。
   * 不能用数组下标当身份——删掉一条之后后面所有下标都会前移，
   * 选中集合会指向错误的标注。
   */
  uid: string
  /** 后端 id；新建的为 null */
  id: number | null
  classId: number
  bbox: [number, number, number, number]
  polygon: number[][]
  maskIndex: number
  score: number
  source: AnnotationSource
  importId?: string | null
  externalId?: string | null
  externalClass?: string | null
  /** 后端标注版本（新画的没有） */
  version?: number
  /** 本次加载后被用户改过；保存时据此决定 auto/verified 是否降级为 edited */
  dirty?: boolean
  /** 视频帧编辑：所属轨道信息（只读展示） */
  trackStartFrame?: number
  trackEndFrame?: number
  trackFrameCount?: number
  trackPrompt?: string
  trackKey?: string
}

export interface AnnotationsResponse {
  image: ImageRow
  annotations: Annotation[]
  /** 稀疏数组：部分下标可能是 undefined（只加载了被引用 mask 时） */
  masks: (Rle | undefined)[]
  classes: ClassLabel[]
  /** 当前标注内容指纹；保存时带回，防止覆盖任务/Agent 的新结果 */
  fingerprint: string
}

export interface MasksResponse {
  /** key 为 mask 文件绝对下标（字符串），与 annotation.mask_index 对应 */
  masks: Record<string, Rle>
  fingerprint: string
}

/** 交互式 SAM（点/框提示）返回的一条结果。坐标均为原图像素。 */
export interface RefineDetection {
  bbox: [number, number, number, number]
  polygon: number[][]
  /** 在该图 mask 文件里的绝对下标；-1 表示没有 mask */
  mask_index: number
  area: number
  score: number
  presence?: number | null
  label?: string
}

export interface RefineResponse {
  image_id: number
  width: number
  height: number
  count: number
  detections: RefineDetection[]
  /** 本次请求新增的 mask（下标从 mask_index_base 开始） */
  masks: Rle[]
  mask_index_base: number
}

export interface QualityPair {
  keep_id: number
  drop_id: number
  class_id: number | null
  iou: number
  containment: number
  keep_score: number
  drop_score: number
  keep_source: string
  drop_source: string
}

export interface QualityCluster {
  image_id: number
  rel_path: string
  keep_id: number
  keep_source: string
  keep_score: number
  drop_ids: number[]
  pairs: QualityPair[]
}

export interface QualityReport {
  project_id: string
  task_id: string | null
  images_scanned: number
  annotations_scanned: number
  images_with_duplicates: number
  duplicate_groups: number
  removable: number
  removable_ids: number[]
  clusters: QualityCluster[]
  truncated_clusters: number
  quality: {
    border_touching: number
    tiny: number
    low_confidence: number
    by_source: Record<string, number>
  }
  thresholds: {
    same_class_only: boolean
    iou: number
    containment: number
  }
  recommendation: string
  dry_run?: boolean
  removed?: number
}

export interface Task {
  id: string
  project_id: string
  name: string
  /** 后端返回的任务说明书（TaskSpec），用于判断全量/小批量 */
  spec_json?: Record<string, unknown>
  /** 对比任务：非空表示结果写候选、复核页逐实例处理 */
  comparison_id?: string | null
  state: 'pending' | 'running' | 'done' | 'partial' | 'failed' | 'cancelled'
  total: number
  done: number
  failed: number
  error: string
  created_at: number
  started_at: number | null
  finished_at: number | null
  media_type?: 'image' | 'video' | string
  jobs?: VideoJob[]
  progress?: {
    total: number; done: number; failed: number; running: number
    queued?: number; percent?: number; videos?: {
      job_id: number; video_id: number; state: string; stage: string;
      progress: number; error: string
    }[]
  }
}

/** 任务完成后的结果统计（`/api/tasks/{id}/summary` 的 results 字段）。 */
export interface TaskResultStats {
  images_done: number
  images_with_detections: number
  images_empty: number
  detections: number
  review_pending: number
  /** 当前标注来源分布：auto / manual / edited / verified */
  source_counts: Record<string, number>
  sample: {
    image_id: number
    rel_path: string
    width: number
    height: number
    written: number
  }[]
}

export interface TaskVideoResultStats {
  task_kind: 'video'
  media_type: 'video'
  videos: number
  tracks: number
  frames: number
  verified_tracks: number
  review_pending: number
  source_counts: Record<string, number>
  sample: {
    track_id: number
    class_name: string
    start_frame: number
    end_frame: number
    frame_count: number
    score: number
    source: string
  }[]
  detections: number
  images_with_detections: number
  images_empty: number
}

export interface TaskImagesResponse {
  task_id: string
  images: ImageRow[]
  next_cursor: number | null
  total: number
}

export interface TaskSummary {
  task_id: string
  task_name?: string
  /** 图片：batch/full/comparison；视频项目：video */
  task_kind: 'batch' | 'full' | 'comparison' | 'video'
  media_type?: 'image' | 'video'
  image_limit?: number | null
  project_image_count?: number
  state: Task['state']
  classes: string[]
  prompt?: string | null
  confidence?: number | null
  precision?: 'fast' | 'standard' | 'precise'
  progress: {
    total: number; done: number; failed: number; running: number
    queued?: number; percent?: number; videos?: {
      job_id: number; video_id: number; state: string; stage: string;
      progress: number; error: string
    }[]
  }
  percent: number
  /** 任务级错误摘要（部分失败可能包含首个失败作业的错误） */
  error?: string
  /** true 表示任务已完成收尾但没有任何成功作业 */
  all_failed?: boolean
  failure_reasons: Record<string, number>
  /** 失败作业样例（供 Agent/失败卡片分析根因） */
  job_errors?: {
    job_id?: number
    image_id?: number
    video_id?: number
    stage?: string
    error: string
  }[]
  results: TaskResultStats | TaskVideoResultStats
  elapsed_seconds: number | null
  /** 对比任务才有：差异统计与待处理数 */
  comparison?: {
    id: string
    state: string
    stats: ComparisonStats
    pending: number
  }
}

/** 多类别计划卡片用的紧凑 probe 摘要（不含 per_image）。 */
export interface PlanProbeSummary {
  prompt: string
  media_type?: 'image' | 'video'
  sampled: number | null
  total_detections: number | null
  images_with_zero_detection: number | null
  zero_rate: number | null
  mean_per_image: number | null
  mean_per_frame?: number | null
  sampled_frames?: { frame_index: number; timestamp?: number }[]
  contact_sheet_url?: string | null
}

/** 探测返回的统计量。**这些数字是给模型看的**（模型看不到图）。 */
export interface ProbeStats {
  prompt: string
  confidence: number
  sampled: number
  total_detections: number
  images_with_zero_detection: number
  zero_rate: number | null
  mean_per_image: number | null
  median_of_medians_score: number | null
  per_image: {
    name: string
    count: number
    score_min: number | null
    score_median: number | null
    score_max: number | null
  }[]
  /** 拼图 URL——**这个是给人看的**，放在确认卡片里 */
  contact_sheet_url: string | null
  note?: string
}

export interface AgentPending {
  action?:
    | 'create_task'
    | 'ask_human'
    | 'delete_annotations'
    | 'delete_tracks'
    | 'export_dataset'
    | 'start_training'
    | 'select_model'
    | 'rollback_model'
    | 'set_model_automation'

  awaiting_human?: boolean
  question?: string
  options?: string[]
  media_type?: 'image' | 'video'
  export_kind?: string
  spec?: Record<string, unknown>
  /** 导出确认卡片：与 /export/preview 相同结构的初始预览 */
  export_preview?: ExportPreview | VideoExportPreview
  /** 导出确认卡片：解析后的输出目录名与路径 */
  output_name?: string
  output_dir?: string
  /** 导出确认卡片：项目原始标签（用于与导出标签名对照展示） */
  class_labels?: { id: number; name: string; name_en?: string }[]
  /** 对比任务计划：存在时确认后创建 comparison，而不是普通标注任务 */
  comparison?: {
    import_id: string
    class_ids: number[]
    scope: 'baseline' | 'all'
    match_iou: number
    unchanged_iou: number
    name: string
  }
  preview?: {
    summary?: Record<string, unknown>
    image_count?: number
    estimated_minutes?: number
    image_count_error?: string
    import_name?: string
    scope?: 'baseline' | 'all'
    match_iou?: number
    unchanged_iou?: number
    classes?: string[]
  }
  /** 删除确认卡片：待删除的标注预览（后端字段名为 annotations） */
  annotations?: {
    annotation_id: number
    image_id: number
    image: string
    class_name: string
    score: number
    area: number
    bbox: number[]
  }[]
  annotation_ids?: number[]
  /** 视频轨道删除确认卡片 */
  track_ids?: number[]
  tracks?: {
    track_id: number
    class_id: number
    class_name: string
    source: string
    verified: boolean
    score: number
    start_frame: number
    end_frame: number
    frame_count: number
    deleted: boolean
  }[]
  count?: number
  reason?: string
  /** 最近一次探测的拼图与统计，供确认卡片展示 */
  probe_sheet_url?: string | null
  probe_stats?: ProbeStats | null
  /** 视频计划：抽样分析帧探测摘要 */
  probe?: Record<string, unknown> | null
  /** 多类别计划：按提示词索引的紧凑 probe 摘要与拼图 */
  probes?: Record<string, PlanProbeSummary>
  probe_sheets?: Record<string, string>
  /** probe 驱动的参数建议（缺省参数自动采用它） */
  recommendation?: {
    confidence: number
    tiling: boolean
    reason: string
    prompt_frame?: number
    min_track_frames?: number
  } | null
  /** 多类别计划的逐类建议 */
  recommendations?: Record<string, {
    confidence: number
    tiling: boolean
    reason: string
    prompt_frame?: number
    min_track_frames?: number
  }>
  /** 显式覆盖建议值时的提示（例如阈值偏离过大） */
  warnings?: string[]
  /** 模型选择卡片：目标模型与当前模型 */
  model_id?: string
  model?: {
    model_id: string
    label?: string
    kind?: string
    status?: string
    scope?: string
    description?: string
    classes?: string[]
    bindable_classes?: string[]
    gate?: Record<string, unknown>
  }
  target?: { model_id: string; label?: string; description?: string }
  current?: {
    model_id?: string
    label?: string
    source_label?: string
    threshold?: number
  }
  current_models?: {
    model_id: string
    label: string
    source_label?: string
    classes?: string[]
    thresholds?: number[]
  }[]
  /** 模型切换/回滚涉及的类别 */
  classes?: string[]
  /** 训练确认卡片 */
  training?: {
    media_type?: 'image' | 'video'
    confirmed_unit?: string
    confirmed_images?: number
    confirmed_frames?: number
    confirmed_tracks?: number
    min_images?: number
    min_manual_images?: number
    max_video_frames?: number
    covered_classes?: string[]
    classes?: {
      class_name: string
      covered?: boolean
      confirmed_images?: number
      confirmed_frames?: number
    }[]
    counts?: Record<string, number>
    positive_counts?: Record<string, number>
    class_counts?: Record<string, unknown>
    data_fingerprint?: string
    warnings?: string[]
    auto_route?: { global_enabled?: boolean; project_enabled?: boolean }
    auto_train?: { global_enabled?: boolean; project_enabled?: boolean }
    reason?: string
  }
  /** 自动化开关确认卡片 */
  automation?: {
    changes?: {
      scope: string
      key: string
      name?: string
      label: string
      from: boolean
      to: boolean
    }[]
    settings?: Record<string, boolean>
  }
  tool_name?: string
  tool_call_id?: string
}

export interface AgentMessage {
  id: number
  session_id: string
  role: 'user' | 'assistant' | 'tool' | 'system'
  content: string
  tool_calls_json: unknown[]
  name: string
  created_at: number
}

export interface AgentSession {
  id: string
  project_id: string
  title: string
  state:
    | 'active'
    | 'awaiting_confirm'
    | 'auto_running'
    | 'waiting_task'
    | 'waiting_training'
    | 'auto_resume'
    | 'done'
    | 'failed'
  mode?: 'manual' | 'auto'
  auto_wait_json?: Record<string, unknown> | null
  pending_json: AgentPending | null
  task_id: string | null
  /** 列表接口附带：该会话已有的消息数（用于跳过空会话） */
  message_count?: number
  updated_at?: number
}

export interface AgentReply {
  reply: string
  paused: boolean
  pending: AgentPending | null
  tool_trace: { tool: string; arguments: Record<string, unknown>; result_ok: boolean }[]
  usage: Record<string, number>
  error: string
  session: AgentSession
}

export interface AgentHealth {
  available: boolean
  provider?: string
  base_url?: string
  model?: string
  has_key?: boolean
  auth_required?: boolean
  configured?: boolean
  supports_json_mode?: boolean
  reachable?: boolean
  reachable_status?: number
  reachable_error?: string
  error?: string
  vision?: { available?: boolean; reason?: string; [key: string]: unknown }
}

export interface ExportSpecPayload {
  format: string
  split_mode: 'none' | 'ratios' | 'quantities' | 'by_file' | 'by_source'
  ratios: [number, number, number]
  seed: number
  stratified: boolean
  image_mode: 'copy' | 'symlink' | 'none'
  only_verified: boolean
  include_empty: boolean
}

export interface ExportPreview {
  counts: Record<string, number>
  split_counts: Record<string, number>
  class_distribution: Record<string, Record<string, number>>
  classes: ClassLabel[]
  split_stats: Record<string, unknown>
  warnings: string[]
  tree: string[]
  options: ExportSpecPayload
  output_name?: string
  out_dir?: string
}

export interface ExportResult extends ExportPreview {
  out_dir: string
  format: string
  sample_files: string[]
  counts_by_split?: Record<string, number>
  output_name?: string
  exported_at?: string
}

export interface VideoExportSpecPayload {
  kind: 'coco-video' | 'frame-dataset' | 'overlay-mp4'
  format: ExportSpecPayload['format']
  only_verified: boolean
  include_empty: boolean
  frame_stride: number
  frame_start: number
  frame_end: number | null
  only_annotated_frames: boolean
  video_mode: 'symlink' | 'copy' | 'none'
  segmentation_format: 'rle' | 'polygon'
  frame_size: 'original' | 'analysis' | 'max_side'
  frame_max_side: number
  image_format: 'jpg' | 'png'
  overlay_fps: number
  burn_score: boolean
  materialize_frames: boolean
}

export interface VideoExportPreview {
  media_type: 'video'
  kind: string
  counts: { videos: number; frames: number; tracks: number; annotations: number }
  class_distribution: Record<string, Record<string, number>>
  classes: ClassLabel[]
  warnings: string[]
  tree: string[]
  options: VideoExportSpecPayload
  output_name?: string
  out_dir?: string
  class_names?: Record<string, string>
}

export interface VideoExportResult {
  media_type: 'video'
  kind: string
  out_dir: string
  format: string
  counts: { videos: number; frames: number; tracks: number; annotations: number }
  class_distribution?: Record<string, Record<string, number>>
  warnings: string[]
  sample_files: string[]
  output_name?: string
  exported_at?: string
}

export interface ExportHistoryItem {
  name: string
  path: string
  size_bytes: number
  modified: number
  format?: string | null
  media_type?: 'image' | 'video'
  export_kind?: string
  project_id?: string | null
  project_name?: string
  output_name?: string
  exported_at?: string | null
  counts?: Record<string, number>
  warnings?: string[]
  class_distribution?: Record<string, Record<string, number>>
}

export interface ExportListResponse {
  exports: ExportHistoryItem[]
}

export interface RuntimeConfig {
  name: string
  export_formats: string[]
  splits: string[]
  allowed_roots: string[]
  thumbnail_size: number
  max_images_per_task: number
  max_video_analysis_frames?: number
  video_proxy_recommend_duration_sec?: number
  video_proxy_recommend_size_bytes?: number
}

export interface ReviewItem {
  id: number
  image_id: number
  task_id: string | null
  reason: string
  score: number
  signals_json: Record<string, unknown>
  state: 'pending' | 'accepted' | 'fixed' | 'ignored'
  rel_path: string
  width: number
  height: number
  thumb_path: string
}

// --------------------------------------------------------------------------- //
// v2：导入已有标签 + 对比复核
// --------------------------------------------------------------------------- //

export type ImportFormat =
  | 'auto'
  | 'coco'
  | 'yolo'
  | 'yolo-detect'
  | 'yolo-segment'

export interface ImportClassRow {
  key: string
  /** 源标注里的类别 ID（YOLO 可能是任意编号，不一定从 0 连续） */
  source_id: number | null
  /** 已确认的源类别名；空字符串表示只有 ID、名称未知 */
  name: string
  count: number
  /** 名称来源：COCO 类别表 / 类别文件显式 ID / 类别文件行号 / 未知 */
  name_source: 'coco' | 'explicit' | 'class_file' | 'none'
  /** 名称是否可信；false 时前端必须让用户确认 */
  name_trusted: boolean
  /** class.txt 与 ID 对不上时，文件里的名称候选 */
  candidates: string[]
  suggested_class_id: number | null
  suggested_name: string
  suggested_source: 'name' | 'history' | null
  /** 本项目历史导入里同一个源 ID 用过什么映射 */
  history: {
    votes: number
    total: number
    conflict: boolean
    class_id: number | null
    name: string
    /** 上次导入时用户确认过的源类别名 */
    source_name: string
  } | null
}

export interface DatasetImportInfo {
  path: string
  root: string
  inside_project_root: boolean
  source_alias: string | null
  images_found: number
  new_images: number
  existing_images: number
  new_image_samples: string[]
  labels_found: boolean
  note: string
}

export interface ImportPreview {
  mode?: 'images_only' | 'labels_only' | 'images_and_labels'
  dataset?: DatasetImportInfo
  format: string
  path: string
  images_matched: number
  images_with_annotations: number
  images_without_annotations: number
  annotations: number
  classes: ImportClassRow[]
  classes_file: {
    path: string
    mode: 'none' | 'explicit' | 'plain' | 'plain_1based' | 'plain_untrusted'
    name_count: number
    note: string
  }
  mapping_suggestions: {
    matched: number
    new: number
    unresolved: number
  }
  splits: Record<string, number>
  skipped: Record<string, number>
  warnings: string[]
  existing_import: {
    id: string
    name: string
    state: string
    stats: Record<string, unknown>
    annotation_count: number
    image_count: number
  } | null
  max_annotations: number
}

export interface ImportBatch {
  id: string
  project_id: string
  name: string
  format: string
  source_path: string
  class_map_json: Record<string, unknown>
  stats_json: Record<string, unknown>
  state: 'importing' | 'activating' | 'active' | 'replaced' | 'deleted' | 'failed'
  error: string
  created_at: number
  updated_at: number
  annotation_count?: number
  image_count?: number
}

export interface ComparisonStats {
  by_type: Record<string, number>
  by_state: Record<string, number>
  pending: number
  total: number
  images: number
}

export interface Comparison {
  id: string
  project_id: string
  import_id: string | null
  task_id: string | null
  name: string
  baseline_kind: string
  scope: 'baseline' | 'all'
  class_ids_json: number[]
  match_iou: number
  unchanged_iou: number
  state:
    | 'created'
    | 'running'
    | 'ready'
    | 'reviewing'
    | 'closed'
    | 'cancelled'
    | 'failed'
  stats?: ComparisonStats
  error: string
  created_at: number
  updated_at: number
  finished_at: number | null
  task?: {
    id: string
    state: Task['state']
    progress: { total: number; done: number; failed: number; running: number }
  }
}

export interface ComparisonItemView {
  item_id: number
  diff_type: 'unchanged' | 'modified' | 'class_changed' | 'added' | 'missing'
  iou: number
  iou_kind: string
  state:
    | 'pending'
    | 'adopting'
    | 'unchanged'
    | 'adopted'
    | 'kept_original'
    | 'kept_both'
    | 'deleted_baseline'
    | 'ignored'
  baseline: {
    annotation_id: number
    class_id: number
    class_name: string
    color: string
    bbox: number[]
    polygon: number[][]
    mask_index?: number | null
    deleted: boolean
    stale: boolean
  } | null
  candidate: {
    candidate_id: number
    class_id: number
    class_name: string
    color: string
    bbox: number[]
    polygon: number[][]
    mask_index?: number | null
    score: number
  } | null
}

export interface ComparisonImageDetail {
  comparison: Comparison
  image: { id: number; rel_path: string; width: number; height: number }
  items: ComparisonItemView[]
  /** baseline 使用项目 mask 文件，candidate 使用 comparison 自己的 mask 文件 */
  baseline_masks?: Rle[]
  candidate_masks?: Rle[]
  pending_count: number
  stale: boolean
}

/** 单条逐实例决策的返回：不再需要二次拉整页详情。 */
export interface ComparisonResolveResult {
  ok: boolean
  state: ComparisonItemView['state']
  pending: number
  comparison: Comparison
  counts?: Record<string, number>
  review_resolved: boolean
}

/** 本图批量决策的返回。 */
export interface ComparisonResolveAllResult {
  results: { item_id: number; state: string; error?: string }[]
  pending: number
  comparison: Comparison
  counts?: Record<string, number>
  review_resolved: boolean
}
