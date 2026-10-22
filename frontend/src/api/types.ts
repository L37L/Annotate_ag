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

export type AnnotationSource = 'auto' | 'manual' | 'edited' | 'verified'

export interface ClassLabel {
  id: number
  project_id: string
  name: string
  name_en: string
  color: string
  synonyms_json: string[]
  order_index: number
}

export interface Project {
  id: string
  name: string
  root_dir: string
  description: string
  settings_json: Record<string, unknown>
  created_at: number
  updated_at: number
  classes?: ClassLabel[]
  image_counts?: Record<string, number>
  review_counts?: Record<string, number>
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
}

export interface AnnotationsResponse {
  image: ImageRow
  annotations: Annotation[]
  masks: Rle[]
  classes: ClassLabel[]
}

export interface Task {
  id: string
  project_id: string
  name: string
  state: 'pending' | 'running' | 'done' | 'partial' | 'failed' | 'cancelled'
  total: number
  done: number
  failed: number
  error: string
  created_at: number
  started_at: number | null
  finished_at: number | null
  progress?: { total: number; done: number; failed: number; running: number }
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
  action?: 'create_task' | 'ask_human'
  awaiting_human?: boolean
  question?: string
  options?: string[]
  spec?: Record<string, unknown>
  preview?: {
    summary?: Record<string, unknown>
    image_count?: number
    estimated_minutes?: number
    image_count_error?: string
  }
  /** 最近一次探测的拼图与统计，供确认卡片展示 */
  probe_sheet_url?: string | null
  probe_stats?: ProbeStats | null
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
  state: 'active' | 'awaiting_confirm' | 'done' | 'failed'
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
}

export interface ExportResult extends ExportPreview {
  out_dir: string
  format: string
  sample_files: string[]
  counts_by_split?: Record<string, number>
}

export interface RuntimeConfig {
  name: string
  export_formats: string[]
  splits: string[]
  allowed_roots: string[]
  thumbnail_size: number
  max_images_per_task: number
}

export interface ReviewItem {
  id: number
  image_id: number
  task_id: string | null
  reason: string
  score: number
  signals_json: Record<string, number | string | null>
  state: 'pending' | 'accepted' | 'fixed' | 'ignored'
  rel_path: string
  width: number
  height: number
  thumb_path: string
}
