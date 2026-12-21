import type { ExportSpecPayload } from '../api/types'

export const EXPORT_FORMAT_LABEL: Record<string, string> = {
  'yolo-detect': 'YOLO 检测（class cx cy w h）',
  'yolo-segment': 'YOLO 分割（class x1 y1 … 多边形）',
  coco: 'COCO（bbox + segmentation）',
  voc: 'Pascal VOC（XML）',
  labelme: 'LabelMe（JSON）',
}

export const EXPORT_FORMATS = Object.keys(EXPORT_FORMAT_LABEL)

export const DEFAULT_EXPORT_SPEC: ExportSpecPayload = {
  format: 'yolo-detect',
  split_mode: 'none',
  ratios: [0.8, 0.1, 0.1],
  seed: 42,
  stratified: true,
  image_mode: 'symlink',
  only_verified: false,
  include_empty: true,
}
