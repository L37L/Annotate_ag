"""SQLite 数据层。

关于选型的一点偏离：方案里写的是「SQLAlchemy ORM」，实际用标准库 `sqlite3` +
显式 SQL 实现。理由：
  1. 依赖更少（少一个会随版本变化的库），部署更简单；
  2. 任务队列的认领查询（`UPDATE ... WHERE state='queued' ... RETURNING`）用显式 SQL
     表达最清楚，ORM 反而要绕；
  3. 表结构固定且不复杂（16 张表），不需要 ORM 的关系映射能力。

并发策略：每次操作开一个短连接（SQLite 本地连接开销是微秒级），
开启 WAL 后读写可并发，彻底回避 sqlite3 对象的线程安全问题。
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .config import get_config

SCHEMA_VERSION = 13

# --------------------------------------------------------------------------- #
# 表结构
# --------------------------------------------------------------------------- #

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- 项目：一个项目对应一个图片根目录 + 一套类别
CREATE TABLE IF NOT EXISTS project (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    root_dir      TEXT NOT NULL,           -- 图片/视频根目录（绝对路径）
    description   TEXT DEFAULT '',
    media_type    TEXT NOT NULL DEFAULT 'image', -- image|video
    settings_json TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);

-- 类别：中文显示名 + 英文提示名 + 同义词（用于归一「船/ship/vessel/boat」）
CREATE TABLE IF NOT EXISTS class_label (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    name          TEXT NOT NULL,           -- 显示名 / 导出名（可为中文）
    name_en       TEXT DEFAULT '',         -- 送给 SAM3 的英文提示词
    synonyms_json TEXT NOT NULL DEFAULT '[]',
    color         TEXT NOT NULL DEFAULT '#22d3ee',
    order_index   INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    UNIQUE (project_id, name)
);

-- 图片：width/height 存的是 EXIF 转正之后的尺寸
CREATE TABLE IF NOT EXISTS image (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    rel_path      TEXT NOT NULL,           -- 相对 root_dir
    abs_path      TEXT NOT NULL,
    width         INTEGER NOT NULL DEFAULT 0,
    height        INTEGER NOT NULL DEFAULT 0,
    sha1          TEXT DEFAULT '',         -- 内容哈希：特征缓存键 / 去重
    size_bytes    INTEGER NOT NULL DEFAULT 0,
    mtime         REAL NOT NULL DEFAULT 0,
    thumb_path    TEXT DEFAULT '',
    split         TEXT DEFAULT '',         -- train|val|test|''
    status        TEXT NOT NULL DEFAULT 'unlabeled',  -- unlabeled|auto|manual|verified|needs_review
    review_score  REAL NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    UNIQUE (project_id, rel_path)
);
CREATE INDEX IF NOT EXISTS idx_image_project_status ON image(project_id, status);
CREATE INDEX IF NOT EXISTS idx_image_project_split  ON image(project_id, split);

-- 标注：bbox + 抽稀多边形内联存（列表/导出快），mask 存 RLE 文件
CREATE TABLE IF NOT EXISTS annotation (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    class_id      INTEGER NOT NULL REFERENCES class_label(id) ON DELETE CASCADE,
    bbox_x1       REAL NOT NULL,
    bbox_y1       REAL NOT NULL,
    bbox_x2       REAL NOT NULL,
    bbox_y2       REAL NOT NULL,
    polygon_json  TEXT NOT NULL DEFAULT '[]',   -- [[x,y], ...]，抽稀到 <=200 点
    mask_index    INTEGER NOT NULL DEFAULT -1,  -- 在该图 masks/<image_id>.json 中的下标；-1 表示无 mask
    area          REAL NOT NULL DEFAULT 0,
    score         REAL NOT NULL DEFAULT 0,      -- SAM3 置信度
    clip_score    REAL NOT NULL DEFAULT 0,      -- CLIP 裁剪-类别相似度
    source        TEXT NOT NULL DEFAULT 'auto', -- auto|manual|edited|verified|imported
    model         TEXT DEFAULT '',              -- 产出该标注的模型
    prompt        TEXT DEFAULT '',              -- 产出该标注的提示词（便于追溯/重跑）
    import_id     TEXT,                         -- 来源导入批次（v2）
    external_id   TEXT,                         -- 源数据集内的标注 id
    external_class TEXT,                        -- 源类别名
    version       INTEGER NOT NULL DEFAULT 1,   -- 乐观锁
    deleted_at    REAL,                         -- 软删除，支持撤销
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_annotation_image ON annotation(image_id) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_annotation_class ON annotation(class_id);

-- 任务：一次批量标注
CREATE TABLE IF NOT EXISTS task (
    id            TEXT PRIMARY KEY,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    name          TEXT DEFAULT '',
    spec_json     TEXT NOT NULL,           -- TaskSpec
    state         TEXT NOT NULL DEFAULT 'pending', -- pending|running|paused|done|failed|cancelled
    total         INTEGER NOT NULL DEFAULT 0,
    done          INTEGER NOT NULL DEFAULT 0,
    failed        INTEGER NOT NULL DEFAULT 0,
    stats_json    TEXT NOT NULL DEFAULT '{}',
    error         TEXT DEFAULT '',
    comparison_id TEXT,                         -- v2：对比任务才有值
    model_id      TEXT NOT NULL DEFAULT '',     -- v5：调度分组用（空=基座旧路径）
    media_type    TEXT NOT NULL DEFAULT 'image', -- image|video
    created_at    REAL NOT NULL,
    started_at    REAL,
    finished_at   REAL
);
CREATE INDEX IF NOT EXISTS idx_task_project ON task(project_id, created_at DESC);

-- 作业：任务拆成的单图工作单元，供 worker 认领
CREATE TABLE IF NOT EXISTS job (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       TEXT NOT NULL REFERENCES task(id) ON DELETE CASCADE,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    state         TEXT NOT NULL DEFAULT 'queued', -- queued|running|done|failed
    worker_id     TEXT DEFAULT '',
    attempts      INTEGER NOT NULL DEFAULT 0,
    lease_until   REAL,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    result_json   TEXT NOT NULL DEFAULT '{}',
    error         TEXT DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    UNIQUE (task_id, image_id)
);
CREATE INDEX IF NOT EXISTS idx_job_claim ON job(state, lease_until, id);
-- image-major 调度：让 claim 能按 state + image_id 顺序扫描，避免大任务全表排序
CREATE INDEX IF NOT EXISTS idx_job_claim_image ON job(state, image_id, id);
CREATE INDEX IF NOT EXISTS idx_job_task  ON job(task_id, state);

-- 复核项：为什么这张图需要人看一眼，以及各信号明细
CREATE TABLE IF NOT EXISTS review_item (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    task_id       TEXT REFERENCES task(id) ON DELETE SET NULL,
    reason        TEXT NOT NULL DEFAULT '',
    score         REAL NOT NULL DEFAULT 0,
    signals_json  TEXT NOT NULL DEFAULT '{}',  -- {"low_conf":2,"clip_low":1,...}
    state         TEXT NOT NULL DEFAULT 'pending', -- pending|accepted|fixed|ignored
    created_at    REAL NOT NULL,
    resolved_at   REAL,
    UNIQUE (image_id, task_id)
);
CREATE INDEX IF NOT EXISTS idx_review_pending ON review_item(state, score DESC);

-- ------------------------------------------------------------------ --
-- v2：数据集标签导入与对比复核
-- ------------------------------------------------------------------ --

-- 导入批次：一次 COCO/YOLO 导入
CREATE TABLE IF NOT EXISTS label_import (
    id            TEXT PRIMARY KEY,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    name          TEXT DEFAULT '',
    format        TEXT NOT NULL DEFAULT '',     -- coco|yolo-detect|yolo-segment
    source_path   TEXT NOT NULL DEFAULT '',
    class_map_json TEXT NOT NULL DEFAULT '{}',
    stats_json    TEXT NOT NULL DEFAULT '{}',
    state         TEXT NOT NULL DEFAULT 'importing', -- importing|activating|active|replaced|deleted|failed
    error         TEXT DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_import_project ON label_import(project_id, created_at DESC);
-- 一个项目最多一个 active、一个正在导入/激活；替换时先导新批次再激活
CREATE UNIQUE INDEX IF NOT EXISTS idx_import_one_active
    ON label_import(project_id) WHERE state = 'active';
CREATE UNIQUE INDEX IF NOT EXISTS idx_import_one_pending
    ON label_import(project_id) WHERE state IN ('importing', 'activating');

-- 批次覆盖的图片（含零标注/负样本），对比范围从这里取
CREATE TABLE IF NOT EXISTS label_import_image (
    import_id     TEXT NOT NULL REFERENCES label_import(id) ON DELETE CASCADE,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    has_annotations INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (import_id, image_id)
);
CREATE INDEX IF NOT EXISTS idx_import_image_image ON label_import_image(image_id);

-- 一次“对比任务”：导入标签 vs 新一轮推理
CREATE TABLE IF NOT EXISTS comparison (
    id            TEXT PRIMARY KEY,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    import_id     TEXT REFERENCES label_import(id) ON DELETE SET NULL,
    task_id       TEXT REFERENCES task(id) ON DELETE SET NULL,
    name          TEXT DEFAULT '',
    baseline_kind TEXT NOT NULL DEFAULT 'import',
    scope         TEXT NOT NULL DEFAULT 'baseline', -- baseline|all
    class_ids_json TEXT NOT NULL DEFAULT '[]',
    match_iou     REAL NOT NULL DEFAULT 0.5,
    unchanged_iou REAL NOT NULL DEFAULT 0.8,
    state         TEXT NOT NULL DEFAULT 'created', -- created|running|ready|reviewing|closed|cancelled|failed
    stats_json    TEXT NOT NULL DEFAULT '{}',
    error         TEXT DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    finished_at   REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_comparison_task ON comparison(task_id);
CREATE INDEX IF NOT EXISTS idx_comparison_project ON comparison(project_id, created_at DESC);

-- 新推理的原始输出；永不直接进 annotation
CREATE TABLE IF NOT EXISTS comparison_candidate (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    comparison_id TEXT NOT NULL REFERENCES comparison(id) ON DELETE CASCADE,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    class_id      INTEGER NOT NULL,
    bbox_x1       REAL NOT NULL,
    bbox_y1       REAL NOT NULL,
    bbox_x2       REAL NOT NULL,
    bbox_y2       REAL NOT NULL,
    polygon_json  TEXT NOT NULL DEFAULT '[]',
    mask_index    INTEGER NOT NULL DEFAULT -1,
    area          REAL NOT NULL DEFAULT 0,
    score         REAL NOT NULL DEFAULT 0,
    clip_score    REAL NOT NULL DEFAULT 0,
    prompt        TEXT DEFAULT '',
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_candidate_comparison_image
    ON comparison_candidate(comparison_id, image_id);

-- 逐实例差异
CREATE TABLE IF NOT EXISTS comparison_item (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    comparison_id TEXT NOT NULL REFERENCES comparison(id) ON DELETE CASCADE,
    image_id      INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    diff_type     TEXT NOT NULL,                 -- unchanged|modified|class_changed|added|missing
    iou           REAL NOT NULL DEFAULT 0,
    iou_kind      TEXT NOT NULL DEFAULT '',      -- mask|polygon|bbox
    baseline_annotation_id INTEGER,
    baseline_class_id      INTEGER,
    baseline_bbox_json     TEXT NOT NULL DEFAULT '[]',
    baseline_polygon_json  TEXT NOT NULL DEFAULT '[]',
    baseline_updated_at    REAL,
    candidate_id  INTEGER REFERENCES comparison_candidate(id) ON DELETE CASCADE,
    state         TEXT NOT NULL DEFAULT 'pending',
    resolved_annotation_id INTEGER,
    resolved_at   REAL,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_comp_item_image
    ON comparison_item(comparison_id, image_id, state);
CREATE UNIQUE INDEX IF NOT EXISTS idx_comp_item_candidate
    ON comparison_item(comparison_id, candidate_id) WHERE candidate_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_comp_item_baseline
    ON comparison_item(comparison_id, baseline_annotation_id)
    WHERE baseline_annotation_id IS NOT NULL;

-- Agent 会话：awaiting_confirm 是「人工确认卡片」挂起的那个状态；
-- mode=auto 时内部确认动作自动批准，外部边界动作仍挂起。
CREATE TABLE IF NOT EXISTS agent_session (
    id                TEXT PRIMARY KEY,
    project_id        TEXT REFERENCES project(id) ON DELETE CASCADE,
    task_id           TEXT REFERENCES task(id) ON DELETE SET NULL,
    title             TEXT DEFAULT '',
    state             TEXT NOT NULL DEFAULT 'active', -- active|awaiting_confirm|auto_running|waiting_task|waiting_training|auto_resume|done|failed
    mode              TEXT NOT NULL DEFAULT 'manual', -- manual|auto
    auto_wait_json    TEXT,                -- 自动模式等待的后台任务/训练目标
    spec_json         TEXT NOT NULL DEFAULT '{}',
    pending_json      TEXT,                -- 挂起的确认请求（含拼图 URL / 指标）
    -- v4：滚动会话摘要。summary_upto_id 是「已压缩到哪条消息」，
    -- 之后的消息保留原文；更早的原文仍完整留在 agent_message 里。
    summary_text      TEXT NOT NULL DEFAULT '',
    summary_upto_id   INTEGER NOT NULL DEFAULT 0,
    summary_updated_at REAL NOT NULL DEFAULT 0,
    created_at        REAL NOT NULL,
    updated_at        REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_message (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL REFERENCES agent_session(id) ON DELETE CASCADE,
    role          TEXT NOT NULL,           -- user|assistant|tool|system
    content       TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    tool_call_id  TEXT DEFAULT '',
    name          TEXT DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_session ON agent_message(session_id, id);

-- 幂等键：确认卡片等有副作用的请求，超时重试时返回第一次的结果而不是重复执行
CREATE TABLE IF NOT EXISTS idempotency_key (
    key           TEXT PRIMARY KEY,
    scope         TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'running', -- running|done
    response_json TEXT NOT NULL DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_idempotency_created ON idempotency_key(created_at);

-- 事件流：前端 WebSocket 断线后可重放进度
CREATE TABLE IF NOT EXISTS event (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       TEXT,
    session_id    TEXT,
    kind          TEXT NOT NULL,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_event_task ON event(task_id, id);
CREATE INDEX IF NOT EXISTS idx_event_session ON event(session_id, id);

-- 已消费的图片特征缓存登记（跨进程重启后可判断磁盘上是否已有特征）
CREATE TABLE IF NOT EXISTS feature_cache (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    sha1          TEXT NOT NULL,
    resolution    INTEGER NOT NULL,
    path          TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    UNIQUE (sha1, resolution)
);

-- 模型记忆（阶段 1）：不可变 artifact + 项目/类别绑定 + 审计历史
CREATE TABLE IF NOT EXISTS model_artifact (
    model_id             TEXT PRIMARY KEY,
    base_model           TEXT NOT NULL DEFAULT 'sam3',
    base_sha256          TEXT NOT NULL DEFAULT '',
    artifact_type        TEXT NOT NULL DEFAULT 'delta',  -- base|delta
    delta_path           TEXT DEFAULT '',
    delta_sha256         TEXT DEFAULT '',
    delta_bytes          INTEGER NOT NULL DEFAULT 0,
    trainable_params     INTEGER NOT NULL DEFAULT 0,
    classes_json         TEXT NOT NULL DEFAULT '[]',
    prompt_map_json      TEXT NOT NULL DEFAULT '{}',
    domain_tags_json     TEXT NOT NULL DEFAULT '[]',
    calibrated_thresholds_json TEXT NOT NULL DEFAULT '{}',
    metrics_json         TEXT NOT NULL DEFAULT '{}',
    status               TEXT NOT NULL DEFAULT 'adopted',
    scope                TEXT NOT NULL DEFAULT 'project',
    source_json          TEXT NOT NULL DEFAULT '{}',
    manifest_json        TEXT NOT NULL DEFAULT '{}',
    created_at           REAL NOT NULL,
    updated_at           REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS project_model_binding (
    project_id         TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    class_name         TEXT NOT NULL DEFAULT '*',
    model_id           TEXT NOT NULL,
    threshold          REAL NOT NULL DEFAULT 0.35,
    source             TEXT NOT NULL DEFAULT 'provisional',
    reason             TEXT NOT NULL DEFAULT '',
    evaluated_at       REAL,
    fallback_model_id  TEXT,
    updated_at         REAL NOT NULL,
    PRIMARY KEY (project_id, class_name)
);
CREATE TABLE IF NOT EXISTS model_binding_history (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id         TEXT NOT NULL,
    class_name         TEXT NOT NULL DEFAULT '*',
    from_model_id      TEXT,
    to_model_id        TEXT NOT NULL,
    from_threshold     REAL,
    to_threshold       REAL,
    source             TEXT NOT NULL DEFAULT 'manual',
    reason             TEXT NOT NULL DEFAULT '',
    created_at         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_binding_history_project
    ON model_binding_history(project_id, created_at);
CREATE TABLE IF NOT EXISTS model_eval_run (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id           TEXT NOT NULL,
    project_id         TEXT NOT NULL,
    class_name         TEXT NOT NULL DEFAULT '',
    probe_ids_json     TEXT NOT NULL DEFAULT '[]',
    ap50               REAL,
    f1                 REAL,
    threshold          REAL,
    passed             INTEGER NOT NULL DEFAULT 0,
    details_json       TEXT NOT NULL DEFAULT '{}',
    created_at         REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS model_usage_stat (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id         TEXT NOT NULL,
    class_name         TEXT NOT NULL DEFAULT '',
    model_id           TEXT NOT NULL,
    metric             TEXT NOT NULL,
    value              REAL NOT NULL DEFAULT 0,
    sample_count       INTEGER NOT NULL DEFAULT 0,
    updated_at         REAL NOT NULL
);

-- 阶段 2：影子路由（只记录推荐，不改绑定）
CREATE TABLE IF NOT EXISTS routing_run (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id         TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    trigger            TEXT NOT NULL DEFAULT 'manual',
    state              TEXT NOT NULL DEFAULT 'queued', -- queued|running|done|failed
    stage              TEXT NOT NULL DEFAULT '',
    result_json        TEXT NOT NULL DEFAULT '{}',
    error              TEXT NOT NULL DEFAULT '',
    created_at         REAL NOT NULL,
    started_at         REAL,
    finished_at        REAL
);
CREATE INDEX IF NOT EXISTS idx_routing_run_project ON routing_run(project_id, id DESC);
CREATE TABLE IF NOT EXISTS routing_candidate (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id             INTEGER NOT NULL REFERENCES routing_run(id) ON DELETE CASCADE,
    model_id           TEXT NOT NULL,
    class_ok           INTEGER NOT NULL DEFAULT 0,
    embedding_score    REAL,
    margin             REAL,
    top1_rate          REAL,
    semantic_pass      INTEGER NOT NULL DEFAULT 0,
    probe_ap50         REAL,
    probe_f1           REAL,
    probe_threshold    REAL,
    decision           TEXT NOT NULL DEFAULT 'insufficient_evidence',
    reason             TEXT NOT NULL DEFAULT '',
    details_json       TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_routing_candidate_run ON routing_candidate(run_id);
-- 阶段 3：全局自动路由运行期开关（key/value）
CREATE TABLE IF NOT EXISTS model_memory_setting (
    key            TEXT PRIMARY KEY,
    value_json     TEXT NOT NULL DEFAULT 'null',
    updated_at     REAL NOT NULL
);
-- 阶段 4：自动训练任务与共享审计
CREATE TABLE IF NOT EXISTS training_run (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id         TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    class_name         TEXT NOT NULL DEFAULT '*',
    classes_json       TEXT NOT NULL DEFAULT '[]',
    state              TEXT NOT NULL DEFAULT 'queued', -- queued|running|done|failed
    trigger            TEXT NOT NULL DEFAULT 'manual',
    data_fingerprint   TEXT NOT NULL DEFAULT '',
    manifest_path      TEXT NOT NULL DEFAULT '',
    config_json        TEXT NOT NULL DEFAULT '{}',
    metrics_json       TEXT NOT NULL DEFAULT '{}',
    progress_json      TEXT NOT NULL DEFAULT '{}',
    model_id           TEXT NOT NULL DEFAULT '',
    gate_passed        INTEGER NOT NULL DEFAULT 0,
    error              TEXT NOT NULL DEFAULT '',
    created_at         REAL NOT NULL,
    started_at         REAL,
    finished_at        REAL
);
CREATE INDEX IF NOT EXISTS idx_training_run_project ON training_run(project_id, id DESC);
CREATE TABLE IF NOT EXISTS model_share_event (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id           TEXT NOT NULL,
    action             TEXT NOT NULL, -- share|retract|gc
    reason             TEXT NOT NULL DEFAULT '',
    created_at         REAL NOT NULL
);

-- ------------------------------------------------------------------ --
-- v5：视频标注
-- ------------------------------------------------------------------ --

-- 视频：元数据 + 导入时确定的规范分析帧网格（所有任务共用）
CREATE TABLE IF NOT EXISTS video (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id            TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    rel_path              TEXT NOT NULL,
    abs_path              TEXT NOT NULL,
    width                 INTEGER NOT NULL DEFAULT 0,
    height                INTEGER NOT NULL DEFAULT 0,
    fps                   REAL NOT NULL DEFAULT 0,
    duration              REAL NOT NULL DEFAULT 0,
    frame_count           INTEGER NOT NULL DEFAULT 0,
    rotation              INTEGER NOT NULL DEFAULT 0,
    codec                 TEXT DEFAULT '',
    container             TEXT DEFAULT '',
    size_bytes            INTEGER NOT NULL DEFAULT 0,
    mtime                 REAL NOT NULL DEFAULT 0,
    sha1                  TEXT DEFAULT '',
    analysis_fps          REAL NOT NULL DEFAULT 0,
    analysis_width        INTEGER NOT NULL DEFAULT 0,
    analysis_height       INTEGER NOT NULL DEFAULT 0,
    analysis_frame_count  INTEGER NOT NULL DEFAULT 0,
    start_sec             REAL NOT NULL DEFAULT 0,
    end_sec               REAL,
    max_frames            INTEGER NOT NULL DEFAULT 0,
    proxy_path            TEXT DEFAULT '',
    proxy_state           TEXT NOT NULL DEFAULT '',   -- ''|pending|ready|failed
    proxy_error           TEXT DEFAULT '',
    thumb_path            TEXT DEFAULT '',
    status                TEXT NOT NULL DEFAULT 'unlabeled',
    split                 TEXT DEFAULT '',
    review_score          REAL NOT NULL DEFAULT 0,
    error                 TEXT DEFAULT '',
    created_at            REAL NOT NULL,
    updated_at            REAL NOT NULL,
    UNIQUE (project_id, rel_path)
);
CREATE INDEX IF NOT EXISTS idx_video_project ON video(project_id, id);

-- 视频轨道（一条轨道跨帧，由 SAM3 obj_id 或人工提示产生）
CREATE TABLE IF NOT EXISTS video_track (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id      INTEGER NOT NULL REFERENCES video(id) ON DELETE CASCADE,
    class_id      INTEGER NOT NULL REFERENCES class_label(id) ON DELETE CASCADE,
    track_key     TEXT NOT NULL,
    task_id       TEXT REFERENCES task(id) ON DELETE SET NULL,
    source        TEXT NOT NULL DEFAULT 'auto',   -- auto|manual|edited|verified|imported
    prompt        TEXT DEFAULT '',
    model         TEXT DEFAULT '',
    prompt_frame  INTEGER NOT NULL DEFAULT 0,
    score         REAL NOT NULL DEFAULT 0,
    start_frame   INTEGER NOT NULL DEFAULT 0,
    end_frame     INTEGER NOT NULL DEFAULT 0,
    frame_count   INTEGER NOT NULL DEFAULT 0,
    area_avg      REAL NOT NULL DEFAULT 0,
    version       INTEGER NOT NULL DEFAULT 1,
    deleted_at    REAL,
    meta_json     TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    UNIQUE (video_id, track_key)
);
CREATE INDEX IF NOT EXISTS idx_video_track_video ON video_track(video_id, deleted_at);

-- 轨道在规范分析帧上的结果；mask 为 zlib 压缩的 RLE
CREATE TABLE IF NOT EXISTS video_track_frame (
    track_id         INTEGER NOT NULL REFERENCES video_track(id) ON DELETE CASCADE,
    frame_index      INTEGER NOT NULL,
    orig_frame_index INTEGER NOT NULL DEFAULT 0,
    timestamp        REAL NOT NULL DEFAULT 0,
    bbox_x1          REAL NOT NULL DEFAULT 0,
    bbox_y1          REAL NOT NULL DEFAULT 0,
    bbox_x2          REAL NOT NULL DEFAULT 0,
    bbox_y2          REAL NOT NULL DEFAULT 0,
    area             REAL NOT NULL DEFAULT 0,
    score            REAL NOT NULL DEFAULT 0,
    polygon_json     TEXT NOT NULL DEFAULT '[]',
    mask_rle_z       BLOB,
    mask_width       INTEGER NOT NULL DEFAULT 0,
    mask_height      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (track_id, frame_index)
);
CREATE INDEX IF NOT EXISTS idx_video_frame_index
    ON video_track_frame(frame_index);

-- 视频作业：auto annotate 属于 task；人工交互新增可无 task
CREATE TABLE IF NOT EXISTS video_job (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       TEXT REFERENCES task(id) ON DELETE CASCADE,
    video_id      INTEGER NOT NULL REFERENCES video(id) ON DELETE CASCADE,
    kind          TEXT NOT NULL DEFAULT 'annotate', -- annotate|add_track
    state         TEXT NOT NULL DEFAULT 'queued',   -- queued|running|done|failed
    worker_id     TEXT DEFAULT '',
    attempts      INTEGER NOT NULL DEFAULT 0,
    lease_until   REAL,
    stage         TEXT DEFAULT '',
    progress      REAL NOT NULL DEFAULT 0,
    progress_json TEXT NOT NULL DEFAULT '{}',
    spec_json     TEXT NOT NULL DEFAULT '{}',
    result_json   TEXT NOT NULL DEFAULT '{}',
    error         TEXT DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_video_job_claim
    ON video_job(state, lease_until, id);
CREATE INDEX IF NOT EXISTS idx_video_job_task
    ON video_job(task_id, state);
CREATE INDEX IF NOT EXISTS idx_video_job_video
    ON video_job(video_id, id);

-- ------------------------------------------------------------------ --
-- v13：Agent 自主性阶段 0——标注修订/反馈历史与策略实验账本
-- ------------------------------------------------------------------ --

-- 一次标注内容变化（人工保存、自动回写、对比采用、帧编辑等）。
-- before_json / after_json 保存逻辑标注快照（不含原始 mask 像素）；
-- video 自动轨道替换只保存轨道摘要，避免在大视频上复制逐帧 mask。
CREATE TABLE IF NOT EXISTS annotation_revision (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    media_type    TEXT NOT NULL DEFAULT 'image',       -- image|video
    target_type   TEXT NOT NULL DEFAULT 'image',       -- image|video_frame|video_track|video|project
    image_id      INTEGER REFERENCES image(id) ON DELETE CASCADE,
    video_id      INTEGER REFERENCES video(id) ON DELETE CASCADE,
    frame_index   INTEGER,
    operation     TEXT NOT NULL DEFAULT '',
    actor         TEXT NOT NULL DEFAULT 'system',      -- api|agent|worker|import|comparison|quality|system
    task_id       TEXT,
    session_id    TEXT,
    review_id     INTEGER,
    change_set_id TEXT,                                -- 阶段 1 ChangeSet 预留
    reason_code   TEXT NOT NULL DEFAULT '',
    note          TEXT NOT NULL DEFAULT '',
    before_json   TEXT NOT NULL DEFAULT '{}',
    after_json    TEXT NOT NULL DEFAULT '{}',
    diff_json     TEXT NOT NULL DEFAULT '{}',
    meta_json     TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_revision_project
    ON annotation_revision(project_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_revision_image
    ON annotation_revision(image_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_revision_video
    ON annotation_revision(video_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_revision_task
    ON annotation_revision(task_id, id DESC);

-- 人工/复核产生的语义反馈。diff 派生反馈按「一次修订 + 一个 kind」聚合，
-- count 表示该 kind 的实例数；examples 在 payload_json。
CREATE TABLE IF NOT EXISTS annotation_feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    media_type    TEXT NOT NULL DEFAULT 'image',
    target_type   TEXT NOT NULL DEFAULT 'image',
    image_id      INTEGER REFERENCES image(id) ON DELETE CASCADE,
    video_id      INTEGER REFERENCES video(id) ON DELETE CASCADE,
    frame_index   INTEGER,
    revision_id   INTEGER REFERENCES annotation_revision(id) ON DELETE SET NULL,
    task_id       TEXT,
    review_id     INTEGER,
    class_id      INTEGER,
    from_class_id INTEGER,
    kind          TEXT NOT NULL,   -- missed_detection|false_positive|class_confusion|boundary_adjust|box_adjust|confirmed|marked_fixed|ignored|note|other
    count         INTEGER NOT NULL DEFAULT 1,
    source        TEXT NOT NULL DEFAULT 'auto_diff', -- auto_diff|review|explicit
    reason_code   TEXT NOT NULL DEFAULT '',
    note          TEXT NOT NULL DEFAULT '',
    payload_json  TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_project
    ON annotation_feedback(project_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_task
    ON annotation_feedback(task_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_kind
    ON annotation_feedback(project_id, kind);
CREATE INDEX IF NOT EXISTS idx_feedback_image
    ON annotation_feedback(image_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_video
    ON annotation_feedback(video_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_revision
    ON annotation_feedback(revision_id);

-- 策略实验账本：每个任务一份，记录参数、样本范围、进度/结果与人工反馈。
-- 阶段 0 只负责任务级记录，后续 ChangeSet 试点可扩展 trial_kind。
CREATE TABLE IF NOT EXISTS strategy_trial (
    task_id              TEXT PRIMARY KEY,
    project_id           TEXT NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    media_type           TEXT NOT NULL DEFAULT 'image',
    trial_kind           TEXT NOT NULL DEFAULT 'task', -- task|pilot|reannotation
    intent               TEXT NOT NULL DEFAULT '',
    name                 TEXT NOT NULL DEFAULT '',
    model_id             TEXT NOT NULL DEFAULT '',
    threshold_source     TEXT NOT NULL DEFAULT '',
    spec_json            TEXT NOT NULL DEFAULT '{}',
    strategy_json        TEXT NOT NULL DEFAULT '{}',
    sample_json          TEXT NOT NULL DEFAULT '{}',
    state                TEXT NOT NULL DEFAULT 'pending',
    total                INTEGER NOT NULL DEFAULT 0,
    done                 INTEGER NOT NULL DEFAULT 0,
    failed               INTEGER NOT NULL DEFAULT 0,
    stats_json           TEXT NOT NULL DEFAULT '{}',
    revision_stats_json  TEXT NOT NULL DEFAULT '{}',
    feedback_stats_json  TEXT NOT NULL DEFAULT '{}',
    error                TEXT NOT NULL DEFAULT '',
    started_at           REAL,
    finished_at          REAL,
    created_at           REAL NOT NULL,
    updated_at           REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trial_project
    ON strategy_trial(project_id, created_at DESC);
"""


# --------------------------------------------------------------------------- #
# 连接管理
# --------------------------------------------------------------------------- #

def _db_file() -> Path:
    return get_config().db_path


# 只读查询复用线程内连接：数据盘在 FUSE 上，每次 sqlite3.connect + PRAGMA
# 实测约 8ms（单条 SELECT 只要 0.1ms）。读接口（图片列表/标注/缩略图）每个
# 请求有 2~5 次查询，反复开连接会白白吃掉几十毫秒。WAL 下复用只读连接
# 每次执行 SELECT 都能看到最新已提交数据；写连接仍然短连接/事务，不改。
_READ_LOCAL = threading.local()


def _readonly_conn(path: Path) -> sqlite3.Connection:
    key = str(path)
    cached = getattr(_READ_LOCAL, "entry", None)
    if cached is not None:
        conn_key, conn = cached
        if conn_key == key:
            try:
                if not conn.in_transaction:
                    return conn
            except Exception:  # noqa: BLE001 - 连接已失效则重建
                pass
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
        _READ_LOCAL.entry = None
    uri = f"file:{path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    _READ_LOCAL.entry = (key, conn)
    return conn


@contextlib.contextmanager
def connect(readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """打开数据库连接。

    读连接（``readonly=True``）按线程+库路径复用，避免 FUSE 上每次查询
    8ms 的打开/PRAGMA 开销；写连接仍是短连接 + 显式事务，保证隔离级别。
    """
    path = _db_file()
    if readonly:
        yield _readonly_conn(path)
        return
    uri = f"file:{path}"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        # WAL 是持久属性，但每次连接设一遍无害且能覆盖新库
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def transaction(immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """写事务：正常提交，异常回滚。

    ``immediate=True`` 用 `BEGIN IMMEDIATE` 一开始就拿写锁，适合
    「先读再写」的原子操作（例如取走待确认卡片）。默认的延迟事务在两个
    连接同时读、再同时升级写锁时，后一个可能拿到 SQLITE_BUSY_SNAPSHOT。
    """
    with connect() as conn:
        try:
            if immediate:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _migrate(conn: sqlite3.Connection) -> None:
    """把旧库逐版本补齐到当前 SCHEMA_VERSION。

    注意：新列的索引必须**在 ALTER TABLE 之后**创建，
    否则旧库执行 SCHEMA 时会因列不存在而直接启动失败。
    """
    annotation_cols = _table_columns(conn, "annotation")
    for name, decl in (
        ("import_id", "TEXT"),
        ("external_id", "TEXT"),
        ("external_class", "TEXT"),
    ):
        if name not in annotation_cols:
            try:
                conn.execute(f"ALTER TABLE annotation ADD COLUMN {name} {decl}")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc):
                    raise

    task_cols = _table_columns(conn, "task")
    if "comparison_id" not in task_cols:
        try:
            conn.execute("ALTER TABLE task ADD COLUMN comparison_id TEXT")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc):
                raise
    if "model_id" not in task_cols:
        try:
            conn.execute("ALTER TABLE task ADD COLUMN model_id TEXT NOT NULL DEFAULT ''")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc):
                raise

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_annotation_import "
        "ON annotation(import_id) WHERE import_id IS NOT NULL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_task_comparison "
        "ON task(comparison_id) WHERE comparison_id IS NOT NULL"
    )

    # v4：agent 会话摘要字段
    session_cols = _table_columns(conn, "agent_session")
    for name, decl in (
        ("summary_text", "TEXT NOT NULL DEFAULT ''"),
        ("summary_upto_id", "INTEGER NOT NULL DEFAULT 0"),
        ("summary_updated_at", "REAL NOT NULL DEFAULT 0"),
        ("mode", "TEXT NOT NULL DEFAULT 'manual'"),
        ("auto_wait_json", "TEXT"),
    ):
        if name not in session_cols:
            try:
                conn.execute(f"ALTER TABLE agent_session ADD COLUMN {name} {decl}")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc):
                    raise

    # v5：视频项目/任务标记（新表由 SCHEMA 的 CREATE TABLE IF NOT EXISTS 建好）
    project_cols = _table_columns(conn, "project")
    if "media_type" not in project_cols:
        try:
            conn.execute("ALTER TABLE project ADD COLUMN media_type TEXT NOT NULL DEFAULT 'image'")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc):
                raise
    task_cols = _table_columns(conn, "task")
    if "media_type" not in task_cols:
        try:
            conn.execute("ALTER TABLE task ADD COLUMN media_type TEXT NOT NULL DEFAULT 'image'")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc):
                raise


    # v9：项目级多类训练任务覆盖类别；v10：训练进度（阶段/步数/百分比）
    if "training_run" in {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}:
        training_cols = _table_columns(conn, "training_run")
        for name, decl in (
            ("classes_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("progress_json", "TEXT NOT NULL DEFAULT '{}'"),
        ):
            if name not in training_cols:
                try:
                    conn.execute(
                        f"ALTER TABLE training_run ADD COLUMN {name} {decl}"
                    )
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc):
                        raise


def init_db() -> None:
    """建表 + 迁移（幂等）。

    `executescript` 会隐式提交，因此不能把它和后续 ALTER 当成一个可回滚事务；
    `user_version` 只在全部迁移成功后才写，失败时下次启动会重试。
    """
    with transaction() as conn:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"数据库版本 {version} 高于当前程序支持的 {SCHEMA_VERSION}，"
                "请使用更新版本的 Annotate_ag，避免旧代码写坏新库。"
            )
        conn.executescript(SCHEMA)
        _migrate(conn)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


# --------------------------------------------------------------------------- #
# 便捷查询
# --------------------------------------------------------------------------- #

def query_all(sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
    with connect(readonly=True) as conn:
        return list(conn.execute(sql, tuple(params)))


def query_one(sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
    with connect(readonly=True) as conn:
        return conn.execute(sql, tuple(params)).fetchone()


def query_scalar(sql: str, params: Iterable[Any] = (), default: Any = None) -> Any:
    row = query_one(sql, params)
    if row is None:
        return default
    return row[0]


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    """执行写语句，返回 lastrowid。"""
    with transaction() as conn:
        cur = conn.execute(sql, tuple(params))
        return cur.lastrowid or 0


def executemany(sql: str, seq: Iterable[Iterable[Any]]) -> None:
    with transaction() as conn:
        conn.executemany(sql, [tuple(p) for p in seq])


def insert(table: str, values: dict[str, Any]) -> int:
    cols = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    return execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(values.values()))


def update(table: str, values: dict[str, Any], where: str, params: Iterable[Any]) -> int:
    if not values:
        return 0
    sets = ", ".join(f"{k} = ?" for k in values)
    with transaction() as conn:
        cur = conn.execute(
            f"UPDATE {table} SET {sets} WHERE {where}", [*values.values(), *params]
        )
        return cur.rowcount


def row_to_dict(row: sqlite3.Row | None, json_fields: Iterable[str] = ()) -> dict[str, Any] | None:
    """Row -> dict，顺带把 JSON 字段解出来。"""
    if row is None:
        return None
    d = dict(row)
    for f in json_fields:
        if f in d and isinstance(d[f], str):
            try:
                d[f] = json.loads(d[f])
            except (json.JSONDecodeError, TypeError):
                pass
    return d


def rows_to_dicts(rows: Iterable[sqlite3.Row], json_fields: Iterable[str] = ()) -> list[dict[str, Any]]:
    return [row_to_dict(r, json_fields) for r in rows]  # type: ignore[misc]


def now() -> float:
    return time.time()


# --------------------------------------------------------------------------- #
# 事件（供 WebSocket 推送 / 断线重放）
# --------------------------------------------------------------------------- #

def emit_event(kind: str, payload: dict[str, Any], *,
               task_id: str | None = None, session_id: str | None = None) -> int:
    return insert("event", {
        "task_id": task_id,
        "session_id": session_id,
        "kind": kind,
        "payload_json": json.dumps(payload, ensure_ascii=False),
        "created_at": now(),
    })


def events_since(task_id: str, after_id: int = 0, limit: int = 500) -> list[dict[str, Any]]:
    rows = query_all(
        "SELECT * FROM event WHERE task_id = ? AND id > ? ORDER BY id LIMIT ?",
        (task_id, after_id, limit),
    )
    return rows_to_dicts(rows, json_fields=["payload_json"])


def session_events_since(session_id: str, after_id: int = 0, limit: int = 500) -> list[dict[str, Any]]:
    rows = query_all(
        "SELECT * FROM event WHERE session_id = ? AND id > ? ORDER BY id LIMIT ?",
        (session_id, after_id, limit),
    )
    return rows_to_dicts(rows, json_fields=["payload_json"])
