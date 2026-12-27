from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest


class _Cfg:
    def __init__(self, root: Path):
        self.root = root
        self.data = root / "data"
        self.data.mkdir(parents=True, exist_ok=True)

    def get(self, key: str, default=None):
        return {
            "paths.data_root": str(self.data),
            "paths.allowed_roots": [str(self.root)],
        }.get(key, default)

    @property
    def data_root(self) -> Path:
        return self.data

    @property
    def db_path(self) -> Path:
        return self.data / "annotate.db"

    @property
    def allowed_roots(self) -> list[Path]:
        return [self.root]

    def subdir(self, *parts: str) -> Path:
        p = self.data.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


V1_ANNOTATION = """
CREATE TABLE annotation (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  image_id INTEGER NOT NULL,
  class_id INTEGER NOT NULL,
  bbox_x1 REAL NOT NULL, bbox_y1 REAL NOT NULL,
  bbox_x2 REAL NOT NULL, bbox_y2 REAL NOT NULL,
  polygon_json TEXT NOT NULL DEFAULT '[]',
  mask_index INTEGER NOT NULL DEFAULT -1,
  area REAL NOT NULL DEFAULT 0, score REAL NOT NULL DEFAULT 0,
  clip_score REAL NOT NULL DEFAULT 0,
  source TEXT NOT NULL DEFAULT 'auto',
  model TEXT DEFAULT '', prompt TEXT DEFAULT '',
  version INTEGER NOT NULL DEFAULT 1,
  deleted_at REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE task (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL, name TEXT DEFAULT '',
  spec_json TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
  total INTEGER NOT NULL DEFAULT 0, done INTEGER NOT NULL DEFAULT 0,
  failed INTEGER NOT NULL DEFAULT 0, stats_json TEXT NOT NULL DEFAULT '{}',
  error TEXT DEFAULT '', created_at REAL NOT NULL,
  started_at REAL, finished_at REAL
);
"""


def test_v1_db_migrates_to_current(tmp_path, monkeypatch):
    from annotate_ag import db

    cfg = _Cfg(tmp_path)
    # 先造一个 v1 库
    conn = sqlite3.connect(cfg.db_path)
    conn.executescript(V1_ANNOTATION)
    conn.execute(
        "INSERT INTO annotation (image_id, class_id, bbox_x1, bbox_y1, bbox_x2, "
        "bbox_y2, created_at, updated_at) VALUES (1, 2, 0, 0, 10, 10, 1, 1)"
    )
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()

    monkeypatch.setattr(db, "get_config", lambda: cfg)
    db.init_db()
    db.init_db()  # 幂等

    with db.connect(readonly=True) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(annotation)")}
        assert {"import_id", "external_id", "external_class"} <= cols
        task_cols = {r[1] for r in conn.execute("PRAGMA table_info(task)")}
        assert {"comparison_id", "model_id", "media_type"} <= task_cols
        assert conn.execute(
            "SELECT COUNT(*) FROM annotation"
        ).fetchone()[0] == 1
        indexes = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )}
        assert "idx_annotation_import" in indexes
        assert "idx_task_comparison" in indexes
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        assert {"label_import", "label_import_image", "comparison",
                "comparison_candidate", "comparison_item",
                "idempotency_key", "model_artifact", "project_model_binding",
                "training_run", "video", "video_track",
                "annotation_revision", "annotation_feedback",
                "strategy_trial"} <= tables
        assert conn.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
        session_cols = {
            r[1] for r in conn.execute("PRAGMA table_info(agent_session)")
        }
        assert {"summary_text", "summary_upto_id", "summary_updated_at"} <= session_cols


def test_v3_session_gains_summary_columns(tmp_path, monkeypatch):
    """v3 库升级：旧会话保留，只补摘要字段；重复初始化幂等。"""
    from annotate_ag import db

    cfg = _Cfg(tmp_path)
    conn = sqlite3.connect(cfg.db_path)
    conn.executescript(
        """
        CREATE TABLE agent_session (
          id TEXT PRIMARY KEY,
          project_id TEXT,
          task_id TEXT,
          title TEXT DEFAULT '',
          state TEXT NOT NULL DEFAULT 'active',
          spec_json TEXT NOT NULL DEFAULT '{}',
          pending_json TEXT,
          created_at REAL NOT NULL,
          updated_at REAL NOT NULL
        );
        INSERT INTO agent_session (id, title, created_at, updated_at)
        VALUES ('old-session', '旧会话', 1, 1);
        """
    )
    conn.execute("PRAGMA user_version = 3")
    conn.commit()
    conn.close()

    monkeypatch.setattr(db, "get_config", lambda: cfg)
    db.init_db()
    db.init_db()

    with db.connect(readonly=True) as conn:
        row = conn.execute(
            "SELECT title, summary_text, summary_upto_id, summary_updated_at, "
            "mode, auto_wait_json "
            "FROM agent_session WHERE id = 'old-session'"
        ).fetchone()
        assert row["title"] == "旧会话"
        assert row["summary_text"] == ""
        assert row["summary_upto_id"] == 0
        assert row["summary_updated_at"] == 0
        assert row["mode"] == "manual"
        assert row["auto_wait_json"] is None


def test_v9_training_run_gains_progress_column(tmp_path, monkeypatch):
    """v9 库升级：已有 training_run 补 progress_json，不丢历史记录。"""
    from annotate_ag import db

    cfg = _Cfg(tmp_path)
    conn = sqlite3.connect(cfg.db_path)
    conn.executescript(
        """
        CREATE TABLE training_run (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          project_id TEXT NOT NULL,
          class_name TEXT NOT NULL DEFAULT '*',
          state TEXT NOT NULL DEFAULT 'queued',
          trigger TEXT NOT NULL DEFAULT 'manual',
          data_fingerprint TEXT NOT NULL DEFAULT '',
          manifest_path TEXT NOT NULL DEFAULT '',
          config_json TEXT NOT NULL DEFAULT '{}',
          metrics_json TEXT NOT NULL DEFAULT '{}',
          model_id TEXT NOT NULL DEFAULT '',
          gate_passed INTEGER NOT NULL DEFAULT 0,
          error TEXT NOT NULL DEFAULT '',
          created_at REAL NOT NULL,
          started_at REAL,
          finished_at REAL
        );
        INSERT INTO training_run (project_id, state, created_at)
        VALUES ('p1', 'done', 1);
        """
    )
    conn.execute("PRAGMA user_version = 9")
    conn.commit()
    conn.close()

    monkeypatch.setattr(db, "get_config", lambda: cfg)
    db.init_db()
    db.init_db()

    with db.connect(readonly=True) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(training_run)")}
        assert {"classes_json", "progress_json"} <= cols
        row = conn.execute(
            "SELECT state, progress_json FROM training_run WHERE project_id='p1'"
        ).fetchone()
        assert row["state"] == "done" and row["progress_json"] == "{}"


def test_newer_db_version_is_rejected(tmp_path, monkeypatch):
    from annotate_ag import db

    cfg = _Cfg(tmp_path)
    conn = sqlite3.connect(cfg.db_path)
    conn.executescript(V1_ANNOTATION)
    conn.execute(f"PRAGMA user_version = {db.SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()

    monkeypatch.setattr(db, "get_config", lambda: cfg)
    with pytest.raises(RuntimeError, match="高于当前程序支持"):
        db.init_db()
