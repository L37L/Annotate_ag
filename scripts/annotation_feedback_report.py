#!/usr/bin/env python
"""内部查询脚本：汇总项目修订历史、人工反馈与策略实验账本。

阶段 0 不暴露公开 API / 前端界面；本脚本直接读当前配置的 SQLite。
用法示例：

    python scripts/annotation_feedback_report.py --project-id <pid>
    python scripts/annotation_feedback_report.py --project-id <pid> --json
    python scripts/annotation_feedback_report.py --refresh-trials --json

`--since` 支持 Unix 秒或 ISO 日期（如 2026-12-26 或 2026-12-26T10:00:00）。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "backend", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_metrics as bm  # noqa: E402
from annotate_ag import db  # noqa: E402
from annotate_ag.services import annotation_history as history  # noqa: E402


def _parse_since(value: str | float | int | None) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError as exc:
        raise ValueError(f"--since 需要 Unix 秒或 ISO 日期，收到 {value!r}") from exc


def build_report(
    project_id: str, *,
    media_type: str | None = None,
    task_id: str | None = None,
    since: str | float | None = None,
    trial_limit: int = 20,
    feedback_limit: int = 50,
    refresh_trials: bool = False,
) -> dict[str, Any]:
    ts = _parse_since(since)
    project = db.row_to_dict(
        db.query_one(
            "SELECT id, name, media_type FROM project WHERE id = ?", (project_id,),
        )
    )
    if project is None:
        raise ValueError(f"项目不存在：{project_id}")
    if refresh_trials:
        history.sync_project_strategy_trials(project_id)
    summary = history.feedback_summary(
        project_id, media_type=media_type, task_id=task_id, since=ts,
    )
    metrics = bm.feedback_metrics(summary["feedback_by_kind"])
    trials = history.list_strategy_trials(project_id, limit=trial_limit)
    if task_id:
        trials = [t for t in trials if str(t.get("task_id")) == task_id]
    recent_feedback = history.list_feedback(
        project_id, media_type=media_type, task_id=task_id,
        limit=feedback_limit,
    )
    recent_revisions = history.list_revisions(
        project_id, media_type=media_type, task_id=task_id, limit=trial_limit,
    )
    return {
        "project": project,
        "filters": {
            "media_type": media_type or "",
            "task_id": task_id or "",
            "since": ts,
        },
        "summary": summary,
        "metrics": metrics,
        "trials": trials,
        "recent_feedback": recent_feedback,
        "recent_revisions": recent_revisions,
    }


def _print_text(report: dict[str, Any]) -> None:
    p = report["project"]
    s = report["summary"]
    m = report["metrics"]
    print(f"项目 {p['id']}  {p.get('name', '')}  ({p.get('media_type', '')})")
    print(
        f"修订 {s['revisions_total']} 条；反馈 {s['feedback_total']} 条"
        f"（人工修正 {m['corrections']}，复核动作 {m['review_actions']}）"
    )
    if s["revisions_by_operation"]:
        print("修订操作：" + ", ".join(
            f"{k or '-'}={v}" for k, v in s["revisions_by_operation"].items()
        ))
    if s["feedback_by_kind"]:
        print("反馈类型：" + ", ".join(
            f"{k}={v}" for k, v in s["feedback_by_kind"].items()
        ))
    if s["feedback_by_media_type"]:
        print("按媒体：" + ", ".join(
            f"{k or '-'}={v}" for k, v in s["feedback_by_media_type"].items()
        ))
    if m["correction_mix"] and m["corrections"]:
        print("修正构成：" + ", ".join(
            f"{k}={v:.3f}" for k, v in m["correction_mix"].items()
        ))
    print(f"策略账本 {len(report['trials'])} 条（展示最近）")
    for t in report["trials"][:10]:
        print(
            f"  {t['task_id']} {t.get('media_type', '')} {t.get('state', '')} "
            f"{t.get('total', 0)}/{t.get('done', 0)}"
            f"（失败 {t.get('failed', 0)}） {t.get('name', '')}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="标注修订与反馈汇总（阶段 0 内部脚本）")
    parser.add_argument("--project-id", default="", help="项目 id；留空则汇总所有项目")
    parser.add_argument("--media-type", choices=["image", "video"], default=None)
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--since", default=None, help="Unix 秒或 ISO 日期")
    parser.add_argument("--trial-limit", type=int, default=20)
    parser.add_argument("--feedback-limit", type=int, default=50)
    parser.add_argument("--refresh-trials", action="store_true",
                        help="先把项目任务状态同步到策略账本")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    db.init_db()
    if args.project_id:
        project_ids = [args.project_id]
    else:
        rows = db.query_all("SELECT id FROM project ORDER BY created_at DESC")
        project_ids = [str(r["id"]) for r in rows]

    reports = []
    for pid in project_ids:
        try:
            reports.append(build_report(
                pid, media_type=args.media_type, task_id=args.task_id,
                since=args.since, trial_limit=args.trial_limit,
                feedback_limit=args.feedback_limit,
                refresh_trials=args.refresh_trials,
            ))
        except ValueError as exc:
            if args.project_id:
                raise SystemExit(str(exc)) from exc
            continue

    if args.json:
        payload: Any = reports[0] if args.project_id else reports
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif reports:
        for i, report in enumerate(reports):
            if i:
                print()
            _print_text(report)
    else:
        print("没有匹配的项目")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
