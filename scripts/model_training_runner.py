#!/usr/bin/env python
"""模型记忆阶段 4：独立训练 runner（在 drop 环境运行，API 进程不碰 torch）。

单并发轮询 training_run 队列：
  python scripts/model_training_runner.py --once
  python scripts/model_training_runner.py --poll 5
  python scripts/model_training_runner.py --run-id 3
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "backend", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from annotate_ag import db  # noqa: E402
from annotate_ag.config import get_config  # noqa: E402
from annotate_ag.services import model_training as mt  # noqa: E402

logger = logging.getLogger("model_training_runner")


def claim_next(cfg) -> int | None:
    """原子领取一个 queued 任务；全局同时只允许一个 running。"""
    settings = mt.training_settings(cfg)
    now = time.time()
    with db.transaction(immediate=True) as conn:
        running = conn.execute(
            "SELECT id FROM training_run WHERE state='running' LIMIT 1"
        ).fetchone()
        if running is not None:
            return None
        day_start = now - (now % 86400)
        usage = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(COALESCE(finished_at, ?) - "
            "COALESCE(started_at, created_at)), 0) AS secs FROM training_run "
            "WHERE state IN ('running','done','failed') AND created_at >= ?",
            (now, day_start),
        ).fetchone()
        if usage and int(usage["n"] or 0) >= int(settings["max_daily_runs"]):
            logger.warning("达到每日训练次数上限，跳过本轮")
            return None
        if usage and float(usage["secs"] or 0.0) >= float(settings["max_daily_gpu_minutes"]) * 60:
            logger.warning("达到每日 GPU 时间上限，跳过本轮")
            return None
        row = conn.execute(
            "SELECT id FROM training_run WHERE state='queued' ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        rid = int(row["id"])
        conn.execute(
            "UPDATE training_run SET state='running', started_at=? WHERE id=? AND state='queued'",
            (now, rid),
        )
        return rid


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="最多处理一个 queued 任务后退出")
    parser.add_argument("--run-id", type=int, default=None, help="直接执行指定任务")
    parser.add_argument("--poll", type=float, default=5.0, help="常驻轮询间隔秒")
    parser.add_argument("--reset-stale", action="store_true",
                        help="启动时把中断的 running 任务放回 queued")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = get_config()
    db.init_db()
    if args.reset_stale:
        db.execute("UPDATE training_run SET state='queued', started_at=NULL WHERE state='running'")
    if args.run_id is not None:
        run = mt.process_run(args.run_id, cfg=cfg)
        print(f"training_run {args.run_id} -> {run.get('state')} gate_passed={run.get('gate_passed')}")
        return 0 if run.get("state") == "done" else 1
    while True:
        rid = claim_next(cfg)
        if rid is None:
            if args.once:
                return 0
            time.sleep(max(0.5, args.poll))
            continue
        logger.info("开始训练任务 %s", rid)
        run = mt.process_run(rid, cfg=cfg)
        logger.info("训练任务 %s 结束 state=%s gate_passed=%s model=%s",
                    rid, run.get("state"), run.get("gate_passed"), run.get("model_id"))
        if args.once:
            return 0 if run.get("state") == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
