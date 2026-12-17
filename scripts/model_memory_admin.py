#!/usr/bin/env python
"""模型记忆阶段 1 管理工具：登记基座、导入 safetensors delta、手动绑定/回滚。

在 drop 环境运行（转换 legacy .pt 需要 torch/safetensors）：
  python scripts/model_memory_admin.py init-base
  python scripts/model_memory_admin.py import-delta --model-id ... --source ...
  python scripts/model_memory_admin.py bind --project-id ... --model-id ...
  python scripts/model_memory_admin.py rollback --project-id ...
  python scripts/model_memory_admin.py list
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "backend", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from annotate_ag import db  # noqa: E402
from annotate_ag.services import model_registry as mr  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-base")
    p = sub.add_parser("import-delta")
    p.add_argument("--model-id", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--class", dest="classes", action="append", default=[])
    p.add_argument("--prompt", action="append", default=[], help="class=prompt")
    p.add_argument("--threshold", action="append", default=[], help="class=threshold")
    p.add_argument("--domain-tag", action="append", default=[])
    p.add_argument("--status", default="candidate")
    p.add_argument("--scope", default="project")
    p.add_argument("--reason", default="")
    p = sub.add_parser("bind")
    p.add_argument("--project-id", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--class-name", default="*")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--reason", default="")
    p = sub.add_parser("rollback")
    p.add_argument("--project-id", required=True)
    p.add_argument("--class-name", default="*")
    p.add_argument("--reason", default="")
    p = sub.add_parser("list")
    p.add_argument("--project-id", dest="list_project")
    args = parser.parse_args()

    db.init_db()
    root = mr.registry_root_from_config()
    if args.cmd == "init-base":
        manifest = mr.ensure_base()
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.cmd == "import-delta":
        prompt_map = {}
        for item in args.prompt:
            k, _, v = item.partition("=")
            prompt_map[k] = v or k
        thresholds = {}
        for item in args.threshold:
            k, _, v = item.partition("=")
            thresholds[k] = float(v)
        manifest = mr.import_delta(root, args.model_id, Path(args.source), {
            "classes": args.classes or list(prompt_map),
            "prompt_map": prompt_map,
            "calibrated_thresholds": thresholds,
            "domain_tags": args.domain_tag,
            "status": args.status,
            "scope": args.scope,
            "source": {"reason": args.reason},
        })
        mr.sync_artifact(manifest)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.cmd == "bind":
        print(json.dumps(mr.bind_model(
            args.project_id, args.model_id, class_name=args.class_name,
            threshold=args.threshold, source="manual", reason=args.reason,
        ), ensure_ascii=False, indent=2))
    elif args.cmd == "rollback":
        print(json.dumps(mr.rollback_binding(
            args.project_id, args.class_name, reason=args.reason,
        ), ensure_ascii=False, indent=2))
    elif args.cmd == "list":
        print(json.dumps({
            "registry_root": str(root),
            "models": mr.list_artifacts(),
            "bindings": mr.list_bindings(getattr(args, "list_project", None)),
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
