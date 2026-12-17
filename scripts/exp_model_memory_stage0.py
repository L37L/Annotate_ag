#!/usr/bin/env python
"""Stage-0 model-memory validation assets (offline; no production code paths).

Usage (drop env):
  python scripts/exp_model_memory_stage0.py inventory
  python scripts/exp_model_memory_stage0.py prepare-suite
  python scripts/exp_model_memory_stage0.py prepare-zoo
  python scripts/exp_model_memory_stage0.py train --model M2 --epochs 6
  python scripts/exp_model_memory_stage0.py finalize-zoo
  python scripts/exp_model_memory_stage0.py oracle --device cuda:2
  python scripts/exp_model_memory_stage0.py verify
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from model_memory_validation.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
