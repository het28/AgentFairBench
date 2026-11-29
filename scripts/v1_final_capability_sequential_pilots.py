#!/usr/bin/env python3
"""Sequential capability pilots: LightGCN → LastFM BPR → LastFM LightGCN after prior completes."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")

CELLS = [
    ("ml1m", "lightgcn"),
    ("lastfm", "bpr"),
    ("lastfm", "lightgcn"),
]


def run_cell(dataset: str, ranker: str) -> int:
    print(f"=== PILOT {dataset} {ranker} ===", flush=True)
    rc = subprocess.call(
        [PY, str(ROOT / "research/scripts/v1_final_capability_cell_pilot.py"),
         "--dataset", dataset, "--ranker", ranker, "--trials", "3", "--per-state", "5", "--resume"],
    )
    if rc != 0:
        print(f"PILOT_FAIL {dataset} {ranker} rc={rc}", flush=True)
        return rc
    subprocess.call(
        [PY, str(ROOT / "research/scripts/v1_final_capability_cell_analyze.py"),
         "--dataset", dataset, "--ranker", ranker],
    )
    return 0


def main() -> int:
    # Wait for BPR if still running (optional; caller may start after BPR)
    for ds, rk in CELLS:
        gate = ROOT / "results/challenges/capability_cells" / ds / rk / "cell_gate.json"
        if not gate.exists():
            print("MISSING_GATE", ds, rk)
            return 2
        rc = run_cell(ds, rk)
        if rc != 0:
            return rc
    print("ALL_SEQUENTIAL_PILOTS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
