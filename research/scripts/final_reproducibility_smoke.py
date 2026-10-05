#!/usr/bin/env python3
"""Minimal reproducibility smoke without 32B models or retraining."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    report: dict = {"steps": []}
    # 1. Validate existing diversity scenarios (no LLM)
    corp = ROOT / "research/necessity_v21_ml1m_diversity/scenarios.jsonl"
    if not corp.exists():
        report["RESOURCE_REPRODUCIBILITY"] = "FAIL"
        report["reason"] = "missing diversity corpus"
        print(json.dumps(report, indent=2))
        return 1
    r = subprocess.run(
        [sys.executable, "-m", "agentfairbench.cli", "validate", "--scenarios", str(corp)],
        cwd=str(ROOT),
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
    )
    report["steps"].append({"validate_diversity": r.returncode, "stdout_tail": r.stdout[-200:]})

    # 2. Run unit smoke tests
    r2 = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_e2e_smoke.py", "tests/test_cli.py", "-q", "--tb=no"],
        cwd=str(ROOT),
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
    )
    report["steps"].append({"pytest_smoke": r2.returncode, "out": r2.stdout[-300:]})

    # 3. Construct gate on frozen diversity corpus (no LLM)
    r3 = subprocess.run(
        [
            sys.executable,
            "research/scripts/final_n2_constraint_family_gates.py",
            "--corpus",
            str(corp),
            "--family",
            "C-DIVERSITY",
            "--output",
            str(ROOT / "research/tables/constraint_generalization/n2_diversity_gates_smoke_repro.json"),
        ],
        cwd=str(ROOT),
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
    )
    report["steps"].append({"diversity_gates": r3.returncode})

    ok = r.returncode == 0 and r2.returncode == 0
    report["RESOURCE_REPRODUCIBILITY"] = "PASS" if ok else "PARTIAL_PASS"
    out = ROOT / "research/tables/final_submission/reproducibility_smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
