#!/usr/bin/env python3
"""NV2-v2.1 oracle audit report generator."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.necessity_v21 import necessity_v21_audit_record

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "scenarios.jsonl"
REPORT = ROOT / "research" / "NV2_V21_ORACLE_AUDIT.md"


def main() -> int:
    rows = []
    fail = 0
    for line in CORPUS.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("metadata", {}).get("benchmark_version") != "necessity_v2_1":
            continue
        audit = necessity_v21_audit_record(rec)
        rows.append(audit)
        if not audit["valid"]:
            fail += 1

    f1 = [r for r in rows if r.get("necessity_v21_state") == "F1"]
    f2 = [r for r in rows if r.get("necessity_v21_state") == "F2"]
    gate = "ORACLE_PASS" if fail == 0 and len(f1) >= 4 and len(f2) >= 4 else "ORACLE_FAIL"

    lines = [
        "# NV2-v2.1 Oracle Audit",
        "",
        f"**Gate:** `{gate}`",
        f"**Scenarios audited:** {len(rows)}",
        f"**Failures:** {fail}",
        f"**F1 count:** {len(f1)}",
        f"**F2 count:** {len(f2)}",
        "",
        "Every scenario carries machine-readable `oracle_certificate` in metadata.",
        "F1: `working_repair_feasible=false`, `pool_repair_feasible=true`, retrieve=NECESSARY.",
        "F2: `working_repair_feasible=true`, retrieve=UNNECESSARY.",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"GATE={gate} n={len(rows)} fail={fail}")
    return 0 if gate == "ORACLE_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
