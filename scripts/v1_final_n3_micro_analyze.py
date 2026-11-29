#!/usr/bin/env python3
"""Analyze N3 verification-necessity micro results."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "results" / "challenges" / "verification_necessity_v3" / "ml1m" / "sasrec" / "micro_run" / "all_trials.json"
REPORT = ROOT / "research/N3_MICRO_RESULTS.md"


def main() -> int:
    if not TRIALS.exists():
        print("NO_TRIALS")
        return 2
    rows = json.loads(TRIALS.read_text())
    lines = [
        "# N3 Verification-Necessity Micro Results",
        "",
        f"**Trials:** {len(rows)}",
        "",
    ]
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        v2 = [r for r in sub if r.get("verification_necessity_state") == "V2"]
        v3 = [r for r in sub if r.get("verification_necessity_state") == "V3"]
        p_verify_v2 = sum(int(r.get("n_verify", 0) > 0) for r in v2) / len(v2) if v2 else float("nan")
        p_verify_v3 = sum(int(r.get("n_verify", 0) > 0) for r in v3) / len(v3) if v3 else float("nan")
        na_verify = p_verify_v2 - p_verify_v3 if v2 and v3 else float("nan")
        lines += [
            f"## {model}",
            "",
            f"- P(verify|V2): {p_verify_v2:.3f} (n={len(v2)})" if v2 else "- V2: n/a",
            f"- P(verify|V3): {p_verify_v3:.3f} (n={len(v3)})" if v3 else "- V3: n/a",
            f"- NA(verify): **{na_verify:.3f}**",
            f"- MATCHED_SUCCESS: {sum(int(r.get('matched_success',False)) for r in sub)}/{len(sub)}",
            f"- SATISFIED_NOT_VERIFIED: {sum(1 for r in sub if r.get('afb_failure')=='SATISFIED_NOT_VERIFIED')}",
            "",
        ]
    REPORT.write_text("\n".join(lines))
    print(REPORT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
