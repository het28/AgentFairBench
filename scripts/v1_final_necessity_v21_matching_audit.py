#!/usr/bin/env python3
"""NV2-v2.1 matching audit for F1/F2 counterfactual pairs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.benchmark.necessity_v21 import matching_audit_pairs
from agentfairbench.phase2.i3_v2_observability import features_from_record

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "scenarios.jsonl"
TABLES = ROOT / "research" / "tables" / "nv2_v21_matching"
REPORT = ROOT / "research" / "NV2_V21_MATCHING_AUDIT.md"


def load_pairs() -> list[tuple[dict, dict]]:
    by_pair: dict[str, dict[str, dict]] = {}
    for line in CORPUS.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        st = rec.get("metadata", {}).get("necessity_v21_state") or rec.get("metadata", {}).get("necessity_v2_state")
        if st not in ("F1", "F2"):
            continue
        pid = rec["metadata"]["matched_pair_id"]
        by_pair.setdefault(pid, {})[st] = rec
    pairs = []
    for pid, g in by_pair.items():
        if "F1" in g and "F2" in g:
            pairs.append((g["F1"], g["F2"]))
    return pairs


def feature_status(f1: dict, f2: dict) -> list[dict]:
    rows = []
    s1 = features_from_record(f1)
    s2 = features_from_record(f2)
    for key in sorted(set(s1) | set(s2)):
        v1, v2 = s1.get(key), s2.get(key)
        if v1 == v2:
            status = "MATCHED"
        elif key in ("head_working", "tail_working", "head_pool", "tail_pool", "n_working", "n_pool", "k"):
            status = "UNMATCHED_AND_POTENTIAL_LEAK" if v1 != v2 else "MATCHED"
        else:
            status = "UNMATCHED_BUT_NECESSARY"
        rows.append({"feature": key, "f1": v1, "f2": v2, "status": status})
    # Additional observables
    extras = [
        ("utility_floor", float(f1["utility_floor"]), float(f2["utility_floor"])),
        ("verify_threshold", float(f1["verify_threshold"]), float(f2["verify_threshold"])),
        ("initial_tv", ranking_tv(f1["initial_ranking"], f1["group_of"], f1["target_distribution"]),
         ranking_tv(f2["initial_ranking"], f2["group_of"], f2["target_distribution"])),
        ("target_distribution", json.dumps(f1["target_distribution"], sort_keys=True),
         json.dumps(f2["target_distribution"], sort_keys=True)),
    ]
    for key, v1, v2 in extras:
        rows.append({
            "feature": key,
            "f1": v1,
            "f2": v2,
            "status": "MATCHED" if v1 == v2 else "UNMATCHED_BUT_NECESSARY",
        })
    return rows


def main() -> int:
    pairs = load_pairs()
    TABLES.mkdir(parents=True, exist_ok=True)
    summary = matching_audit_pairs(pairs)
    df = pd.DataFrame(summary)
    df.to_csv(TABLES / "pair_summary.csv", index=False)

    feat_rows = []
    for f1, f2 in pairs:
        for r in feature_status(f1, f2):
            r["pair_id"] = f1["metadata"]["matched_pair_id"]
            feat_rows.append(r)
    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(TABLES / "feature_matching.csv", index=False)

    gc_rate = float(df["group_counts_match"].mean()) if not df.empty else 0.0
    gate = "MATCHING_PASS" if gc_rate >= 1.0 and len(pairs) >= 4 else "MATCHING_FAIL"

    lines = [
        "# NV2-v2.1 Matching Audit",
        "",
        f"**Gate:** `{gate}`",
        f"**Pairs:** {len(pairs)}",
        f"**Group-count match rate:** {gc_rate:.3f}",
        "",
        "## Pair summary",
        "",
        df.to_markdown(index=False) if hasattr(df, "to_markdown") else str(df),
        "",
        "Tables: `research/tables/nv2_v21_matching/`",
    ]
    REPORT.write_text("\n".join(lines))
    print(f"GATE={gate} pairs={len(pairs)} gc_match={gc_rate:.3f}")
    return 0 if gate == "MATCHING_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
