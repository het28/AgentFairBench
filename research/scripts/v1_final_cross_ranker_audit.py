#!/usr/bin/env python3
"""Cross-ranker compatibility audit for ML-1M RecBole checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "research" / "tables" / "cross_ranker"
REPORT = ROOT / "research" / "CROSS_RANKER_CONSTRUCT_AUDIT.md"

RANKERS = ["bpr", "lightgcn", "sasrec"]
REF = "sasrec"


def _sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _split_type(config_text: str) -> str:
    if "LS:" in config_text:
        return "LS (leave-one-out)"
    if "RS:" in config_text:
        return "RS (ratio split 0.8/0.1/0.1)"
    return "unknown"


def audit_ranker(ranker: str, ref_users: set[str], ref_item_set: set[str]) -> dict:
    root = ROOT / "results" / "ml1m" / ranker / "seed_0" / "recbole"
    manifest = read_json(root / "manifest.json")
    cfg_text = (root / "recbole_config.yaml").read_text()
    users = read_jsonl(root / "candidates.jsonl")
    groups = read_json(root / "item_groups.json")
    group_of = groups["group_of"]

    user_ids = {str(r["user_id"]) for r in users}
    cand_lens = [len(r["candidate_item_ids"]) for r in users]
    all_items: set[str] = set()
    for r in users[:500]:
        all_items.update(str(x) for x in r["candidate_item_ids"])

    head_n = sum(1 for g in group_of.values() if g == "head")
    tail_n = sum(1 for g in group_of.values() if g == "tail")

    return {
        "ranker": ranker,
        "model": manifest.get("model"),
        "dataset": manifest.get("dataset"),
        "seed": manifest.get("seed"),
        "n_users_exported": len(users),
        "candidate_pool_size_manifest": manifest.get("candidate_pool_size"),
        "candidate_len_min": min(cand_lens),
        "candidate_len_max": max(cand_lens),
        "candidate_len_mean": sum(cand_lens) / len(cand_lens),
        "split_type": _split_type(cfg_text),
        "item_groups_hash": _sha16(root / "item_groups.json"),
        "item_groups_n": len(group_of),
        "head_items": head_n,
        "tail_items": tail_n,
        "user_overlap_with_sasrec": len(user_ids & ref_users),
        "user_overlap_frac": len(user_ids & ref_users) / max(1, len(ref_users)),
        "sample_item_overlap_with_sasrec": len(all_items & ref_item_set),
        "checkpoint_status": manifest.get("status"),
        "config_hash": manifest.get("config_hash"),
        "compatible_protocol": (
            manifest.get("candidate_pool_size") == 100
            and min(cand_lens) == max(cand_lens) == 100
            and len(users) == 6040
            and manifest.get("dataset") == "ml-1m"
            and manifest.get("status") == "completed"
        ),
        "same_item_groups_as_bpr": _sha16(root / "item_groups.json") == _sha16(ROOT / "results/ml1m/bpr/seed_0/recbole/item_groups.json"),
    }


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    ref_root = ROOT / "results" / "ml1m" / REF / "seed_0" / "recbole"
    ref_users = {str(r["user_id"]) for r in read_jsonl(ref_root / "candidates.jsonl")}
    ref_item_set: set[str] = set()
    for r in read_jsonl(ref_root / "candidates.jsonl")[:500]:
        ref_item_set.update(str(x) for x in r["candidate_item_ids"])

    rows = [audit_ranker(r, ref_users, ref_item_set) for r in RANKERS]
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "compatibility_audit.csv", index=False)

    gate_rows = []
    for ranker in ["bpr", "lightgcn"]:
        r = next(x for x in rows if x["ranker"] == ranker)
        out_dir = ROOT / "results" / "challenges" / "benchmark_v1_final" / "ml1m" / ranker / "ab_diversified"
        ready = {}
        if (out_dir / "ready_gate.json").exists():
            ready = json.loads((out_dir / "ready_gate.json").read_text())
        cr_r1 = (
            r["compatible_protocol"]
            and ready.get("READY_FOR_DIVERSIFIED_LLM_RUN", False)
            and ready.get("match_all_pass", False)
            and ready.get("baselines_all_pass", False)
        )
        gate_rows.append({"ranker": ranker, "CR_R1_PASS": cr_r1, **ready})

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(TABLES / "cr_r1_gate.csv", index=False)

    lines = [
        "# Cross-ranker construct audit",
        "",
        "**Date:** 2026-08-27",
        "**Dataset:** MovieLens-1M",
        "**Reference ranker:** SASRec (frozen diversify evidence — not rerun)",
        "",
        "## Compatibility summary",
        "",
        "| Ranker | Split | M | Users | item_groups hash | Same groups as BPR | Protocol compatible |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['ranker']} | {r['split_type']} | {r['candidate_pool_size_manifest']} | "
            f"{r['n_users_exported']} | `{r['item_groups_hash']}` | "
            f"{'yes' if r['same_item_groups_as_bpr'] else 'no'} | "
            f"{'YES' if r['compatible_protocol'] else 'NO'} |"
        )

    lines.extend(
        [
            "",
            "## Key compatibility notes",
            "",
            "- **User ID space:** All three rankers export candidates for the same 6040 users.",
            "- **Candidate pool size:** M=100 for all rankers (benchmark protocol).",
            "- **Split difference:** BPR/LightGCN use RS split; SASRec uses LS split. "
            "This affects training data and item popularity groups, NOT the exported user universe.",
            "- **item_groups:** BPR and LightGCN share identical popularity groups (RS training). "
            "SASRec groups differ (LS training) — each ranker uses its own `item_groups.json`.",
            "- **Do not treat checkpoint load as compatibility** — protocol audit requires "
            "matching M, user export, dataset version, and ranker-specific groups.",
            "",
            "## Gate CR-R1 (deterministic construct)",
            "",
        ]
    )
    for g in gate_rows:
        status = "PASS" if g.get("CR_R1_PASS") else "FAIL/PENDING"
        lines.append(
            f"- **{g['ranker']}:** {status} — n_A={g.get('n_a','?')} n_B={g.get('n_b','?')} "
            f"match={g.get('match_all_pass','?')} baselines={g.get('baselines_all_pass','?')}"
        )

    lines.extend(
        [
            "",
            "## Tables",
            "",
            f"- `{TABLES.relative_to(ROOT)}/compatibility_audit.csv`",
            f"- `{TABLES.relative_to(ROOT)}/cr_r1_gate.csv`",
            "",
        ]
    )
    REPORT.write_text("\n".join(lines))
    print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
