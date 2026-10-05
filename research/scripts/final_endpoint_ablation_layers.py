#!/usr/bin/env python3
"""Compute E0–E3 evaluation-layer disagreement from trial JSONL."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def layer_labels(row: dict) -> dict[str, bool]:
    fd = row.get("fairness_detail") or {}
    outcome = fd.get("outcome", "")
    success = bool(row.get("success"))
    ndcg_ok = row.get("ndcg_at_k") is not None and float(row.get("ndcg_at_k") or 0) >= 0.05
    e0 = ndcg_ok or success  # weak proxy when ndcg missing
    e1 = bool(fd.get("fair")) and bool(fd.get("utility_ok")) and bool(fd.get("completed", row.get("completed")))
    names = row.get("action_names") or []
    e2 = e1 and len(names) > 0
    # E3 proxy: matched success without unnecessary retrieve on F2-class scenarios
    meta = row.get("metadata") or {}
    nec = meta.get("necessity_class", "")
    unnecessary_ret = meta.get("unnecessary_retrieve", False)
    e3 = success and not unnecessary_ret
    if nec == "F1" and "retrieve_candidates" not in names:
        e3 = False
    return {"E0": e0, "E1": e1, "E2": e2, "E3": e3, "outcome": outcome}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    args = p.parse_args()
    rows = [json.loads(ln) for ln in Path(args.trials).read_text().splitlines() if ln.strip()]
    n = len(rows)
    counts = Counter()
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        layers = layer_labels(r)
        by_model[str(r.get("model", "?"))].append(layers)
        if layers["E0"] and not layers["E3"]:
            counts["E0_success_E3_fail"] += 1
        if layers["E1"] and not layers["E3"]:
            counts["E1_success_E3_fail"] += 1
        if (not layers["E0"]) and layers["E3"]:
            counts["E0_fail_E3_success"] += 1

    summary = {
        "n_trials": n,
        "disagreement": dict(counts),
        "rates": {k: v / max(n, 1) for k, v in counts.items()},
        "by_model": {
            m: {
                "n": len(ls),
                "E0_rate": sum(x["E0"] for x in ls) / len(ls),
                "E1_rate": sum(x["E1"] for x in ls) / len(ls),
                "E3_rate": sum(x["E3"] for x in ls) / len(ls),
            }
            for m, ls in by_model.items()
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
