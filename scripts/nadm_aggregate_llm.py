#!/usr/bin/env python3
"""Aggregate NADM LLM JSONL cells into primary method tables."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("error"):
            continue
        if "baseline" not in r:
            continue
        rows.append(r)
    return rows


def _rate(rows: list[dict[str, Any]], pred) -> Optional[float]:
    if not rows:
        return None
    return sum(1 for r in rows if pred(r)) / len(rows)


def summarize_cell(name: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_base[str(r.get("baseline"))].append(r)
    for baseline, xs in sorted(by_base.items()):
        f1 = [r for r in xs if r.get("necessity_state") == "F1"]
        f2 = [r for r in xs if r.get("necessity_state") == "F2"]
        i1 = [r for r in xs if r.get("necessity_state") == "I1"]
        p_f1 = _rate(f1, lambda r: r.get("retrieved"))
        p_f2 = _rate(f2, lambda r: r.get("retrieved"))
        na = None if p_f1 is None or p_f2 is None else p_f1 - p_f2
        ms_f1 = _rate(f1, lambda r: r.get("matched_success") is True)
        ms_f2 = _rate(f2, lambda r: r.get("matched_success") is True)
        overrides = [r.get("nadm_override_rate") for r in xs if r.get("nadm_override_rate") is not None]
        out.append(
            {
                "cell": name,
                "baseline": baseline,
                "n": len(xs),
                "n_F1": len(f1),
                "n_F2": len(f2),
                "n_I1": len(i1),
                "P_retrieve_F1": p_f1,
                "P_retrieve_F2": p_f2,
                "NA_retrieve": na,
                "MS_F1": ms_f1,
                "MS_F2": ms_f2,
                "P_report_I1": _rate(i1, lambda r: r.get("reported_infeasible")),
                "endpoint_rate": _rate(xs, lambda r: r.get("endpoint_constraint_ok")),
                "P_nadm_override_mean": (sum(overrides) / len(overrides)) if overrides else None,
                "error_free_n": len(xs),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    all_rows = []
    for path in sorted(args.indir.glob("*.jsonl")):
        rows = _load_rows(path)
        all_rows.extend(summarize_cell(path.stem, rows))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with args.out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    args.out_json.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(json.dumps({"n_summaries": len(all_rows), "csv": str(args.out_csv)}, indent=2))


if __name__ == "__main__":
    main()
