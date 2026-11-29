#!/usr/bin/env python3
"""Build a community-facing model fingerprint leaderboard from NADM LLM CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(args.csv.open(encoding="utf-8")))
    # Prefer ML-1M SASRec N2 cells (A1/A2/M*)
    keep = []
    for r in rows:
        cell = r.get("cell", "")
        if not (
            cell.startswith("A1_")
            or cell.startswith("A2_")
            or cell.startswith("M")
            or cell.startswith("V2_")
            or cell.startswith("V3_")
        ):
            continue
        if r.get("baseline") not in {"B0_unconstrained", "B3_nadm", "B4_nadm_dpa"}:
            continue
        keep.append(r)

    fields = [
        "cell",
        "baseline",
        "MS_F1",
        "MS_F2",
        "NA_retrieve",
        "endpoint_rate",
        "P_nadm_override_mean",
        "n_F1",
        "n_F2",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(keep, key=lambda x: (x["cell"], x["baseline"])):
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"wrote {len(keep)} rows → {args.out}")


if __name__ == "__main__":
    main()
