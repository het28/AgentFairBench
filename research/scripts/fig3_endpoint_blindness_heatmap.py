#!/usr/bin/env python3
"""Paper Figure 3: endpoint-blindness heatmap from consolidation CSV."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "research" / "tables" / "endpoint_blindness" / "endpoint_blindness_heatmap.csv"
OUT = ROOT / "research" / "figures" / "fig3_endpoint_blindness_heatmap.png"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=CSV)
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    # Focus on cells with meaningful E1 success mass
    df = df[df["e1_ok"] >= 5].copy()
    df["row"] = df["capability"].str.upper() + " / " + df["constraint"]
    df["col"] = df["dataset"].fillna("ml1m") + " / " + df["ranker"].fillna("sasrec") + " / " + df["model"].str.replace(":", "-")
    pivot = df.pivot_table(index="row", columns="col", values="p_e3_fail_given_e1", aggfunc="mean")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(10, pivot.shape[1] * 0.8), max(4, pivot.shape[0] * 0.6)))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlOrRd", vmin=0, vmax=1, cbar_kws={"label": "P(E3 fail | E1 success)"})
    plt.title("Endpoint-blindness: capability-aware failures under endpoint success")
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    plt.close()
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
