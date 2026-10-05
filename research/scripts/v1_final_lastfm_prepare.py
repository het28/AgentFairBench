#!/usr/bin/env python3
"""Download RecBole LastFM atomic files and run popularity distribution audit.

Does NOT train rankers (GPU training deferred to cluster). Prepares data +
documents fairness-task feasibility for LF-R1 gate planning.
"""
from __future__ import annotations

import json
import os
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "recbole" / "lastfm"
REPORT = ROOT / "research" / "LASTFM_INSTRUMENT_AUDIT.md"
TABLES = ROOT / "research" / "tables" / "lastfm"
LASTFM_URL = "https://recbole.s3-accelerate.amazonaws.com/ProcessedDatasets/LastFM/lastfm.zip"


def download_lastfm() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    inter = DATA_DIR / "lastfm.inter"
    if inter.is_file():
        return inter
    zip_path = DATA_DIR / "lastfm.zip"
    print(f"Downloading {LASTFM_URL} …")
    request = urllib.request.Request(
        LASTFM_URL,
        headers={"User-Agent": "agentfairbench/0.1 (research; RecBole atomic download)"},
    )
    try:
        with urllib.request.urlopen(request) as response, zip_path.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    except Exception as exc:
        raise SystemExit(
            f"LastFM download failed ({exc}). "
            "Manual: place RecBole lastfm.inter under data/recbole/lastfm/"
        ) from exc
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    # flatten if nested
    if not inter.is_file():
        for p in DATA_DIR.rglob("*.inter"):
            if p.name == "lastfm.inter":
                p.replace(inter)
                break
    source = DATA_DIR / "SOURCE.txt"
    source.write_text(
        "LastFM HetRec 2011 — RecBole processed atomic files.\n"
        f"url: {LASTFM_URL}\n"
        "RecBole dataset name: lastfm\n",
        encoding="utf-8",
    )
    zip_path.unlink(missing_ok=True)
    return inter


def popularity_audit(inter_path: Path, *, head_fraction: float = 0.2) -> dict:
    """Training-only popularity proxy: count interactions per item in full file.

    RecBole RS split uses 80% train — for audit we use full interaction counts
    as upper-bound proxy; final groups must use train-only counts at export time.
    """
    item_counts: Counter[str] = Counter()
    n_inter = 0
    users: set[str] = set()
    with inter_path.open("r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            uid, iid = parts[0], parts[1]
            users.add(uid)
            item_counts[iid] += 1
            n_inter += 1
    counts = sorted(item_counts.values())
    n_items = len(item_counts)
    cutoff_idx = max(0, int(n_items * (1 - head_fraction)) - 1)
    cutoff = counts[cutoff_idx] if counts else 0
    head_n = sum(1 for c in item_counts.values() if c >= cutoff)
    tail_n = n_items - head_n
    return {
        "n_interactions": n_inter,
        "n_users": len(users),
        "n_items": n_items,
        "head_fraction_target": head_fraction,
        "popularity_cutoff_interactions": cutoff,
        "head_items": head_n,
        "tail_items": tail_n,
        "head_frac_actual": head_n / max(1, n_items),
        "median_item_interactions": counts[len(counts) // 2] if counts else 0,
        "max_item_interactions": max(counts) if counts else 0,
    }


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    inter = download_lastfm()
    audit = popularity_audit(inter)
    audit["inter_path"] = str(inter)
    audit["dataset_version"] = "recbole-lastfm-atomic"
    write_path = TABLES / "popularity_audit.json"
    write_path.write_text(json.dumps(audit, indent=2))

    # Proposed target: keep 50/50 if pool supports it (same as ML-1M F1 for comparability)
    target = {"head": 0.5, "tail": 0.5}
    lines = [
        "# LastFM instrument audit",
        "",
        "**Date:** 2026-08-27",
        "**Status:** PARTIAL — data prepared; ranker training NOT_RUN locally",
        "",
        "## Dataset",
        "",
        f"| Field | Value |",
        f"|---|---|",
        f"| RecBole name | `lastfm` |",
        f"| Atomic file | `{inter.relative_to(ROOT)}` |",
        f"| Interactions | {audit['n_interactions']:,} |",
        f"| Users | {audit['n_users']:,} |",
        f"| Items (artists) | {audit['n_items']:,} |",
        f"| Source | RecBole ProcessedDatasets/LastFM |",
        "",
        "## Fairness task F1 (artist popularity exposure)",
        "",
        f"| Field | Value |",
        f"|---|---|",
        f"| Group definition | Artist/item popularity head/tail (top {int(audit['head_fraction_target']*100)}% interaction count = head) |",
        f"| Cutoff (full-file proxy) | {audit['popularity_cutoff_interactions']} interactions |",
        f"| Head items | {audit['head_items']} ({audit['head_frac_actual']:.1%}) |",
        f"| Tail items | {audit['tail_items']} |",
        f"| Target distribution (proposed) | 50% head / 50% tail exposure in Top-K |",
        f"| Metric | Total variation distance (same verifier family as ML-1M) |",
        f"| Rationale | Observable catalog attribute; no demographic inference |",
        "",
        "## Gate LF-R1",
        "",
        "**NOT_RUN** — requires BPR/SASRec training + M=100 candidate export on GPU cluster.",
        "",
        "Local blocker: PyTorch/RecBole training environment unavailable on this machine "
        "(ImportError on torch). Data download and popularity audit complete.",
        "",
        "## Next steps",
        "",
        "1. Train BPR + SASRec on cluster with `configs/datasets/lastfm.yaml`",
        "2. Export M=100 candidates + train-only item_groups",
        "3. Run `v1_final_lastfm_build.py` (TODO) for A/B oracle gate",
        "",
        f"Popularity audit: `{write_path.relative_to(ROOT)}`",
    ]
    REPORT.write_text("\n".join(lines))
    print(json.dumps(audit, indent=2))
    print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
