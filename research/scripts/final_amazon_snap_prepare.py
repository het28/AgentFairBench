#!/usr/bin/env python3
"""Convert Stanford SNAP Amazon Books ratings to AgentFairBench canonical format.

Source: http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/ratings_Books.csv
Format: userId,productId,rating,timestamp (unix seconds)
License: Stanford SNAP academic use (see SNAP terms)

Outputs:
  data/raw/amazon-books/ratings_Books.csv          (input, user-provided or downloaded)
  data/processed/amazon-books/interactions.parquet OR .csv.gz (canonical)
  data/processed/amazon-books/provenance.json
  data/recbole/amazon-books/amazon-books.inter     (RecBole atomic for training)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "amazon-books"
PROC_DIR = ROOT / "data" / "processed" / "amazon-books"
RECB_DIR = ROOT / "data" / "recbole" / "amazon-books"
SNAP_URL = "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/ratings_Books.csv"

# Subsample policy for Gate 0 smoke / dev (full scale optional via --full)
DEFAULT_MAX_INTERACTIONS = 2_000_000
K_CORE_USER = 5
K_CORE_ITEM = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_snap(raw_path: Path) -> None:
    import urllib.request

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.is_file() and raw_path.stat().st_size > 1_000_000:
        return
    req = urllib.request.Request(SNAP_URL, headers={"User-Agent": "agentfairbench/0.1 (academic)"})
    with urllib.request.urlopen(req) as resp, raw_path.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def convert(
    *,
    raw_path: Path,
    max_interactions: int,
    full: bool,
) -> dict:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    RECB_DIR.mkdir(parents=True, exist_ok=True)

    raw_sha = sha256_file(raw_path)
    out_csv = PROC_DIR / "interactions.csv.gz"
    inter_path = RECB_DIR / "amazon-books.inter"

    user_counts: Counter[str] = Counter()
    item_counts: Counter[str] = Counter()
    rows: list[tuple[str, str, float, int]] = []

    limit = None if full else max_interactions
    with raw_path.open("r", encoding="utf-8") as src:
        reader = csv.reader(src)
        for i, parts in enumerate(reader):
            if limit is not None and i >= limit:
                break
            if len(parts) < 4:
                continue
            uid, iid, rating, ts = parts[0], parts[1], float(parts[2]), int(float(parts[3]))
            user_counts[uid] += 1
            item_counts[iid] += 1
            rows.append((uid, iid, rating, ts))

    # k-core filter on sampled rows (iterative once — dev gate, not full 5-core pipeline)
    kept = [
        (u, it, r, t)
        for u, it, r, t in rows
        if user_counts[u] >= K_CORE_USER and item_counts[it] >= K_CORE_ITEM
    ]

    # Remap to dense integer IDs for RecBole compatibility
    users = sorted({u for u, _, _, _ in kept})
    items = sorted({it for _, it, _, _ in kept})
    umap = {u: str(i + 1) for i, u in enumerate(users)}
    imap = {it: str(i + 1) for i, it in enumerate(items)}

    with gzip.open(out_csv, "wt", encoding="utf-8", newline="") as gz:
        w = csv.writer(gz)
        w.writerow(["user_id", "item_id", "rating", "timestamp"])
        for u, it, r, t in kept:
            w.writerow([umap[u], imap[it], r, t])

    with inter_path.open("w", encoding="utf-8") as dst:
        dst.write("user_id:token\titem_id:token\trating:float\ttimestamp:float\n")
        for u, it, r, t in kept:
            dst.write(f"{umap[u]}\t{imap[it]}\t{r}\t{t}\n")

    proc_sha = sha256_file(out_csv)
    mapping_hash = hashlib.sha256(json.dumps({"users": len(umap), "items": len(imap)}, sort_keys=True).encode()).hexdigest()[:16]

    provenance = {
        "dataset": "amazon-books",
        "source": "stanford_snap",
        "source_url": SNAP_URL,
        "license": "SNAP academic dataset terms",
        "raw_path": str(raw_path),
        "raw_sha256": raw_sha,
        "processed_path": str(out_csv),
        "processed_sha256": proc_sha,
        "recbole_inter": str(inter_path),
        "n_interactions_raw_sample": len(rows),
        "n_interactions_after_kcore": len(kept),
        "n_users": len(umap),
        "n_items": len(imap),
        "k_core": {"user": K_CORE_USER, "item": K_CORE_ITEM},
        "full_mode": full,
        "mapping_hash": mapping_hash,
        "id_remapped": True,
        "original_ids_preserved_in": None,
        "note": "SNAP string IDs remapped to dense tokens; raw file retained for audit.",
    }
    prov_path = PROC_DIR / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (RECB_DIR / "SOURCE.txt").write_text(
        f"Amazon Books ratings from Stanford SNAP.\nurl: {SNAP_URL}\nprovenance: {prov_path}\n",
        encoding="utf-8",
    )
    return provenance


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--raw", type=str, default=str(RAW_DIR / "ratings_Books.csv"))
    p.add_argument("--full", action="store_true", help="Process entire raw file (slow)")
    p.add_argument("--max-interactions", type=int, default=DEFAULT_MAX_INTERACTIONS)
    args = p.parse_args()
    raw_path = Path(args.raw)
    if args.download:
        download_snap(raw_path)
    if not raw_path.is_file():
        raise SystemExit(f"Missing raw file: {raw_path}. Use --download or place SNAP csv manually.")
    prov = convert(raw_path=raw_path, max_interactions=int(args.max_interactions), full=bool(args.full))
    print(json.dumps(prov, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
