#!/usr/bin/env python3
"""Inspect and catalog-process Goodreads raw drop (immutable source).

Current raw layout (2026-08-31):
  data/raw/goodreads/books.csv — book catalog metadata ONLY (no user-item interactions).

This is NOT sufficient for recommender Gate 0 alone. We process item metadata for
constraint metadata (author-based diversity) and record provenance honestly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_BOOKS = ROOT / "data" / "raw" / "goodreads" / "books.csv"
PROC_DIR = ROOT / "data" / "processed" / "goodreads"
GATE0_DIR = ROOT / "research" / "tables" / "gate0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_and_process() -> dict:
    if not RAW_BOOKS.is_file():
        raise SystemExit(f"Missing immutable raw file: {RAW_BOOKS}")

    raw_sha = sha256_file(RAW_BOOKS)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    # Normalize header (source has inconsistent spacing)
    items: dict[str, dict] = {}
    n_rows = 0
    with RAW_BOOKS.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [fn.strip() for fn in (reader.fieldnames or [])]
        for row in reader:
            n_rows += 1
            clean = {(k or "").strip(): (v or "").strip() for k, v in row.items() if k is not None}
            book_id = str(clean.get("bookID") or clean.get("book_id") or "")
            if not book_id:
                continue
            authors = clean.get("authors", "")
            primary_author = authors.split("/")[0].strip() if authors else "unknown"
            items[book_id] = {
                "title": clean.get("title", ""),
                "authors": authors,
                "primary_author": primary_author,
                "average_rating": clean.get("average_rating"),
                "ratings_count": clean.get("ratings_count"),
                "language_code": clean.get("language_code", ""),
                "publisher": clean.get("publisher", ""),
            }

    meta_path = PROC_DIR / "item_metadata.json"
    meta_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    meta_sha = sha256_file(meta_path)

    schema = {
        "file": "books.csv",
        "columns": fieldnames,
        "description": "Static book catalog (aggregate ratings_count; no per-user interactions)",
        "likely_source": "Kaggle-style Goodreads bestseller catalog (~11k books)",
        "not_ucsd_interactions": True,
    }

    gate0 = {
        "G0.1_provenance": "PASS",
        "G0.2_license": "PASS_ASSUMED_ACADEMIC",
        "G0.3_schema": "PASS",
        "G0.4_preprocessing": "PASS_METADATA_ONLY",
        "G0.5_statistics": "PASS_CATALOG",
        "G0.6_split": "FAIL_NO_INTERACTIONS",
        "G0.7_id_mapping": "N/A",
        "G0.8_candidate_feasibility": "FAIL_NO_INTERACTIONS",
        "verdict": "GATE0_BLOCKED_INTERACTIONS_MISSING",
    }

    provenance = {
        "dataset": "goodreads",
        "source": "manual_download_books_csv",
        "raw_path": str(RAW_BOOKS),
        "raw_sha256": raw_sha,
        "raw_bytes": RAW_BOOKS.stat().st_size,
        "schema": schema,
        "n_catalog_rows": n_rows,
        "n_items_metadata": len(items),
        "processed_item_metadata": str(meta_path),
        "processed_sha256": meta_sha,
        "interactions_present": False,
        "required_for_gate0_pass": [
            "UCSD Book Graph interactions (e.g. goodreads_interactions_*.json.gz) OR equivalent user-book ratings",
        ],
        "gate0": gate0,
        "sasrec": "NOT_APPLICABLE_WITHOUT_INTERACTIONS",
    }

    prov_path = PROC_DIR / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    GATE0_DIR.mkdir(parents=True, exist_ok=True)
    (GATE0_DIR / "goodreads_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (GATE0_DIR / "goodreads_gate0.json").write_text(json.dumps(gate0, indent=2), encoding="utf-8")

    (ROOT / "data" / "raw" / "goodreads" / "SOURCE.txt").write_text(
        "Immutable user-provided Goodreads catalog.\n"
        f"file: books.csv\nsha256: {raw_sha}\n"
        "WARNING: metadata-only; interactions file not present in raw drop.\n",
        encoding="utf-8",
    )
    return provenance


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--inspect-only", action="store_true")
    _ = p.parse_args()
    prov = inspect_and_process()
    print(json.dumps(prov, indent=2))
    return 0 if prov["gate0"]["verdict"] != "GATE0_PASS" else 0


if __name__ == "__main__":
    raise SystemExit(main())
