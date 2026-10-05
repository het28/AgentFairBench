#!/usr/bin/env python3
"""Convert HetRec 2011 LastFM-2k to RecBole atomic lastfm.inter.

Provenance: GroupLens HetRec 2011 (non-commercial). RecBole S3 blocked (403);
official RecBole processed zip unavailable — we convert from authoritative HetRec source.

Timestamp policy:
  user_artists.dat has NO interaction timestamps. We do NOT invent temporal order
  for sequential models. For general models (BPR/LightGCN) we emit a constant
  timestamp=0 so RecBole load_col succeeds; eval order MUST be RO (random), not TO.
  SASRec is NOT authorized on this conversion without a defensible temporal signal.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "recbole" / "lastfm"
RAW = DATA / "_hetrec_raw"
INTER = DATA / "lastfm.inter"
ARTISTS = DATA / "lastfm.item"  # optional artist names
SOURCE = DATA / "SOURCE.txt"
PROVENANCE_JSON = ROOT / "research" / "tables" / "lastfm" / "data_provenance.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def convert() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    (ROOT / "research" / "tables" / "lastfm").mkdir(parents=True, exist_ok=True)

    zip_path = DATA / "hetrec2011-lastfm-2k.zip"
    if not RAW.exists() and zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(RAW)

    ua = RAW / "user_artists.dat"
    artists = RAW / "artists.dat"
    if not ua.is_file():
        raise SystemExit(f"Missing {ua}")

    users: set[str] = set()
    items: set[str] = set()
    n = 0
    with ua.open("r", encoding="utf-8") as src, INTER.open("w", encoding="utf-8") as dst:
        header = src.readline()
        dst.write("user_id:token\titem_id:token\tweight:float\ttimestamp:float\n")
        for line in src:
            line = line.strip()
            if not line:
                continue
            uid, iid, weight = line.split("\t")
            # Constant timestamp — no temporal claim; see SOURCE.txt / provenance.
            dst.write(f"{uid}\t{iid}\t{weight}\t0\n")
            users.add(uid)
            items.add(iid)
            n += 1

    # Optional item file with artist names (for second-construct audit)
    if artists.is_file():
        with artists.open("r", encoding="latin-1") as src, ARTISTS.open("w", encoding="utf-8") as dst:
            src.readline()
            dst.write("item_id:token\tartist_name:token\n")
            for line in src:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                iid, name = parts[0], parts[1]
                # sanitize tabs/newlines in names
                name = name.replace("\t", " ").replace("\n", " ")
                dst.write(f"{iid}\t{name}\n")

    zip_sha = sha256_file(zip_path) if zip_path.exists() else None
    inter_sha = sha256_file(INTER)
    SOURCE.write_text(
        "LastFM HetRec 2011 (hetrec2011-lastfm-2k)\n"
        "Official source: https://grouplens.org/datasets/hetrec-2011/\n"
        "Download URL: https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip\n"
        "License: non-commercial use (see readme.txt in archive)\n"
        f"zip_sha256: {zip_sha}\n"
        f"inter_sha256: {inter_sha}\n"
        "Conversion: user_artists.dat → lastfm.inter (user_id, item_id, weight, timestamp=0)\n"
        "Timestamp policy: NO real interaction timestamps in user_artists.dat;\n"
        "  timestamp field is a RecBole placeholder. Use eval order RO for general models.\n"
        "  SASRec NOT authorized on this conversion.\n"
        "RecBole S3 ProcessedDatasets/LastFM/lastfm.zip: HTTP 403 (unavailable).\n"
        "This conversion is the project's authoritative LastFM asset.\n",
        encoding="utf-8",
    )

    meta = {
        "dataset_id": "hetrec2011-lastfm-2k",
        "version": "1.0 (May 2011)",
        "source": "GroupLens HetRec 2011",
        "download_url": "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
        "license": "non-commercial (HetRec readme)",
        "zip_sha256": zip_sha,
        "inter_sha256": inter_sha,
        "inter_path": str(INTER.relative_to(ROOT)),
        "n_interactions": n,
        "n_users": len(users),
        "n_items": len(items),
        "fields": ["user_id", "item_id", "weight", "timestamp"],
        "timestamp_policy": "placeholder_zero_no_temporal_claim",
        "recbole_s3_status": "403_forbidden",
        "sasrec_authorized": False,
    }
    PROVENANCE_JSON.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    convert()
