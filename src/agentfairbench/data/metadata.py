"""Item metadata loaders for constraint evaluation (evaluator-side only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from agentfairbench.utils.io import repo_root


def _movies_dat_path() -> Path:
    root = repo_root()
    candidates = [
        root / "data" / "recbole" / "ml-1m" / "_grouplens_raw" / "ml-1m" / "movies.dat",
        root / "data" / "raw" / "ml-1m" / "movies.dat",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"movies.dat not found under {candidates}")


def load_ml1m_genres() -> dict[str, list[str]]:
    """MovieLens-1M movie_id -> list of genre labels (pipe-separated in source)."""
    path = _movies_dat_path()
    genres: dict[str, list[str]] = {}
    with path.open("r", encoding="latin-1") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split("::")
            if len(parts) < 3:
                continue
            movie_id, _title, genre_blob = parts[0], parts[1], parts[2]
            labels = [g.strip() for g in genre_blob.split("|") if g.strip() and g.strip() != "(no genres listed)"]
            genres[str(movie_id)] = labels
    return genres


def load_item_metadata(dataset: str) -> Mapping[str, Mapping[str, object]]:
    """Load processed item metadata JSON if present."""
    path = repo_root() / "data" / "processed" / dataset / "item_metadata.json"
    if not path.is_file():
        if dataset in {"ml-1m", "ml1m"}:
            genres = load_ml1m_genres()
            return {iid: {"genres": gs, "primary_genre": gs[0] if gs else "unknown"} for iid, gs in genres.items()}
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
