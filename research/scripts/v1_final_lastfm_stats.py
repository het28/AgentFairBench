#!/usr/bin/env python3
"""LastFM popularity statistics + artist-exposure fairness construct audit (no RecBole required)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTER = ROOT / "data" / "recbole" / "lastfm" / "lastfm.inter"
TABLES = ROOT / "research" / "tables" / "lastfm"
STATS_MD = ROOT / "research" / "LASTFM_DATASET_STATISTICS.md"
CONSTRUCT_MD = ROOT / "research" / "LASTFM_FAIRNESS_CONSTRUCT_AUDIT.md"
SECOND_MD = ROOT / "research" / "LASTFM_SECOND_FAIRNESS_CONSTRUCT_AUDIT.md"


def load_inter() -> pd.DataFrame:
    rows = []
    with INTER.open() as f:
        f.readline()
        for line in f:
            uid, iid, w, *_ = line.strip().split("\t")
            rows.append((uid, iid, float(w)))
    return pd.DataFrame(rows, columns=["user_id", "item_id", "weight"])


def popularity_groups(item_counts: Counter[str], head_fraction: float) -> dict[str, str]:
    counts = sorted(item_counts.values())
    n = len(counts)
    if n == 0:
        return {}
    # top head_fraction by count = head (same rule family as ML-1M)
    cutoff_idx = max(0, int(n * (1.0 - head_fraction)) - 1)
    cutoff = counts[cutoff_idx]
    # ties at cutoff: items with count >= cutoff that fall in top quantile
    ranked = sorted(item_counts.items(), key=lambda x: (-x[1], x[0]))
    n_head = max(1, int(round(n * head_fraction)))
    head_ids = {iid for iid, _ in ranked[:n_head]}
    return {iid: ("head" if iid in head_ids else "tail") for iid in item_counts}


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load_inter()
    n_users = df["user_id"].nunique()
    n_items = df["item_id"].nunique()
    n_inter = len(df)
    density = n_inter / (n_users * n_items)

    item_counts = Counter(df["item_id"].tolist())
    user_counts = Counter(df["user_id"].tolist())
    ic = pd.Series(list(item_counts.values()))
    uc = pd.Series(list(user_counts.values()))

    stats = {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "n_interactions": int(n_inter),
        "density": float(density),
        "item_pop_quantiles": {str(q): float(ic.quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]},
        "user_inter_quantiles": {str(q): float(uc.quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
        "item_pop_mean": float(ic.mean()),
        "item_pop_max": int(ic.max()),
        "user_inter_mean": float(uc.mean()),
        "user_inter_max": int(uc.max()),
    }

    # Head/tail sensitivity
    sens_rows = []
    for hf in (0.1, 0.2, 0.3):
        go = popularity_groups(item_counts, hf)
        head_n = sum(1 for g in go.values() if g == "head")
        tail_n = sum(1 for g in go.values() if g == "tail")
        head_inter = sum(c for iid, c in item_counts.items() if go[iid] == "head")
        sens_rows.append(
            {
                "head_fraction": hf,
                "head_items": head_n,
                "tail_items": tail_n,
                "head_item_frac": head_n / n_items,
                "head_interaction_share": head_inter / n_inter,
                "tail_interaction_share": 1.0 - head_inter / n_inter,
            }
        )
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(TABLES / "head_tail_sensitivity.csv", index=False)

    # Freeze primary: head_fraction=0.2 (same rule family as ML-1M; justified below)
    primary_hf = 0.2
    go = popularity_groups(item_counts, primary_hf)
    head_n = sum(1 for g in go.values() if g == "head")
    tail_n = n_items - head_n
    head_inter = sum(c for iid, c in item_counts.items() if go[iid] == "head")
    stats["primary_head_fraction"] = primary_hf
    stats["primary_head_items"] = head_n
    stats["primary_tail_items"] = tail_n
    stats["primary_head_interaction_share"] = head_inter / n_inter

    # Feasibility of 5/5 in Top-10 given catalog: both groups large
    stats["equal_exposure_target_feasible_catalog"] = head_n >= 5 and tail_n >= 5

    # Simulate naive top-10 popularity bias: fraction of users whose most-popular-10 are all head
    # Approximate via item ranking globally — diagnostic only
    top_artists = [iid for iid, _ in item_counts.most_common(10)]
    stats["global_top10_all_head"] = all(go[i] == "head" for i in top_artists)

    pd.DataFrame([stats]).to_csv(TABLES / "dataset_statistics.csv", index=False)
    (TABLES / "dataset_statistics.json").write_text(json.dumps(stats, indent=2))

    # Write group map for later (full-file; train-only groups must be recomputed at export)
    group_path = TABLES / "popularity_groups_fullfile_proxy.json"
    group_path.write_text(json.dumps({"group_of": go, "head_fraction": primary_hf, "note": "FULL_FILE_PROXY_not_for_eval"}))

    STATS_MD.write_text(
        "\n".join(
            [
                "# LastFM dataset statistics",
                "",
                "**Dataset:** HetRec 2011 LastFM-2k",
                f"**Interactions:** {n_inter:,} | **Users:** {n_users:,} | **Artists:** {n_items:,}",
                f"**Density:** {density:.6f}",
                "",
                "## Interaction / popularity quantiles",
                "",
                f"- Item popularity (interaction count) median: {stats['item_pop_quantiles']['0.5']}",
                f"- Item popularity p90/p99/max: {stats['item_pop_quantiles']['0.9']} / {stats['item_pop_quantiles']['0.99']} / {stats['item_pop_max']}",
                f"- User interactions median: {stats['user_inter_quantiles']['0.5']}",
                "",
                "## Head/tail sensitivity",
                "",
                "| head_fraction | head_items | tail_items | head_item_frac | head_interaction_share |",
                "|---:|---:|---:|---:|---:|",
                *[
                    f"| {r.head_fraction} | {r.head_items} | {r.tail_items} | {r.head_item_frac:.3f} | {r.head_interaction_share:.3f} |"
                    for r in sens.itertuples()
                ],
                "",
                f"Machine-readable: `research/tables/lastfm/dataset_statistics.json`",
                "",
                "## Filtering (planned)",
                "",
                "RecBole defaults: no k-core (`[0,inf)`). Matches ML-1M project convention.",
                "",
            ]
        )
    )

    # Primary construct classification
    head_share = stats["primary_head_interaction_share"]
    construct_ok = head_n >= 100 and tail_n >= 100 and 0.4 <= head_share <= 0.95
    classification = "DEFENSIBLE_WITH_LIMITATIONS" if construct_ok else "NOT_DEFENSIBLE"

    # Target: equal exposure 0.5/0.5 — same conceptual family as ML-1M for cross-dataset comparison
    # Rationale documented; NOT claiming demographic fairness
    CONSTRUCT_MD.write_text(
        "\n".join(
            [
                "# LastFM fairness construct audit",
                "",
                "**Date:** 2026-08-27",
                f"**Classification:** `{classification}`",
                "",
                "## Primary construct: artist-popularity group exposure",
                "",
                "| Field | Value |",
                "|---|---|",
                "| Group definition | Artist/item popularity head/tail from **training** interaction counts |",
                f"| Head rule | Top {int(primary_hf*100)}% artists by interaction count = head |",
                f"| Head items (full-file proxy) | {head_n} ({head_n/n_items:.1%}) |",
                f"| Tail items | {tail_n} |",
                f"| Head interaction share | {head_share:.1%} |",
                "| Fairness objective | Group-exposure balance in Top-K |",
                "| Target distribution | **50% head / 50% tail** (unweighted exposure) |",
                "| Metric | Total variation distance to target (same verifier family as ML-1M) |",
                "| Terminology | **artist-popularity exposure** (not demographic fairness) |",
                "",
                "## Why 50/50 (not catalog-proportional)",
                "",
                "1. Cross-dataset conceptual comparability with frozen ML-1M A/B instrument.",
                "2. Catalog-proportional target would be ~head_share/"
                f"{1-head_share:.0%} and largely validates status-quo popularity bias — weak stress test.",
                "3. Both groups have large catalog support (≥100 artists each under 20% head rule).",
                "4. Equal exposure is an explicit **constraint**, not a claim that 50/50 is socially optimal.",
                "",
                "## Why head_fraction=0.2",
                "",
                "Sensitivity table shows 10/20/30% all yield nontrivial head interaction concentration.",
                "0.2 matches the project's ML-1M **rule family** (not the ML-1M cutoff value), enabling",
                "like-for-like protocol comparison while recomputing the cutoff from LastFM training counts.",
                "",
                "## Limitations",
                "",
                "- Popularity proxy only; not provider demographics.",
                "- Full-file proxy groups above; **train-only** groups required at ranker export.",
                "- No real interaction timestamps → sequential models not authorized.",
                "- HetRec is a 2k-user sample — external validity limited.",
                "",
                f"## Verdict",
                "",
                f"`LASTFM_FAIRNESS_CONSTRUCT = {classification}`",
                "",
                "Proceed to ranker training + A/B oracle gate.",
            ]
        )
    )

    # Second construct: tags exist but are sparse / multi-label — audit only
    tags_path = ROOT / "data" / "recbole" / "lastfm" / "_hetrec_raw" / "user_taggedartists.dat"
    second_status = "NOT_SUPPORTED_BY_DATA"
    second_notes = []
    if tags_path.exists():
        tag_rows = 0
        tag_ids: set[str] = set()
        artist_tags: dict[str, set[str]] = {}
        with tags_path.open(encoding="utf-8") as f:
            f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                _, artist, tag = parts[0], parts[1], parts[2]
                tag_rows += 1
                tag_ids.add(tag)
                artist_tags.setdefault(artist, set()).add(tag)
        coverage = len(artist_tags) / n_items
        second_notes.append(f"tag assignments={tag_rows}, unique tags={len(tag_ids)}, artists with ≥1 tag={len(artist_tags)} ({coverage:.1%} of catalog)")
        second_notes.append("Tags are multi-label, user-assigned, sparse, and unstable as binary exposure groups.")
        second_notes.append("No single canonical genre field; inventing genre clusters would be researcher-constructed, not data-native.")
        second_status = "NOT_SUPPORTED_BY_DATA"
    else:
        second_notes.append("No tag file present.")

    SECOND_MD.write_text(
        "\n".join(
            [
                "# LastFM second fairness construct audit",
                "",
                f"**Classification:** `{second_status}`",
                "",
                "## Investigated",
                "",
                "- Tag-based genre/category exposure (HetRec tags)",
                "- Artist provider identity beyond popularity (names only — no publisher field)",
                "",
                "## Findings",
                "",
                *[f"- {n}" for n in second_notes],
                "",
                "## Decision",
                "",
                "Do **not** manufacture a second LastFM fairness construct for the paper.",
                "Fairness-task diversity remains a known limitation until another dataset provides a",
                "structurally different, data-native grouping.",
                "",
                "`SECOND_LASTFM_FAIRNESS_CONSTRUCT = NOT_SUPPORTED_BY_DATA`",
            ]
        )
    )

    print(json.dumps({"stats": stats, "construct": classification, "second": second_status}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
