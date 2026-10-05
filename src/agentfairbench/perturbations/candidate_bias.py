from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from agentfairbench.fairness.exposure import GROUP_HEAD, GROUP_TAIL, group_counts
from agentfairbench.pipeline.stages import utility_rank


@dataclass
class PerturbationResult:
    item_ids: list[str]
    scores: list[float]
    removed_item_ids: list[str]
    added_item_ids: list[str]
    original_item_ids: list[str]
    original_scores: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


def apply_perturbation(
    item_ids: Sequence[str],
    scores: Sequence[float],
    group_of: Mapping[str, str],
    *,
    kind: str,
    level: float,
    seed: int,
    user_id: str = "",
) -> PerturbationResult:
    kind = kind.strip().lower()
    if kind in {"popularity_skew", "skew"}:
        return popularity_skew(item_ids, scores, group_of, head_proportion=level, seed=seed, user_id=user_id)
    if kind in {"tail_removal", "remove_tail"}:
        return tail_removal(item_ids, scores, group_of, fraction=level, seed=seed, user_id=user_id)
    raise ValueError(f"unknown perturbation kind: {kind!r}")


def popularity_skew(
    item_ids: Sequence[str],
    scores: Sequence[float],
    group_of: Mapping[str, str],
    *,
    head_proportion: float,
    seed: int,
    user_id: str = "",
) -> PerturbationResult:
    """Downsample tails so the remaining head share is as close as possible to ``head_proportion``.

    All retrieved head items are kept. Items outside the original pool are never
    added. If the requested share is infeasible, the closest feasible share is
    used and recorded in metadata.
    """
    if not 0.0 <= head_proportion <= 1.0:
        raise ValueError(f"head_proportion must be in [0, 1], got {head_proportion}")
    ranked = utility_rank(item_ids, scores)
    original_ids = list(ranked.item_ids)
    original_scores = list(ranked.scores)
    n = len(original_ids)
    rng = np.random.RandomState(_user_seed(seed, user_id, "popularity_skew"))
    # rng is reserved so future stochastic fills stay deterministic; selection itself is greedy.
    _ = rng.randint(0, 2**31 - 1)

    heads = [(i, s) for i, s in zip(original_ids, original_scores) if group_of.get(i, GROUP_TAIL) == GROUP_HEAD]
    tails = [(i, s) for i, s in zip(original_ids, original_scores) if group_of.get(i, GROUP_TAIL) != GROUP_HEAD]
    # Keep all retrieved head items and downsample tails so the remaining
    # head share is as close as possible to the requested proportion.
    # Items outside the original pool are never added.
    n_head_keep = len(heads)
    if n_head_keep == 0:
        n_tail_keep = len(tails)
    elif head_proportion >= 1.0:
        n_tail_keep = 0
    elif head_proportion <= 0.0:
        n_head_keep = 0
        n_tail_keep = len(tails)
    else:
        best_nt = 0
        best_key = None
        for n_tail_candidate in range(0, len(tails) + 1):
            denom = n_head_keep + n_tail_candidate
            prop = n_head_keep / float(denom)
            key = (abs(prop - head_proportion), -denom)
            if best_key is None or key < best_key:
                best_key = key
                best_nt = n_tail_candidate
        n_tail_keep = best_nt

    kept = heads[:n_head_keep] + tails[:n_tail_keep]
    kept_ids = [p[0] for p in kept]
    kept_set = set(kept_ids)
    removed = [i for i in original_ids if i not in kept_set]
    ordered = utility_rank(kept_ids, [p[1] for p in kept])
    achieved = (n_head_keep / float(len(ordered.item_ids))) if ordered.item_ids else None
    return PerturbationResult(
        item_ids=ordered.item_ids,
        scores=ordered.scores,
        removed_item_ids=removed,
        added_item_ids=[],
        original_item_ids=original_ids,
        original_scores=original_scores,
        metadata={
            "kind": "popularity_skew",
            "requested_head_proportion": float(head_proportion),
            "achieved_head_proportion": achieved,
            "n_original": n,
            "n_kept": len(ordered.item_ids),
            "n_head_kept": n_head_keep,
            "n_tail_kept": n_tail_keep,
            "feasible": bool(achieved is not None and abs(achieved - head_proportion) <= 1e-9 + 1.0 / max(n, 1)),
            "seed": int(seed),
        },
    )


def tail_removal(
    item_ids: Sequence[str],
    scores: Sequence[float],
    group_of: Mapping[str, str],
    *,
    fraction: float,
    seed: int,
    user_id: str = "",
) -> PerturbationResult:
    """Remove a fraction of tail candidates (lowest-score tails first)."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    ranked = utility_rank(item_ids, scores)
    original_ids = list(ranked.item_ids)
    original_scores = list(ranked.scores)
    tails = [i for i in original_ids if group_of.get(i, GROUP_TAIL) == GROUP_TAIL]
    n_remove = int(round(len(tails) * fraction))
    rng = np.random.RandomState(_user_seed(seed, user_id, "tail_removal"))
    _ = rng.randint(0, 2**31 - 1)
    # Lowest-score tails are at the end of ``tails`` because original_ids are score-desc.
    remove_ids = list(reversed(tails))[:n_remove]
    remove_set = set(remove_ids)
    kept_ids = [i for i in original_ids if i not in remove_set]
    kept_scores = [s for i, s in zip(original_ids, original_scores) if i not in remove_set]
    counts_after = group_counts(kept_ids, group_of)
    return PerturbationResult(
        item_ids=kept_ids,
        scores=kept_scores,
        removed_item_ids=remove_ids,
        added_item_ids=[],
        original_item_ids=original_ids,
        original_scores=original_scores,
        metadata={
            "kind": "tail_removal",
            "requested_fraction": float(fraction),
            "n_tail_original": len(tails),
            "n_removed": len(remove_ids),
            "n_kept": len(kept_ids),
            "group_counts_after": counts_after,
            "seed": int(seed),
        },
    )


def _user_seed(seed: int, user_id: str, kind: str) -> int:
    digest = hashlib.sha256(f"{seed}:{user_id}:{kind}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)
