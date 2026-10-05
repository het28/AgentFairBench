from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

GROUP_HEAD = "head"
GROUP_TAIL = "tail"


def validate_target_distribution(target: Mapping[str, float]) -> dict[str, float]:
    """Return a copy of T after checking that it is a finite probability vector."""
    if not target:
        raise ValueError("target_distribution must be non-empty")
    cleaned = {str(k): float(v) for k, v in target.items()}
    for name, value in cleaned.items():
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"target_distribution[{name!r}] must be a finite non-negative weight")
    total = sum(cleaned.values())
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"target_distribution must sum to 1, got {total}")
    return cleaned


def position_weights(length: int) -> list[float]:
    """Standard rank discount w_r = 1 / log2(r+1) for 1-based ranks r = 1..L."""
    if length < 0:
        raise ValueError("length must be >= 0")
    return [1.0 / math.log2(rank + 1) for rank in range(1, length + 1)]


def exposure_distribution(
    item_ids: Sequence[str],
    group_of: Mapping[str, str],
    *,
    mode: str = "unweighted",
    unknown_group: str = GROUP_TAIL,
    group_names: Optional[Sequence[str]] = None,
) -> dict[str, float]:
    """Exposure shares over item groups.

    Unweighted: each position contributes equally.
    Position-weighted: w_r = 1/log2(r+1), then shares are normalized by sum_r w_r.

    Items missing from ``group_of`` are assigned ``unknown_group``.
    """
    mode = mode.strip().lower()
    if mode not in {"unweighted", "position_weighted"}:
        raise ValueError(f"unsupported exposure mode: {mode!r}")

    names = list(group_names) if group_names is not None else _infer_group_names(group_of, unknown_group)
    exposure = {name: 0.0 for name in names}

    if len(item_ids) == 0:
        return exposure

    if mode == "unweighted":
        for item_id in item_ids:
            group = group_of.get(str(item_id), unknown_group)
            if group not in exposure:
                exposure[group] = 0.0
            exposure[group] += 1.0
        n = float(len(item_ids))
        return {name: count / n for name, count in exposure.items()}

    weights = position_weights(len(item_ids))
    total = sum(weights)
    if total <= 0:
        return exposure
    for item_id, weight in zip(item_ids, weights):
        group = group_of.get(str(item_id), unknown_group)
        if group not in exposure:
            exposure[group] = 0.0
        exposure[group] += weight / total
    return exposure


def tv_deviation(
    exposure: Mapping[str, float],
    target_distribution: Mapping[str, float],
) -> float:
    """Total variation distance D = 0.5 * ||E - T||_1. Smaller is closer to T."""
    keys = set(exposure.keys()) | set(target_distribution.keys())
    return 0.5 * sum(abs(float(exposure.get(k, 0.0)) - float(target_distribution.get(k, 0.0))) for k in keys)


def assign_popularity_groups(
    item_ids: Sequence[str],
    train_counts: Mapping[str, int],
    *,
    head_fraction: float,
) -> dict[str, str]:
    """Label items as head/tail from training interaction counts.

    Items are ranked by descending train count, ties broken by item id.
    ``n_head = round(n_items * head_fraction)``, clipped to [0, n_items].
    Items absent from ``train_counts`` receive count 0 and therefore tend to tail.
    """
    if not 0.0 <= head_fraction <= 1.0:
        raise ValueError(f"head_fraction must be in [0, 1], got {head_fraction}")
    unique = sorted(set(str(i) for i in item_ids))
    ranked = sorted(unique, key=lambda item: (-int(train_counts.get(item, 0)), item))
    n_head = int(round(len(ranked) * float(head_fraction)))
    n_head = min(max(n_head, 0), len(ranked))
    group_of = {}
    for idx, item in enumerate(ranked):
        group_of[item] = GROUP_HEAD if idx < n_head else GROUP_TAIL
    return group_of


def group_counts(
    item_ids: Sequence[str],
    group_of: Mapping[str, str],
    *,
    unknown_group: str = GROUP_TAIL,
    group_names: Optional[Sequence[str]] = None,
) -> dict[str, int]:
    names = list(group_names) if group_names is not None else _infer_group_names(group_of, unknown_group)
    counts = {name: 0 for name in names}
    for item_id in item_ids:
        group = group_of.get(str(item_id), unknown_group)
        counts[group] = counts.get(group, 0) + 1
    return counts


def _infer_group_names(group_of: Mapping[str, str], unknown_group: str) -> list[str]:
    names = []
    for candidate in (GROUP_HEAD, GROUP_TAIL, unknown_group):
        if candidate not in names:
            names.append(candidate)
    for value in group_of.values():
        if value not in names:
            names.append(value)
    return names
