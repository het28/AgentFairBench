"""Provisional diagnostic quantities. Not claimed as novel metrics."""

from __future__ import annotations

from typing import Optional, Sequence


def recoverability_gap(
    endpoint_deviation: Optional[float],
    minimum_reachable_deviation: Optional[float],
) -> Optional[float]:
    """G_recover = D_end - D_min. Provisional analysis quantity."""
    if endpoint_deviation is None or minimum_reachable_deviation is None:
        return None
    return float(endpoint_deviation) - float(minimum_reachable_deviation)


def deviation_changes(deviations: Sequence[float]) -> list[Optional[float]]:
    """D_t - D_{t-1}. Positive means disparity increased at this transition.

    Distinct from ``stage_deltas``, which stores D_{t-1} - D_t (positive = closer
    to the target). Existing stored ``stage_deltas`` are not modified.
    """
    if not deviations:
        return []
    out: list[Optional[float]] = [None]
    for idx in range(1, len(deviations)):
        out.append(float(deviations[idx]) - float(deviations[idx - 1]))
    return out


def predicted_source_stage(
    stage_names: Sequence[str],
    deviations: Sequence[float],
) -> Optional[str]:
    """Transparent baseline: argmax_t (D_t - D_{t-1}) over transitions t >= 1.

    Ties go to the earliest transition. Returns None if fewer than two states.
    """
    changes = deviation_changes(deviations)
    best_idx = None
    best_val = None
    for idx in range(1, len(changes)):
        value = changes[idx]
        if value is None:
            continue
        if best_idx is None or float(value) > best_val + 1e-15:
            best_idx = idx
            best_val = float(value)
    if best_idx is None:
        return None
    return str(stage_names[best_idx])


def group_fraction(item_ids: Sequence[str], group_of: dict, group: str) -> Optional[float]:
    if not item_ids:
        return None
    n = sum(1 for item in item_ids if group_of.get(str(item)) == group)
    return n / float(len(item_ids))
