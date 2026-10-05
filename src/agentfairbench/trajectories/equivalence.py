from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence


def _quantize(v: Optional[float], *, decimals: int = 12) -> Optional[float]:
    if v is None:
        return None
    return round(float(v), decimals)


def state_equivalence_key(step: Mapping[str, Any], *, decimals: int = 12) -> tuple[Any, ...]:
    """A transparent equivalence key for consequential fairness states.

    This key is designed for *stutter robustness*: consecutive states that are
    observationally the same with respect to fairness-relevant content are
    compressible.

    Included components (best-effort given what is logged in Phase 1):
    - candidate IDs and ordering (`output_item_ids`)
    - current fairness deviation and minimum reachable deviation
    - constraint/verification state if present in `metadata` (e.g. `violated`)
    """
    out_ids = tuple(str(x) for x in (step.get("output_item_ids") or []))
    fairness_metrics = step.get("fairness_metrics") or {}
    deviation = fairness_metrics.get("deviation")
    min_reachable = fairness_metrics.get("minimum_reachable_deviation")

    meta = step.get("metadata") or {}
    violated = meta.get("violated")

    return (
        out_ids,
        _quantize(deviation, decimals=decimals),
        _quantize(min_reachable, decimals=decimals),
        violated if violated is None else bool(violated),
    )


def compress_consecutive_state_deviations(
    steps: Sequence[Mapping[str, Any]],
    *,
    decimals: int = 12,
) -> list[float]:
    """Return deviation values after consecutive equivalent-state compression."""
    if not steps:
        return []
    out: list[float] = []
    last_key: Optional[tuple[Any, ...]] = None
    for step in steps:
        metrics = step.get("fairness_metrics") or {}
        if "deviation" not in metrics:
            continue
        key = state_equivalence_key(step, decimals=decimals)
        if last_key is None or key != last_key:
            out.append(float(metrics["deviation"]))
            last_key = key
    return out

