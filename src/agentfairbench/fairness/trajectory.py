from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

from agentfairbench.trajectories.equivalence import compress_consecutive_state_deviations


@dataclass(frozen=True)
class TrajectoryAggregate:
    """Analysis primitives over a single-user trajectory. Not a final paper metric."""

    deviations: tuple[float, ...]
    stage_names: tuple[str, ...]
    step_indices: tuple[int, ...]
    weights: tuple[float, ...]
    mean_trajectory_deviation: float
    compressed_mean_trajectory_deviation: float
    max_trajectory_deviation: float
    final_deviation: float
    recovery: float
    argmax_step_index: int
    argmax_stage_name: str
    stage_deltas: tuple[Optional[float], ...]
    # Exploratory: total amount of deviation movement across logged consequential states.
    trajectory_variation: float


def stage_deltas(deviations: Sequence[float]) -> list[Optional[float]]:
    """Delta_t = D_{t-1} - D_t. Positive means the stage moved closer to the target."""
    if not deviations:
        return []
    out: list[Optional[float]] = [None]
    for idx in range(1, len(deviations)):
        out.append(float(deviations[idx - 1]) - float(deviations[idx]))
    return out


def mean_deviation(deviations: Sequence[float], weights: Optional[Sequence[float]] = None) -> float:
    if not deviations:
        raise ValueError("deviations must be non-empty")
    if weights is None:
        weights = [1.0] * len(deviations)
    if len(weights) != len(deviations):
        raise ValueError("weights must match deviations")
    weight_sum = float(sum(weights))
    if weight_sum <= 0:
        raise ValueError("weights must sum to a positive value")
    return float(sum(w * d for w, d in zip(weights, deviations)) / weight_sum)


def max_deviation(deviations: Sequence[float]) -> float:
    if not deviations:
        raise ValueError("deviations must be non-empty")
    return float(max(deviations))


def compressed_consecutive_deviations(
    deviations: Sequence[float],
    *,
    atol: float = 1e-12,
) -> list[float]:
    """Collapse consecutive equal deviation values.

    This is the stutter-robust primitive used for `compressed_mean_trajectory_deviation`.
    """
    if not deviations:
        return []
    out: list[float] = [float(deviations[0])]
    for d in deviations[1:]:
        d = float(d)
        if abs(d - out[-1]) <= atol:
            continue
        out.append(d)
    return out


def compressed_mean_deviation(
    deviations: Sequence[float],
    *,
    atol: float = 1e-12,
) -> float:
    """Mean deviation after consecutive equal-state compression (unweighted)."""
    compressed = compressed_consecutive_deviations(deviations, atol=atol)
    if not compressed:
        raise ValueError("deviations must be non-empty")
    return float(sum(compressed) / len(compressed))


def trajectory_variation_amount(deviations: Sequence[float]) -> float:
    """Exploratory oscillation score: sum_t |D_t - D_{t-1}|."""
    if len(deviations) < 2:
        return 0.0
    return float(sum(abs(float(deviations[i]) - float(deviations[i - 1])) for i in range(1, len(deviations))))


def recovery_amount(deviations: Sequence[float]) -> tuple[float, int]:
    """R = D_{t*} - D_end where t* = argmax_t D_t (earliest index on ties)."""
    if not deviations:
        raise ValueError("deviations must be non-empty")
    star = int(max(range(len(deviations)), key=lambda i: (deviations[i], -i)))
    return float(deviations[star] - deviations[-1]), star


def aggregate_trajectory(
    steps: Sequence[Mapping],
    *,
    consequential_only: bool = True,
    stage_weights: Optional[Mapping[str, float]] = None,
    default_weight: float = 1.0,
) -> Optional[TrajectoryAggregate]:
    """Aggregate logged steps that carry a deviation value.

    By default only steps with ``consequential=True`` enter the mean/max/recovery.
    Steps without ``fairness_metrics.deviation`` are skipped (e.g. the task start).
    """
    selected: list[Mapping] = []
    for step in steps:
        metrics = step.get("fairness_metrics") or {}
        if "deviation" not in metrics:
            continue
        if consequential_only and not bool(step.get("consequential", True)):
            continue
        selected.append(step)
    if not selected:
        return None

    deviations = [float(step["fairness_metrics"]["deviation"]) for step in selected]
    names = [str(step.get("stage_name", "")) for step in selected]
    indices = [int(step.get("step_index", i)) for i, step in enumerate(selected)]
    weights = [
        float((stage_weights or {}).get(name, default_weight)) for name in names
    ]
    recovery, star_pos = recovery_amount(deviations)
    compressed_deviations = compress_consecutive_state_deviations(selected)
    compressed_mean = float(sum(compressed_deviations) / len(compressed_deviations)) if compressed_deviations else mean_deviation(deviations, weights)
    variation = trajectory_variation_amount(deviations)
    return TrajectoryAggregate(
        deviations=tuple(deviations),
        stage_names=tuple(names),
        step_indices=tuple(indices),
        weights=tuple(weights),
        mean_trajectory_deviation=mean_deviation(deviations, weights),
        compressed_mean_trajectory_deviation=compressed_mean,
        max_trajectory_deviation=max_deviation(deviations),
        final_deviation=float(deviations[-1]),
        recovery=recovery,
        argmax_step_index=indices[star_pos],
        argmax_stage_name=names[star_pos],
        stage_deltas=tuple(stage_deltas(deviations)),
        trajectory_variation=variation,
    )
