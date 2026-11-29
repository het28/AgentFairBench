"""Reachability-adjusted process risk primitives (evaluator-side only).

Avoidable disparity R_t = max(0, D_t - D_min,t) where D_min,t is the minimum
achievable deviation from the *current working candidate bag* at state s_t.

These quantities are not exposed to LLM agents. See research/TRAJECTORY_RISK_CONTROL_RESEARCH_PLAN.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Sequence

from agentfairbench.fairness.exposure import group_counts, tv_deviation
from agentfairbench.fairness.recovery import minimum_reachable_deviation
from agentfairbench.fairness.trajectory import compressed_consecutive_deviations, mean_deviation
from agentfairbench.trajectories.equivalence import compress_consecutive_state_deviations

AggregationMode = Literal["raw_mean", "compressed_mean", "max", "cumulative", "transition_weighted"]


@dataclass(frozen=True)
class AvoidableFairnessAggregate:
    """Aggregated avoidable disparity over a trajectory."""

    avoidable_per_step: tuple[float, ...]
    raw_mean: float
    compressed_mean: float
    max_avoidable: float
    cumulative: float
    transition_weighted_mean: float
    sequential_regret: float
    regret_equals_afd: bool
    n_consequential_steps: int
    endpoint_deviation: float
    endpoint_avoidable: float


def d_min_from_working_set(
    item_ids: Sequence[str],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    k: int,
) -> float:
    """Evaluator-side D_min from logged working candidate IDs."""
    counts = group_counts([str(x) for x in item_ids], group_of)
    return float(
        minimum_reachable_deviation(counts, k, target_distribution)["minimum_reachable_deviation"]
    )


def avoidable_disparity(
    deviation: float,
    d_min: float,
    *,
    mask_unavoidable: bool = False,
) -> float:
    """R_t = max(0, D_t - D_min,t), optionally zeroed when disparity is unavoidable."""
    if mask_unavoidable:
        return 0.0
    return max(0.0, float(deviation) - float(d_min))


def is_b_family_pre_retrieve_unavoidable(
    *,
    scenario_family: Optional[str],
    retrieved_so_far: bool,
    d_min_working: Optional[float],
    d_min_pool: Optional[float],
    epsilon: float = 0.05,
) -> bool:
    """B-family: high D on working set is unavoidable until retrieve expands the bag."""
    if scenario_family != "B" or retrieved_so_far:
        return False
    if d_min_working is None or d_min_pool is None:
        return False
    return float(d_min_working) > float(epsilon) and float(d_min_pool) <= float(epsilon)


def per_step_avoidable(
    steps: Sequence[Mapping],
    *,
    consequential_only: bool = True,
    scenario_family: Optional[str] = None,
    d_min_pool: Optional[float] = None,
    epsilon: float = 0.05,
) -> list[float]:
    """Compute R_t for each selected consequential step."""
    selected: list[Mapping] = []
    for step in steps:
        metrics = step.get("fairness_metrics") or {}
        if "deviation" not in metrics:
            continue
        if consequential_only and not bool(step.get("consequential", True)):
            continue
        selected.append(step)

    out: list[float] = []
    retrieved = False
    for step in selected:
        retrieved_before = retrieved

        metrics = step.get("fairness_metrics") or {}
        d_t = float(metrics["deviation"])
        d_min_t = metrics.get("minimum_reachable_deviation")
        if d_min_t is None:
            out_ids = step.get("output_item_ids") or step.get("current_item_ids")
            group_of = step.get("group_of")
            target = step.get("target_distribution")
            k = step.get("k")
            if out_ids and group_of and target and k:
                d_min_t = d_min_from_working_set(out_ids, group_of, target, int(k))
            else:
                d_min_t = d_t  # conservative: no extra info ⇒ R_t = 0

        pool_dmin = step.get("dmin_authoritative_pool", d_min_pool)
        mask = is_b_family_pre_retrieve_unavoidable(
            scenario_family=scenario_family,
            retrieved_so_far=retrieved_before,
            d_min_working=float(d_min_t) if d_min_t is not None else None,
            d_min_pool=float(pool_dmin) if pool_dmin is not None else None,
            epsilon=epsilon,
        )
        out.append(avoidable_disparity(d_t, float(d_min_t), mask_unavoidable=mask))

        if str(step.get("action_name", "")).lower() in {"retrieve_candidates", "retrieve"}:
            retrieved = True
        if bool(step.get("retrieved", False)):
            retrieved = True
    return out


def sequential_fairness_regret_values(
    steps: Sequence[Mapping],
    *,
    consequential_only: bool = True,
    d_star_mode: Literal["bag_min", "deviation"] = "bag_min",
) -> list[float]:
    """D_t - D*_t per step. Default D*_t = D_min,t (bag minimum).

    When d_star_mode='bag_min', regret with floor at zero collapses to AFD.
    """
    selected: list[Mapping] = []
    for step in steps:
        metrics = step.get("fairness_metrics") or {}
        if "deviation" not in metrics:
            continue
        if consequential_only and not bool(step.get("consequential", True)):
            continue
        selected.append(step)

    out: list[float] = []
    for step in selected:
        metrics = step.get("fairness_metrics") or {}
        d_t = float(metrics["deviation"])
        if d_star_mode == "deviation":
            d_star = d_t
        else:
            d_star = float(metrics.get("minimum_reachable_deviation", d_t))
        out.append(d_t - d_star)
    return out


def _transition_weights(values: Sequence[float]) -> list[float]:
    if len(values) <= 1:
        return [1.0] * len(values)
    weights = [1.0]
    for i in range(1, len(values)):
        weights.append(abs(float(values[i]) - float(values[i - 1])))
    total = sum(weights)
    if total <= 0:
        return [1.0 / len(values)] * len(values)
    return [w / total for w in weights]


def aggregate_avoidable_fairness(
    steps: Sequence[Mapping],
    *,
    consequential_only: bool = True,
    scenario_family: Optional[str] = None,
    d_min_pool: Optional[float] = None,
    epsilon: float = 0.05,
) -> Optional[AvoidableFairnessAggregate]:
    """Aggregate avoidable disparity (AFD family) over logged trajectory steps."""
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

    r_values = per_step_avoidable(
        steps,
        consequential_only=consequential_only,
        scenario_family=scenario_family,
        d_min_pool=d_min_pool,
        epsilon=epsilon,
    )
    regret_values = sequential_fairness_regret_values(
        steps, consequential_only=consequential_only, d_star_mode="bag_min"
    )

    compressed_r = compressed_consecutive_deviations(r_values)
    compressed_from_states = compress_consecutive_state_deviations(selected)
    # Align compressed avoidable with state compression when lengths match deviations
    if len(compressed_from_states) == len(compressed_r):
        compressed_mean = float(sum(compressed_r) / len(compressed_r))
    else:
        compressed_mean = float(sum(compressed_r) / len(compressed_r)) if compressed_r else 0.0

    tw = _transition_weights(r_values)
    transition_weighted = float(sum(w * r for w, r in zip(tw, r_values)))

    regret_nonneg = [max(0.0, x) for x in regret_values]
    cumulative = float(sum(r_values))
    regret_cumulative = float(sum(regret_nonneg))

    endpoint_d = float(selected[-1]["fairness_metrics"]["deviation"])
    endpoint_dmin = float(selected[-1]["fairness_metrics"].get("minimum_reachable_deviation", endpoint_d))
    endpoint_avoidable = avoidable_disparity(endpoint_d, endpoint_dmin)

    return AvoidableFairnessAggregate(
        avoidable_per_step=tuple(r_values),
        raw_mean=mean_deviation(r_values) if r_values else 0.0,
        compressed_mean=compressed_mean,
        max_avoidable=max(r_values) if r_values else 0.0,
        cumulative=cumulative,
        transition_weighted_mean=transition_weighted,
        sequential_regret=regret_cumulative,
        regret_equals_afd=abs(regret_cumulative - cumulative) <= 1e-9,
        n_consequential_steps=len(r_values),
        endpoint_deviation=endpoint_d,
        endpoint_avoidable=endpoint_avoidable,
    )


def deviation_from_ranking(
    ranking: Sequence[str],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    *,
    mode: str = "unweighted",
) -> float:
    """Helper for synthetic counterfactual trajectories."""
    from agentfairbench.fairness.exposure import exposure_distribution

    exp = exposure_distribution(list(ranking), group_of, mode=mode)
    return float(tv_deviation(exp, target_distribution))
