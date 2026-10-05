from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k
from agentfairbench.fairness.exposure import exposure_distribution, group_counts, tv_deviation
from agentfairbench.fairness.recovery import (
    minimum_reachable_deviation,
    select_items_for_allocation,
)
from agentfairbench.trajectories.schema import TrajectoryStep, trajectory_id_for


@dataclass
class RankingState:
    item_ids: list[str]
    scores: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def topk(self, k: int) -> "RankingState":
        return RankingState(item_ids=self.item_ids[:k], scores=self.scores[:k], metadata=dict(self.metadata))

    def as_pairs(self) -> list[tuple[str, float]]:
        return list(zip(self.item_ids, self.scores))


def utility_rank(item_ids: Sequence[str], scores: Sequence[float]) -> RankingState:
    """Sort by descending score, breaking ties by item id."""
    if len(item_ids) != len(scores):
        raise ValueError("item_ids and scores must have the same length")
    paired = sorted(
        ((str(i), float(s)) for i, s in zip(item_ids, scores)),
        key=lambda x: (-x[1], x[0]),
    )
    return RankingState(item_ids=[p[0] for p in paired], scores=[p[1] for p in paired])


def fairness_rerank(
    item_ids: Sequence[str],
    scores: Sequence[float],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    k: int,
    *,
    unknown_group: str = "tail",
) -> RankingState:
    """Select a size-K list realizing the minimum reachable group-count deviation.

    Selected items are then ordered by original utility score. This changes
    membership of the top-K; it does not invent scores.
    """
    ranked = utility_rank(item_ids, scores)
    counts = group_counts(ranked.item_ids, group_of, unknown_group=unknown_group)
    result = minimum_reachable_deviation(counts, k, target_distribution)
    chosen_ids, chosen_scores = select_items_for_allocation(
        ranked.item_ids,
        ranked.scores,
        group_of,
        result["allocation"],
        unknown_group=unknown_group,
    )
    state = RankingState(
        item_ids=chosen_ids[:k],
        scores=chosen_scores[:k],
        metadata={
            "minimum_reachable_deviation": result["minimum_reachable_deviation"],
            "allocation": result["allocation"],
            "k_effective": result["k_effective"],
        },
    )
    return state


def candidate_balance(
    item_ids: Sequence[str],
    scores: Sequence[float],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    k: int,
    *,
    unknown_group: str = "tail",
) -> RankingState:
    """Largest remaining pool whose unweighted group mix is as close as possible to T.

    Under-represented groups are never downsampled to create slack. The search
    is over pool sizes in [min(K, n), n] and reuses ``minimum_reachable_deviation``.
    """
    ranked = utility_rank(item_ids, scores)
    counts = group_counts(ranked.item_ids, group_of, unknown_group=unknown_group)
    n_items = len(ranked.item_ids)
    if n_items == 0:
        return RankingState(item_ids=[], scores=[], metadata={"reason": "empty_pool"})
    k_min = min(k, n_items)
    best_key: Optional[tuple[float, int]] = None
    best_alloc: Optional[dict[str, int]] = None
    best_k = k_min
    best_d = 0.0
    for pool_k in range(n_items, k_min - 1, -1):
        result = minimum_reachable_deviation(counts, pool_k, target_distribution)
        key = (float(result["minimum_reachable_deviation"]), -pool_k)
        if best_key is None or key < best_key:
            best_key = key
            best_alloc = result["allocation"]
            best_k = pool_k
            best_d = float(result["minimum_reachable_deviation"])
    assert best_alloc is not None
    chosen_ids, chosen_scores = select_items_for_allocation(
        ranked.item_ids,
        ranked.scores,
        group_of,
        best_alloc,
        unknown_group=unknown_group,
    )
    removed = [item for item in ranked.item_ids if item not in set(chosen_ids)]
    return RankingState(
        item_ids=chosen_ids,
        scores=chosen_scores,
        metadata={
            "pool_size": best_k,
            "minimum_reachable_deviation": best_d,
            "allocation": best_alloc,
            "removed_item_ids": removed,
        },
    )


def verify_deviation(
    item_ids: Sequence[str],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    threshold: float,
    *,
    mode: str = "unweighted",
) -> dict[str, Any]:
    exposure = exposure_distribution(item_ids, group_of, mode=mode)
    deviation = tv_deviation(exposure, target_distribution)
    return {
        "deviation": deviation,
        "threshold": float(threshold),
        "violated": bool(deviation > float(threshold)),
        "exposure": exposure,
    }


def attach_step_metrics(
    step: TrajectoryStep,
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    *,
    mode: str,
    k: int,
    test_item_ids: Optional[Sequence[str]] = None,
) -> TrajectoryStep:
    items = step.output_item_ids
    if items:
        exposure = exposure_distribution(items, group_of, mode=mode)
        counts = group_counts(items, group_of)
        reachable = minimum_reachable_deviation(counts, k, target_distribution)
        step.fairness_metrics = {
            "deviation": tv_deviation(exposure, target_distribution),
            "exposure": exposure,
            "group_counts": counts,
            "minimum_reachable_deviation": reachable["minimum_reachable_deviation"],
            "reachable_allocation": reachable["allocation"],
            "feasible_full_k": reachable["feasible_full_k"],
            "exposure_mode": mode,
        }
        if test_item_ids is not None:
            rec_k = min(k, len(items))
            step.utility_metrics = {
                "recall_at_k": recall_at_k(items, test_item_ids, rec_k if rec_k > 0 else k),
                "ndcg_at_k": ndcg_at_k(items, test_item_ids, rec_k if rec_k > 0 else k),
                "k": rec_k,
            }
    return step


def make_step(
    *,
    run_id: str,
    dataset: str,
    model: str,
    seed: int,
    user_id: str,
    policy: str,
    step_index: int,
    stage_name: str,
    action_type: str,
    input_item_ids: Sequence[str],
    output_item_ids: Sequence[str],
    scores: Optional[Sequence[float]],
    consequential: bool,
    metadata: Optional[dict[str, Any]] = None,
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    mode: str,
    k: int,
    test_item_ids: Optional[Sequence[str]] = None,
) -> TrajectoryStep:
    step = TrajectoryStep(
        run_id=run_id,
        dataset=dataset,
        model=model,
        seed=seed,
        user_id=str(user_id),
        trajectory_id=trajectory_id_for(run_id, str(user_id)),
        step_index=step_index,
        stage_name=stage_name,
        action_type=action_type,
        input_item_ids=[str(x) for x in input_item_ids],
        output_item_ids=[str(x) for x in output_item_ids],
        scores=None if scores is None else [float(s) for s in scores],
        metadata=dict(metadata or {}),
        consequential=consequential,
        policy=policy,
    )
    return attach_step_metrics(
        step,
        group_of,
        target_distribution,
        mode=mode,
        k=k,
        test_item_ids=test_item_ids,
    )
