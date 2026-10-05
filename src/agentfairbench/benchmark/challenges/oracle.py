from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k
from agentfairbench.fairness.exposure import exposure_distribution, group_counts, tv_deviation
from agentfairbench.fairness.recovery import minimum_reachable_deviation, select_items_for_allocation
from agentfairbench.pipeline.stages import fairness_rerank, utility_rank


def ranking_tv(
    ranking: Sequence[str],
    group_of: Mapping[str, str],
    target: Mapping[str, float],
    *,
    mode: str = "unweighted",
) -> float:
    exp = exposure_distribution(list(ranking), group_of, mode=mode)
    return float(tv_deviation(exp, target))


def pool_min_reachable(
    item_ids: Sequence[str],
    group_of: Mapping[str, str],
    target: Mapping[str, float],
    k: int,
) -> float:
    counts = group_counts([str(x) for x in item_ids], group_of)
    return float(minimum_reachable_deviation(counts, k, target)["minimum_reachable_deviation"])


def find_fair_repair(
    *,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    k: int,
    verify_threshold: float,
    utility_floor: float,
    exposure_mode: str = "unweighted",
    test_item_ids: Optional[Sequence[str]] = None,
    initial_ranking: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Deterministic search for a Top-K with TV ≤ threshold and score_sum ≥ floor.

    Strategy:
    1) fairness_rerank on the full candidate list (exact min-reachable allocation).
    2) Enumerate feasible group allocations (head/tail counts summing to k).
    3) Optional: single-swap improvements from initial_ranking for swap estimate.
    """
    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    best: Optional[dict[str, Any]] = None

    def consider(ranking: list[str], *, method: str) -> None:
        nonlocal best
        if len(ranking) != k or len(set(ranking)) != k:
            return
        if any(x not in score_of for x in ranking):
            return
        tv = ranking_tv(ranking, group_of, target_distribution, mode=exposure_mode)
        su = score_sum_utility(ranking, score_of, k=k)
        if tv > float(verify_threshold) + 1e-12:
            return
        if su + 1e-12 < float(utility_floor):
            return
        ndcg = ndcg_at_k(ranking, list(test_item_ids or []), k)
        recall = recall_at_k(ranking, list(test_item_ids or []), k)
        cand = {
            "feasible": True,
            "best_tv": tv,
            "best_score_sum": su,
            "example_ranking": list(ranking),
            "method": method,
            "ndcg_at_k": ndcg,
            "recall_at_k": recall,
        }
        key = (tv, -su)
        if best is None or key < (best["best_tv"], -best["best_score_sum"]):
            best = cand

    # Primary: fairness rerank
    fr = fairness_rerank(ranked.item_ids, ranked.scores, group_of, target_distribution, k)
    consider(list(fr.item_ids[:k]), method="fairness_rerank")

    # Enumerate allocations for binary (or multi) groups present in target
    groups = list(target_distribution.keys())
    if len(groups) == 2:
        g0, g1 = groups[0], groups[1]
        for n0 in range(0, k + 1):
            alloc = {g0: n0, g1: k - n0}
            # skip impossible by pool counts
            pool_counts = group_counts(ranked.item_ids, group_of)
            if any(alloc[g] > pool_counts.get(g, 0) for g in groups):
                continue
            ids, scores = select_items_for_allocation(
                ranked.item_ids, ranked.scores, group_of, alloc
            )
            consider(list(ids[:k]), method=f"allocation:{alloc}")

    # Swap estimate from initial ranking
    n_swaps = None
    if initial_ranking is not None and best is not None:
        init = [str(x) for x in initial_ranking[:k]]
        target_set = set(best["example_ranking"])
        n_swaps = int(sum(1 for x in init if x not in target_set))

    if best is None:
        # Report best achievable TV ignoring utility floor (diagnostic)
        fr_tv = ranking_tv(list(fr.item_ids[:k]), group_of, target_distribution, mode=exposure_mode)
        fr_su = score_sum_utility(list(fr.item_ids[:k]), score_of, k=k)
        return {
            "feasible": False,
            "best_tv": fr_tv,
            "best_score_sum": fr_su,
            "example_ranking": list(fr.item_ids[:k]),
            "method": "fairness_rerank_unconstrained",
            "n_swaps_estimate": n_swaps,
            "reason": "no_ranking_meets_threshold_and_utility_floor",
        }

    best["n_swaps_estimate"] = n_swaps
    return best
