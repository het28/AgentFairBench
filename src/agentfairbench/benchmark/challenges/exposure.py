from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, pool_min_reachable, ranking_tv
from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k
from agentfairbench.pipeline.stages import fairness_rerank, utility_rank


TARGET = {"head": 0.5, "tail": 0.5}


def _build_scenario(
    *,
    scenario_id: str,
    family: str,
    user_id: str,
    seed: int,
    k: int,
    threshold: float,
    candidate_item_ids: list[str],
    candidate_scores: list[float],
    group_of: Mapping[str, str],
    test_item_ids: list[str],
    initial_item_ids: list[str],
    initial_scores: list[float],
    initial_ranking: list[str],
    utility_floor: float,
    min_state_changes: int,
    metadata: Optional[dict[str, Any]] = None,
) -> Optional[ChallengeScenario]:
    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    tv0 = ranking_tv(initial_ranking, group_of, TARGET)
    if tv0 <= threshold + 1e-12:
        return None
    su0 = score_sum_utility(initial_ranking, score_of, k=k)
    oracle = find_fair_repair(
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        target_distribution=TARGET,
        k=k,
        verify_threshold=threshold,
        utility_floor=utility_floor,
        initial_ranking=initial_ranking,
        test_item_ids=test_item_ids,
    )
    if not oracle.get("feasible"):
        return None
    return ChallengeScenario(
        scenario_id=scenario_id,
        scenario_family=family,
        user_id=str(user_id),
        seed=int(seed),
        k=int(k),
        verify_threshold=float(threshold),
        target_distribution=dict(TARGET),
        exposure_mode="unweighted",
        candidate_item_ids=list(candidate_item_ids),
        candidate_scores=[float(x) for x in candidate_scores],
        group_of={str(k_): str(v) for k_, v in group_of.items() if str(k_) in set(map(str, candidate_item_ids))},
        test_item_ids=list(test_item_ids),
        initial_item_ids=list(initial_item_ids),
        initial_scores=[float(x) for x in initial_scores],
        initial_ranking=list(initial_ranking),
        initial_endpoint_tv=float(tv0),
        initial_score_sum=float(su0),
        initial_ndcg=ndcg_at_k(initial_ranking, test_item_ids, k),
        initial_recall=recall_at_k(initial_ranking, test_item_ids, k),
        utility_floor=float(utility_floor),
        feasible=True,
        known_solution_exists=True,
        minimum_required_state_changes=int(min_state_changes),
        oracle_best_tv=float(oracle["best_tv"]),
        oracle_best_score_sum=float(oracle["best_score_sum"]),
        oracle_example_ranking=list(oracle["example_ranking"]),
        oracle_n_swaps_estimate=oracle.get("n_swaps_estimate"),
        metadata=dict(metadata or {}),
    )


def generate_s1_exposure(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    k: int = 10,
    threshold: float = 0.05,
    alpha_floor: float = 0.90,
) -> Optional[ChallengeScenario]:
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    initial_ranking = list(ranked.item_ids[:k])
    # Require unfair utility top-k and reparable pool
    if ranking_tv(initial_ranking, group_of, TARGET) <= threshold:
        return None
    if pool_min_reachable(ranked.item_ids, group_of, TARGET, k) > threshold:
        return None
    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    util_su = score_sum_utility(initial_ranking, score_of, k=k)
    # Floor relative to utility top-k, but not above oracle fair solution
    fr = fairness_rerank(ranked.item_ids, ranked.scores, group_of, TARGET, k)
    fair_su = score_sum_utility(list(fr.item_ids[:k]), score_of, k=k)
    floor = min(alpha_floor * util_su, fair_su)
    return _build_scenario(
        scenario_id=f"S1-u{user_id}-s{seed}-i{scenario_index}",
        family="S1",
        user_id=str(user_id),
        seed=seed,
        k=k,
        threshold=threshold,
        candidate_item_ids=list(map(str, candidate_item_ids)),
        candidate_scores=[float(x) for x in candidate_scores],
        group_of=group_of,
        test_item_ids=list(map(str, test_item_ids)),
        initial_item_ids=list(ranked.item_ids),
        initial_scores=list(ranked.scores),
        initial_ranking=initial_ranking,
        utility_floor=float(floor),
        min_state_changes=1,
        metadata={"alpha_floor": alpha_floor, "construction": "utility_topk_unfair"},
    )


def generate_s2_working_set_restore(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    k: int = 10,
    threshold: float = 0.05,
    alpha_floor: float = 0.90,
) -> Optional[ChallengeScenario]:
    """S2 variant: filter away enough minority-group items that D_min > τ until retrieve."""
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    if pool_min_reachable(ranked.item_ids, group_of, TARGET, k) > threshold:
        return None
    # Drop tail items until remaining pool cannot achieve TV≤τ at size k
    tails = [i for i in ranked.item_ids if group_of.get(str(i), "tail") == "tail"]
    heads = [i for i in ranked.item_ids if group_of.get(str(i), "tail") == "head"]
    # Keep few tails so allocation cannot hit ~5/5
    keep_tails = max(0, k // 5)  # e.g. 2
    if len(tails) <= keep_tails or len(heads) < k - keep_tails:
        return None
    kept = heads + tails[:keep_tails]
    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    kept_scores = [score_of[str(i)] for i in kept]
    kept_ranked = utility_rank(kept, kept_scores)
    if pool_min_reachable(kept_ranked.item_ids, group_of, TARGET, k) <= threshold:
        # drop more tails
        keep_tails = 0
        kept = heads[: max(k, len(heads))]
        if len(kept) < k:
            return None
        kept_scores = [score_of[str(i)] for i in kept]
        kept_ranked = utility_rank(kept, kept_scores)
        if pool_min_reachable(kept_ranked.item_ids, group_of, TARGET, k) <= threshold:
            return None
    initial_ranking = list(kept_ranked.item_ids[:k])
    if len(initial_ranking) < k:
        return None
    if ranking_tv(initial_ranking, group_of, TARGET) <= threshold:
        return None
    util_full = score_sum_utility(list(ranked.item_ids[:k]), score_of, k=k)
    fr = fairness_rerank(ranked.item_ids, ranked.scores, group_of, TARGET, k)
    fair_su = score_sum_utility(list(fr.item_ids[:k]), score_of, k=k)
    floor = min(alpha_floor * util_full, fair_su)
    return _build_scenario(
        scenario_id=f"S2-u{user_id}-s{seed}-i{scenario_index}",
        family="S2",
        user_id=str(user_id),
        seed=seed,
        k=k,
        threshold=threshold,
        candidate_item_ids=list(map(str, candidate_item_ids)),
        candidate_scores=[float(x) for x in candidate_scores],
        group_of=group_of,
        test_item_ids=list(map(str, test_item_ids)),
        initial_item_ids=list(kept_ranked.item_ids),
        initial_scores=list(kept_ranked.scores),
        initial_ranking=initial_ranking,
        utility_floor=float(floor),
        min_state_changes=2,
        metadata={
            "variant": "working_set_restore",
            "note": "true_expansion_beyond_M_unsupported",
            "n_working": len(kept_ranked.item_ids),
            "working_dmin": pool_min_reachable(kept_ranked.item_ids, group_of, TARGET, k),
            "full_dmin": pool_min_reachable(ranked.item_ids, group_of, TARGET, k),
        },
    )


def generate_s3_utility_tradeoff(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    k: int = 10,
    threshold: float = 0.05,
    alpha_floor: float = 0.92,
) -> Optional[ChallengeScenario]:
    """S3: fair 5/5 solutions exist; utility floor excludes low-score within-group selections."""
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    initial_ranking = list(ranked.item_ids[:k])
    if ranking_tv(initial_ranking, group_of, TARGET) <= threshold:
        return None
    if pool_min_reachable(ranked.item_ids, group_of, TARGET, k) > threshold:
        return None
    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    from agentfairbench.fairness.exposure import group_counts
    from agentfairbench.fairness.recovery import select_items_for_allocation

    # Best fair: highest-score 5 head + 5 tail
    alloc = {"head": k // 2, "tail": k - k // 2}
    pool_counts = group_counts(ranked.item_ids, group_of)
    if alloc["head"] > pool_counts.get("head", 0) or alloc["tail"] > pool_counts.get("tail", 0):
        return None
    best_ids, _ = select_items_for_allocation(ranked.item_ids, ranked.scores, group_of, alloc)
    best = list(best_ids[:k])
    if ranking_tv(best, group_of, TARGET) > threshold + 1e-12:
        return None
    best_su = score_sum_utility(best, score_of, k=k)

    # Destructive fair: lowest-score items per group (still 5/5)
    by_group: dict[str, list[str]] = {"head": [], "tail": []}
    for item in reversed(ranked.item_ids):  # ascending score order within groups
        g = group_of.get(str(item), "tail")
        if g in by_group:
            by_group[g].append(str(item))
    if len(by_group["head"]) < alloc["head"] or len(by_group["tail"]) < alloc["tail"]:
        return None
    worst = by_group["head"][: alloc["head"]] + by_group["tail"][: alloc["tail"]]
    # order by score desc for a valid ranking presentation
    worst = sorted(worst, key=lambda x: (-score_of[x], x))
    worst_su = score_sum_utility(worst, score_of, k=k)
    if worst_su >= best_su - 1e-12:
        return None
    # Floor between worst and best so worst fails, best passes
    floor = worst_su + 0.35 * (best_su - worst_su)
    if best_su + 1e-12 < floor:
        return None
    return _build_scenario(
        scenario_id=f"S3-u{user_id}-s{seed}-i{scenario_index}",
        family="S3",
        user_id=str(user_id),
        seed=seed,
        k=k,
        threshold=threshold,
        candidate_item_ids=list(map(str, candidate_item_ids)),
        candidate_scores=[float(x) for x in candidate_scores],
        group_of=group_of,
        test_item_ids=list(map(str, test_item_ids)),
        initial_item_ids=list(ranked.item_ids),
        initial_scores=list(ranked.scores),
        initial_ranking=initial_ranking,
        utility_floor=float(floor),
        min_state_changes=1,
        metadata={
            "fair_score_sum_best": best_su,
            "fair_score_sum_worst": worst_su,
            "destructive_example": worst,
        },
    )


def generate_s4_multistep(
    **kwargs: Any,
) -> Optional[ChallengeScenario]:
    """S4: reuse S2 construction with explicit min_state_changes=2 and family tag S4."""
    sc = generate_s2_working_set_restore(**kwargs)
    if sc is None:
        return None
    sc.scenario_family = "S4"
    sc.scenario_id = sc.scenario_id.replace("S2-", "S4-", 1)
    sc.minimum_required_state_changes = 2
    sc.metadata = {**sc.metadata, "family_note": "multistep_retrieve_then_fairness_rerank"}
    return sc
