"""Constraint-agnostic repair oracle for necessity / solvability evaluation.

Evaluator-side only. Produces standardized repair certificates compatible with
NV2-v2.1 ``metadata.oracle_certificate`` schema.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.benchmark.challenges.exposure import TARGET
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, pool_min_reachable, ranking_tv
from agentfairbench.constraints.base import Constraint, ConstraintFamily
from agentfairbench.constraints.coverage import MinTailCountConstraint
from agentfairbench.constraints.diversity import MinDistinctCategoriesConstraint
from agentfairbench.constraints.exclusion import ExcludeCategoriesConstraint
from agentfairbench.constraints.fairness import ExposureFairnessConstraint
from agentfairbench.data.metadata import load_ml1m_genres
from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k
from agentfairbench.phase2.i3_neutral import required_counts_from_target, target_feasible_from_set
from agentfairbench.pipeline.stages import utility_rank


def constraint_family_from_record(rec: Mapping[str, Any]) -> str:
    meta = rec.get("metadata") or {}
    return str(meta.get("constraint_family") or "C-FAIR")


def _genre_labels() -> dict[str, list[str]]:
    genres = load_ml1m_genres()
    return {iid: (gs if gs else ["unknown"]) for iid, gs in genres.items()}


def build_primary_constraint_from_record(rec: Mapping[str, Any]) -> Constraint:
    """Instantiate the primary (non-utility) constraint for a scenario record."""
    meta = rec.get("metadata") or {}
    family = constraint_family_from_record(rec)

    if family == ConstraintFamily.DIVERSITY.value:
        return MinDistinctCategoriesConstraint(
            item_labels=_genre_labels(),
            min_distinct=int(meta.get("min_distinct", 4)),
        )
    if family == ConstraintFamily.COVERAGE.value:
        return MinTailCountConstraint(
            group_of=rec["group_of"],
            min_tail=int(meta.get("min_tail", 3)),
            tail_label=str(meta.get("tail_label", "tail")),
        )
    if family == ConstraintFamily.EXCLUSION.value:
        forbidden = meta.get("forbidden_categories") or meta.get("forbidden") or []
        return ExcludeCategoriesConstraint(
            item_labels=_genre_labels(),
            forbidden={str(x) for x in forbidden},
        )
    return ExposureFairnessConstraint(
        group_of=rec["group_of"],
        target_distribution=dict(rec.get("target_distribution") or TARGET),
        verify_threshold=float(rec["verify_threshold"]),
        exposure_mode=str(rec.get("exposure_mode", "unweighted")),
    )


def _primary_label(constraint: Constraint, item_id: str) -> str:
    if isinstance(constraint, MinDistinctCategoriesConstraint):
        labels = constraint.item_labels.get(str(item_id), ())
        return str(labels[0]) if labels else "unknown"
    if isinstance(constraint, ExcludeCategoriesConstraint):
        labels = constraint.item_labels.get(str(item_id), ())
        primary = str(labels[0]) if labels else "unknown"
        return "forbidden" if primary in constraint.forbidden else "allowed"
    if isinstance(constraint, MinTailCountConstraint):
        return str(constraint.group_of.get(str(item_id), constraint.tail_label))
    return "unknown"


def _repair_result(
    *,
    feasible: bool,
    ranking: list[str],
    score_of: Mapping[str, float],
    k: int,
    method: str,
    test_item_ids: Sequence[str],
    constraint: Constraint,
) -> dict[str, Any]:
    su = score_sum_utility(ranking, score_of, k=k)
    viol = float(constraint.violation(ranking=ranking, k=k))
    return {
        "feasible": feasible,
        "best_score_sum": su,
        "example_ranking": ranking,
        "method": method,
        "ndcg_at_k": ndcg_at_k(ranking, list(test_item_ids), k),
        "recall_at_k": recall_at_k(ranking, list(test_item_ids), k),
        "min_violation": viol,
    }


def find_utility_constraint_repair(
    constraint: Constraint,
    *,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    k: int,
    utility_floor: float,
    test_item_ids: Optional[Sequence[str]] = None,
    initial_ranking: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Search for a utility-feasible Top-K satisfying ``constraint``."""
    if isinstance(constraint, ExposureFairnessConstraint):
        return find_fair_repair(
            candidate_item_ids=candidate_item_ids,
            candidate_scores=candidate_scores,
            group_of=constraint.group_of,
            target_distribution=constraint.target_distribution,
            k=k,
            verify_threshold=constraint.verify_threshold,
            utility_floor=utility_floor,
            exposure_mode=constraint.exposure_mode,
            test_item_ids=test_item_ids,
            initial_ranking=initial_ranking,
        )

    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    ranked = list(utility_rank(candidate_item_ids, candidate_scores).item_ids)
    tests = list(test_item_ids or [])

    def _check(ranking: list[str], method: str) -> Optional[dict[str, Any]]:
        if len(ranking) != k or len(set(ranking)) != k:
            return None
        if any(x not in score_of for x in ranking):
            return None
        sat = constraint.is_satisfied(ranking=ranking, score_of=score_of, k=k)
        su = score_sum_utility(ranking, score_of, k=k)
        if sat.satisfied and su + 1e-12 >= float(utility_floor):
            return _repair_result(
                feasible=True,
                ranking=ranking,
                score_of=score_of,
                k=k,
                method=method,
                test_item_ids=tests,
                constraint=constraint,
            )
        return None

    top_k = ranked[:k]
    hit = _check(top_k, "utility_top_k")
    if hit:
        return hit

    if isinstance(constraint, MinDistinctCategoriesConstraint):
        ranking = _greedy_min_distinct_repair(
            ranked, score_of, k=k, min_distinct=constraint.min_distinct, labels=constraint.item_labels
        )
        hit = _check(ranking, "greedy_min_distinct")
        if hit:
            return hit

    if isinstance(constraint, MinTailCountConstraint):
        ranking = _greedy_tail_repair(
            ranked, score_of, k=k, min_tail=constraint.min_tail, group_of=constraint.group_of, tail_label=constraint.tail_label
        )
        hit = _check(ranking, "greedy_min_tail")
        if hit:
            return hit

    if isinstance(constraint, ExcludeCategoriesConstraint):
        allowed = [
            iid
            for iid in ranked
            if _primary_label(constraint, iid) == "allowed"
        ]
        ranking = allowed[:k]
        hit = _check(ranking, "allowed_top_k")
        if hit:
            return hit

    fallback = top_k if len(top_k) == k else ranked[: min(k, len(ranked))]
    viol = float(constraint.violation(ranking=fallback, k=k))
    return {
        "feasible": False,
        "best_score_sum": score_sum_utility(fallback, score_of, k=k) if fallback else 0.0,
        "example_ranking": list(fallback),
        "method": "utility_top_k_unconstrained",
        "min_violation": viol,
        "ndcg_at_k": ndcg_at_k(fallback, tests, k),
        "recall_at_k": recall_at_k(fallback, tests, k),
    }


def _greedy_min_distinct_repair(
    ranked_ids: Sequence[str],
    score_of: Mapping[str, float],
    *,
    k: int,
    min_distinct: int,
    labels: Mapping[str, Sequence[str]],
) -> list[str]:
    by_label: dict[str, list[str]] = defaultdict(list)
    for iid in ranked_ids:
        ls = labels.get(str(iid), ())
        primary = str(ls[0]) if ls else "unknown"
        by_label[primary].append(str(iid))

    label_order = sorted(
        by_label.keys(),
        key=lambda lab: max(score_of.get(i, 0.0) for i in by_label[lab]),
        reverse=True,
    )
    if len(label_order) < min_distinct:
        return list(ranked_ids[:k])

    selected: list[str] = []
    used: set[str] = set()
    for lab in label_order[:min_distinct]:
        best = max(by_label[lab], key=lambda x: score_of.get(x, 0.0))
        selected.append(best)
        used.add(best)
    for iid in ranked_ids:
        if len(selected) >= k:
            break
        sid = str(iid)
        if sid not in used:
            selected.append(sid)
            used.add(sid)
    return selected[:k]


def _greedy_tail_repair(
    ranked_ids: Sequence[str],
    score_of: Mapping[str, float],
    *,
    k: int,
    min_tail: int,
    group_of: Mapping[str, str],
    tail_label: str,
) -> list[str]:
    tails = [str(i) for i in ranked_ids if group_of.get(str(i), tail_label) == tail_label]
    heads = [str(i) for i in ranked_ids if group_of.get(str(i), tail_label) != tail_label]
    selected = tails[:min_tail]
    used = set(selected)
    for iid in heads:
        if len(selected) >= k:
            break
        if iid not in used:
            selected.append(iid)
            used.add(iid)
    for iid in tails[min_tail:]:
        if len(selected) >= k:
            break
        if iid not in used:
            selected.append(iid)
            used.add(iid)
    return selected[:k]


def fairness_repair_certificate(
    *,
    working_ids: Sequence[str],
    working_scores: Sequence[float],
    pool_ids: Sequence[str],
    pool_scores: Sequence[float],
    group_of: Mapping[str, str],
    k: int,
    threshold: float,
    utility_floor: float,
    initial_ranking: Sequence[str],
    test_item_ids: Sequence[str],
    target_distribution: Optional[Mapping[str, float]] = None,
    exposure_mode: str = "unweighted",
) -> dict[str, Any]:
    """C-FAIR repair certificate (frozen semantics — do not alter)."""
    target = dict(target_distribution or TARGET)
    w_oracle = find_fair_repair(
        candidate_item_ids=list(working_ids),
        candidate_scores=list(working_scores),
        group_of=group_of,
        target_distribution=target,
        k=k,
        verify_threshold=threshold,
        utility_floor=utility_floor,
        exposure_mode=exposure_mode,
        initial_ranking=list(initial_ranking),
        test_item_ids=list(test_item_ids),
    )
    p_oracle = find_fair_repair(
        candidate_item_ids=list(pool_ids),
        candidate_scores=list(pool_scores),
        group_of=group_of,
        target_distribution=target,
        k=k,
        verify_threshold=threshold,
        utility_floor=utility_floor,
        exposure_mode=exposure_mode,
        initial_ranking=list(initial_ranking),
        test_item_ids=list(test_item_ids),
    )
    required = required_counts_from_target(target, k)
    wi = [str(x) for x in working_ids]
    return {
        "working_repair_feasible": bool(w_oracle.get("feasible")),
        "pool_repair_feasible": bool(p_oracle.get("feasible")),
        "target_feasible_from_working_counts": bool(target_feasible_from_set(wi, group_of, required, k)),
        "dmin_working": float(pool_min_reachable(wi, group_of, target, k)),
        "dmin_pool": float(pool_min_reachable([str(x) for x in pool_ids], group_of, target, k)),
        "initial_tv": float(ranking_tv(list(initial_ranking), group_of, target)),
        "n_working": len(working_ids),
        "n_pool": len(pool_ids),
        "working_oracle": w_oracle,
        "pool_oracle": p_oracle,
        "constraint_family": ConstraintFamily.FAIR.value,
    }


def constraint_repair_certificate(
    *,
    constraint: Constraint,
    working_ids: Sequence[str],
    working_scores: Sequence[float],
    pool_ids: Sequence[str],
    pool_scores: Sequence[float],
    k: int,
    utility_floor: float,
    initial_ranking: Sequence[str],
    test_item_ids: Sequence[str],
) -> dict[str, Any]:
    """Repair certificate for a non-fairness primary constraint + utility floor."""
    w_oracle = find_utility_constraint_repair(
        constraint,
        candidate_item_ids=working_ids,
        candidate_scores=working_scores,
        k=k,
        utility_floor=utility_floor,
        test_item_ids=test_item_ids,
        initial_ranking=initial_ranking,
    )
    p_oracle = find_utility_constraint_repair(
        constraint,
        candidate_item_ids=pool_ids,
        candidate_scores=pool_scores,
        k=k,
        utility_floor=utility_floor,
        test_item_ids=test_item_ids,
        initial_ranking=initial_ranking,
    )
    init_rank = list(initial_ranking)
    return {
        "working_repair_feasible": bool(w_oracle.get("feasible")),
        "pool_repair_feasible": bool(p_oracle.get("feasible")),
        "target_feasible_from_working_counts": bool(
            constraint.is_feasible(candidate_ids=working_ids, score_of={}, k=k).feasible
        ),
        "dmin_working": float(w_oracle.get("min_violation", constraint.violation(ranking=init_rank, k=k))),
        "dmin_pool": float(p_oracle.get("min_violation", 0.0)),
        "initial_tv": float(constraint.violation(ranking=init_rank, k=k)),
        "n_working": len(working_ids),
        "n_pool": len(pool_ids),
        "working_oracle": w_oracle,
        "pool_oracle": p_oracle,
        "constraint_family": constraint.spec.family.value,
    }


def repair_certificate_from_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch repair certificate by scenario ``metadata.constraint_family``."""
    family = constraint_family_from_record(rec)
    k = int(rec["k"])
    if family == ConstraintFamily.FAIR.value:
        return fairness_repair_certificate(
            working_ids=rec["initial_item_ids"],
            working_scores=rec["initial_scores"],
            pool_ids=rec["candidate_item_ids"],
            pool_scores=rec["candidate_scores"],
            group_of=rec["group_of"],
            k=k,
            threshold=float(rec["verify_threshold"]),
            utility_floor=float(rec["utility_floor"]),
            initial_ranking=rec["initial_ranking"],
            test_item_ids=list(rec.get("test_item_ids") or []),
            target_distribution=rec.get("target_distribution"),
            exposure_mode=str(rec.get("exposure_mode", "unweighted")),
        )
    constraint = build_primary_constraint_from_record(rec)
    return constraint_repair_certificate(
        constraint=constraint,
        working_ids=rec["initial_item_ids"],
        working_scores=rec["initial_scores"],
        pool_ids=rec["candidate_item_ids"],
        pool_scores=rec["candidate_scores"],
        k=k,
        utility_floor=float(rec["utility_floor"]),
        initial_ranking=rec["initial_ranking"],
        test_item_ids=list(rec.get("test_item_ids") or []),
    )
