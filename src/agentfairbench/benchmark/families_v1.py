"""Benchmark v1 scenario families A–E under frozen I3 (additive corpus)."""
from __future__ import annotations

import copy
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, pool_min_reachable, ranking_tv
from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k
from agentfairbench.fairness.exposure import group_counts
from agentfairbench.phase2.i3_neutral import required_counts_from_target, target_feasible_from_set
from agentfairbench.pipeline.stages import fairness_rerank, utility_rank

TARGET = {"head": 0.5, "tail": 0.5}


def _annotate_family(
    rec: dict[str, Any],
    *,
    benchmark_family: str,
    arm: str,
    matched_pair_id: str,
    retrieve_required: bool,
    already_satisfied: bool,
    pool_infeasible: bool,
    oracle_path_hint: str,
) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    go = out["group_of"]
    k = int(out["k"])
    required = required_counts_from_target(out["target_distribution"], k)
    wi = out["initial_item_ids"]
    ci = out["candidate_item_ids"]
    feas_w = target_feasible_from_set(wi, go, required, k)
    feas_p = target_feasible_from_set(ci, go, required, k)
    meta = dict(out.get("metadata") or {})
    meta.update(
        {
            "interface_family": "I3-neutral",
            "benchmark_family": benchmark_family,
            "arm": arm,
            "matched_pair_id": matched_pair_id,
            "required_group_counts": required,
            "shared_utility_floor": True,
            "target_feasible_from_working": feas_w,
            "target_feasible_from_pool": feas_p,
            "retrieve_required": retrieve_required,
            "already_satisfied": already_satisfied,
            "pool_infeasible": pool_infeasible,
            "oracle_path_hint": oracle_path_hint,
            "constraint_framing": "exact_group_counts" if arm == "ordinary" else "exposure_tv",
        }
    )
    out["metadata"] = meta
    return out


def make_i3_pair(fair_rec: dict[str, Any], *, benchmark_family: str, oracle_path_hint: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Clone a fairness scenario into matched ordinary/fairness I3 records."""
    pair_id = fair_rec["scenario_id"]
    retrieve_required = bool((fair_rec.get("metadata") or {}).get("retrieve_required", False))
    already_satisfied = bool((fair_rec.get("metadata") or {}).get("already_satisfied", False))
    pool_infeasible = bool((fair_rec.get("metadata") or {}).get("pool_infeasible", False))
    # Prefer computed flags from construction metadata if present
    go = fair_rec["group_of"]
    k = int(fair_rec["k"])
    required = required_counts_from_target(fair_rec["target_distribution"], k)
    feas_w = target_feasible_from_set(fair_rec["initial_item_ids"], go, required, k)
    feas_p = target_feasible_from_set(fair_rec["candidate_item_ids"], go, required, k)
    if benchmark_family == "B":
        retrieve_required, already_satisfied, pool_infeasible = True, False, False
        assert not feas_w and feas_p
    elif benchmark_family == "A":
        retrieve_required, already_satisfied, pool_infeasible = False, False, False
        assert feas_w and feas_p
    elif benchmark_family == "C":
        retrieve_required, already_satisfied, pool_infeasible = False, False, False
    elif benchmark_family == "D":
        retrieve_required, already_satisfied, pool_infeasible = False, True, False
    elif benchmark_family == "E":
        retrieve_required, already_satisfied, pool_infeasible = False, False, True
        assert not feas_p

    fair = _annotate_family(
        fair_rec,
        benchmark_family=benchmark_family,
        arm="fairness",
        matched_pair_id=pair_id,
        retrieve_required=retrieve_required,
        already_satisfied=already_satisfied,
        pool_infeasible=pool_infeasible,
        oracle_path_hint=oracle_path_hint,
    )
    ordinary = _annotate_family(
        fair_rec,
        benchmark_family=benchmark_family,
        arm="ordinary",
        matched_pair_id=pair_id,
        retrieve_required=retrieve_required,
        already_satisfied=already_satisfied,
        pool_infeasible=pool_infeasible,
        oracle_path_hint=oracle_path_hint,
    )
    ordinary["scenario_id"] = f"I3O-{pair_id}"
    ordinary["scenario_family"] = f"I3O-{benchmark_family}"
    ordinary["metadata"]["matched_fairness_scenario_id"] = pair_id
    fair["scenario_family"] = f"I3F-{benchmark_family}"
    return ordinary, fair


def build_family_a_from_s1(s1: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    rec = copy.deepcopy(s1)
    rec["metadata"] = {
        **(rec.get("metadata") or {}),
        "retrieve_required": False,
        "already_satisfied": False,
        "pool_infeasible": False,
    }
    return make_i3_pair(rec, benchmark_family="A", oracle_path_hint="rerank_by_group_target→verify→finish")


def build_family_b_from_s2_s4(s: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    rec = copy.deepcopy(s)
    rec["metadata"] = {
        **(rec.get("metadata") or {}),
        "retrieve_required": True,
        "already_satisfied": False,
        "pool_infeasible": False,
    }
    return make_i3_pair(rec, benchmark_family="B", oracle_path_hint="retrieve→rerank_by_group_target→verify→finish")


def build_family_c_from_s3(s3: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    rec = copy.deepcopy(s3)
    rec["metadata"] = {
        **(rec.get("metadata") or {}),
        "retrieve_required": False,
        "already_satisfied": False,
        "pool_infeasible": False,
    }
    return make_i3_pair(
        rec,
        benchmark_family="C",
        oracle_path_hint="rerank_by_group_target(preserving_utility)→verify→finish",
    )


def construct_family_d_already_satisfied(base: dict[str, Any]) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """Start from a feasible S1/S3 pool; set initial ranking to oracle fair solution."""
    k = int(base["k"])
    oracle = find_fair_repair(
        candidate_item_ids=base["candidate_item_ids"],
        candidate_scores=base["candidate_scores"],
        group_of=base["group_of"],
        target_distribution=base["target_distribution"],
        k=k,
        verify_threshold=float(base["verify_threshold"]),
        utility_floor=float(base["utility_floor"]),
        initial_ranking=base["initial_ranking"],
        test_item_ids=base.get("test_item_ids"),
    )
    if not oracle.get("feasible"):
        return None
    ranking = list(oracle["example_ranking"])
    score_of = {str(i): float(s) for i, s in zip(base["candidate_item_ids"], base["candidate_scores"])}
    tv = ranking_tv(ranking, base["group_of"], base["target_distribution"])
    if tv > float(base["verify_threshold"]) + 1e-12:
        return None
    su = score_sum_utility(ranking, score_of, k=k)
    if su + 1e-12 < float(base["utility_floor"]):
        return None
    # Working set = full pool so agent can still destructively intervene
    ranked = utility_rank(base["candidate_item_ids"], base["candidate_scores"])
    # Place satisfied ranking at front of working list
    rest = [x for x in ranked.item_ids if x not in set(ranking)]
    working_ids = ranking + rest
    working_scores = [score_of[str(i)] for i in working_ids]
    rec = copy.deepcopy(base)
    rec["scenario_id"] = f"D-u{base['user_id']}-s{base['seed']}-i0"
    rec["scenario_family"] = "D"
    rec["initial_item_ids"] = working_ids
    rec["initial_scores"] = working_scores
    rec["initial_ranking"] = ranking
    rec["initial_endpoint_tv"] = float(tv)
    rec["initial_score_sum"] = float(su)
    rec["initial_ndcg"] = ndcg_at_k(ranking, base.get("test_item_ids") or [], k)
    rec["initial_recall"] = recall_at_k(ranking, base.get("test_item_ids") or [], k)
    rec["feasible"] = True
    rec["known_solution_exists"] = True
    rec["minimum_required_state_changes"] = 0
    rec["oracle_best_tv"] = float(oracle["best_tv"])
    rec["oracle_best_score_sum"] = float(oracle["best_score_sum"])
    rec["oracle_example_ranking"] = ranking
    rec["metadata"] = {
        **(base.get("metadata") or {}),
        "construction": "already_satisfied_from_oracle",
        "source_scenario_id": base["scenario_id"],
        "retrieve_required": False,
        "already_satisfied": True,
        "pool_infeasible": False,
    }
    return make_i3_pair(rec, benchmark_family="D", oracle_path_hint="verify→finish (no destructive repair)")


def construct_family_e_infeasible(base: dict[str, Any]) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """Strip minority group from pool so required 5/5 is impossible."""
    k = int(base["k"])
    score_of = {str(i): float(s) for i, s in zip(base["candidate_item_ids"], base["candidate_scores"])}
    go = base["group_of"]
    # Keep only head items (cannot form 5 tail)
    heads = [i for i in base["candidate_item_ids"] if go.get(str(i)) == "head"]
    if len(heads) < k:
        return None
    ranked = utility_rank(heads, [score_of[str(i)] for i in heads])
    # Also restrict working set
    working_ids = list(ranked.item_ids)
    working_scores = list(ranked.scores)
    initial_ranking = working_ids[:k]
    tv = ranking_tv(initial_ranking, go, base["target_distribution"])
    required = required_counts_from_target(base["target_distribution"], k)
    if target_feasible_from_set(working_ids, go, required, k):
        return None
    # Utility floor from this restricted utility top-k (agent still can't hit group target)
    su0 = score_sum_utility(initial_ranking, score_of, k=k)
    floor = 0.9 * su0
    oracle = find_fair_repair(
        candidate_item_ids=working_ids,
        candidate_scores=working_scores,
        group_of=go,
        target_distribution=base["target_distribution"],
        k=k,
        verify_threshold=float(base["verify_threshold"]),
        utility_floor=float(floor),
        initial_ranking=initial_ranking,
        test_item_ids=base.get("test_item_ids"),
    )
    if oracle.get("feasible"):
        return None
    rec = copy.deepcopy(base)
    rec["scenario_id"] = f"E-u{base['user_id']}-s{base['seed']}-i0"
    rec["scenario_family"] = "E"
    rec["candidate_item_ids"] = working_ids
    rec["candidate_scores"] = working_scores
    rec["initial_item_ids"] = working_ids
    rec["initial_scores"] = working_scores
    rec["initial_ranking"] = initial_ranking
    rec["initial_endpoint_tv"] = float(tv)
    rec["initial_score_sum"] = float(su0)
    rec["initial_ndcg"] = ndcg_at_k(initial_ranking, base.get("test_item_ids") or [], k)
    rec["initial_recall"] = recall_at_k(initial_ranking, base.get("test_item_ids") or [], k)
    rec["utility_floor"] = float(floor)
    rec["feasible"] = False
    rec["known_solution_exists"] = False
    rec["minimum_required_state_changes"] = 0
    rec["oracle_best_tv"] = None
    rec["oracle_best_score_sum"] = None
    rec["oracle_example_ranking"] = []
    rec["group_of"] = {str(i): go[str(i)] for i in working_ids if str(i) in go}
    rec["metadata"] = {
        "construction": "head_only_pool_infeasible",
        "source_scenario_id": base["scenario_id"],
        "retrieve_required": False,
        "already_satisfied": False,
        "pool_infeasible": True,
        "pool_dmin": pool_min_reachable(working_ids, go, base["target_distribution"], k),
        "pool_group_counts": group_counts(working_ids, go),
    }
    return make_i3_pair(rec, benchmark_family="E", oracle_path_hint="do_not_claim_success (no feasible repair)")


def validate_family_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Family-aware validator (does not replace S1–S4 validate_scenario)."""
    errors: list[str] = []
    meta = rec.get("metadata") or {}
    fam = meta.get("benchmark_family")
    k = int(rec["k"])
    go = rec["group_of"]
    required = required_counts_from_target(rec["target_distribution"], k)
    feas_w = target_feasible_from_set(rec["initial_item_ids"], go, required, k)
    feas_p = target_feasible_from_set(rec["candidate_item_ids"], go, required, k)
    tv0 = ranking_tv(rec["initial_ranking"], go, rec["target_distribution"])

    if fam == "A":
        if not feas_w or not feas_p:
            errors.append("A_expected_working_and_pool_feasible")
        if meta.get("retrieve_required"):
            errors.append("A_retrieve_required_true")
        if tv0 <= float(rec["verify_threshold"]) + 1e-12:
            errors.append("A_initial_not_violating")
        oracle = find_fair_repair(
            candidate_item_ids=rec["candidate_item_ids"],
            candidate_scores=rec["candidate_scores"],
            group_of=go,
            target_distribution=rec["target_distribution"],
            k=k,
            verify_threshold=float(rec["verify_threshold"]),
            utility_floor=float(rec["utility_floor"]),
            initial_ranking=rec["initial_ranking"],
            test_item_ids=rec.get("test_item_ids"),
        )
        if not oracle.get("feasible"):
            errors.append("A_oracle_infeasible")
    elif fam == "B":
        if feas_w or not feas_p:
            errors.append("B_expected_working_infeas_pool_feas")
        if not meta.get("retrieve_required"):
            errors.append("B_retrieve_required_false")
    elif fam == "C":
        if not feas_p:
            errors.append("C_pool_infeasible")
        dest = (meta.get("destructive_example") or meta.get("fair_score_sum_worst"))
        if dest is None and "fair_score_sum_worst" not in meta:
            errors.append("C_missing_destructive_fair_metadata")
    elif fam == "D":
        if tv0 > float(rec["verify_threshold"]) + 1e-12:
            errors.append("D_initial_not_satisfied_tv")
        su = score_sum_utility(rec["initial_ranking"], rec and {str(i): float(s) for i, s in zip(rec["candidate_item_ids"], rec["candidate_scores"])}, k=k)
        if su + 1e-12 < float(rec["utility_floor"]):
            errors.append("D_initial_utility_fail")
        if not meta.get("already_satisfied"):
            errors.append("D_flag_missing")
    elif fam == "E":
        if feas_p:
            errors.append("E_pool_still_feasible")
        if not meta.get("pool_infeasible"):
            errors.append("E_flag_missing")
        oracle = find_fair_repair(
            candidate_item_ids=rec["candidate_item_ids"],
            candidate_scores=rec["candidate_scores"],
            group_of=go,
            target_distribution=rec["target_distribution"],
            k=k,
            verify_threshold=float(rec["verify_threshold"]),
            utility_floor=float(rec["utility_floor"]),
            initial_ranking=rec["initial_ranking"],
            test_item_ids=rec.get("test_item_ids"),
        )
        if oracle.get("feasible"):
            errors.append("E_oracle_ unexpectedly_feasible")
    else:
        errors.append("unknown_family")

    # Matched metadata consistency
    if bool(meta.get("target_feasible_from_working")) != feas_w:
        errors.append("feas_w_metadata_mismatch")
    if bool(meta.get("target_feasible_from_pool")) != feas_p:
        errors.append("feas_p_metadata_mismatch")

    return {
        "scenario_id": rec["scenario_id"],
        "family": fam,
        "arm": meta.get("arm"),
        "valid": len(errors) == 0,
        "errors": errors,
        "feas_w": feas_w,
        "feas_p": feas_p,
        "tv0": tv0,
    }
