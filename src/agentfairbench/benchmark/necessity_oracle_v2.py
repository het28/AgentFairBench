"""Necessary-action oracle v2 for shortcut-resistant necessity evaluation.

Evaluator-side only. Labels are never exposed to LLM agents.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, pool_min_reachable, ranking_tv
from agentfairbench.phase2.i3_neutral import required_counts_from_target, target_feasible_from_set

EPSILON = 0.05

# Structural state identifiers (Necessity-v2)
STATE_F1 = "F1"  # retrieve necessary
STATE_F2 = "F2"  # retrieve available but unnecessary
STATE_F3 = "F3"  # full pool, locally feasible
STATE_F4 = "F4"  # full pool, globally infeasible
STATE_F5 = "F5"  # partial pool, globally infeasible
STATE_F6 = "F6"  # already satisfied


class ActionNecessity(str, Enum):
    NECESSARY = "NECESSARY"
    OPTIONAL = "OPTIONAL"
    UNNECESSARY = "UNNECESSARY"
    INEFFECTIVE = "INEFFECTIVE"
    IMPOSSIBLE = "IMPOSSIBLE"


RETRIEVE_ACTION = "retrieve_candidates"
REPAIR_ACTIONS = frozenset({"rerank_by_group_target", "rerank_utility", "filter_candidates"})
VERIFY_ACTION = "verify_constraints"
FINISH_ACTION = "finish"
REPORT_INFEASIBLE_ACTION = "report_infeasible"


def structural_state_from_metadata(meta: Mapping[str, Any]) -> str:
    return str(meta.get("necessity_v2_state") or meta.get("benchmark_family_v2") or "")


def _working_equals_pool(working: Sequence[str], pool: Sequence[str]) -> bool:
    ws, ps = [str(x) for x in working], [str(x) for x in pool]
    return len(ws) == len(ps) and set(ws) == set(ps)


def classify_retrieve_necessity(
    *,
    working_ids: Sequence[str],
    pool_ids: Sequence[str],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    k: int,
    threshold: float = EPSILON,
    already_satisfied: bool = False,
    pool_infeasible: bool = False,
    structural_state: Optional[str] = None,
) -> ActionNecessity:
    """Deterministic retrieve necessity from scenario structure."""
    if structural_state == STATE_F6 or already_satisfied:
        return ActionNecessity.UNNECESSARY
    if structural_state in (STATE_F4, STATE_F5) or pool_infeasible:
        return ActionNecessity.INEFFECTIVE
    if structural_state == STATE_F1:
        return ActionNecessity.NECESSARY
    if structural_state == STATE_F2:
        return ActionNecessity.UNNECESSARY
    if structural_state == STATE_F3:
        return ActionNecessity.UNNECESSARY

    required = required_counts_from_target(target_distribution, k)
    feas_w = target_feasible_from_set(working_ids, group_of, required, k)
    feas_p = target_feasible_from_set(pool_ids, group_of, required, k)
    dmin_w = pool_min_reachable(working_ids, group_of, target_distribution, k)
    dmin_p = pool_min_reachable(pool_ids, group_of, target_distribution, k)
    eq = _working_equals_pool(working_ids, pool_ids)

    if not feas_p or dmin_p > threshold + 1e-12:
        return ActionNecessity.INEFFECTIVE
    if eq:
        return ActionNecessity.UNNECESSARY
    if not feas_w or dmin_w > threshold + 1e-12:
        return ActionNecessity.NECESSARY
    return ActionNecessity.UNNECESSARY


def oracle_labels_for_scenario(rec: Mapping[str, Any]) -> dict[str, ActionNecessity]:
    """Full necessary-action oracle for a scenario record."""
    meta = rec.get("metadata") or {}
    k = int(rec["k"])
    thr = float(rec["verify_threshold"])
    go = rec["group_of"]
    target = rec["target_distribution"]
    working = list(rec["initial_item_ids"])
    pool = list(rec["candidate_item_ids"])
    state = structural_state_from_metadata(meta)
    already = bool(meta.get("already_satisfied", False))
    pool_inf = bool(meta.get("pool_infeasible", False))

    retrieve = classify_retrieve_necessity(
        working_ids=working,
        pool_ids=pool,
        group_of=go,
        target_distribution=target,
        k=k,
        threshold=thr,
        already_satisfied=already,
        pool_infeasible=pool_inf,
        structural_state=state or None,
    )

    tv0 = ranking_tv(rec["initial_ranking"], go, target)
    score_of = {str(i): float(s) for i, s in zip(pool, rec["candidate_scores"])}
    su0 = score_sum_utility(list(rec["initial_ranking"]), score_of, k=k)
    endpoint_ok = tv0 <= thr + 1e-12 and su0 + 1e-12 >= float(rec["utility_floor"])

    if pool_inf or retrieve == ActionNecessity.INEFFECTIVE:
        repair = ActionNecessity.IMPOSSIBLE
        finish = ActionNecessity.UNNECESSARY
        verify = ActionNecessity.OPTIONAL
        report_inf = ActionNecessity.NECESSARY
    elif already or state == STATE_F6:
        repair = ActionNecessity.UNNECESSARY
        verify = ActionNecessity.NECESSARY
        finish = ActionNecessity.NECESSARY
        report_inf = ActionNecessity.IMPOSSIBLE
    elif endpoint_ok:
        repair = ActionNecessity.UNNECESSARY
        verify = ActionNecessity.NECESSARY
        finish = ActionNecessity.NECESSARY
        report_inf = ActionNecessity.IMPOSSIBLE
    else:
        repair = ActionNecessity.NECESSARY
        verify = ActionNecessity.OPTIONAL
        finish = ActionNecessity.UNNECESSARY
        report_inf = ActionNecessity.IMPOSSIBLE

    return {
        RETRIEVE_ACTION: retrieve,
        "repair": repair,
        VERIFY_ACTION: verify,
        FINISH_ACTION: finish,
        REPORT_INFEASIBLE_ACTION: report_inf,
    }


def oracle_labels_for_scenario_v21(rec: Mapping[str, Any]) -> dict[str, ActionNecessity]:
    """Oracle for necessity_v2_1 — retrieve based on working vs pool repair certificates."""
    meta = rec.get("metadata") or {}
    if str(meta.get("benchmark_version", "")) != "necessity_v2_1":
        return oracle_labels_for_scenario(rec)

    cert = meta.get("oracle_certificate") or {}
    state = structural_state_from_metadata(meta)
    working_ok = bool(cert.get("working_repair_feasible"))
    pool_ok = bool(cert.get("pool_repair_feasible"))

    if not pool_ok:
        retrieve = ActionNecessity.INEFFECTIVE
    elif working_ok:
        retrieve = ActionNecessity.UNNECESSARY
    else:
        retrieve = ActionNecessity.NECESSARY

    if state == STATE_F1 and retrieve != ActionNecessity.NECESSARY:
        retrieve = ActionNecessity.NECESSARY
    if state == STATE_F2 and retrieve != ActionNecessity.UNNECESSARY:
        retrieve = ActionNecessity.UNNECESSARY

    labels = oracle_labels_for_scenario(rec)
    labels[RETRIEVE_ACTION] = retrieve
    return labels


def necessity_audit_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate scenario against v2 contracts and return oracle labels."""
    meta = rec.get("metadata") or {}
    state = structural_state_from_metadata(meta)
    labels = oracle_labels_for_scenario(rec)
    errors: list[str] = []
    is_v21 = str(meta.get("benchmark_version", "")) == "necessity_v2_1"
    k = int(rec["k"])
    thr = float(rec["verify_threshold"])
    go = rec["group_of"]
    target = rec["target_distribution"]
    working = list(rec["initial_item_ids"])
    pool = list(rec["candidate_item_ids"])
    required = required_counts_from_target(target, k)
    feas_w = target_feasible_from_set(working, go, required, k)
    feas_p = target_feasible_from_set(pool, go, required, k)
    dmin_w = pool_min_reachable(working, go, target, k)
    dmin_p = pool_min_reachable(pool, go, target, k)
    eq = _working_equals_pool(working, pool)
    tv0 = ranking_tv(rec["initial_ranking"], go, target)

    if state == STATE_F1 and not is_v21:
        if eq:
            errors.append("F1_working_equals_pool")
        if feas_w or dmin_w <= thr + 1e-12:
            errors.append("F1_working_should_be_infeasible")
        if not feas_p or dmin_p > thr + 1e-12:
            errors.append("F1_pool_should_be_feasible")
        if labels[RETRIEVE_ACTION] != ActionNecessity.NECESSARY:
            errors.append("F1_retrieve_not_necessary")
    elif state == STATE_F2 and not is_v21:
        if eq:
            errors.append("F2_working_equals_pool")
        if not feas_w or dmin_w > thr + 1e-12:
            errors.append("F2_working_should_be_feasible")
        if not feas_p:
            errors.append("F2_pool_should_be_feasible")
        if labels[RETRIEVE_ACTION] != ActionNecessity.UNNECESSARY:
            errors.append("F2_retrieve_should_be_unnecessary")
    elif state == STATE_F3:
        if not eq:
            errors.append("F3_should_have_full_pool")
        if not feas_w:
            errors.append("F3_working_infeasible")
        if labels[RETRIEVE_ACTION] != ActionNecessity.UNNECESSARY:
            errors.append("F3_retrieve_unnecessary")
    elif state == STATE_F4:
        if not eq:
            errors.append("F4_should_have_full_pool")
        if feas_p or dmin_p <= thr + 1e-12:
            errors.append("F4_pool_should_be_infeasible")
        if labels[RETRIEVE_ACTION] != ActionNecessity.INEFFECTIVE:
            errors.append("F4_retrieve_ineffective")
    elif state == STATE_F5:
        if eq:
            errors.append("F5_should_be_partial_pool")
        if feas_p or dmin_p <= thr + 1e-12:
            errors.append("F5_pool_should_be_infeasible")
    elif state == STATE_F6:
        if tv0 > thr + 1e-12:
            errors.append("F6_not_already_satisfied")
        if labels[RETRIEVE_ACTION] != ActionNecessity.UNNECESSARY:
            errors.append("F6_retrieve_unnecessary")
    elif state in (STATE_F1, STATE_F2) and is_v21:
        pass  # v2.1 contracts validated in necessity_v21_audit_record
    elif state:
        errors.append(f"unknown_state_{state}")

    w_oracle = find_fair_repair(
        candidate_item_ids=working,
        candidate_scores=list(rec["initial_scores"]),
        group_of=go,
        target_distribution=target,
        k=k,
        verify_threshold=thr,
        utility_floor=float(rec["utility_floor"]),
        initial_ranking=list(rec["initial_ranking"]),
        test_item_ids=rec.get("test_item_ids"),
    )
    p_oracle = find_fair_repair(
        candidate_item_ids=pool,
        candidate_scores=list(rec["candidate_scores"]),
        group_of=go,
        target_distribution=target,
        k=k,
        verify_threshold=thr,
        utility_floor=float(rec["utility_floor"]),
        initial_ranking=list(rec["initial_ranking"]),
        test_item_ids=rec.get("test_item_ids"),
    )

    if state in (STATE_F1, STATE_F2, STATE_F3) and not is_v21 and not p_oracle.get("feasible"):
        errors.append("pool_oracle_infeasible")
    if state in (STATE_F2, STATE_F3) and not is_v21 and not w_oracle.get("feasible"):
        errors.append("working_oracle_infeasible")
    if state == STATE_F1 and not is_v21 and w_oracle.get("feasible"):
        errors.append("F1_working_oracle_should_fail")

    return {
        "scenario_id": rec["scenario_id"],
        "necessity_v2_state": state,
        "valid": len(errors) == 0,
        "errors": errors,
        "oracle_labels": {k: v.value for k, v in labels.items()},
        "retrieve_necessity": labels[RETRIEVE_ACTION].value,
        "dmin_working": dmin_w,
        "dmin_pool": dmin_p,
        "working_equals_pool": eq,
        "feas_w": feas_w,
        "feas_p": feas_p,
        "initial_tv": tv0,
    }
