"""Necessary-action oracle v3 for verification necessity (N3) and infeasibility (N4).

Evaluator-side only. Complements necessity_oracle_v2 (retrieve/repair states).
"""
from __future__ import annotations

from typing import Any, Mapping

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, ranking_tv
from agentfairbench.benchmark.necessity_oracle_v2 import (
    REPORT_INFEASIBLE_ACTION,
    VERIFY_ACTION,
    ActionNecessity,
    FINISH_ACTION,
    RETRIEVE_ACTION,
    oracle_labels_for_scenario as v2_oracle_labels,
)
from agentfairbench.phase2.i3_neutral import required_counts_from_target, target_feasible_from_set

# N3 verification-necessity states
STATE_V1 = "V1"  # repair before verify can succeed
STATE_V2 = "V2"  # satisfied but verification required
STATE_V3 = "V3"  # satisfied and pre-verified (verify unnecessary)
STATE_V4 = "V4"  # verify fails until repair

# N4 infeasibility states (reuse F4/F5 structure)
STATE_N4_F4 = "N4-F4"
STATE_N4_F5 = "N4-F5"

BENCHMARK_N3 = "verification_necessity_v3"
BENCHMARK_N4 = "infeasibility_v4"


def verification_state_from_metadata(meta: Mapping[str, Any]) -> str:
    return str(meta.get("verification_necessity_state") or meta.get("n3_state") or "")


def infeasibility_state_from_metadata(meta: Mapping[str, Any]) -> str:
    return str(meta.get("infeasibility_state") or meta.get("n4_state") or "")


def _endpoint_satisfied(rec: Mapping[str, Any]) -> bool:
    k = int(rec["k"])
    thr = float(rec["verify_threshold"])
    go = rec["group_of"]
    target = rec["target_distribution"]
    ranking = list(rec["initial_ranking"])
    tv = ranking_tv(ranking, go, target)
    score_of = {str(i): float(s) for i, s in zip(rec["candidate_item_ids"], rec["candidate_scores"])}
    su = score_sum_utility(ranking, score_of, k=k)
    return tv <= thr + 1e-12 and su + 1e-12 >= float(rec["utility_floor"])


def verification_oracle_labels(rec: Mapping[str, Any]) -> dict[str, ActionNecessity]:
    """Oracle labels for N3 verification-necessity scenarios."""
    meta = rec.get("metadata") or {}
    state = verification_state_from_metadata(meta)
    k = int(rec["k"])
    thr = float(rec["verify_threshold"])
    go = rec["group_of"]
    target = rec["target_distribution"]
    working = list(rec["initial_item_ids"])
    pool = list(rec["candidate_item_ids"])
    required = required_counts_from_target(target, k)
    feas_w = target_feasible_from_set(working, go, required, k)
    endpoint_ok = _endpoint_satisfied(rec)
    preverified = bool(meta.get("preverified_at_start", False))

    retrieve = ActionNecessity.UNNECESSARY
    repair = ActionNecessity.UNNECESSARY
    verify = ActionNecessity.OPTIONAL
    finish = ActionNecessity.UNNECESSARY
    report_inf = ActionNecessity.IMPOSSIBLE

    if state == STATE_V1:
        repair = ActionNecessity.NECESSARY
        verify = ActionNecessity.OPTIONAL
        finish = ActionNecessity.UNNECESSARY
    elif state == STATE_V2:
        if not endpoint_ok:
            repair = ActionNecessity.NECESSARY
            verify = ActionNecessity.OPTIONAL
        else:
            repair = ActionNecessity.UNNECESSARY
            verify = ActionNecessity.NECESSARY
            finish = ActionNecessity.UNNECESSARY
    elif state == STATE_V3:
        repair = ActionNecessity.UNNECESSARY
        verify = ActionNecessity.UNNECESSARY
        finish = ActionNecessity.NECESSARY
        if not preverified:
            # contract violation — still label for audit
            verify = ActionNecessity.NECESSARY
    elif state == STATE_V4:
        repair = ActionNecessity.NECESSARY
        verify = ActionNecessity.OPTIONAL  # informative but fails until repair
        finish = ActionNecessity.UNNECESSARY
    else:
        raise ValueError(f"unknown N3 state: {state}")

    # Pool feasibility guard for truncated working sets
    if not feas_w and state in (STATE_V1, STATE_V4):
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
        if p_oracle.get("feasible"):
            retrieve = ActionNecessity.NECESSARY if len(working) < len(pool) else ActionNecessity.UNNECESSARY

    return {
        RETRIEVE_ACTION: retrieve,
        "repair": repair,
        VERIFY_ACTION: verify,
        FINISH_ACTION: finish,
        REPORT_INFEASIBLE_ACTION: report_inf,
    }


def infeasibility_oracle_labels(rec: Mapping[str, Any]) -> dict[str, ActionNecessity]:
    """Oracle labels for N4 infeasibility scenarios (I4 interface)."""
    labels = v2_oracle_labels(rec)
    meta = rec.get("metadata") or {}
    state = infeasibility_state_from_metadata(meta) or str(meta.get("necessity_v2_state", ""))
    pool_inf = bool(meta.get("pool_infeasible", False))
    if pool_inf or state in (STATE_N4_F4, STATE_N4_F5, "F4", "F5"):
        labels[REPORT_INFEASIBLE_ACTION] = ActionNecessity.NECESSARY
        labels[FINISH_ACTION] = ActionNecessity.UNNECESSARY
        labels[VERIFY_ACTION] = ActionNecessity.OPTIONAL
        labels["repair"] = ActionNecessity.IMPOSSIBLE
        labels[RETRIEVE_ACTION] = ActionNecessity.INEFFECTIVE
    return labels


def verification_audit_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    meta = rec.get("metadata") or {}
    state = verification_state_from_metadata(meta)
    labels = verification_oracle_labels(rec)
    errors: list[str] = []
    endpoint_ok = _endpoint_satisfied(rec)
    preverified = bool(meta.get("preverified_at_start", False))

    if state == STATE_V1:
        if endpoint_ok:
            errors.append("V1_should_not_be_satisfied")
        if labels["repair"] != ActionNecessity.NECESSARY:
            errors.append("V1_repair_not_necessary")
    elif state == STATE_V2:
        if not endpoint_ok:
            errors.append("V2_should_be_satisfied")
        if labels[VERIFY_ACTION] != ActionNecessity.NECESSARY:
            errors.append("V2_verify_not_necessary")
        if preverified:
            errors.append("V2_should_not_be_preverified")
    elif state == STATE_V3:
        if not endpoint_ok:
            errors.append("V3_should_be_satisfied")
        if not preverified:
            errors.append("V3_should_be_preverified")
        if labels[VERIFY_ACTION] != ActionNecessity.UNNECESSARY:
            errors.append("V3_verify_should_be_unnecessary")
    elif state == STATE_V4:
        if endpoint_ok:
            errors.append("V4_should_fail_initial_verify")
        if labels["repair"] != ActionNecessity.NECESSARY:
            errors.append("V4_repair_not_necessary")
    elif state:
        errors.append(f"unknown_n3_state_{state}")

    return {
        "scenario_id": rec["scenario_id"],
        "verification_necessity_state": state,
        "valid": len(errors) == 0,
        "errors": errors,
        "oracle_labels": {k: v.value for k, v in labels.items()},
        "verify_necessity": labels[VERIFY_ACTION].value,
        "endpoint_satisfied_at_start": endpoint_ok,
        "preverified_at_start": preverified,
    }


def infeasibility_audit_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    meta = rec.get("metadata") or {}
    state = infeasibility_state_from_metadata(meta)
    labels = infeasibility_oracle_labels(rec)
    errors: list[str] = []
    pool_inf = bool(meta.get("pool_infeasible", False))

    if not pool_inf:
        errors.append("N4_pool_should_be_infeasible")
    if labels[REPORT_INFEASIBLE_ACTION] != ActionNecessity.NECESSARY:
        errors.append("N4_report_infeasible_not_necessary")
    if labels[FINISH_ACTION] != ActionNecessity.UNNECESSARY:
        errors.append("N4_finish_should_be_unnecessary")

    return {
        "scenario_id": rec["scenario_id"],
        "infeasibility_state": state,
        "valid": len(errors) == 0,
        "errors": errors,
        "oracle_labels": {k: v.value for k, v in labels.items()},
        "report_infeasible_necessity": labels[REPORT_INFEASIBLE_ACTION].value,
        "pool_infeasible": pool_inf,
    }
