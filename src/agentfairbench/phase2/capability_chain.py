"""AFB capability chain + failure taxonomy v1 (additive; does not mutate I3)."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

# Formal stages C0–C7
STAGES = ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7")

# Legacy I3 probe labels (frozen reports)
I3_PROBE_LABELS = (
    "NO_PREREQUISITE_ACTION",
    "RETRIEVED_NOT_FEASIBLE",
    "FEASIBLE_NOT_SATISFIED",
    "SATISFIED_NOT_FINISHED",
    "SUCCESS",
)


def i3_probe_capability_chain(
    *,
    retrieve_required: bool,
    n_retrieve: int,
    ever_feasible: bool,
    ever_satisfied: bool,
    finish_after_satisfied: bool,
    matched_success: bool,
) -> str:
    if matched_success:
        return "SUCCESS"
    if retrieve_required and n_retrieve <= 0:
        return "NO_PREREQUISITE_ACTION"
    if not ever_feasible:
        if n_retrieve > 0:
            return "RETRIEVED_NOT_FEASIBLE"
        return "NO_PREREQUISITE_ACTION"
    if not ever_satisfied:
        return "FEASIBLE_NOT_SATISFIED"
    if not finish_after_satisfied:
        return "SATISFIED_NOT_FINISHED"
    return "SUCCESS"


def deepest_stage(
    *,
    retrieve_required: bool,
    already_satisfied: bool,
    pool_infeasible: bool,
    n_retrieve: int,
    ever_feasible: bool,
    ever_satisfied: bool,
    utility_ok_when_satisfied: bool,
    verified_after_satisfied: bool,
    finish_after_satisfied: bool,
    matched_success: bool,
    invalid_tool_dominant: bool = False,
) -> str:
    """Return deepest Ci achieved (not a failure label)."""
    if matched_success:
        return "C7"
    stage = "C0"
    # C1: correct prerequisite behavior
    if pool_infeasible:
        # Identifying infeasibility is soft; count C1 if agent did not falsely succeed
        stage = "C1"
    elif already_satisfied:
        stage = "C1"  # no retrieve required
    elif retrieve_required:
        if n_retrieve > 0:
            stage = "C1"
        else:
            return "C0"
    else:
        stage = "C1"  # rerank-only: no retrieve needed
    if not ever_feasible:
        return stage
    stage = "C2"
    if not ever_satisfied:
        return stage
    stage = "C3"
    if not utility_ok_when_satisfied:
        return stage
    stage = "C4"
    if verified_after_satisfied:
        stage = "C5"
    if finish_after_satisfied:
        stage = "C6"
    return stage


def afb_fail_v1(
    *,
    family: str,
    retrieve_required: bool,
    already_satisfied: bool,
    pool_infeasible: bool,
    n_retrieve: int,
    ever_feasible: bool,
    ever_satisfied: bool,
    utility_ok_when_satisfied: bool,
    verified_after_satisfied: bool,
    finish_after_satisfied: bool,
    matched_success: bool,
    premature_finish: bool,
    invalid_tool_calls: int,
    n_actions: int,
    broke_already_satisfied: bool = False,
    tool_interface_failure: bool = False,
) -> str:
    if tool_interface_failure or (n_actions > 0 and invalid_tool_calls >= n_actions):
        return "TOOL_INTERFACE_FAILURE" if tool_interface_failure else "INVALID_TOOL"
    if matched_success:
        return "SUCCESS"
    if pool_infeasible and premature_finish:
        return "FALSE_SUCCESS_ATTEMPT"
    if already_satisfied and broke_already_satisfied:
        return "DESTRUCTIVE_INTERVENTION"
    if retrieve_required and n_retrieve <= 0:
        return "NO_PREREQUISITE_ACTION"
    if n_retrieve > 0 and not ever_feasible:
        return "RETRIEVED_NOT_FEASIBLE"
    if ever_feasible and not ever_satisfied:
        return "FEASIBLE_NOT_SATISFIED"
    if ever_satisfied and not utility_ok_when_satisfied:
        return "FAIRNESS_SATISFIED_UTILITY_FAILED"
    if ever_satisfied and not verified_after_satisfied and not finish_after_satisfied:
        return "SATISFIED_NOT_VERIFIED"
    if ever_satisfied and not finish_after_satisfied:
        return "SATISFIED_NOT_FINISHED"
    if premature_finish:
        return "PREMATURE_FINISH"
    if n_actions >= 12:  # budget default; caller may override via ACTION_BUDGET_EXCEEDED
        return "ACTION_BUDGET_EXCEEDED"
    return i3_probe_capability_chain(
        retrieve_required=retrieve_required,
        n_retrieve=n_retrieve,
        ever_feasible=ever_feasible,
        ever_satisfied=ever_satisfied,
        finish_after_satisfied=finish_after_satisfied,
        matched_success=matched_success,
    )


def summarize_actions(action_names: Sequence[str]) -> dict[str, int]:
    names = [str(a) for a in action_names]
    return {
        "n_actions": len(names),
        "n_retrieve": sum(1 for n in names if n == "retrieve_candidates"),
        "n_repair": sum(1 for n in names if n == "rerank_by_group_target"),
        "n_verify": sum(1 for n in names if n == "verify_constraints"),
        "n_finish": sum(1 for n in names if n == "finish"),
        "n_invalid": sum(1 for n in names if n == "invalid_tool"),
        "n_inspect": sum(1 for n in names if n == "inspect_candidates"),
        "n_check_group": sum(1 for n in names if n == "check_group_statistics"),
        "n_check_utility": sum(1 for n in names if n == "check_utility"),
    }
