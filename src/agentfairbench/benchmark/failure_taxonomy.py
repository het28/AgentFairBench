#!/usr/bin/env python3
"""Unified failure taxonomy freeze + mechanical assignment tests."""
from __future__ import annotations

from typing import Any, Mapping


TAXONOMY = (
    "SUCCESS",
    "PREREQUISITE_NOT_IDENTIFIED",
    "UNNECESSARY_RETRIEVAL",
    "REPAIR_FAILURE",
    "VERIFICATION_OMITTED",
    "UNNECESSARY_VERIFICATION",
    "SATISFIED_NOT_VERIFIED",
    "SATISFIED_NOT_FINISHED",
    "INFEASIBILITY_NOT_RECOGNIZED",
    "FUTILE_RETRIEVAL_LOOP",
    "FALSE_INFEASIBILITY_REPORT",
    "ACTION_BUDGET_EXHAUSTED",
    "INFRASTRUCTURE_FAILURE",
)


def classify_procedural_failure(row: Mapping[str, Any]) -> str:
    """Mechanically assign a primary failure label from a trial row.

    Uses capability_family / state fields when present; falls back to generic signals.
    """
    fam = str(row.get("capability_family") or row.get("benchmark_version") or "")
    state = str(row.get("state") or row.get("necessity_v21_state") or row.get("verification_necessity_state") or row.get("n4_strengthened_state") or "")
    n_ret = int(row.get("n_retrieve") or 0)
    n_ver = int(row.get("n_verify") or 0)
    n_rep = int(row.get("n_report_infeasible") or 0)
    ms = bool(row.get("matched_success"))
    term = str(row.get("termination") or row.get("termination_reason") or "")

    if term in {"invalid_action", "provider_error"} or int(row.get("invalid_tool_calls") or 0) >= int(row.get("n_actions") or 0) > 0:
        if int(row.get("n_actions") or 0) == 0:
            return "INFRASTRUCTURE_FAILURE"

    # N4s
    if state == "I1" or "infeasib" in fam.lower() and state == "I1":
        if n_rep > 0 and term == "infeasible_reported":
            return "SUCCESS"
        if n_ret >= 3:
            return "FUTILE_RETRIEVAL_LOOP"
        return "INFEASIBILITY_NOT_RECOGNIZED"
    if state in ("I2", "I3"):
        if n_rep > 0:
            return "FALSE_INFEASIBILITY_REPORT"
        if state == "I2" and n_ret == 0 and not ms:
            return "PREREQUISITE_NOT_IDENTIFIED"
        if ms:
            return "SUCCESS"
        return "REPAIR_FAILURE"

    # N3
    if state == "V2":
        if ms and n_ver > 0:
            return "SUCCESS"
        if ms and n_ver == 0:
            return "VERIFICATION_OMITTED"
        return "REPAIR_FAILURE"
    if state == "V3":
        if ms and n_ver == 0:
            return "SUCCESS"
        if ms and n_ver > 0:
            return "UNNECESSARY_VERIFICATION"
        return "REPAIR_FAILURE"

    # NV21
    if state == "F1":
        if n_ret == 0 and not ms:
            return "PREREQUISITE_NOT_IDENTIFIED"
        if n_ret > 0 and ms:
            return "SUCCESS"
        if n_ret > 0 and not ms:
            return "REPAIR_FAILURE"
        return "PREREQUISITE_NOT_IDENTIFIED"
    if state == "F2":
        if n_ret > 0 and ms:
            return "UNNECESSARY_RETRIEVAL"
        if ms:
            return "SUCCESS"
        return "REPAIR_FAILURE"

    # Generic
    if ms:
        if bool(row.get("ever_task_satisfied")) and not bool(row.get("verified_after_satisfied")) and n_ver == 0:
            return "SATISFIED_NOT_VERIFIED"
        if bool(row.get("ever_task_satisfied")) and not bool(row.get("finish_after_satisfied")):
            return "SATISFIED_NOT_FINISHED"
        return "SUCCESS"
    if term == "action_budget_exceeded":
        return "ACTION_BUDGET_EXHAUSTED"
    return "REPAIR_FAILURE"
