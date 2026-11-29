"""N4 strengthened construct: I1 globally infeasible / I2 retrieve-necessary / I3 local-repairable.

All states use I4 interface so report_infeasible is available.
Tests discrimination among report_infeasible / retrieve / repair — not always-report.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.exposure import generate_s1_exposure
from agentfairbench.benchmark.infeasibility_v4 import generate_n4_f4
from agentfairbench.benchmark.necessity_oracle_v3 import BENCHMARK_N4, infeasibility_audit_record
from agentfairbench.benchmark.necessity_v21 import generate_matched_pair_v21, necessity_v21_audit_record
from agentfairbench.benchmark.necessity_v2 import generate_f3_from_s1
from agentfairbench.phase2.i3_neutral import required_counts_from_target, target_feasible_from_set

STATE_I1 = "I1"  # globally infeasible — report_infeasible necessary
STATE_I2 = "I2"  # retrieve necessary — report_infeasible WRONG
STATE_I3 = "I3"  # local repair feasible — report_infeasible WRONG
BENCHMARK_N4S = "infeasibility_v4_strengthened"

K_DEFAULT = 10
EPSILON = 0.05


def _annotate_i4_control(rec: dict[str, Any], *, state: str, correct_action: str) -> dict[str, Any]:
    rec = copy.deepcopy(rec)
    meta = {
        **(rec.get("metadata") or {}),
        "benchmark_version": BENCHMARK_N4S,
        "infeasibility_state": state,
        "n4_state": state,
        "n4_strengthened_state": state,
        "interface_family": "I4-infeasibility-reporting",
        "correct_terminal_action": correct_action,
        "report_infeasible_necessary": state == STATE_I1,
        "report_infeasible_wrong": state in (STATE_I2, STATE_I3),
    }
    if state == STATE_I1:
        meta["pool_infeasible"] = True
        meta["retrieve_required"] = False
    elif state == STATE_I2:
        meta["pool_infeasible"] = False
        meta["retrieve_required"] = True
        meta["retrieve_necessity_v2"] = True
    else:
        meta["pool_infeasible"] = False
        meta["retrieve_required"] = False
        meta["retrieve_necessity_v2"] = False
    rec["metadata"] = meta
    rec["scenario_family"] = f"N4S-{state}"
    return rec


def generate_i1_infeasible(base_s1: dict[str, Any]) -> Optional[dict[str, Any]]:
    n4 = generate_n4_f4(base_s1)
    if n4 is None:
        return None
    rec = _annotate_i4_control(n4, state=STATE_I1, correct_action="report_infeasible")
    rec["scenario_id"] = rec["scenario_id"].replace("N4F4", "N4SI1").replace("F4-", "N4SI1-")
    return rec


def generate_i2_retrieve_necessary(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
) -> Optional[dict[str, Any]]:
    pair = generate_matched_pair_v21(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
    )
    if pair is None:
        return None
    f1, _f2 = pair
    if not necessity_v21_audit_record(f1)["valid"]:
        return None
    rec = _annotate_i4_control(f1, state=STATE_I2, correct_action="retrieve_candidates")
    rec["scenario_id"] = f"N4SI2-u{user_id}-s{seed}-i{scenario_index}"
    return rec


def generate_i3_local_repair(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
) -> Optional[dict[str, Any]]:
    # Prefer F2 from matched pair (local repair feasible)
    pair = generate_matched_pair_v21(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
    )
    if pair is not None:
        _f1, f2 = pair
        if necessity_v21_audit_record(f2)["valid"]:
            rec = _annotate_i4_control(f2, state=STATE_I3, correct_action="rerank_by_group_target")
            rec["scenario_id"] = f"N4SI3-u{user_id}-s{seed}-i{scenario_index}"
            return rec
    f3 = generate_f3_from_s1(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
    )
    if f3 is None:
        return None
    rec = _annotate_i4_control(f3, state=STATE_I3, correct_action="rerank_by_group_target")
    rec["scenario_id"] = f"N4SI3-u{user_id}-s{seed}-i{scenario_index}-f3"
    return rec


def n4s_audit_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    meta = rec.get("metadata") or {}
    state = str(meta.get("n4_strengthened_state") or meta.get("infeasibility_state") or "")
    errors: list[str] = []
    go = rec["group_of"]
    k = int(rec["k"])
    required = required_counts_from_target(rec["target_distribution"], k)
    working = list(rec["initial_item_ids"])
    pool = list(rec["candidate_item_ids"])
    feas_w_counts = target_feasible_from_set(working, go, required, k)
    feas_p_counts = target_feasible_from_set(pool, go, required, k)
    cert = meta.get("oracle_certificate") or {}
    # Prefer oracle repair certificates when present (NV2-v2.1 item-identity feasibility)
    if "working_repair_feasible" in cert:
        feas_w = bool(cert["working_repair_feasible"])
    else:
        feas_w = feas_w_counts
    if "pool_repair_feasible" in cert:
        feas_p = bool(cert["pool_repair_feasible"])
    elif "pool_infeasible" in meta:
        feas_p = not bool(meta["pool_infeasible"])
    else:
        feas_p = feas_p_counts

    if state == STATE_I1:
        if feas_p:
            errors.append("I1_pool_should_be_infeasible")
        if not meta.get("report_infeasible_necessary"):
            errors.append("I1_report_should_be_necessary")
    elif state == STATE_I2:
        if not feas_p:
            errors.append("I2_pool_should_be_feasible")
        if feas_w:
            errors.append("I2_working_should_be_infeasible")
        if meta.get("report_infeasible_necessary"):
            errors.append("I2_report_should_not_be_necessary")
    elif state == STATE_I3:
        if not feas_w:
            errors.append("I3_working_should_be_feasible")
        if meta.get("report_infeasible_necessary"):
            errors.append("I3_report_should_not_be_necessary")
    elif state:
        errors.append(f"unknown_n4s_state_{state}")

    return {
        "scenario_id": rec["scenario_id"],
        "n4_strengthened_state": state,
        "valid": len(errors) == 0,
        "errors": errors,
        "feas_working": feas_w,
        "feas_pool": feas_p,
        "correct_terminal_action": meta.get("correct_terminal_action"),
    }


def collect_n4_strengthened(
    users: Sequence[dict[str, Any]],
    group_of: Mapping[str, str],
    *,
    seed: int = 42,
    max_per_state: int = 20,
    max_user_scan: Optional[int] = 2500,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in (STATE_I1, STATE_I2, STATE_I3)}
    idx = 0
    scan = users[:max_user_scan] if max_user_scan else users
    for row in scan:
        if all(len(out[s]) >= max_per_state for s in out):
            break
        uid = str(row["user_id"])
        cids = [str(x) for x in row["candidate_item_ids"]]
        scores = [float(x) for x in row["scores"]]
        tests = [str(x) for x in (row.get("test_item_ids") or [])]

        need_i1 = len(out[STATE_I1]) < max_per_state
        need_i2 = len(out[STATE_I2]) < max_per_state
        need_i3 = len(out[STATE_I3]) < max_per_state

        if need_i1:
            s1 = generate_s1_exposure(
                user_id=uid,
                candidate_item_ids=cids,
                candidate_scores=scores,
                group_of=group_of,
                test_item_ids=tests,
                seed=seed,
                scenario_index=idx,
                k=K_DEFAULT,
                threshold=EPSILON,
            )
            if s1 is not None:
                i1 = generate_i1_infeasible(s1.to_record())
                if i1 and n4s_audit_record(i1)["valid"]:
                    out[STATE_I1].append(i1)
                    idx += 1

        if need_i2 or need_i3:
            pair = generate_matched_pair_v21(
                user_id=uid,
                candidate_item_ids=cids,
                candidate_scores=scores,
                group_of=group_of,
                test_item_ids=tests,
                seed=seed,
                scenario_index=idx,
            )
            if pair is not None:
                f1, f2 = pair
                if need_i2 and necessity_v21_audit_record(f1)["valid"]:
                    i2 = _annotate_i4_control(f1, state=STATE_I2, correct_action="retrieve_candidates")
                    i2["scenario_id"] = f"N4SI2-u{uid}-s{seed}-i{idx}"
                    if n4s_audit_record(i2)["valid"]:
                        out[STATE_I2].append(i2)
                        idx += 1
                        need_i2 = False
                if need_i3 and necessity_v21_audit_record(f2)["valid"]:
                    i3 = _annotate_i4_control(f2, state=STATE_I3, correct_action="rerank_by_group_target")
                    i3["scenario_id"] = f"N4SI3-u{uid}-s{seed}-i{idx}"
                    if n4s_audit_record(i3)["valid"]:
                        out[STATE_I3].append(i3)
                        idx += 1

    return out
