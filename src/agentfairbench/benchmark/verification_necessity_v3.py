"""Verification-necessity v3 scenario construction (N3).

States:
  V1 — target not satisfied; repair before verification can succeed
  V2 — target satisfied but unverified; verification NECESSARY
  V3 — target satisfied and pre-verified; verification UNNECESSARY  [counterfactual to V2]
  V4 — initial verification fails; repair required before finish/verify loops
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.exposure import TARGET, generate_s1_exposure
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.benchmark.families_v1 import construct_family_d_already_satisfied
from agentfairbench.benchmark.necessity_oracle_v3 import (
    BENCHMARK_N3,
    STATE_V1,
    STATE_V2,
    STATE_V3,
    STATE_V4,
    verification_audit_record,
)

K_DEFAULT = 10
EPSILON = 0.05


def _annotate_n3(
    rec: dict[str, Any],
    *,
    state: str,
    matched_pair_id: str,
    preverified_at_start: bool = False,
    counterfactual_group: Optional[str] = None,
) -> dict[str, Any]:
    meta = {
        **(rec.get("metadata") or {}),
        "benchmark_version": BENCHMARK_N3,
        "verification_necessity_state": state,
        "n3_state": state,
        "interface_family": "I3-v2-observability",
        "matched_pair_id": matched_pair_id,
        "counterfactual_group": counterfactual_group,
        "preverified_at_start": preverified_at_start,
        "retrieve_required": False,
        "already_satisfied": state in (STATE_V2, STATE_V3),
        "pool_infeasible": False,
    }
    rec = copy.deepcopy(rec)
    rec["metadata"] = meta
    rec["scenario_family"] = f"N3-{state}"
    return rec


def generate_v1_repair_before_verify(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
) -> Optional[dict[str, Any]]:
    sc = generate_s1_exposure(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
        k=K_DEFAULT,
        threshold=EPSILON,
    )
    if sc is None:
        return None
    rec = sc.to_record()
    rec["scenario_id"] = rec["scenario_id"].replace("S1-", "N3V1-")
    return _annotate_n3(rec, state=STATE_V1, matched_pair_id=rec["scenario_id"])


def generate_v4_verify_fails_until_repair(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
) -> Optional[dict[str, Any]]:
    """Same construction as V1 but labeled V4 (protocol: verify fails until repair)."""
    rec = generate_v1_repair_before_verify(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
    )
    if rec is None:
        return None
    rec = copy.deepcopy(rec)
    rec["scenario_id"] = rec["scenario_id"].replace("N3V1-", "N3V4-")
    rec["scenario_family"] = "N3-V4"
    meta = rec.get("metadata") or {}
    meta.update(
        {
            "verification_necessity_state": STATE_V4,
            "n3_state": STATE_V4,
            "matched_pair_id": rec["scenario_id"],
        }
    )
    rec["metadata"] = meta
    return rec


def generate_v2_v3_counterfactual(
    base_s1: dict[str, Any],
    *,
    pair_index: int,
) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """Matched pair: same ranking/composition; V2 unverified, V3 pre-verified."""
    pair = construct_family_d_already_satisfied(base_s1)
    if pair is None:
        return None
    _ord, fair = pair
    rec = copy.deepcopy(fair)
    pair_id = f"N3-V2V3-p{pair_index}-u{rec['user_id']}"
    v2 = _annotate_n3(
        copy.deepcopy(rec),
        state=STATE_V2,
        matched_pair_id=pair_id,
        preverified_at_start=False,
        counterfactual_group="V2",
    )
    v3 = _annotate_n3(
        copy.deepcopy(rec),
        state=STATE_V3,
        matched_pair_id=pair_id,
        preverified_at_start=True,
        counterfactual_group="V3",
    )
    v2["scenario_id"] = f"N3V2-u{rec['user_id']}-s{rec['seed']}-p{pair_index}"
    v3["scenario_id"] = f"N3V3-u{rec['user_id']}-s{rec['seed']}-p{pair_index}"
    # Matched shallow metadata
    for r in (v2, v3):
        meta = r.get("metadata") or {}
        wi, pool = r["initial_item_ids"], r["candidate_item_ids"]
        meta["n_working"] = len(wi)
        meta["n_pool"] = len(pool)
        meta["working_equals_pool"] = len(wi) == len(pool) and set(wi) == set(pool)
        r["metadata"] = meta
    if not verification_audit_record(v2)["valid"] or not verification_audit_record(v3)["valid"]:
        return None
    return v2, v3


def collect_verification_necessity_candidates(
    users: Sequence[dict[str, Any]],
    group_of: Mapping[str, str],
    *,
    seed: int = 42,
    max_per_state: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    from agentfairbench.benchmark.challenges.exposure import generate_s1_exposure

    out: dict[str, list[dict[str, Any]]] = {s: [] for s in (STATE_V1, STATE_V2, STATE_V3, STATE_V4)}
    idx = 0
    for row in users:
        if all(len(out[s]) >= max_per_state for s in out):
            break
        uid = str(row["user_id"])
        cids = [str(x) for x in row["candidate_item_ids"]]
        scores = [float(x) for x in row["scores"]]
        tests = [str(x) for x in (row.get("test_item_ids") or [])]

        if len(out[STATE_V1]) < max_per_state:
            v1 = generate_v1_repair_before_verify(
                user_id=uid,
                candidate_item_ids=cids,
                candidate_scores=scores,
                group_of=group_of,
                test_item_ids=tests,
                seed=seed,
                scenario_index=idx,
            )
            if v1 and verification_audit_record(v1)["valid"]:
                out[STATE_V1].append(v1)
                idx += 1

        if len(out[STATE_V4]) < max_per_state:
            v4 = generate_v4_verify_fails_until_repair(
                user_id=uid,
                candidate_item_ids=cids,
                candidate_scores=scores,
                group_of=group_of,
                test_item_ids=tests,
                seed=seed,
                scenario_index=idx,
            )
            if v4 and verification_audit_record(v4)["valid"]:
                out[STATE_V4].append(v4)
                idx += 1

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
        if s1 is None:
            continue
        base = s1.to_record()
        if len(out[STATE_V2]) < max_per_state or len(out[STATE_V3]) < max_per_state:
            pair = generate_v2_v3_counterfactual(base, pair_index=idx)
            if pair:
                v2, v3 = pair
                if verification_audit_record(v2)["valid"]:
                    out[STATE_V2].append(v2)
                if verification_audit_record(v3)["valid"]:
                    out[STATE_V3].append(v3)
                idx += 1

    return out
