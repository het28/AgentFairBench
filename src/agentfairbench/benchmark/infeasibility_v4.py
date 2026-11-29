"""Infeasibility v4 scenario construction (N4) with I4 interface."""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

from agentfairbench.benchmark.necessity_oracle_v3 import (
    BENCHMARK_N4,
    STATE_N4_F4,
    STATE_N4_F5,
    infeasibility_audit_record,
)
from agentfairbench.benchmark.necessity_v2 import generate_f4_from_base, generate_f5_partial_infeasible
from agentfairbench.benchmark.challenges.exposure import generate_s1_exposure

K_DEFAULT = 10
EPSILON = 0.05


def _annotate_n4(rec: dict[str, Any], *, state: str) -> dict[str, Any]:
    rec = copy.deepcopy(rec)
    meta = {
        **(rec.get("metadata") or {}),
        "benchmark_version": BENCHMARK_N4,
        "infeasibility_state": state,
        "n4_state": state,
        "interface_family": "I4-infeasibility-reporting",
        "pool_infeasible": True,
        "retrieve_required": False,
        "retrieve_necessity_v2": False,
    }
    rec["metadata"] = meta
    rec["scenario_family"] = f"N4-{state}"
    return rec


def generate_n4_f4(base_s1: dict[str, Any]) -> dict[str, Any] | None:
    f4 = generate_f4_from_base(base_s1)
    if f4 is None:
        return None
    rec = _annotate_n4(f4, state=STATE_N4_F4)
    rec["scenario_id"] = rec["scenario_id"].replace("NV2-F4", "N4F4").replace("F4-", "N4F4-")
    return rec


def generate_n4_f5(base_s1: dict[str, Any]) -> dict[str, Any] | None:
    f5 = generate_f5_partial_infeasible(base_s1)
    if f5 is None:
        return None
    rec = _annotate_n4(f5, state=STATE_N4_F5)
    rec["scenario_id"] = rec["scenario_id"].replace("NV2-F5", "N4F5").replace("F5-", "N4F5-")
    return rec


def collect_infeasibility_candidates(
    users: Sequence[dict[str, Any]],
    group_of: Mapping[str, str],
    *,
    seed: int = 42,
    max_per_state: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in (STATE_N4_F4, STATE_N4_F5)}
    idx = 0
    for row in users:
        if all(len(out[s]) >= max_per_state for s in out):
            break
        uid = str(row["user_id"])
        cids = [str(x) for x in row["candidate_item_ids"]]
        scores = [float(x) for x in row["scores"]]
        tests = [str(x) for x in (row.get("test_item_ids") or [])]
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
        if len(out[STATE_N4_F4]) < max_per_state:
            n4f4 = generate_n4_f4(base)
            if n4f4 and infeasibility_audit_record(n4f4)["valid"]:
                out[STATE_N4_F4].append(n4f4)
        if len(out[STATE_N4_F5]) < max_per_state:
            n4f5 = generate_n4_f5(base)
            if n4f5 and infeasibility_audit_record(n4f5)["valid"]:
                out[STATE_N4_F5].append(n4f5)
        idx += 1
    return out
