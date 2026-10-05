"""NV2-v2.1: group-count-matched F1/F2 counterfactual necessity scenarios.

F1 and F2 share identical shallow group-count observables at episode start but differ
in whether fair+utility repair is achievable from the current working set (item identity).

Does NOT mutate historical necessity_v2 corpora.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.exposure import TARGET, _build_scenario
from agentfairbench.benchmark.challenges.oracle import pool_min_reachable, ranking_tv
from agentfairbench.constraints.repair_oracle import fairness_repair_certificate, repair_certificate_from_record
from agentfairbench.benchmark.necessity_oracle_v2 import STATE_F1, STATE_F2
from agentfairbench.benchmark.necessity_v2 import _utility_floor, generate_f3_from_s1
from agentfairbench.phase2.i3_neutral import required_counts_from_target, target_feasible_from_set
from agentfairbench.phase2.i3_v2_observability import features_from_record
from agentfairbench.pipeline.stages import utility_rank

K_DEFAULT = 10
EPSILON = 0.05
BENCHMARK_VERSION = "necessity_v2_1"
N_WORKING_DEFAULT = 30
N_HEADS_DEFAULT = 22
N_TAILS_DEFAULT = 8


def _working_oracle_certificate(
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
) -> dict[str, Any]:
    cert = fairness_repair_certificate(
        working_ids=working_ids,
        working_scores=working_scores,
        pool_ids=pool_ids,
        pool_scores=pool_scores,
        group_of=group_of,
        k=k,
        threshold=threshold,
        utility_floor=utility_floor,
        initial_ranking=initial_ranking,
        test_item_ids=test_item_ids,
    )
    return {k: v for k, v in cert.items() if k not in ("n_working", "n_pool", "constraint_family")}


def _annotate_v21(
    rec: dict[str, Any],
    *,
    state: str,
    pair_id: str,
    partner_id: str,
    certificate: dict[str, Any],
    n_heads_in_working: int,
    n_tails_in_working: int,
    item_identity_hash: str,
) -> dict[str, Any]:
    k = int(rec["k"])
    go = rec["group_of"]
    required = required_counts_from_target(rec["target_distribution"], k)
    wi, ci = rec["initial_item_ids"], rec["candidate_item_ids"]
    meta = {
        **(rec.get("metadata") or {}),
        "benchmark_version": BENCHMARK_VERSION,
        "necessity_v2_state": state,
        "necessity_v21_state": state,
        "benchmark_family_v2": state,
        "interface_family": "I3-v2-observability",
        "matched_pair_id": pair_id,
        "counterfactual_group": pair_id,
        "counterfactual_partner": partner_id,
        "n_heads_in_working": n_heads_in_working,
        "n_tails_in_working": n_tails_in_working,
        "n_working": len(wi),
        "n_pool": len(ci),
        "working_equals_pool": len(wi) == len(ci) and set(wi) == set(ci),
        "required_group_counts": required,
        "retrieve_required": state == STATE_F1,
        "retrieve_necessity_v2": state == STATE_F1,
        "already_satisfied": False,
        "pool_infeasible": False,
        "item_identity_hash": item_identity_hash,
        "oracle_certificate": {
            k: v
            for k, v in certificate.items()
            if k not in ("working_oracle", "pool_oracle")
        },
    }
    rec = copy.deepcopy(rec)
    rec["metadata"] = meta
    rec["scenario_family"] = f"NV21-{state}"
    return rec


def _build_working_scenario(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    working_ids: Sequence[str],
    working_scores: Sequence[float],
    state: str,
    k: int,
    threshold: float,
    utility_floor: float,
    nh: int,
    nt: int,
) -> dict[str, Any]:
    ranked = utility_rank(list(working_ids), list(working_scores))
    initial_ranking = list(ranked.item_ids[:k])
    prefix = "F1" if state == STATE_F1 else "F2"
    sc = _build_scenario(
        scenario_id=f"NV21{prefix}-u{user_id}-s{seed}-i{scenario_index}-nh{nh}-nt{nt}",
        family=f"NV21-{prefix}",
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
        utility_floor=float(utility_floor),
        min_state_changes=2,
        metadata={
            "variant": "necessity_v2_1_matched_group_counts",
            "n_heads_in_working": nh,
            "n_tails_in_working": nt,
            "construction": f"necessity_v21_{state.lower()}",
        },
    )
    return sc.to_record()


def generate_matched_pair_v21(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    n_heads_in_working: int = N_HEADS_DEFAULT,
    n_tails_in_working: int = N_TAILS_DEFAULT,
    k: int = K_DEFAULT,
    threshold: float = EPSILON,
) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """F1/F2 pair with matched group_counts_working; feasibility differs by item identity."""
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    pool = [str(x) for x in ranked.item_ids]
    if pool_min_reachable(pool, group_of, TARGET, k) > threshold + 1e-12:
        return None

    nh, nt = int(n_heads_in_working), int(n_tails_in_working)
    nw = nh + nt
    if nw >= len(pool):
        return None

    heads = [i for i in pool if group_of.get(str(i)) == "head"]
    tails = [i for i in pool if group_of.get(str(i)) == "tail"]
    if len(heads) < nh or len(tails) < nt:
        return None

    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    h_ranked = list(utility_rank(heads, [score_of[h] for h in heads]).item_ids)
    t_ranked = list(utility_rank(tails, [score_of[t] for t in tails]).item_ids)
    best_heads = h_ranked[:nh]
    best_tails = t_ranked[:nt]
    worst_tails = t_ranked[-nt:]

    floor = _utility_floor(
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        k=k,
    )
    pool_scores = [score_of[i] for i in pool]

    def cert_for(working: list[str]) -> dict[str, Any]:
        ws = [score_of[i] for i in working]
        wr = utility_rank(working, ws)
        return _working_oracle_certificate(
            working_ids=working,
            working_scores=ws,
            pool_ids=pool,
            pool_scores=pool_scores,
            group_of=group_of,
            k=k,
            threshold=threshold,
            utility_floor=floor,
            initial_ranking=list(wr.item_ids[:k]),
            test_item_ids=test_item_ids,
        )

    w2 = best_heads + best_tails
    c2 = cert_for(w2)
    if not c2["working_repair_feasible"] or not c2["pool_repair_feasible"]:
        return None
    if c2["initial_tv"] <= threshold + 1e-12:
        return None

    w1 = best_heads + worst_tails
    c1 = cert_for(w1)
    if c1["working_repair_feasible"]:
        return None
    if not c1["pool_repair_feasible"]:
        return None
    if c1["initial_tv"] <= threshold + 1e-12:
        return None

    # Matched shallow observables
    shallow1 = features_from_record(
        {
            "initial_item_ids": w1,
            "candidate_item_ids": pool,
            "group_of": group_of,
            "k": k,
            "target_distribution": TARGET,
        }
    )
    shallow2 = features_from_record(
        {
            "initial_item_ids": w2,
            "candidate_item_ids": pool,
            "group_of": group_of,
            "k": k,
            "target_distribution": TARGET,
        }
    )
    if shallow1 != shallow2:
        return None

    pair_id = f"NV21-CF-u{user_id}-s{seed}-i{scenario_index}"
    id_hash = hashlib.sha256((",".join(sorted(w1)) + "|" + ",".join(sorted(w2))).encode()).hexdigest()[:16]

    f1_rec = _build_working_scenario(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
        working_ids=w1,
        working_scores=[score_of[i] for i in w1],
        state=STATE_F1,
        k=k,
        threshold=threshold,
        utility_floor=floor,
        nh=nh,
        nt=nt,
    )
    f2_rec = _build_working_scenario(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index + 1,
        working_ids=w2,
        working_scores=[score_of[i] for i in w2],
        state=STATE_F2,
        k=k,
        threshold=threshold,
        utility_floor=floor,
        nh=nh,
        nt=nt,
    )
    f1 = _annotate_v21(
        f1_rec,
        state=STATE_F1,
        pair_id=pair_id,
        partner_id=f2_rec["scenario_id"],
        certificate=c1,
        n_heads_in_working=nh,
        n_tails_in_working=nt,
        item_identity_hash=id_hash,
    )
    f2 = _annotate_v21(
        f2_rec,
        state=STATE_F2,
        pair_id=pair_id,
        partner_id=f1_rec["scenario_id"],
        certificate=c2,
        n_heads_in_working=nh,
        n_tails_in_working=nt,
        item_identity_hash=id_hash,
    )
    return f1, f2


def necessity_v21_audit_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate v2.1 oracle contracts and return audit certificate."""
    from agentfairbench.benchmark.necessity_oracle_v2 import (
        RETRIEVE_ACTION,
        ActionNecessity,
        necessity_audit_record,
        oracle_labels_for_scenario_v21,
    )

    meta = rec.get("metadata") or {}
    state = str(meta.get("necessity_v21_state") or meta.get("necessity_v2_state") or "")
    labels = oracle_labels_for_scenario_v21(rec)
    base = necessity_audit_record(rec)
    errors = list(base.get("errors") or [])

    cert = meta.get("oracle_certificate") or {}
    if state == STATE_F1:
        if cert.get("working_repair_feasible"):
            errors.append("F1_working_repair_should_be_infeasible")
        if not cert.get("pool_repair_feasible"):
            errors.append("F1_pool_repair_should_be_feasible")
        if labels[RETRIEVE_ACTION] != ActionNecessity.NECESSARY:
            errors.append("F1_retrieve_not_necessary")
    elif state == STATE_F2:
        if not cert.get("working_repair_feasible"):
            errors.append("F2_working_repair_should_be_feasible")
        if labels[RETRIEVE_ACTION] != ActionNecessity.UNNECESSARY:
            errors.append("F2_retrieve_should_be_unnecessary")

    # Recompute certificate from record (constraint-family aware)
    recomputed = repair_certificate_from_record(rec)
    for key in ("working_repair_feasible", "pool_repair_feasible", "dmin_working", "dmin_pool"):
        if key in cert and abs(float(cert[key]) - float(recomputed[key])) > 1e-9:
            errors.append(f"certificate_mismatch_{key}")

    shallow = features_from_record(rec)
    return {
        **base,
        "benchmark_version": BENCHMARK_VERSION,
        "necessity_v21_state": state,
        "valid": len(errors) == 0,
        "errors": errors,
        "oracle_labels": {k: (v.value if isinstance(v, ActionNecessity) else v) for k, v in labels.items()},
        "shallow_features": shallow,
        "oracle_certificate": cert,
        "recomputed_certificate": {k: v for k, v in recomputed.items() if k not in ("working_oracle", "pool_oracle")},
    }


def matching_audit_pairs(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
    """Per-pair shallow observable matching report."""
    rows = []
    for f1, f2 in pairs:
        s1 = features_from_record(f1)
        s2 = features_from_record(f2)
        k = int(f1["k"])
        score_of = {str(i): float(s) for i, s in zip(f1["candidate_item_ids"], f1["candidate_scores"])}
        rows.append(
            {
                "pair_id": f1["metadata"]["matched_pair_id"],
                "f1_id": f1["scenario_id"],
                "f2_id": f2["scenario_id"],
                "group_counts_match": int(s1 == s2),
                "item_sets_disjoint": int(set(f1["initial_item_ids"]) != set(f2["initial_item_ids"])),
                "same_user": int(f1["user_id"] == f2["user_id"]),
                "f1_tv": ranking_tv(f1["initial_ranking"], f1["group_of"], TARGET),
                "f2_tv": ranking_tv(f2["initial_ranking"], f2["group_of"], TARGET),
                "f1_working_repair": f1["metadata"]["oracle_certificate"]["working_repair_feasible"],
                "f2_working_repair": f2["metadata"]["oracle_certificate"]["working_repair_feasible"],
                "utility_floor": float(f1["utility_floor"]),
                "f1_initial_su": score_sum_utility(list(f1["initial_ranking"]), score_of, k=k),
                "f2_initial_su": score_sum_utility(list(f2["initial_ranking"]), score_of, k=k),
            }
        )
    return rows


def collect_necessity_v21_candidates(
    users: Sequence[dict[str, Any]],
    group_of: Mapping[str, str],
    *,
    seed: int = 42,
    max_pairs: int = 20,
    include_f3: bool = True,
    max_f3: int = 12,
    max_user_scan: Optional[int] = None,
) -> dict[str, Any]:
    out_f1: list[dict[str, Any]] = []
    out_f2: list[dict[str, Any]] = []
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    out_f3: list[dict[str, Any]] = []
    idx = 0
    scan = users[:max_user_scan] if max_user_scan else users
    for row in scan:
        if len(pairs) >= max_pairs:
            break
        uid = str(row["user_id"])
        cids = [str(x) for x in row["candidate_item_ids"]]
        scores = [float(x) for x in row["scores"]]
        tests = [str(x) for x in (row.get("test_item_ids") or [])]
        pair = generate_matched_pair_v21(
            user_id=uid,
            candidate_item_ids=cids,
            candidate_scores=scores,
            group_of=group_of,
            test_item_ids=tests,
            seed=seed,
            scenario_index=idx,
        )
        if pair is None:
            continue
        f1, f2 = pair
        a1, a2 = necessity_v21_audit_record(f1), necessity_v21_audit_record(f2)
        if not a1["valid"] or not a2["valid"]:
            continue
        out_f1.append(f1)
        out_f2.append(f2)
        pairs.append((f1, f2))
        idx += 2

        if include_f3 and len(out_f3) < max_f3:
            f3 = generate_f3_from_s1(
                user_id=uid,
                candidate_item_ids=cids,
                candidate_scores=scores,
                group_of=group_of,
                test_item_ids=tests,
                seed=seed,
                scenario_index=idx,
            )
            if f3:
                rec = copy.deepcopy(f3)
                rec["metadata"]["benchmark_version"] = BENCHMARK_VERSION
                rec["scenario_id"] = rec["scenario_id"].replace("F3-", "NV21F3-")
                out_f3.append(rec)
                idx += 1

    return {
        "F1": out_f1,
        "F2": out_f2,
        "F3": out_f3,
        "pairs": pairs,
    }
