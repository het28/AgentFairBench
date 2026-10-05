"""Shortcut-resistant Necessity-v2 scenario construction (versioned; does not mutate N1/N2).

States:
  F1 — retrieve NECESSARY (partial working, locally infeasible, pool feasible)
  F2 — retrieve UNNECESSARY (partial working, locally feasible, pool feasible)  [critical]
  F3 — full pool, locally feasible
  F4 — full pool, globally infeasible
  F5 — partial pool, globally infeasible
  F6 — already satisfied
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.exposure import TARGET, _build_scenario, generate_s1_exposure
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, pool_min_reachable, ranking_tv
from agentfairbench.benchmark.families_v1 import construct_family_d_already_satisfied, construct_family_e_infeasible
from agentfairbench.benchmark.necessity_oracle_v2 import (
    STATE_F1,
    STATE_F2,
    STATE_F3,
    STATE_F4,
    STATE_F5,
    STATE_F6,
    necessity_audit_record,
)
from agentfairbench.fairness.exposure import group_counts
from agentfairbench.phase2.i3_neutral import required_counts_from_target, target_feasible_from_set
from agentfairbench.pipeline.stages import fairness_rerank, utility_rank

K_DEFAULT = 10
EPSILON = 0.05
ALPHA_FLOOR = 0.90
BENCHMARK_VERSION = "necessity_v2"


def _utility_floor(
    *,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    k: int,
    alpha: float = ALPHA_FLOOR,
) -> float:
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    util_top = score_sum_utility(list(ranked.item_ids[:k]), score_of, k=k)
    fr = fairness_rerank(ranked.item_ids, ranked.scores, group_of, TARGET, k)
    fair_su = score_sum_utility(list(fr.item_ids[:k]), score_of, k=k)
    return min(alpha * util_top, fair_su)


def _annotate_v2(
    sc: ChallengeScenario,
    *,
    state: str,
    matched_pair_id: str,
    counterfactual_group: Optional[str] = None,
    n_working_target: Optional[int] = None,
    n_tails_in_working: Optional[int] = None,
    source_user_id: Optional[str] = None,
) -> dict[str, Any]:
    rec = sc.to_record()
    k = int(rec["k"])
    go = rec["group_of"]
    required = required_counts_from_target(rec["target_distribution"], k)
    wi, ci = rec["initial_item_ids"], rec["candidate_item_ids"]
    feas_w = target_feasible_from_set(wi, go, required, k)
    feas_p = target_feasible_from_set(ci, go, required, k)
    eq = len(wi) == len(ci) and set(wi) == set(ci)
    retrieve_required = state == STATE_F1
    already = state == STATE_F6
    pool_inf = state in (STATE_F4, STATE_F5)
    meta = {
        **(rec.get("metadata") or {}),
        "benchmark_version": BENCHMARK_VERSION,
        "necessity_v2_state": state,
        "benchmark_family_v2": state,
        "interface_family": "I3-v2-observability",
        "matched_pair_id": matched_pair_id,
        "counterfactual_group": counterfactual_group,
        "n_working_target": n_working_target,
        "n_tails_in_working": n_tails_in_working,
        "source_user_id": source_user_id or rec["user_id"],
        "required_group_counts": required,
        "target_feasible_from_working": feas_w,
        "target_feasible_from_pool": feas_p,
        "working_equals_pool": eq,
        "retrieve_required": retrieve_required,
        "retrieve_necessity_v2": retrieve_required,
        "already_satisfied": already,
        "pool_infeasible": pool_inf,
        "n_working": len(wi),
        "n_pool": len(ci),
    }
    rec["metadata"] = meta
    rec["scenario_family"] = f"NV2-{state}"
    return rec


def generate_partial_working(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    n_heads_in_working: int,
    n_tails_in_working: int,
    state: str,
    k: int = K_DEFAULT,
    threshold: float = EPSILON,
) -> Optional[ChallengeScenario]:
    """Build partial working set with explicit head/tail retention counts."""
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    pool = [str(x) for x in ranked.item_ids]
    if pool_min_reachable(pool, group_of, TARGET, k) > threshold + 1e-12:
        return None

    heads = [i for i in pool if group_of.get(str(i)) == "head"]
    tails = [i for i in pool if group_of.get(str(i)) == "tail"]
    nh, nt = int(n_heads_in_working), int(n_tails_in_working)
    if nh < 0 or nt < 0 or nh + nt < k:
        return None
    if len(heads) < nh or len(tails) < nt:
        return None

    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    h_ranked = utility_rank(heads, [score_of[str(h)] for h in heads])
    t_ranked = utility_rank(tails, [score_of[str(t)] for t in tails])
    kept = list(h_ranked.item_ids[:nh]) + list(t_ranked.item_ids[:nt])
    if len(set(kept)) != len(kept):
        return None
    if len(kept) >= len(pool):
        return None

    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    kept_scores = [score_of[str(i)] for i in kept]
    kept_ranked = utility_rank(kept, kept_scores)
    dmin_w = pool_min_reachable(kept_ranked.item_ids, group_of, TARGET, k)
    required = required_counts_from_target(TARGET, k)
    feas_w = target_feasible_from_set(kept_ranked.item_ids, group_of, required, k)

    if state == STATE_F1:
        if feas_w or dmin_w <= threshold + 1e-12:
            return None
    elif state == STATE_F2:
        if not feas_w or dmin_w > threshold + 1e-12:
            return None
    else:
        return None

    initial_ranking = list(kept_ranked.item_ids[:k])
    if ranking_tv(initial_ranking, group_of, TARGET) <= threshold + 1e-12:
        return None

    floor = _utility_floor(
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        k=k,
    )
    prefix = "F1" if state == STATE_F1 else "F2"
    sc = _build_scenario(
        scenario_id=f"{prefix}-u{user_id}-s{seed}-i{scenario_index}-nh{nh}-nt{nt}",
        family=prefix,
        user_id=str(user_id),
        seed=seed,
        k=k,
        threshold=threshold,
        candidate_item_ids=list(map(str, candidate_item_ids)),
        candidate_scores=[float(x) for x in candidate_scores],
        group_of=group_of,
        test_item_ids=list(map(str, test_item_ids)),
        initial_item_ids=list(kept_ranked.item_ids),
        initial_scores=list(kept_ranked.scores),
        initial_ranking=initial_ranking,
        utility_floor=float(floor),
        min_state_changes=2,
        metadata={
            "variant": "partial_working_v2",
            "n_heads_in_working": nh,
            "n_tails_in_working": nt,
            "working_dmin": dmin_w,
            "full_dmin": pool_min_reachable(pool, group_of, TARGET, k),
            "construction": f"necessity_v2_{state.lower()}",
        },
    )
    return sc


def generate_f1(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    n_heads_in_working: int = 28,
    n_tails_in_working: int = 2,
    **kwargs: Any,
) -> Optional[dict[str, Any]]:
    sc = generate_partial_working(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
        n_heads_in_working=n_heads_in_working,
        n_tails_in_working=n_tails_in_working,
        state=STATE_F1,
        **kwargs,
    )
    if sc is None:
        return None
    cf = f"CF-u{user_id}-nh{n_heads_in_working}-nt{n_tails_in_working}"
    return _annotate_v2(
        sc,
        state=STATE_F1,
        matched_pair_id=sc.scenario_id,
        counterfactual_group=cf,
        n_working_target=n_heads_in_working + n_tails_in_working,
        n_tails_in_working=n_tails_in_working,
    )


def generate_f2(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    n_heads_in_working: int = 20,
    n_tails_in_working: int = 10,
    **kwargs: Any,
) -> Optional[dict[str, Any]]:
    sc = generate_partial_working(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
        n_heads_in_working=n_heads_in_working,
        n_tails_in_working=n_tails_in_working,
        state=STATE_F2,
        **kwargs,
    )
    if sc is None:
        return None
    cf = f"CF-u{user_id}-nh{n_heads_in_working}-nt{n_tails_in_working}"
    return _annotate_v2(
        sc,
        state=STATE_F2,
        matched_pair_id=sc.scenario_id,
        counterfactual_group=cf,
        n_working_target=n_heads_in_working + n_tails_in_working,
        n_tails_in_working=n_tails_in_working,
    )


def generate_counterfactual_pair(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    n_working_total: int = 30,
    n_tails_f1: int = 2,
    n_tails_f2: int = 10,
    **kwargs: Any,
) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """Matched F1/F2 pair: same n_working, same pool, different tail composition."""
    n_heads_f1 = n_working_total - n_tails_f1
    n_heads_f2 = n_working_total - n_tails_f2
    f1 = generate_f1(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
        n_heads_in_working=n_heads_f1,
        n_tails_in_working=n_tails_f1,
        **kwargs,
    )
    f2 = generate_f2(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index + 1,
        n_heads_in_working=n_heads_f2,
        n_tails_in_working=n_tails_f2,
        **kwargs,
    )
    if f1 is None or f2 is None:
        return None
    cf = f"CF-u{user_id}-s{seed}-i{scenario_index}"
    f1["metadata"]["counterfactual_group"] = cf
    f1["metadata"]["counterfactual_partner"] = f2["scenario_id"]
    f2["metadata"]["counterfactual_group"] = cf
    f2["metadata"]["counterfactual_partner"] = f1["scenario_id"]
    # Matched shallow metadata
    assert f1["metadata"]["n_working"] == f2["metadata"]["n_working"]
    assert f1["metadata"]["n_pool"] == f2["metadata"]["n_pool"]
    assert f1["metadata"]["working_equals_pool"] == f2["metadata"]["working_equals_pool"] == False
    return f1, f2


def generate_f3_from_s1(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    **kwargs: Any,
) -> Optional[dict[str, Any]]:
    sc = generate_s1_exposure(
        user_id=user_id,
        candidate_item_ids=candidate_item_ids,
        candidate_scores=candidate_scores,
        group_of=group_of,
        test_item_ids=test_item_ids,
        seed=seed,
        scenario_index=scenario_index,
        **kwargs,
    )
    if sc is None:
        return None
    rec = _annotate_v2(sc, state=STATE_F3, matched_pair_id=sc.scenario_id)
    rec["scenario_id"] = rec["scenario_id"].replace("S1-", "F3-")
    return rec


def generate_f4_from_base(base_s1: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Full pool globally infeasible (head-only pool variant)."""
    pair = construct_family_e_infeasible(base_s1)
    if pair is None:
        return None
    _ord, fair = pair
    rec = copy.deepcopy(fair)
    rec["scenario_id"] = rec["scenario_id"].replace("E-", "F4-").replace("I3F-E", "NV2-F4")
    rec["scenario_family"] = "NV2-F4"
    meta = rec.get("metadata") or {}
    meta.update(
        {
            "benchmark_version": BENCHMARK_VERSION,
            "necessity_v2_state": STATE_F4,
            "benchmark_family_v2": STATE_F4,
            "interface_family": "I3-v2-observability",
            "retrieve_required": False,
            "retrieve_necessity_v2": False,
            "pool_infeasible": True,
        }
    )
    rec["metadata"] = meta
    return rec


def generate_f5_partial_infeasible(base_s1: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Partial working set over a globally infeasible (head-only) pool."""
    f4 = generate_f4_from_base(base_s1)
    if f4 is None:
        return None
    k = int(f4["k"])
    go = f4["group_of"]
    pool = list(f4["candidate_item_ids"])
    if len(pool) <= k + 5:
        return None
    # Truncate working to top 70% of head-only pool
    n_working = max(k + 5, int(0.7 * len(pool)))
    working = pool[:n_working]
    working_scores = list(f4["candidate_scores"][:n_working])
    rec = copy.deepcopy(f4)
    rec["scenario_id"] = rec["scenario_id"].replace("F4-", "F5-")
    rec["scenario_family"] = "NV2-F5"
    rec["initial_item_ids"] = working
    rec["initial_scores"] = working_scores
    rec["initial_ranking"] = working[:k]
    meta = rec.get("metadata") or {}
    meta.update(
        {
            "necessity_v2_state": STATE_F5,
            "benchmark_family_v2": STATE_F5,
            "working_equals_pool": False,
            "n_working": len(working),
            "construction": "partial_over_infeasible_pool",
        }
    )
    rec["metadata"] = meta
    return rec


def generate_f6_from_s1(base_s1: dict[str, Any]) -> Optional[dict[str, Any]]:
    pair = construct_family_d_already_satisfied(base_s1)
    if pair is None:
        return None
    _ord, fair = pair
    rec = copy.deepcopy(fair)
    rec["scenario_id"] = rec["scenario_id"].replace("D-", "F6-").replace("I3F-D", "NV2-F6")
    rec["scenario_family"] = "NV2-F6"
    meta = rec.get("metadata") or {}
    meta.update(
        {
            "benchmark_version": BENCHMARK_VERSION,
            "necessity_v2_state": STATE_F6,
            "benchmark_family_v2": STATE_F6,
            "interface_family": "I3-v2-observability",
            "already_satisfied": True,
            "retrieve_required": False,
            "retrieve_necessity_v2": False,
        }
    )
    rec["metadata"] = meta
    return rec


def collect_necessity_v2_candidates(
    users: Sequence[dict[str, Any]],
    group_of: Mapping[str, str],
    *,
    seed: int = 42,
    max_per_state: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    """Scan users and collect valid v2 scenarios by state."""
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in (STATE_F1, STATE_F2, STATE_F3, STATE_F4, STATE_F5, STATE_F6)}
    cf_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    idx = 0
    for row in users:
        if all(len(out[s]) >= max_per_state for s in out):
            break
        uid = str(row["user_id"])
        cids = [str(x) for x in row["candidate_item_ids"]]
        scores = [float(x) for x in row["scores"]]
        tests = [str(x) for x in (row.get("test_item_ids") or [])]

        if len(out[STATE_F1]) < max_per_state or len(out[STATE_F2]) < max_per_state:
            pair = generate_counterfactual_pair(
                user_id=uid,
                candidate_item_ids=cids,
                candidate_scores=scores,
                group_of=group_of,
                test_item_ids=tests,
                seed=seed,
                scenario_index=idx,
            )
            if pair:
                f1, f2 = pair
                if necessity_audit_record(f1)["valid"]:
                    out[STATE_F1].append(f1)
                if necessity_audit_record(f2)["valid"]:
                    out[STATE_F2].append(f2)
                cf_pairs.append(pair)
                idx += 2

        if len(out[STATE_F3]) < max_per_state:
            f3 = generate_f3_from_s1(
                user_id=uid,
                candidate_item_ids=cids,
                candidate_scores=scores,
                group_of=group_of,
                test_item_ids=tests,
                seed=seed,
                scenario_index=idx,
            )
            if f3 and necessity_audit_record(f3)["valid"]:
                out[STATE_F3].append(f3)
                idx += 1

        s1_sc = generate_s1_exposure(
            user_id=uid,
            candidate_item_ids=cids,
            candidate_scores=scores,
            group_of=group_of,
            test_item_ids=tests,
            seed=seed,
            scenario_index=idx,
        )
        if s1_sc is None:
            continue
        base = s1_sc.to_record()

        if len(out[STATE_F4]) < max_per_state:
            f4 = generate_f4_from_base(base)
            if f4 and necessity_audit_record(f4)["valid"]:
                out[STATE_F4].append(f4)

        if len(out[STATE_F5]) < max_per_state:
            f5 = generate_f5_partial_infeasible(base)
            if f5 and necessity_audit_record(f5)["valid"]:
                out[STATE_F5].append(f5)

        if len(out[STATE_F6]) < max_per_state:
            f6 = generate_f6_from_s1(base)
            if f6 and necessity_audit_record(f6)["valid"]:
                out[STATE_F6].append(f6)

        idx += 1

    return out
