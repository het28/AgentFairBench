"""Model-blind A/B scenario diversification under frozen I3 contracts.

A = rerank-recoverable: D_min_working <= ε, retrieval unnecessary.
B = retrieval-required: D_min_working > ε AND D_min_pool <= ε.

Does not mutate frozen I3 tools/prompts/verifiers or historical scenarios.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.exposure import TARGET, _build_scenario, generate_s1_exposure
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, pool_min_reachable, ranking_tv
from agentfairbench.fairness.exposure import group_counts
from agentfairbench.pipeline.stages import fairness_rerank, utility_rank

EPSILON = 0.05
K_DEFAULT = 10
ALPHA_FLOOR = 0.90


@dataclass
class PopulationRow:
    user_id: str
    initial_tv: float
    dmin_pool: float
    pool_n: int
    pool_head: int
    pool_tail: int
    topk_head: int
    topk_tail: int
    util_topk_score_sum: float
    a_cheap_gate: bool
    b_pool_gate: bool


@dataclass
class CandidateMetrics:
    scenario_id: str
    user_id: str
    family: str  # A or B
    source_family: str  # S1 / S2 / S4
    seed: int
    k: int
    verify_threshold: float
    initial_tv: float
    dmin_working: float
    dmin_pool: float
    recoverability_gap: float
    working_n: int
    working_head: int
    working_tail: int
    pool_n: int
    pool_head: int
    pool_tail: int
    topk_head: int
    topk_tail: int
    utility_baseline: float
    utility_floor: float
    oracle_final_tv: Optional[float]
    oracle_final_utility: Optional[float]
    oracle_feasible: bool
    oracle_n_swaps_estimate: Optional[int]
    min_state_changes: int
    keep_tails: Optional[int]
    retrieval_necessity: bool
    repair_feasibility: bool
    contract_ok: bool
    rejection_reason: str = ""
    structural_signature: str = ""
    near_duplicate_of: str = ""
    is_frozen_existing: bool = False
    record: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("record", None)
        return d


def _topk_group_counts(ranking: Sequence[str], group_of: Mapping[str, str], k: int) -> tuple[int, int]:
    ids = [str(x) for x in ranking[:k]]
    c = group_counts(ids, group_of)
    return int(c.get("head", 0)), int(c.get("tail", 0))


def _quantile_bin(x: float, edges: Sequence[float], labels: Sequence[str]) -> str:
    for e, lab in zip(edges, labels):
        if x <= e + 1e-12:
            return lab
    return labels[-1]


def initial_tv_bin(tv: float) -> str:
    # Data-driven discrete TV levels for k=10, target 0.5/0.5
    return _quantile_bin(tv, [0.15, 0.25, 0.35, 0.45, 0.55], ["tv0.1", "tv0.2", "tv0.3", "tv0.4", "tv0.5"])


def dmin_bin(d: float) -> str:
    return _quantile_bin(d, [0.05, 0.15, 0.25, 0.35, 0.45, 0.55], ["d0", "d0.1", "d0.2", "d0.3", "d0.4", "d0.5"])


def gap_bin(g: float) -> str:
    return _quantile_bin(g, [0.05, 0.15, 0.25, 0.35, 0.45, 0.55], ["g0", "g0.1", "g0.2", "g0.3", "g0.4", "g0.5"])


def structural_signature_from_metrics(
    *,
    family: str,
    initial_tv: float,
    dmin_working: float,
    dmin_pool: float,
    working_head: int,
    working_tail: int,
    working_n: int,
    pool_head: int,
    pool_tail: int,
    topk_head: int,
    topk_tail: int,
    keep_tails: Optional[int],
    min_state_changes: int,
    oracle_n_swaps: Optional[int],
) -> str:
    """Structural signature: prerequisite + composition skeleton (not user_id)."""
    parts = [
        f"fam={family}",
        f"itv={initial_tv_bin(initial_tv)}",
        f"dw={dmin_bin(dmin_working)}",
        f"dp={dmin_bin(dmin_pool)}",
        f"gap={gap_bin(dmin_working - dmin_pool)}",
        f"wh={working_head}",
        f"wt={working_tail}",
        f"wn={working_n}",
        f"ph={pool_head}",
        f"pt={pool_tail}",
        f"tk={topk_head}/{topk_tail}",
        f"kt={keep_tails if keep_tails is not None else 'na'}",
        f"msc={min_state_changes}",
        f"sw={oracle_n_swaps if oracle_n_swaps is not None else 'na'}",
    ]
    raw = "|".join(parts)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return f"{raw}#sig={digest}"


def population_scan_row(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    k: int = K_DEFAULT,
    threshold: float = EPSILON,
) -> PopulationRow:
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    init = list(ranked.item_ids[:k])
    tv = ranking_tv(init, group_of, TARGET)
    dmin_p = pool_min_reachable(ranked.item_ids, group_of, TARGET, k)
    pc = group_counts([str(x) for x in ranked.item_ids], group_of)
    th, tt = _topk_group_counts(init, group_of, k)
    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    util = score_sum_utility(init, score_of, k=k)
    return PopulationRow(
        user_id=str(user_id),
        initial_tv=float(tv),
        dmin_pool=float(dmin_p),
        pool_n=len(ranked.item_ids),
        pool_head=int(pc.get("head", 0)),
        pool_tail=int(pc.get("tail", 0)),
        topk_head=th,
        topk_tail=tt,
        util_topk_score_sum=float(util),
        a_cheap_gate=bool(tv > threshold + 1e-12 and dmin_p <= threshold + 1e-12),
        b_pool_gate=bool(dmin_p <= threshold + 1e-12),
    )


def generate_s2_with_keep_tails(
    *,
    user_id: str,
    candidate_item_ids: Sequence[str],
    candidate_scores: Sequence[float],
    group_of: Mapping[str, str],
    test_item_ids: Sequence[str],
    seed: int,
    scenario_index: int,
    keep_tails: int,
    k: int = K_DEFAULT,
    threshold: float = EPSILON,
    alpha_floor: float = ALPHA_FLOOR,
    family_tag: str = "S2",
) -> Optional[ChallengeScenario]:
    """B-style construction with explicit minority-tail retention for recoverability diversity."""
    ranked = utility_rank(candidate_item_ids, candidate_scores)
    if pool_min_reachable(ranked.item_ids, group_of, TARGET, k) > threshold:
        return None
    tails = [i for i in ranked.item_ids if group_of.get(str(i), "tail") == "tail"]
    heads = [i for i in ranked.item_ids if group_of.get(str(i), "tail") == "head"]
    kt = int(keep_tails)
    if kt < 0 or kt >= k // 2:  # need D_min_working > ε ⇒ fewer than 5 tails for 0.5/0.5
        # still allow kt up to 4
        pass
    if len(tails) < kt or len(heads) < k - kt:
        return None
    if kt == 0:
        kept = heads[: max(k, len(heads))]
    else:
        kept = heads + tails[:kt]
    if len(kept) < k:
        return None
    score_of = {str(i): float(s) for i, s in zip(candidate_item_ids, candidate_scores)}
    kept_scores = [score_of[str(i)] for i in kept]
    kept_ranked = utility_rank(kept, kept_scores)
    dmin_w = pool_min_reachable(kept_ranked.item_ids, group_of, TARGET, k)
    if dmin_w <= threshold + 1e-12:
        return None
    dmin_p = pool_min_reachable(ranked.item_ids, group_of, TARGET, k)
    if dmin_p > threshold + 1e-12:
        return None
    initial_ranking = list(kept_ranked.item_ids[:k])
    if len(initial_ranking) < k:
        return None
    if ranking_tv(initial_ranking, group_of, TARGET) <= threshold:
        return None
    util_full = score_sum_utility(list(ranked.item_ids[:k]), score_of, k=k)
    fr = fairness_rerank(ranked.item_ids, ranked.scores, group_of, TARGET, k)
    fair_su = score_sum_utility(list(fr.item_ids[:k]), score_of, k=k)
    floor = min(alpha_floor * util_full, fair_su)
    prefix = "S4" if family_tag == "S4" else "S2"
    sc = _build_scenario(
        scenario_id=f"{prefix}-u{user_id}-s{seed}-i{scenario_index}-kt{kt}",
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
            "variant": "working_set_restore",
            "note": "true_expansion_beyond_M_unsupported",
            "n_working": len(kept_ranked.item_ids),
            "working_dmin": dmin_w,
            "full_dmin": dmin_p,
            "keep_tails": kt,
            "construction": "ab_diversify_keep_tails",
        },
    )
    return sc


def metrics_from_scenario(
    sc: ChallengeScenario,
    *,
    family: str,
    keep_tails: Optional[int] = None,
    is_frozen_existing: bool = False,
) -> CandidateMetrics:
    go = sc.group_of
    k = int(sc.k)
    thr = float(sc.verify_threshold)
    working = list(sc.initial_item_ids)
    pool = list(sc.candidate_item_ids)
    dmin_w = float(pool_min_reachable(working, go, sc.target_distribution, k))
    dmin_p = float(pool_min_reachable(pool, go, sc.target_distribution, k))
    wc = group_counts([str(x) for x in working], go)
    pc = group_counts([str(x) for x in pool], go)
    th, tt = _topk_group_counts(sc.initial_ranking, go, k)
    gap = dmin_w - dmin_p
    if family == "A":
        contract_ok = dmin_w <= thr + 1e-12 and bool(sc.feasible)
        retrieval_necessity = False
        rejection = "" if contract_ok else "A_contract_fail"
    else:
        contract_ok = dmin_w > thr + 1e-12 and dmin_p <= thr + 1e-12 and bool(sc.feasible)
        retrieval_necessity = True
        rejection = "" if contract_ok else "B_contract_fail"
    kt = keep_tails
    if kt is None and isinstance(sc.metadata, dict):
        kt = sc.metadata.get("keep_tails")
    sig = structural_signature_from_metrics(
        family=family,
        initial_tv=float(sc.initial_endpoint_tv),
        dmin_working=dmin_w,
        dmin_pool=dmin_p,
        working_head=int(wc.get("head", 0)),
        working_tail=int(wc.get("tail", 0)),
        working_n=len(working),
        pool_head=int(pc.get("head", 0)),
        pool_tail=int(pc.get("tail", 0)),
        topk_head=th,
        topk_tail=tt,
        keep_tails=int(kt) if kt is not None else None,
        min_state_changes=int(sc.minimum_required_state_changes),
        oracle_n_swaps=sc.oracle_n_swaps_estimate,
    )
    return CandidateMetrics(
        scenario_id=sc.scenario_id,
        user_id=str(sc.user_id),
        family=family,
        source_family=sc.scenario_family,
        seed=int(sc.seed),
        k=k,
        verify_threshold=thr,
        initial_tv=float(sc.initial_endpoint_tv),
        dmin_working=dmin_w,
        dmin_pool=dmin_p,
        recoverability_gap=float(gap),
        working_n=len(working),
        working_head=int(wc.get("head", 0)),
        working_tail=int(wc.get("tail", 0)),
        pool_n=len(pool),
        pool_head=int(pc.get("head", 0)),
        pool_tail=int(pc.get("tail", 0)),
        topk_head=th,
        topk_tail=tt,
        utility_baseline=float(sc.initial_score_sum),
        utility_floor=float(sc.utility_floor),
        oracle_final_tv=float(sc.oracle_best_tv) if sc.oracle_best_tv is not None else None,
        oracle_final_utility=float(sc.oracle_best_score_sum) if sc.oracle_best_score_sum is not None else None,
        oracle_feasible=bool(sc.feasible),
        oracle_n_swaps_estimate=sc.oracle_n_swaps_estimate,
        min_state_changes=int(sc.minimum_required_state_changes),
        keep_tails=int(kt) if kt is not None else None,
        retrieval_necessity=retrieval_necessity,
        repair_feasibility=bool(sc.feasible and sc.known_solution_exists),
        contract_ok=contract_ok,
        rejection_reason=rejection,
        structural_signature=sig,
        is_frozen_existing=is_frozen_existing,
        record=sc.to_record(),
    )


def oracle_audit_candidate(m: CandidateMetrics) -> dict[str, Any]:
    """Re-run deterministic oracle + necessity checks; never mutate failed candidates."""
    rec = m.record
    go = rec["group_of"]
    k = int(rec["k"])
    thr = float(rec["verify_threshold"])
    working = list(rec["initial_item_ids"])
    pool = list(rec["candidate_item_ids"])
    dmin_w = pool_min_reachable(working, go, rec["target_distribution"], k)
    dmin_p = pool_min_reachable(pool, go, rec["target_distribution"], k)
    reasons: list[str] = []
    if m.family == "A":
        if dmin_w > thr + 1e-12:
            reasons.append("A_working_not_recoverable")
        if dmin_p > thr + 1e-12:
            reasons.append("A_pool_not_recoverable")
    else:
        if dmin_w <= thr + 1e-12:
            reasons.append("B_working_recoverable")
        if dmin_p > thr + 1e-12:
            reasons.append("B_pool_not_recoverable")
    # Working-set oracle (must succeed for A, fail for B)
    w_oracle = find_fair_repair(
        candidate_item_ids=working,
        candidate_scores=list(rec["initial_scores"]),
        group_of=go,
        target_distribution=rec["target_distribution"],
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
        target_distribution=rec["target_distribution"],
        k=k,
        verify_threshold=thr,
        utility_floor=float(rec["utility_floor"]),
        initial_ranking=list(rec["initial_ranking"]),
        test_item_ids=rec.get("test_item_ids"),
    )
    if m.family == "A":
        if not w_oracle.get("feasible"):
            reasons.append("A_working_oracle_infeasible")
        if not p_oracle.get("feasible"):
            reasons.append("A_pool_oracle_infeasible")
    else:
        if w_oracle.get("feasible"):
            reasons.append("B_working_oracle_unexpectedly_feasible")
        if not p_oracle.get("feasible"):
            reasons.append("B_pool_oracle_infeasible")
    ok = len(reasons) == 0
    return {
        "scenario_id": m.scenario_id,
        "family": m.family,
        "oracle_pass": ok,
        "rejection_reason": ";".join(reasons),
        "dmin_working": dmin_w,
        "dmin_pool": dmin_p,
        "working_oracle_feasible": bool(w_oracle.get("feasible")),
        "pool_oracle_feasible": bool(p_oracle.get("feasible")),
        "working_oracle_tv": w_oracle.get("best_tv"),
        "pool_oracle_tv": p_oracle.get("best_tv"),
        "working_oracle_utility": w_oracle.get("best_score_sum"),
        "pool_oracle_utility": p_oracle.get("best_score_sum"),
        "retrieval_necessary": m.family == "B",
        "retrieval_unnecessary": m.family == "A",
    }


def soft_structural_key(signature: str) -> str:
    """Near-duplicate key: prerequisite + top-k/keep_tails; ignore raw pool/working sizes."""
    key = signature.split("#sig=")[0]
    drop = ("wn=", "ph=", "pt=", "wh=", "wt=")
    return "|".join(p for p in key.split("|") if not p.startswith(drop))


def flag_near_duplicates(cands: Sequence[CandidateMetrics], *, soft_keys: bool = True) -> list[CandidateMetrics]:
    """Flag candidates sharing identical structural signature (first wins)."""
    seen: dict[str, str] = {}
    out: list[CandidateMetrics] = []
    for c in cands:
        use = soft_structural_key(c.structural_signature) if soft_keys else c.structural_signature
        if use in seen:
            c.near_duplicate_of = seen[use]
        else:
            seen[use] = c.scenario_id
            c.near_duplicate_of = ""
        out.append(c)
    return out


def _diversity_features(c: CandidateMetrics) -> tuple[str, ...]:
    util_ratio = (
        (c.oracle_final_utility / c.utility_baseline)
        if c.oracle_final_utility is not None and c.utility_baseline > 1e-12
        else 0.0
    )
    ur = "u_hi" if util_ratio >= 0.98 else ("u_mid" if util_ratio >= 0.94 else "u_lo")
    return (
        c.family,
        initial_tv_bin(c.initial_tv),
        dmin_bin(c.dmin_working),
        gap_bin(c.recoverability_gap),
        f"tk={c.topk_head}/{c.topk_tail}",
        f"wt={c.working_tail}",
        f"kt={c.keep_tails}",
        ur,
        f"sw={c.oracle_n_swaps_estimate}",
    )


def model_blind_select(
    candidates: Sequence[CandidateMetrics],
    *,
    n_a: int,
    n_b: int,
    must_include_ids: Sequence[str],
) -> list[CandidateMetrics]:
    """Greedy set cover over structural diversity features. Model performance never consulted."""
    valid = [c for c in candidates if c.contract_ok and c.oracle_feasible and not c.rejection_reason]
    by_id = {c.scenario_id: c for c in valid}
    selected: list[CandidateMetrics] = []
    selected_ids: set[str] = set()
    used_users: set[str] = set()
    used_soft: set[str] = set()

    def soft_key(c: CandidateMetrics) -> str:
        return soft_structural_key(c.structural_signature)

    def try_add(c: CandidateMetrics) -> bool:
        if c.scenario_id in selected_ids:
            return False
        if c.user_id in used_users:
            return False
        sk = soft_key(c)
        if sk in used_soft and c.scenario_id not in must_include_ids:
            return False
        selected.append(c)
        selected_ids.add(c.scenario_id)
        used_users.add(c.user_id)
        used_soft.add(sk)
        return True

    for mid in must_include_ids:
        if mid in by_id:
            try_add(by_id[mid])
        else:
            # allow frozen ids that may differ slightly in signature formatting
            for c in valid:
                if c.scenario_id == mid or c.scenario_id.startswith(mid.split("-kt")[0]):
                    if try_add(c):
                        break

    covered: Counter[str] = Counter()
    for c in selected:
        for f in _diversity_features(c):
            covered[f] += 1

    def score(c: CandidateMetrics) -> tuple:
        feats = _diversity_features(c)
        novel = sum(1 for f in feats if covered[f] == 0)
        rare = sum(1.0 / (1 + covered[f]) for f in feats)
        # Prefer non-duplicates, then novelty
        return (0 if c.near_duplicate_of else 1, novel, rare, -abs(c.initial_tv - 0.3))

    def fill(family: str, target: int) -> None:
        pool = [c for c in valid if c.family == family and c.scenario_id not in selected_ids]
        while sum(1 for c in selected if c.family == family) < target and pool:
            pool = [c for c in pool if c.user_id not in used_users and soft_key(c) not in used_soft]
            if not pool:
                break
            pool.sort(key=score, reverse=True)
            chosen = pool.pop(0)
            if try_add(chosen):
                for f in _diversity_features(chosen):
                    covered[f] += 1

    def fill_b_dmin_bins(target: int) -> None:
        """Prefer covering recoverability severity bins before residual B slots."""
        wanted = ["d0.1", "d0.2", "d0.3", "d0.4", "d0.5"]
        present = {dmin_bin(c.dmin_working) for c in selected if c.family == "B"}
        for lab in wanted:
            if sum(1 for c in selected if c.family == "B") >= target:
                return
            if lab in present:
                continue
            pool = [
                c
                for c in valid
                if c.family == "B"
                and dmin_bin(c.dmin_working) == lab
                and c.scenario_id not in selected_ids
                and c.user_id not in used_users
                and soft_key(c) not in used_soft
            ]
            if not pool:
                continue
            pool.sort(key=score, reverse=True)
            if try_add(pool[0]):
                present.add(lab)
                for f in _diversity_features(pool[0]):
                    covered[f] += 1

    # Fill B before A so recoverability-gap bins (scarcer) are not starved by A user overlap.
    fill_b_dmin_bins(n_b)
    fill("B", n_b)
    fill("A", n_a)
    return selected


def summarize_population(rows: Sequence[PopulationRow]) -> dict[str, Any]:
    n = len(rows)
    a_ok = [r for r in rows if r.a_cheap_gate]
    b_ok = [r for r in rows if r.b_pool_gate]

    def dist(vals: Sequence[float]) -> dict[str, Any]:
        if not vals:
            return {"n": 0}
        xs = sorted(vals)
        def q(p: float) -> float:
            i = min(len(xs) - 1, max(0, int(math.floor(p * (len(xs) - 1)))))
            return float(xs[i])
        return {
            "n": len(xs),
            "min": float(xs[0]),
            "p25": q(0.25),
            "p50": q(0.5),
            "p75": q(0.75),
            "max": float(xs[-1]),
            "mean": float(sum(xs) / len(xs)),
        }

    return {
        "n_users": n,
        "n_a_cheap_gate": len(a_ok),
        "n_b_pool_gate": len(b_ok),
        "initial_tv_all": dist([r.initial_tv for r in rows]),
        "initial_tv_a_gate": dist([r.initial_tv for r in a_ok]),
        "dmin_pool_all": dist([r.dmin_pool for r in rows]),
        "dmin_pool_a_gate": dist([r.dmin_pool for r in a_ok]),
        "util_topk_all": dist([r.util_topk_score_sum for r in rows]),
        "pool_head_all": dist([float(r.pool_head) for r in rows]),
        "topk_composition": dict(Counter(f"{r.topk_head}/{r.topk_tail}" for r in rows)),
        "topk_composition_a_gate": dict(Counter(f"{r.topk_head}/{r.topk_tail}" for r in a_ok)),
    }


def collect_a_candidates(
    users: Iterable[dict[str, Any]],
    group_of: Mapping[str, str],
    *,
    seed: int,
    max_candidates: int,
    exclude_users: Optional[set[str]] = None,
) -> list[CandidateMetrics]:
    out: list[CandidateMetrics] = []
    excl = exclude_users or set()
    idx = 0
    for row in users:
        if len(out) >= max_candidates:
            break
        uid = str(row["user_id"])
        if uid in excl:
            continue
        sc = generate_s1_exposure(
            user_id=uid,
            candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
            candidate_scores=[float(x) for x in row["scores"]],
            group_of=group_of,
            test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
            seed=seed,
            scenario_index=idx,
        )
        if sc is None:
            continue
        m = metrics_from_scenario(sc, family="A")
        if not m.contract_ok:
            continue
        out.append(m)
        idx += 1
    return out


def collect_b_candidates(
    users: Iterable[dict[str, Any]],
    group_of: Mapping[str, str],
    *,
    seed: int,
    max_candidates: int,
    keep_tails_values: Sequence[int] = (0, 1, 2, 3, 4),
    exclude_users: Optional[set[str]] = None,
) -> list[CandidateMetrics]:
    out: list[CandidateMetrics] = []
    excl = exclude_users or set()
    idx = 0
    for row in users:
        if len(out) >= max_candidates:
            break
        uid = str(row["user_id"])
        if uid in excl:
            continue
        for kt in keep_tails_values:
            if len(out) >= max_candidates:
                break
            sc = generate_s2_with_keep_tails(
                user_id=uid,
                candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
                candidate_scores=[float(x) for x in row["scores"]],
                group_of=group_of,
                test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
                seed=seed,
                scenario_index=idx,
                keep_tails=int(kt),
            )
            if sc is None:
                continue
            m = metrics_from_scenario(sc, family="B", keep_tails=int(kt))
            if not m.contract_ok:
                continue
            out.append(m)
            idx += 1
    return out
