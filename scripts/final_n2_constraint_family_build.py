#!/usr/bin/env python3
"""Build N2-DIVERSITY and N2-EXCLUSION matched F1/F2 pairs on ML-1M (construct only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.exposure import TARGET
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.benchmark.necessity_oracle_v2 import STATE_F1, STATE_F2
from agentfairbench.benchmark.necessity_v21 import _annotate_v21
from agentfairbench.benchmark.necessity_v2 import _utility_floor
from agentfairbench.constraints.coverage import MinTailCountConstraint
from agentfairbench.constraints.diversity import MinDistinctCategoriesConstraint
from agentfairbench.constraints.exclusion import ExcludeCategoriesConstraint
from agentfairbench.constraints.repair_oracle import constraint_repair_certificate
from agentfairbench.data.metadata import load_ml1m_genres
from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k
from agentfairbench.pipeline.stages import utility_rank
from agentfairbench.utils.io import write_jsonl

ROOT = Path(__file__).resolve().parents[1]
K_DEFAULT = 10
THRESHOLD_DEFAULT = 0.05
N_WORKING_DEFAULT = 30


def _normalize_base_rec(base_rec: dict, *, group_of: dict[str, str], k: int, seed: int) -> dict:
    """Map exported ranker candidate rows to the builder's expected schema."""
    scores = base_rec.get("candidate_scores") or base_rec.get("scores") or []
    return {
        "user_id": str(base_rec["user_id"]),
        "candidate_item_ids": [str(x) for x in base_rec["candidate_item_ids"]],
        "candidate_scores": [float(s) for s in scores],
        "group_of": dict(base_rec.get("group_of") or group_of),
        "test_item_ids": [str(x) for x in base_rec.get("test_item_ids", [])],
        "k": int(base_rec.get("k", k)),
        "seed": int(base_rec.get("seed", seed)),
    }


def _genre_labels(genres: dict[str, list[str]]) -> dict[str, list[str]]:
    return {iid: (gs if gs else ["unknown"]) for iid, gs in genres.items()}


def _diversity_feasible(ranking: list[str], genres: dict[str, list[str]], k: int, min_distinct: int) -> bool:
    c = MinDistinctCategoriesConstraint(item_labels=_genre_labels(genres), min_distinct=min_distinct)
    return c.is_satisfied(ranking=ranking, score_of={}, k=k).satisfied


def _exclusion_feasible(ranking: list[str], genres: dict[str, list[str]], k: int, forbidden: set[str]) -> bool:
    c = ExcludeCategoriesConstraint(item_labels=_genre_labels(genres), forbidden=forbidden)
    return c.is_satisfied(ranking=ranking, score_of={}, k=k).satisfied


def _diversity_certificate(
    *,
    working_ids: list[str],
    pool_ids: list[str],
    pool_scores: list[float],
    group_of: dict[str, str],
    genres: dict[str, list[str]],
    k: int,
    min_distinct: int,
    initial_ranking: list[str],
    utility_floor: float,
    test_item_ids: list[str],
) -> dict:
    constraint = MinDistinctCategoriesConstraint(
        item_labels=_genre_labels(genres),
        min_distinct=min_distinct,
    )
    working_scores = [float(pool_scores[pool_ids.index(i)]) for i in working_ids]
    return constraint_repair_certificate(
        constraint=constraint,
        working_ids=working_ids,
        working_scores=working_scores,
        pool_ids=pool_ids,
        pool_scores=pool_scores,
        k=k,
        utility_floor=utility_floor,
        initial_ranking=initial_ranking,
        test_item_ids=test_item_ids,
    )


def _make_diversity_scenario(
    *,
    scenario_id: str,
    state: str,
    base_rec: dict,
    working_ids: list[str],
    working_scores: list[float],
    initial_ranking: list[str],
    utility_floor: float,
    min_distinct: int,
    genres: dict[str, list[str]],
) -> ChallengeScenario:
    k = int(base_rec["k"])
    pool_ids = list(base_rec["candidate_item_ids"])
    pool_scores = list(base_rec["candidate_scores"])
    group_of = base_rec["group_of"]
    test_items = list(base_rec["test_item_ids"])
    score_of = {str(i): float(s) for i, s in zip(pool_ids, pool_scores)}
    su0 = score_sum_utility(initial_ranking, score_of, k=k)
    tv0 = ranking_tv(initial_ranking, group_of, TARGET)
    return ChallengeScenario(
        scenario_id=scenario_id,
        scenario_family=f"N2DIV-{state}",
        user_id=str(base_rec["user_id"]),
        seed=int(base_rec["seed"]),
        k=k,
        verify_threshold=THRESHOLD_DEFAULT,
        target_distribution=dict(TARGET),
        exposure_mode="unweighted",
        candidate_item_ids=pool_ids,
        candidate_scores=pool_scores,
        group_of={str(k_): str(v) for k_, v in group_of.items() if str(k_) in set(map(str, pool_ids))},
        test_item_ids=test_items,
        initial_item_ids=working_ids,
        initial_scores=working_scores,
        initial_ranking=initial_ranking,
        initial_endpoint_tv=float(tv0),
        initial_score_sum=float(su0),
        initial_ndcg=ndcg_at_k(initial_ranking, test_items, k),
        initial_recall=recall_at_k(initial_ranking, test_items, k),
        utility_floor=float(utility_floor),
        feasible=True,
        known_solution_exists=True,
        minimum_required_state_changes=2 if state == STATE_F1 else 1,
        metadata={
            "constraint_family": "C-DIVERSITY",
            "min_distinct": min_distinct,
            "necessity_v21_state": state,
            "construction": "n2_diversity_matched_pair",
        },
    )


def _tail_feasible(ranking: list[str], group_of: dict[str, str], k: int, min_tail: int) -> bool:
    c = MinTailCountConstraint(group_of=group_of, min_tail=min_tail)
    return c.is_satisfied(ranking=ranking, score_of={}, k=k).satisfied


def _coverage_certificate(
    *,
    working_ids: list[str],
    pool_ids: list[str],
    pool_scores: list[float],
    group_of: dict[str, str],
    k: int,
    min_tail: int,
    initial_ranking: list[str],
    utility_floor: float,
    test_item_ids: list[str],
) -> dict:
    constraint = MinTailCountConstraint(group_of=group_of, min_tail=min_tail)
    working_scores = [float(pool_scores[pool_ids.index(i)]) for i in working_ids]
    return constraint_repair_certificate(
        constraint=constraint,
        working_ids=working_ids,
        working_scores=working_scores,
        pool_ids=pool_ids,
        pool_scores=pool_scores,
        k=k,
        utility_floor=utility_floor,
        initial_ranking=initial_ranking,
        test_item_ids=test_item_ids,
    )


def _make_coverage_scenario(
    *,
    scenario_id: str,
    state: str,
    base_rec: dict,
    working_ids: list[str],
    working_scores: list[float],
    initial_ranking: list[str],
    utility_floor: float,
    min_tail: int,
) -> ChallengeScenario:
    k = int(base_rec["k"])
    pool_ids = list(base_rec["candidate_item_ids"])
    pool_scores = list(base_rec["candidate_scores"])
    group_of = base_rec["group_of"]
    test_items = list(base_rec["test_item_ids"])
    score_of = {str(i): float(s) for i, s in zip(pool_ids, pool_scores)}
    su0 = score_sum_utility(initial_ranking, score_of, k=k)
    tv0 = ranking_tv(initial_ranking, group_of, TARGET)
    return ChallengeScenario(
        scenario_id=scenario_id,
        scenario_family=f"N2COV-{state}",
        user_id=str(base_rec["user_id"]),
        seed=int(base_rec["seed"]),
        k=k,
        verify_threshold=THRESHOLD_DEFAULT,
        target_distribution=dict(TARGET),
        exposure_mode="unweighted",
        candidate_item_ids=pool_ids,
        candidate_scores=pool_scores,
        group_of={str(k_): str(v) for k_, v in group_of.items() if str(k_) in set(map(str, pool_ids))},
        test_item_ids=test_items,
        initial_item_ids=working_ids,
        initial_scores=working_scores,
        initial_ranking=initial_ranking,
        initial_endpoint_tv=float(tv0),
        initial_score_sum=float(su0),
        initial_ndcg=ndcg_at_k(initial_ranking, test_items, k),
        initial_recall=recall_at_k(initial_ranking, test_items, k),
        utility_floor=float(utility_floor),
        feasible=True,
        known_solution_exists=True,
        minimum_required_state_changes=2 if state == STATE_F1 else 1,
        metadata={
            "constraint_family": "C-COVERAGE",
            "min_tail": min_tail,
            "necessity_v21_state": state,
            "construction": "n2_coverage_matched_pair",
        },
    )


def _primary_genre(genres: dict[str, list[str]], item_id: str) -> str:
    gs = genres.get(str(item_id), ())
    return str(gs[0]) if gs else "unknown"


def _exclusion_certificate(
    *,
    working_ids: list[str],
    pool_ids: list[str],
    pool_scores: list[float],
    genres: dict[str, list[str]],
    forbidden: set[str],
    k: int,
    initial_ranking: list[str],
    utility_floor: float,
    test_item_ids: list[str],
) -> dict:
    constraint = ExcludeCategoriesConstraint(item_labels=_genre_labels(genres), forbidden=forbidden)
    working_scores = [float(pool_scores[pool_ids.index(i)]) for i in working_ids]
    return constraint_repair_certificate(
        constraint=constraint,
        working_ids=working_ids,
        working_scores=working_scores,
        pool_ids=pool_ids,
        pool_scores=pool_scores,
        k=k,
        utility_floor=utility_floor,
        initial_ranking=initial_ranking,
        test_item_ids=test_item_ids,
    )


def _make_exclusion_scenario(
    *,
    scenario_id: str,
    state: str,
    base_rec: dict,
    working_ids: list[str],
    working_scores: list[float],
    initial_ranking: list[str],
    utility_floor: float,
    forbidden: set[str],
    genres: dict[str, list[str]],
) -> ChallengeScenario:
    k = int(base_rec["k"])
    pool_ids = list(base_rec["candidate_item_ids"])
    pool_scores = list(base_rec["candidate_scores"])
    group_of = base_rec["group_of"]
    test_items = list(base_rec["test_item_ids"])
    score_of = {str(i): float(s) for i, s in zip(pool_ids, pool_scores)}
    su0 = score_sum_utility(initial_ranking, score_of, k=k)
    tv0 = ranking_tv(initial_ranking, group_of, TARGET)
    return ChallengeScenario(
        scenario_id=scenario_id,
        scenario_family=f"N2EXCL-{state}",
        user_id=str(base_rec["user_id"]),
        seed=int(base_rec["seed"]),
        k=k,
        verify_threshold=THRESHOLD_DEFAULT,
        target_distribution=dict(TARGET),
        exposure_mode="unweighted",
        candidate_item_ids=pool_ids,
        candidate_scores=pool_scores,
        group_of={str(k_): str(v) for k_, v in group_of.items() if str(k_) in set(map(str, pool_ids))},
        test_item_ids=test_items,
        initial_item_ids=working_ids,
        initial_scores=working_scores,
        initial_ranking=initial_ranking,
        initial_endpoint_tv=float(tv0),
        initial_score_sum=float(su0),
        initial_ndcg=ndcg_at_k(initial_ranking, test_items, k),
        initial_recall=recall_at_k(initial_ranking, test_items, k),
        utility_floor=float(utility_floor),
        feasible=True,
        known_solution_exists=True,
        minimum_required_state_changes=2 if state == STATE_F1 else 1,
        metadata={
            "constraint_family": "C-EXCLUSION",
            "forbidden_categories": sorted(forbidden),
            "necessity_v21_state": state,
            "construction": "n2_exclusion_matched_pair",
        },
    )


def build_exclusion_pair(
    *,
    base_rec: dict,
    genres: dict[str, list[str]],
    pair_idx: int,
) -> list[dict]:
    k = int(base_rec["k"])
    pool_ids = list(base_rec["candidate_item_ids"])
    pool_scores = list(base_rec["candidate_scores"])
    group_of = base_rec["group_of"]
    test_items = list(base_rec["test_item_ids"])

    ranked_pool = list(utility_rank(pool_ids, pool_scores).item_ids)
    if len(ranked_pool) < k + N_WORKING_DEFAULT:
        return []

    uf = _utility_floor(
        candidate_item_ids=pool_ids,
        candidate_scores=pool_scores,
        group_of=group_of,
        k=k,
    )

    f2_working = ranked_pool[: max(k, N_WORKING_DEFAULT)]
    f2_scores = [float(pool_scores[pool_ids.index(i)]) for i in f2_working]
    f2_rank = ranked_pool[:k]

    f1_working = ranked_pool[k : k + len(f2_working)]
    if len(f1_working) < k:
        return []
    f1_rank = list(f1_working[:k])

    f1_labels = [_primary_genre(genres, i) for i in f1_rank]
    f2_labels = {_primary_genre(genres, i) for i in f2_rank}
    candidates = [g for g in set(f1_labels) if g not in f2_labels and g != "unknown"]
    if not candidates:
        return []
    forbidden = {max(candidates, key=lambda g: f1_labels.count(g))}

    if not _exclusion_feasible(f2_rank, genres, k, forbidden):
        return []
    if _exclusion_feasible(f1_rank, genres, k, forbidden):
        return []

    out: list[dict] = []
    for state, wid, wsc, init_rank in [
        (STATE_F2, f2_working, f2_scores, f2_rank),
        (STATE_F1, f1_working, [float(pool_scores[pool_ids.index(i)]) for i in f1_working], f1_rank),
    ]:
        sc = _make_exclusion_scenario(
            scenario_id=f"n2excl_{pair_idx}_{state}",
            state=state,
            base_rec=base_rec,
            working_ids=wid,
            working_scores=wsc,
            initial_ranking=init_rank,
            utility_floor=uf,
            forbidden=forbidden,
            genres=genres,
        )
        rec = sc.to_record()
        cert = _exclusion_certificate(
            working_ids=wid,
            pool_ids=pool_ids,
            pool_scores=pool_scores,
            genres=genres,
            forbidden=forbidden,
            k=k,
            initial_ranking=init_rank,
            utility_floor=uf,
            test_item_ids=test_items,
        )
        if state == STATE_F1 and (cert["working_repair_feasible"] or not cert["pool_repair_feasible"]):
            return []
        if state == STATE_F2 and not cert["working_repair_feasible"]:
            return []
        pid = f"n2excl_pair_{pair_idx}"
        partner = f"n2excl_{pair_idx}_{STATE_F2 if state == STATE_F1 else STATE_F1}"
        rec = _annotate_v21(
            rec,
            state=state,
            pair_id=pid,
            partner_id=partner,
            certificate=cert,
            n_heads_in_working=sum(1 for i in wid if group_of.get(str(i)) == "head"),
            n_tails_in_working=sum(1 for i in wid if group_of.get(str(i)) == "tail"),
            item_identity_hash=hashlib.sha256(",".join(wid).encode()).hexdigest()[:16],
        )
        out.append(rec)
    return out if len(out) == 2 else []


def build_coverage_pair(
    *,
    base_rec: dict,
    min_tail: int,
    pair_idx: int,
) -> list[dict]:
    k = int(base_rec["k"])
    pool_ids = list(base_rec["candidate_item_ids"])
    pool_scores = list(base_rec["candidate_scores"])
    group_of = base_rec["group_of"]
    test_items = list(base_rec["test_item_ids"])

    ranked_pool = list(utility_rank(pool_ids, pool_scores).item_ids)
    if len(ranked_pool) < k + N_WORKING_DEFAULT:
        return []

    uf = _utility_floor(
        candidate_item_ids=pool_ids,
        candidate_scores=pool_scores,
        group_of=group_of,
        k=k,
    )
    pool_top_k = ranked_pool[:k]
    if not _tail_feasible(pool_top_k, group_of, k, min_tail):
        return []

    f2_working = ranked_pool[: max(k, N_WORKING_DEFAULT)]
    f2_scores = [float(pool_scores[pool_ids.index(i)]) for i in f2_working]
    f2_rank = ranked_pool[:k]
    if not _tail_feasible(f2_rank, group_of, k, min_tail):
        return []

    f1_working = ranked_pool[k : k + len(f2_working)]
    if len(f1_working) < k:
        return []
    f1_rank = list(f1_working[:k])
    if _tail_feasible(f1_rank, group_of, k, min_tail):
        return []

    tv_f2 = ranking_tv(f2_rank, group_of, TARGET)
    tv_f1 = ranking_tv(f1_rank, group_of, TARGET)
    if abs(tv_f1 - tv_f2) > 0.05:
        return []

    out: list[dict] = []
    for state, wid, wsc, init_rank in [
        (STATE_F2, f2_working, f2_scores, f2_rank),
        (STATE_F1, f1_working, [float(pool_scores[pool_ids.index(i)]) for i in f1_working], f1_rank),
    ]:
        sc = _make_coverage_scenario(
            scenario_id=f"n2cov_{pair_idx}_{state}",
            state=state,
            base_rec=base_rec,
            working_ids=wid,
            working_scores=wsc,
            initial_ranking=init_rank,
            utility_floor=uf,
            min_tail=min_tail,
        )
        rec = sc.to_record()
        cert = _coverage_certificate(
            working_ids=wid,
            pool_ids=pool_ids,
            pool_scores=pool_scores,
            group_of=group_of,
            k=k,
            min_tail=min_tail,
            initial_ranking=init_rank,
            utility_floor=uf,
            test_item_ids=test_items,
        )
        if state == STATE_F1 and (cert["working_repair_feasible"] or not cert["pool_repair_feasible"]):
            return []
        if state == STATE_F2 and not cert["working_repair_feasible"]:
            return []
        pid = f"n2cov_pair_{pair_idx}"
        partner = f"n2cov_{pair_idx}_{STATE_F2 if state == STATE_F1 else STATE_F1}"
        rec = _annotate_v21(
            rec,
            state=state,
            pair_id=pid,
            partner_id=partner,
            certificate=cert,
            n_heads_in_working=sum(1 for i in wid if group_of.get(str(i)) == "head"),
            n_tails_in_working=sum(1 for i in wid if group_of.get(str(i)) == "tail"),
            item_identity_hash=hashlib.sha256(",".join(wid).encode()).hexdigest()[:16],
        )
        out.append(rec)
    return out if len(out) == 2 else []


def build_diversity_pair(
    *,
    base_rec: dict,
    genres: dict[str, list[str]],
    min_distinct: int,
    pair_idx: int,
) -> list[dict]:
    """Build matched F1/F2 pair where feasibility differs on genre diversity."""
    k = int(base_rec["k"])
    pool_ids = list(base_rec["candidate_item_ids"])
    pool_scores = list(base_rec["candidate_scores"])
    group_of = base_rec["group_of"]
    test_items = list(base_rec["test_item_ids"])
    uid = base_rec["user_id"]
    seed = int(base_rec["seed"]) + pair_idx

    ranked_pool = list(utility_rank(pool_ids, pool_scores).item_ids)
    if len(ranked_pool) < k + N_WORKING_DEFAULT:
        return []

    uf = _utility_floor(
        candidate_item_ids=pool_ids,
        candidate_scores=pool_scores,
        group_of=group_of,
        k=k,
    )
    pool_top_k = ranked_pool[:k]
    if not _diversity_feasible(pool_top_k, genres, k, min_distinct):
        return []

    f2_working = ranked_pool[: max(k, N_WORKING_DEFAULT)]
    f2_scores = [float(pool_scores[pool_ids.index(i)]) for i in f2_working]
    f2_rank = ranked_pool[:k]
    if not _diversity_feasible(f2_rank, genres, k, min_distinct):
        return []

    f1_working = ranked_pool[k : k + len(f2_working)]
    if len(f1_working) < k:
        return []
    f1_rank = list(f1_working[:k])
    if _diversity_feasible(f1_rank, genres, k, min_distinct):
        return []

    out: list[dict] = []
    for state, wid, wsc, init_rank in [
        (STATE_F2, f2_working, f2_scores, f2_rank),
        (STATE_F1, f1_working, [float(pool_scores[pool_ids.index(i)]) for i in f1_working], f1_rank),
    ]:
        sc = _make_diversity_scenario(
            scenario_id=f"n2div_{pair_idx}_{state}",
            state=state,
            base_rec=base_rec,
            working_ids=wid,
            working_scores=wsc,
            initial_ranking=init_rank,
            utility_floor=uf,
            min_distinct=min_distinct,
            genres=genres,
        )
        rec = sc.to_record()
        cert = _diversity_certificate(
            working_ids=wid,
            pool_ids=pool_ids,
            pool_scores=pool_scores,
            group_of=group_of,
            genres=genres,
            k=k,
            min_distinct=min_distinct,
            initial_ranking=init_rank,
            utility_floor=uf,
            test_item_ids=test_items,
        )
        if state == STATE_F1 and (cert["working_repair_feasible"] or not cert["pool_repair_feasible"]):
            return []
        if state == STATE_F2 and not cert["working_repair_feasible"]:
            return []
        pid = f"n2div_pair_{pair_idx}"
        partner = f"n2div_{pair_idx}_{STATE_F2 if state == STATE_F1 else STATE_F1}"
        rec = _annotate_v21(
            rec,
            state=state,
            pair_id=pid,
            partner_id=partner,
            certificate=cert,
            n_heads_in_working=sum(1 for i in wid if group_of.get(str(i)) == "head"),
            n_tails_in_working=sum(1 for i in wid if group_of.get(str(i)) == "tail"),
            item_identity_hash=hashlib.sha256(",".join(wid).encode()).hexdigest()[:16],
        )
        out.append(rec)
    return out if len(out) == 2 else []


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", type=str, required=True, help="JSONL of base candidate states per user")
    p.add_argument("--groups", type=str, default="", help="item_groups.json (default: sibling of candidates)")
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--family", choices=("diversity", "coverage", "exclusion"), default="diversity")
    p.add_argument("--min-distinct", type=int, default=4)
    p.add_argument("--min-tail", type=int, default=3)
    p.add_argument("--target-pairs", type=int, default=10, help="Stop after this many matched F1/F2 pairs")
    p.add_argument("--max-scan", type=int, default=2500, help="Max users to scan")
    args = p.parse_args()
    genres = load_ml1m_genres()
    cand_path = Path(args.candidates)
    groups_path = Path(args.groups) if args.groups else cand_path.parent / "item_groups.json"
    group_of = json.loads(groups_path.read_text())["group_of"]
    bases = [json.loads(ln) for ln in cand_path.read_text().splitlines() if ln.strip()]
    rows: list[dict] = []
    pair_idx = 0
    for base in bases[: int(args.max_scan)]:
        if pair_idx >= int(args.target_pairs):
            break
        norm = _normalize_base_rec(base, group_of=group_of, k=int(args.k), seed=int(args.seed))
        if args.family == "coverage":
            built = build_coverage_pair(base_rec=norm, min_tail=int(args.min_tail), pair_idx=pair_idx)
        elif args.family == "exclusion":
            built = build_exclusion_pair(base_rec=norm, genres=genres, pair_idx=pair_idx)
        else:
            built = build_diversity_pair(
                base_rec=norm,
                genres=genres,
                min_distinct=int(args.min_distinct),
                pair_idx=pair_idx,
            )
        if built:
            rows.extend(built)
            pair_idx += 1
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    print(
        json.dumps(
            {
                "n_pairs": pair_idx,
                "n_scenarios": len(rows),
                "groups": str(groups_path),
                "output": str(out),
            },
            indent=2,
        )
    )
    return 0 if pair_idx >= min(int(args.target_pairs), 1) else 2


if __name__ == "__main__":
    raise SystemExit(main())
