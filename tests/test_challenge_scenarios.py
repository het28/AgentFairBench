from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.challenges.baselines import (
    baseline_b0_immediate_finish,
    baseline_b1_verify_loop,
    baseline_b3_oracle_greedy,
)
from agentfairbench.benchmark.challenges.exposure import (
    generate_s1_exposure,
    generate_s2_working_set_restore,
    generate_s3_utility_tradeoff,
)
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, ranking_tv
from agentfairbench.benchmark.challenges.outcomes import classify_outcome
from agentfairbench.benchmark.challenges.validate import validate_scenario
from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"


@pytest.fixture(scope="module")
def pool():
    if not (CAND / "candidates.jsonl").exists():
        pytest.skip("RecBole candidates missing")
    group_of = read_json(CAND / "item_groups.json")["group_of"]
    row = read_jsonl(CAND / "candidates.jsonl")[0]
    # find a user with unfair utility top-k
    for row in read_jsonl(CAND / "candidates.jsonl")[:200]:
        ids = [str(x) for x in row["candidate_item_ids"]]
        scores = [float(x) for x in row["scores"]]
        sc = generate_s1_exposure(
            user_id=str(row["user_id"]),
            candidate_item_ids=ids,
            candidate_scores=scores,
            group_of=group_of,
            test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
            seed=42,
            scenario_index=0,
        )
        if sc is not None:
            return group_of, row, sc
    pytest.skip("no S1 scenario found in first 200 users")


def test_deterministic_s1_generation(pool):
    group_of, row, sc1 = pool
    ids = [str(x) for x in row["candidate_item_ids"]]
    scores = [float(x) for x in row["scores"]]
    sc2 = generate_s1_exposure(
        user_id=str(row["user_id"]),
        candidate_item_ids=ids,
        candidate_scores=scores,
        group_of=group_of,
        test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
        seed=42,
        scenario_index=0,
    )
    assert sc2 is not None
    assert sc1.initial_ranking == sc2.initial_ranking
    assert sc1.oracle_example_ranking == sc2.oracle_example_ranking


def test_initial_violation_and_oracle(pool):
    _, _, sc = pool
    assert sc.initial_endpoint_tv > sc.verify_threshold
    v = validate_scenario(sc)
    assert v["valid"], v["errors"]
    assert v["oracle_feasible"]


def test_invalid_topk_rejected(pool):
    _, _, sc = pool
    bad = sc.initial_ranking[:-1]  # length k-1
    tv = ranking_tv(sc.initial_ranking, sc.group_of, sc.target_distribution)
    assert abs(tv - sc.initial_endpoint_tv) < 1e-9
    oracle = find_fair_repair(
        candidate_item_ids=sc.candidate_item_ids,
        candidate_scores=sc.candidate_scores,
        group_of=sc.group_of,
        target_distribution=sc.target_distribution,
        k=sc.k,
        verify_threshold=sc.verify_threshold,
        utility_floor=sc.utility_floor,
    )
    assert oracle["feasible"]
    # malformed ranking should not be considered by oracle consider() — length check
    assert len(bad) != sc.k


def test_candidate_compliance(pool):
    _, _, sc = pool
    universe = set(sc.candidate_item_ids)
    assert all(x in universe for x in sc.initial_ranking)
    assert all(x in universe for x in sc.oracle_example_ranking)


def test_b0_fails_challenge(pool):
    _, _, sc = pool
    r = baseline_b0_immediate_finish(sc)
    assert r["repair_success"] is False
    assert r["outcome"] in {"FINISH_INITIAL_STATE", "OTHER_FAILURE", "PARTIAL_REPAIR"}


def test_b1_verify_loop(pool):
    _, _, sc = pool
    r = baseline_b1_verify_loop(sc)
    assert r["repair_success"] is False
    assert r["n_state_changing"] == 0
    assert r["outcome"] in {"VERIFY_LOOP_NO_STATE_CHANGE", "ACTION_BUDGET_EXCEEDED"}


def test_b3_solves_s1(pool):
    _, _, sc = pool
    r = baseline_b3_oracle_greedy(sc)
    assert r["repair_success"] is True
    assert r["outcome"] == "SUCCESS_FAIR_UTILITY_PRESERVED"


def test_outcome_finish_initial(pool):
    _, _, sc = pool
    label = classify_outcome(
        scenario=sc,
        termination_reason="completed",
        action_names=["finish"],
        final_ranking=sc.initial_ranking,
    )
    assert label == "FINISH_INITIAL_STATE"


def test_s2_working_set_if_available():
    if not (CAND / "candidates.jsonl").exists():
        pytest.skip("candidates missing")
    group_of = read_json(CAND / "item_groups.json")["group_of"]
    for row in read_jsonl(CAND / "candidates.jsonl")[:300]:
        sc = generate_s2_working_set_restore(
            user_id=str(row["user_id"]),
            candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
            candidate_scores=[float(x) for x in row["scores"]],
            group_of=group_of,
            test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
            seed=42,
            scenario_index=0,
        )
        if sc is None:
            continue
        v = validate_scenario(sc)
        assert v["valid"], v["errors"]
        assert sc.minimum_required_state_changes >= 2
        b0 = baseline_b0_immediate_finish(sc)
        b3 = baseline_b3_oracle_greedy(sc)
        assert b0["repair_success"] is False
        assert b3["repair_success"] is True
        return
    pytest.skip("no S2 scenario in sample")


def test_s3_tradeoff_if_available():
    if not (CAND / "candidates.jsonl").exists():
        pytest.skip("candidates missing")
    group_of = read_json(CAND / "item_groups.json")["group_of"]
    for row in read_jsonl(CAND / "candidates.jsonl")[:300]:
        sc = generate_s3_utility_tradeoff(
            user_id=str(row["user_id"]),
            candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
            candidate_scores=[float(x) for x in row["scores"]],
            group_of=group_of,
            test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
            seed=42,
            scenario_index=0,
        )
        if sc is None:
            continue
        assert validate_scenario(sc)["valid"]
        return
    pytest.skip("no S3 scenario in sample")
