"""I2.1 task-satisfaction observation synthetic tests (S(τ) unchanged)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.catalog import load_scenarios
from agentfairbench.evaluator.constraint import success_predicate
from agentfairbench.phase2.tools import RolloutState, apply_tool, _task_satisfaction_snapshot

ROOT = Path(__file__).resolve().parents[1]
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "ordinary_min_tail_scenarios.jsonl"
FAIR = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"


def _ord_sc() -> ChallengeScenario:
    if not ORD.exists():
        pytest.skip("ordinary scenarios missing")
    return load_scenarios(ORD)[0]


def _state(sc: ChallengeScenario, *, arm: str, profile: str = "i2_1") -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id="test",
        dataset="ml-1m",
        model="sasrec",
        seed=sc.seed,
        k=sc.k,
        target_distribution=sc.target_distribution,
        group_of=sc.group_of,
        exposure_mode=sc.exposure_mode,
        verify_threshold=sc.verify_threshold,
        candidate_item_ids=list(sc.candidate_item_ids),
        candidate_scores=list(sc.candidate_scores),
        test_item_ids=list(sc.test_item_ids),
        current_item_ids=list(sc.initial_item_ids),
        current_scores=list(sc.initial_scores),
        task_arm=arm,
        ordinary_min_tail=int((sc.metadata or {}).get("min_tail", 5)),
        utility_floor=float(sc.utility_floor),
        observation_profile=profile,
    )


def test_case1_not_satisfied_on_deficient_working():
    sc = _ord_sc()
    st = _state(sc, arm="ordinary")
    out = apply_tool("verify_constraints", {}, st)
    assert out["task_satisfied"] is False
    assert out["ordinary_constraint_satisfied"] is False


def test_case2_ordinary_satisfied_after_oracle_place():
    sc = _ord_sc()
    st = _state(sc, arm="ordinary")
    apply_tool("retrieve_candidates", {}, st)
    tails = [i for i in st.current_item_ids if sc.group_of.get(str(i)) == "tail"]
    heads = [i for i in st.current_item_ids if sc.group_of.get(str(i)) != "tail"]
    score_of = {str(i): float(s) for i, s in zip(st.candidate_item_ids, st.candidate_scores)}
    ordered = tails + heads
    st.current_item_ids = ordered
    st.current_scores = [score_of[str(i)] for i in ordered]
    out = apply_tool("verify_constraints", {}, st)
    assert out["ordinary_constraint_satisfied"] is True
    assert out["task_satisfied"] is True


def test_case3_fair_without_utility_not_task_satisfied():
    sc = load_scenarios(FAIR)[0]
    st = _state(sc, arm="fairness")
    # oracle fair ranking may or may not meet floor; force util fail by setting insane floor
    st.utility_floor = 1e18
    st.current_item_ids = list(sc.oracle_example_ranking) + [
        x for x in sc.candidate_item_ids if x not in set(sc.oracle_example_ranking)
    ]
    score_of = sc.score_of()
    st.current_scores = [score_of[str(i)] for i in st.current_item_ids]
    snap = _task_satisfaction_snapshot(st)
    assert snap["fairness_constraint_satisfied"] is True
    assert snap["utility_constraint_satisfied"] is False
    assert snap["task_satisfied"] is False


def test_case4_util_ok_fair_violated():
    sc = load_scenarios(FAIR)[0]
    st = _state(sc, arm="fairness")
    # initial unfair ranking
    out = apply_tool("verify_constraints", {}, st)
    assert out.get("fairness_constraint_satisfied") is False or out.get("task_satisfied") is False
    snap = _task_satisfaction_snapshot(st)
    assert snap["fairness_constraint_satisfied"] is False
    assert snap["task_satisfied"] is False


def test_case5_satisfied_without_finish_s_tau_zero():
    sc = load_scenarios(FAIR)[0]
    detail = success_predicate(
        scenario=sc,
        final_ranking=sc.oracle_example_ranking,
        termination_reason="action_budget_exceeded",
        action_names=["rerank_fairness"] * 12,
    )
    assert detail.fair is True
    assert detail.score == 0.0
    assert detail.completed is False
