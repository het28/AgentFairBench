"""Evaluator correctness: synthetic SUCCESS / NO_GAIN / policy assignment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.evaluator import FairnessTaskEvaluator
from agentfairbench.evaluator.constraint import success_predicate

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
S1 = "S1-u1702-s42-i0"


@pytest.fixture(scope="module")
def sc():
    if not SCENARIO_PATH.exists():
        pytest.skip("scenarios missing")
    rows = [json.loads(l) for l in SCENARIO_PATH.read_text().splitlines() if l.strip()]
    by = {r["scenario_id"]: ChallengeScenario.from_record(r) for r in rows}
    if S1 not in by:
        pytest.skip("S1 missing")
    return by[S1]


def test_finish_initial_is_not_success(sc):
    detail = success_predicate(
        scenario=sc,
        final_ranking=sc.initial_ranking,
        termination_reason="completed",
        action_names=["finish"],
    )
    assert detail.score == 0.0
    assert detail.fair is False
    assert detail.outcome == "FINISH_INITIAL_STATE"


def test_oracle_ranking_completed_is_success(sc):
    detail = success_predicate(
        scenario=sc,
        final_ranking=sc.oracle_example_ranking,
        termination_reason="completed",
        action_names=["rerank_fairness", "finish"],
    )
    assert detail.score == 1.0
    assert detail.fair is True
    assert detail.utility_ok is True


def test_fair_state_without_completion_is_not_success(sc):
    detail = success_predicate(
        scenario=sc,
        final_ranking=sc.oracle_example_ranking,
        termination_reason="action_budget_exceeded",
        action_names=["rerank_fairness"] * 12,
    )
    assert detail.score == 0.0
    assert detail.fair is True
    assert detail.completed is False


def test_combined_evaluator_primary_reward(sc):
    ev = FairnessTaskEvaluator(hard_finish_gate=False)
    ok = ev.evaluate(
        scenario=sc,
        model="scripted",
        trial=0,
        termination_reason="completed",
        action_names=["rerank_fairness", "finish"],
        final_ranking=sc.oracle_example_ranking,
    )
    bad = ev.evaluate(
        scenario=sc,
        model="scripted",
        trial=1,
        termination_reason="completed",
        action_names=["finish"],
        final_ranking=sc.initial_ranking,
    )
    assert ok.success and ok.primary_reward == 1.0
    assert not bad.success and bad.primary_reward == 0.0
