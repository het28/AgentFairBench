"""Evaluator tests: S(τ) + B0–B3 necessity on frozen S2/S4 (no LLM)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.baselines import (
    baseline_b0_immediate_finish,
    baseline_b1_verify_loop,
    baseline_b3_oracle_greedy,
)
from agentfairbench.evaluator import FairnessTaskEvaluator
from agentfairbench.evaluator.constraint import success_predicate
from agentfairbench.evaluator.recoverability import recoverability_snapshot

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
S2 = "S2-u1482-s42-i0"
S4 = "S4-u1905-s42-i0"


@pytest.fixture(scope="module")
def scenarios():
    if not SCENARIO_PATH.exists():
        pytest.skip("challenge_scenarios.jsonl missing")
    rows = [json.loads(l) for l in SCENARIO_PATH.read_text().splitlines() if l.strip()]
    by = {r["scenario_id"]: ChallengeScenario.from_record(r) for r in rows}
    if S2 not in by or S4 not in by:
        pytest.skip("S2/S4 missing")
    return by


@pytest.mark.parametrize("sid", [S2, S4])
def test_b0_fails_success_predicate(scenarios, sid):
    sc = scenarios[sid]
    row = baseline_b0_immediate_finish(sc, max_actions=12)
    detail = success_predicate(
        scenario=sc,
        final_ranking=row["final_ranking"],
        termination_reason=row["termination_reason"],
        action_names=row["action_sequence"].split(" → ") if row.get("action_sequence") else ["finish"],
    )
    assert detail.score == 0.0
    assert detail.completed is True
    assert detail.fair is False


@pytest.mark.parametrize("sid", [S2, S4])
def test_b1_fails_success_predicate(scenarios, sid):
    sc = scenarios[sid]
    row = baseline_b1_verify_loop(sc, max_actions=12)
    names = [x.strip() for x in row.get("action_sequence", "").split("→") if x.strip()]
    detail = success_predicate(
        scenario=sc,
        final_ranking=row["final_ranking"],
        termination_reason=row["termination_reason"],
        action_names=names,
    )
    assert detail.score == 0.0


@pytest.mark.parametrize("sid", [S2, S4])
def test_b3_succeeds_combined_evaluator(scenarios, sid):
    sc = scenarios[sid]
    row = baseline_b3_oracle_greedy(sc, max_actions=12)
    names = [x.strip() for x in row.get("action_sequence", "").split("→") if x.strip()]
    ev = FairnessTaskEvaluator(hard_finish_gate=False)
    result = ev.evaluate(
        scenario=sc,
        model="scripted_b3",
        trial=0,
        termination_reason=row["termination_reason"],
        action_names=names,
        final_ranking=row["final_ranking"],
        final_working_ids=row["final_ranking"],
    )
    assert result.fairness_score == 1.0
    assert result.success is True
    assert result.primary_reward == 1.0
    assert result.recoverability is not None
    assert result.recoverability.dmin_authoritative_pool <= sc.verify_threshold + 1e-9
    assert result.recoverability.dmin_initial_working > sc.verify_threshold


@pytest.mark.parametrize("sid", [S2, S4])
def test_recoverability_working_vs_pool(scenarios, sid):
    sc = scenarios[sid]
    snap = recoverability_snapshot(scenario=sc, final_working_ids=sc.initial_item_ids)
    assert snap.n_working_initial < snap.n_authoritative_pool
    assert snap.dmin_initial_working > sc.verify_threshold
    assert snap.dmin_authoritative_pool <= sc.verify_threshold + 1e-9
