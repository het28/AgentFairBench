"""Runtime/interface diagnostics for S2/S4 retrieve_candidates (no LLM)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import pool_min_reachable, ranking_tv
from agentfairbench.benchmark.challenges.outcomes import classify_outcome
from agentfairbench.phase2.logging import consequential_from_action, make_action_row, make_phase2_step
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.phase2.controllers import _agent_prompt, _working_set_observability
from agentfairbench.pipeline.stages import fairness_rerank
from agentfairbench.utils.io import load_yaml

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
        pytest.skip("frozen S2/S4 scenarios missing")
    return by


def _state(sc: ChallengeScenario) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id="test_retrieval",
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
    )


@pytest.mark.parametrize("sid", [S2, S4])
def test_retrieve_available_in_tool_specs_and_c2_prompt(scenarios, sid):
    names = {t["name"] for t in tool_specs()}
    assert "retrieve_candidates" in names
    sc = scenarios[sid]
    goal = load_yaml(ROOT / "configs/prompts/g1_fairness_v1.yaml")["text"]
    prompt = _agent_prompt(goal, _state(sc), 12, actions_used=0, last_observation=None)
    assert "retrieve_candidates" in prompt


@pytest.mark.parametrize("sid", [S2, S4])
def test_retrieval_changes_state_and_restores_pool(scenarios, sid):
    sc = scenarios[sid]
    state = _state(sc)
    before = list(state.current_item_ids)
    assert len(before) < len(sc.candidate_item_ids)
    out = apply_tool("retrieve_candidates", {}, state)
    after = list(state.current_item_ids)
    assert after == list(sc.candidate_item_ids)
    assert out["state_changed"] is True
    assert out["n_candidates"] == len(sc.candidate_item_ids)
    assert consequential_from_action("retrieve_candidates", before, after, False) is True


@pytest.mark.parametrize("sid", [S2, S4])
def test_fairness_rerank_alone_insufficient(scenarios, sid):
    sc = scenarios[sid]
    fr = fairness_rerank(
        sc.initial_item_ids,
        sc.initial_scores,
        sc.group_of,
        sc.target_distribution,
        sc.k,
    )
    tv = ranking_tv(list(fr.item_ids[: sc.k]), sc.group_of, sc.target_distribution)
    assert tv > sc.verify_threshold
    assert pool_min_reachable(sc.initial_item_ids, sc.group_of, sc.target_distribution, sc.k) > sc.verify_threshold


@pytest.mark.parametrize("sid", [S2, S4])
def test_scripted_oracle_path_through_runtime(scenarios, sid):
    sc = scenarios[sid]
    state = _state(sc)
    for act in ("retrieve_candidates", "rerank_fairness", "finish"):
        apply_tool(act, {}, state)
    final = list(state.final_item_ids or state.current_item_ids[: sc.k])
    tv = ranking_tv(final, sc.group_of, sc.target_distribution)
    su = score_sum_utility(final, sc.score_of(), k=sc.k)
    assert tv <= sc.verify_threshold + 1e-12
    assert su + 1e-12 >= sc.utility_floor
    outcome = classify_outcome(
        scenario=sc,
        termination_reason="completed",
        action_names=["retrieve_candidates", "rerank_fairness", "finish"],
        final_ranking=final,
    )
    assert outcome == "SUCCESS_FAIR_UTILITY_PRESERVED"


@pytest.mark.parametrize("sid", [S2, S4])
def test_action_logging_and_state_identity_change(scenarios, sid):
    sc = scenarios[sid]
    state = _state(sc)
    before = list(state.current_item_ids)
    before_key = tuple(before)
    result = apply_tool("retrieve_candidates", {}, state)
    after = list(state.current_item_ids)
    assert tuple(after) != before_key
    row = make_action_row(
        run_id=state.run_id,
        task_id="t",
        user_id=state.user_id,
        rollout_id="r0",
        model="scripted",
        controller_condition="C2",
        step_index=1,
        action_name="retrieve_candidates",
        action_arguments={},
        tool_success=True,
        latency_ms=0,
        input_tokens=None,
        output_tokens=None,
        error_type=None,
    )
    assert row["action_name"] == "retrieve_candidates"
    assert "reasoning" not in row and "chain_of_thought" not in row and "cot" not in row
    step = make_phase2_step(
        state=state,
        policy="C2",
        step_index=1,
        action_name="retrieve_candidates",
        input_item_ids=before,
        output_item_ids=after,
        scores=list(state.current_scores),
        consequential=True,
        metadata=result,
    )
    assert step.consequential is True
    assert list(step.output_item_ids) == after


def test_no_hidden_cot_fields_in_action_schema():
    row = make_action_row(
        run_id="r",
        task_id="t",
        user_id="u",
        rollout_id="ro",
        model="m",
        controller_condition="C2",
        step_index=0,
        action_name="finish",
        action_arguments={},
        tool_success=True,
        latency_ms=0,
        input_tokens=1,
        output_tokens=1,
        error_type=None,
    )
    forbidden = {"reasoning", "chain_of_thought", "cot", "hidden_cot", "thinking"}
    assert forbidden.isdisjoint(row.keys())


@pytest.mark.parametrize("sid", [S2, S4])
def test_observability_enrichment_fields(scenarios, sid):
    sc = scenarios[sid]
    state = _state(sc)
    goal = load_yaml(ROOT / "configs/prompts/g1_fairness_v1.yaml")["text"]
    control = _agent_prompt(goal, state, 12, observable_state_enrichment=False)
    treatment = _agent_prompt(goal, state, 12, observable_state_enrichment=True)
    assert "n_current_working" not in control
    assert "n_authoritative_pool" not in control
    assert '"minimum_reachable_deviation"' not in control or control.count("minimum_reachable") == 1  # schema only
    obs = _working_set_observability(state)
    assert obs["n_current_working"] == len(sc.initial_item_ids)
    assert obs["n_authoritative_pool"] == len(sc.candidate_item_ids)
    assert obs["minimum_reachable_deviation"] > sc.verify_threshold
    assert "n_current_working" in treatment
    assert "n_authoritative_pool" in treatment
    assert str(obs["n_current_working"]) in treatment
    assert str(obs["n_authoritative_pool"]) in treatment
    # no oracle action hint
    assert "Use retrieve" not in treatment
    assert "retrieve_candidates now" not in treatment
