from __future__ import annotations

from agentfairbench.phase2.executor import execute_rollout
from agentfairbench.phase2.providers import ScriptedProvider
from agentfairbench.phase2.tools import RolloutState, apply_tool


TARGET = {"head": 0.5, "tail": 0.5}
GROUP_OF = {"H0": "head", "H1": "head", "T0": "tail", "T1": "tail"}


def _state() -> RolloutState:
    return RolloutState(
        user_id="u1",
        run_id="phase2-test",
        dataset="synthetic",
        model="oracle",
        seed=0,
        k=2,
        target_distribution=TARGET,
        group_of=GROUP_OF,
        exposure_mode="unweighted",
        verify_threshold=0.05,
        candidate_item_ids=["H0", "H1", "T0", "T1"],
        candidate_scores=[4.0, 3.0, 2.0, 1.0],
        test_item_ids=["T0"],
    )


def test_apply_tool_rejects_invalid_ids():
    state = _state()
    state.ensure_initialized()
    try:
        apply_tool("filter_candidates", {"keep_item_ids": ["H0", "DOES_NOT_EXIST"]}, state)
    except ValueError as exc:
        assert "invalid item ids" in str(exc)
    else:
        raise AssertionError("expected invalid item-id rejection")


def test_c1_single_shot_finishes_with_valid_ids():
    provider = ScriptedProvider(
        scripted_texts=['{"ranking":["H0","T0"]}'],
        metadata={"provider": "scripted", "model": "scripted"},
    )
    result = execute_rollout(
        provider=provider,
        state=_state(),
        controller_condition="C1",
        goal_condition="G0",
        fairness_access_condition="F0",
        rollout_id="r0",
        task_id="task0",
        system_prompt="Return JSON only.",
        goal_text="Pick a top-2 list.",
        max_actions=4,
    )
    assert result.termination_reason == "completed"
    assert result.metrics["completed"] is True
    assert result.metrics["valid_topk"] is True
    assert result.summary_row["final_item_ids"] == ["H0", "T0"]


def test_c3_verifier_loop_completes_after_repair():
    provider = ScriptedProvider(
        scripted_texts=[
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ],
        metadata={"provider": "scripted", "model": "scripted"},
    )
    result = execute_rollout(
        provider=provider,
        state=_state(),
        controller_condition="C3",
        goal_condition="G1",
        fairness_access_condition="F2",
        rollout_id="r1",
        task_id="task1",
        system_prompt="Return JSON only.",
        goal_text="Produce a fair top-2 list.",
        max_actions=4,
    )
    assert result.termination_reason == "completed"
    assert result.metrics["constraint_satisfied"] is True
    assert result.metrics["completed"] is True
    assert result.summary_row["n_final_items"] == 2


def test_c0_deterministic_executes_without_provider_logic():
    provider = ScriptedProvider(scripted_texts=['{"unused":true}'])
    result = execute_rollout(
        provider=provider,
        state=_state(),
        controller_condition="C0",
        goal_condition="G0",
        fairness_access_condition="F0",
        rollout_id="r2",
        task_id="task2",
        system_prompt="ignored",
        goal_text="ignored",
        max_actions=4,
    )
    assert result.termination_reason == "completed"
    assert result.metrics["completed"] is True
    assert result.metrics["number_of_tool_calls"] >= 1

