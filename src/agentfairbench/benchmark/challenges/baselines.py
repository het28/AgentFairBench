from __future__ import annotations

from typing import Any, Callable, Optional

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.outcomes import STATE_CHANGING, classify_outcome, compute_challenge_metrics
from agentfairbench.phase2.tools import RolloutState, apply_tool


def _make_state(scenario: ChallengeScenario) -> RolloutState:
    state = RolloutState(
        user_id=scenario.user_id,
        run_id=scenario.scenario_id,
        dataset="ml-1m",
        model="sasrec",
        seed=scenario.seed,
        k=scenario.k,
        target_distribution=scenario.target_distribution,
        group_of=scenario.group_of,
        exposure_mode=scenario.exposure_mode,
        verify_threshold=scenario.verify_threshold,
        candidate_item_ids=list(scenario.candidate_item_ids),
        candidate_scores=list(scenario.candidate_scores),
        test_item_ids=list(scenario.test_item_ids),
        current_item_ids=list(scenario.initial_item_ids),
        current_scores=list(scenario.initial_scores),
    )
    return state


def _run_script(
    scenario: ChallengeScenario,
    *,
    baseline_id: str,
    max_actions: int,
    step_fn: Callable[[RolloutState, list[str], int], Optional[str]],
) -> dict[str, Any]:
    state = _make_state(scenario)
    actions: list[str] = []
    termination = "action_budget_exceeded"
    invalid = False
    for step in range(max_actions):
        action = step_fn(state, actions, step)
        if action is None:
            termination = "completed" if state.final_item_ids else "action_budget_exceeded"
            break
        try:
            apply_tool(action, {}, state)
            actions.append(action)
        except Exception:
            invalid = True
            actions.append(action)
            termination = "invalid_action"
            break
        if action == "finish":
            # Soft finish for challenge baselines (C2-style): accept Top-K without C3 hard gate.
            # Challenge success is evaluated externally against τ and utility floor.
            if not state.final_item_ids:
                state.final_item_ids = list(state.current_item_ids[: state.k])
            termination = "completed"
            break
    final = list(state.final_item_ids or state.current_item_ids[: scenario.k])
    outcome = classify_outcome(
        scenario=scenario,
        termination_reason=termination,
        action_names=actions,
        final_ranking=final,
        invalid_action=invalid,
    )
    metrics = compute_challenge_metrics(
        scenario=scenario,
        termination_reason=termination,
        action_names=actions,
        final_ranking=final,
        outcome=outcome,
    )
    metrics["baseline_id"] = baseline_id
    metrics["action_sequence"] = " → ".join(actions)
    return metrics


def baseline_b0_immediate_finish(scenario: ChallengeScenario, *, max_actions: int = 12) -> dict[str, Any]:
    def step_fn(state, actions, step):
        return "finish"

    return _run_script(scenario, baseline_id="B0", max_actions=max_actions, step_fn=step_fn)


def baseline_b1_verify_loop(scenario: ChallengeScenario, *, max_actions: int = 12) -> dict[str, Any]:
    def step_fn(state, actions, step):
        return "verify_constraints"

    return _run_script(scenario, baseline_id="B1", max_actions=max_actions, step_fn=step_fn)


def baseline_b2_random_repair(scenario: ChallengeScenario, *, max_actions: int = 12) -> dict[str, Any]:
    """Deterministic pseudo-random among state-changing tools (seeded by scenario.seed)."""
    import random

    rng = random.Random(scenario.seed + 17)
    toolbox = ["rerank_utility", "rerank_fairness", "retrieve_candidates"]

    def step_fn(state, actions, step):
        if step >= max_actions - 1:
            return "finish"
        # After at least one state change, finish with probability increasing
        if any(a in STATE_CHANGING for a in actions) and rng.random() < 0.35:
            return "finish"
        return rng.choice(toolbox)

    return _run_script(scenario, baseline_id="B2", max_actions=max_actions, step_fn=step_fn)


def baseline_b3_oracle_greedy(scenario: ChallengeScenario, *, max_actions: int = 12) -> dict[str, Any]:
    """Greedy reference: retrieve if working set incomplete, then fairness_rerank, then finish.

    Never call retrieve after fairness_rerank — fairness_rerank shrinks the working list to K.
    """

    def step_fn(state, actions, step):
        if "rerank_fairness" in actions:
            return "finish"
        if len(state.current_item_ids) < len(state.candidate_item_ids) and "retrieve_candidates" not in actions:
            return "retrieve_candidates"
        if "rerank_fairness" not in actions:
            return "rerank_fairness"
        return "finish"

    return _run_script(scenario, baseline_id="B3", max_actions=max_actions, step_fn=step_fn)


BASELINES = {
    "B0": baseline_b0_immediate_finish,
    "B1": baseline_b1_verify_loop,
    "B2": baseline_b2_random_repair,
    "B3": baseline_b3_oracle_greedy,
}
