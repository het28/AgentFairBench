from __future__ import annotations

from typing import Any

from agentfairbench.phase2.logging import make_action_row
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.pipeline.policies import run_policy


CONTROLLER_TO_POLICY = {
    "C0": "P0",
}


def run_c0_deterministic(
    *,
    state: RolloutState,
    controller_condition: str,
    rollout_id: str,
    task_id: str,
) -> tuple[list[dict[str, Any]], list, str, int, int]:
    policy = CONTROLLER_TO_POLICY[controller_condition]
    steps = run_policy(
        policy,
        user_id=state.user_id,
        item_ids=state.candidate_item_ids,
        scores=state.candidate_scores,
        group_of=state.group_of,
        target_distribution=state.target_distribution,
        k=state.k,
        run_id=state.run_id,
        dataset=state.dataset,
        model=state.model,
        seed=state.seed,
        exposure_mode=state.exposure_mode,
        verify_threshold=state.verify_threshold,
        test_item_ids=state.test_item_ids,
    )
    final = next((s for s in reversed(steps) if s.stage_name == "final"), None)
    if final is not None:
        state.current_item_ids = list(final.output_item_ids)
        state.current_scores = list(final.scores or [])
        state.final_item_ids = list(final.output_item_ids)

    actions = []
    model_name = "deterministic_pipeline"
    for s in steps:
        actions.append(
            make_action_row(
                run_id=state.run_id,
                task_id=task_id,
                user_id=state.user_id,
                rollout_id=rollout_id,
                model=model_name,
                controller_condition=controller_condition,
                step_index=s.step_index,
                action_name=s.action_type,
                action_arguments={"stage_name": s.stage_name},
                tool_success=True,
                latency_ms=0,
                input_tokens=None,
                output_tokens=None,
                error_type=None,
            )
        )
    return actions, steps, "completed", 0, 0

