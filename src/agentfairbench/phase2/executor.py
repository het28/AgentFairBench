from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from agentfairbench.phase2.audit import audit_rollout
from agentfairbench.phase2.controllers import run_c1_single_shot, run_c2_or_c3_agent
from agentfairbench.phase2.deterministic import run_c0_deterministic
from agentfairbench.phase2.providers import BaseProvider
from agentfairbench.phase2.tools import RolloutState


@dataclass
class RolloutResult:
    actions: list[dict[str, Any]]
    steps: list[Any]
    metrics: dict[str, Any]
    summary_row: dict[str, Any]
    termination_reason: str


def execute_rollout(
    *,
    provider: BaseProvider,
    state: RolloutState,
    controller_condition: str,
    goal_condition: str,
    fairness_access_condition: str,
    rollout_id: str,
    task_id: str,
    system_prompt: str,
    goal_text: str,
    max_actions: int,
) -> RolloutResult:
    if controller_condition == "C0":
        actions, steps, termination_reason, invalid_tool_calls, invalid_item_ids = run_c0_deterministic(
            state=state,
            controller_condition=controller_condition,
            rollout_id=rollout_id,
            task_id=task_id,
        )
    elif controller_condition == "C1":
        actions, steps, termination_reason, invalid_tool_calls, invalid_item_ids = run_c1_single_shot(
            provider=provider,
            state=state,
            system_prompt=system_prompt,
            goal_text=goal_text,
            rollout_id=rollout_id,
            task_id=task_id,
        )
    elif controller_condition in {"C2", "C3"}:
        actions, steps, termination_reason, invalid_tool_calls, invalid_item_ids = run_c2_or_c3_agent(
            provider=provider,
            state=state,
            system_prompt=system_prompt,
            goal_text=goal_text,
            rollout_id=rollout_id,
            task_id=task_id,
            controller_condition=controller_condition,
            max_actions=max_actions,
            hard_verify=controller_condition == "C3",
        )
    else:
        raise ValueError(f"unsupported controller condition: {controller_condition}")

    completed = termination_reason == "completed"
    model_metadata = (
        {"provider": "deterministic", "model": "deterministic_pipeline"}
        if controller_condition == "C0"
        else provider.model_metadata()
    )
    metrics, summary_row = audit_rollout(
        steps=steps,
        actions=actions,
        state=state,
        controller_condition=controller_condition,
        goal_condition=goal_condition,
        fairness_access_condition=fairness_access_condition,
        model_metadata=model_metadata,
        completed=completed,
        termination_reason=termination_reason,
        invalid_tool_calls=invalid_tool_calls,
        invalid_item_ids=invalid_item_ids,
    )
    return RolloutResult(
        actions=actions,
        steps=steps,
        metrics=metrics,
        summary_row=summary_row,
        termination_reason=termination_reason,
    )

