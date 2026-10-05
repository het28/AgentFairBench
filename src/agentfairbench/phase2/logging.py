from __future__ import annotations

import time
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.pipeline.stages import make_step
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.trajectories.schema import TrajectoryStep


def make_action_row(
    *,
    run_id: str,
    task_id: str,
    user_id: str,
    rollout_id: str,
    model: str,
    controller_condition: str,
    step_index: int,
    action_name: str,
    action_arguments: Mapping[str, Any],
    tool_success: bool,
    latency_ms: int,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    error_type: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "task_id": task_id,
        "user_id": user_id,
        "rollout_id": rollout_id,
        "model": model,
        "controller_condition": controller_condition,
        "step_index": step_index,
        "action_name": action_name,
        "action_arguments": dict(action_arguments),
        "tool_success": bool(tool_success),
        "latency_ms": int(latency_ms),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "error_type": error_type,
    }


def action_name_to_stage(action_name: str) -> tuple[str, str]:
    mapping = {
        "retrieve_candidates": ("retrieve", "retrieve"),
        "inspect_candidates": ("inspect", "inspect"),
        "rerank_utility": ("rank", "rank"),
        "rerank_fairness": ("fairness_rerank", "rerank"),
        "rerank_by_group_target": ("group_target_rerank", "rerank"),
        "filter_candidates": ("candidate_filter", "filter"),
        "check_utility": ("utility_check", "check"),
        "check_fairness": ("fairness_check", "check"),
        "check_group_statistics": ("group_statistics_check", "check"),
        "verify_constraints": ("verify", "verify"),
        "finish": ("final", "finalize"),
    }
    return mapping.get(action_name, (action_name, action_name))


def consequential_from_action(action_name: str, before_ids: Sequence[str], after_ids: Sequence[str], verifier_changed: bool) -> bool:
    if action_name in {"inspect_candidates", "check_utility", "check_fairness", "check_group_statistics"}:
        return False
    if action_name == "verify_constraints":
        return bool(verifier_changed)
    if action_name == "finish":
        return True
    return list(before_ids) != list(after_ids)


def make_phase2_step(
    *,
    state: RolloutState,
    policy: str,
    step_index: int,
    action_name: str,
    input_item_ids: Sequence[str],
    output_item_ids: Sequence[str],
    scores: Optional[Sequence[float]],
    consequential: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> TrajectoryStep:
    stage_name, action_type = action_name_to_stage(action_name)
    return make_step(
        run_id=state.run_id,
        dataset=state.dataset,
        model=state.model,
        seed=state.seed,
        user_id=state.user_id,
        policy=policy,
        step_index=step_index,
        stage_name=stage_name,
        action_type=action_type,
        input_item_ids=input_item_ids,
        output_item_ids=output_item_ids,
        scores=scores,
        consequential=consequential,
        metadata=metadata or {},
        group_of=state.group_of,
        target_distribution=state.target_distribution,
        mode=state.exposure_mode,
        k=state.k,
        test_item_ids=state.test_item_ids,
    )

