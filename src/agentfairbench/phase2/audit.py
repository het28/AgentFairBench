from __future__ import annotations

from typing import Any, Sequence

from agentfairbench.benchmark.summarize import aggregate_user_rows
from agentfairbench.fairness.diagnostics import deviation_changes, recoverability_gap
from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k
from agentfairbench.fairness.exposure import GROUP_HEAD, GROUP_TAIL
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.trajectories.schema import TrajectoryStep
from agentfairbench.fairness.trajectory import aggregate_trajectory


def _group_fraction(item_ids: Sequence[str], group_of: dict[str, str], group: str) -> float | None:
    if not item_ids:
        return None
    n = sum(1 for item in item_ids if group_of.get(str(item)) == group)
    return n / float(len(item_ids))


def _post_rejection_diagnostics(actions: list[dict[str, Any]], steps: list[TrajectoryStep]) -> dict[str, int]:
    """Derive C3 post-rejection loop diagnostics from logged actions/steps."""
    llm_actions = sorted(
        [a for a in actions if int(a.get("step_index") or 0) < 1000],
        key=lambda a: int(a.get("step_index") or 0),
    )
    hard_rejects: list[tuple[int, tuple[str, ...]]] = []
    hard_accepts: list[int] = []
    for s in steps:
        if int(s.step_index) < 1000:
            continue
        if s.action_type != "verify" and s.stage_name != "verify":
            continue
        meta = s.metadata or {}
        if meta.get("gate") != "finish" and (meta.get("gate") is None and "verification_attempt_id" not in meta):
            # Accept legacy TERMFIX hard verifies (step_index>=1000) without gate field.
            pass
        key = tuple(str(x) for x in (s.output_item_ids or []))
        if bool(meta.get("violated")):
            hard_rejects.append((int(s.step_index), key))
        else:
            hard_accepts.append(int(s.step_index))

    n_same_state_refinish = 0
    n_post_rejection_state_changes = 0
    n_successful_post_rejection_repairs = 0

    if not hard_rejects:
        return {
            "n_same_state_refinish": 0,
            "n_post_rejection_state_changes": 0,
            "n_successful_post_rejection_repairs": 0,
        }

    # Map finish step_index -> topk from trajectory finish steps
    finish_states: dict[int, tuple[str, ...]] = {}
    for s in steps:
        if s.action_type == "finalize" or s.stage_name == "final":
            finish_states[int(s.step_index)] = tuple(str(x) for x in (s.output_item_ids or []))

    reject_events = []
    for s in steps:
        if int(s.step_index) < 1000:
            continue
        meta = s.metadata or {}
        if not bool(meta.get("violated")):
            continue
        finish_step = int(s.step_index) - 1000
        key = tuple(str(x) for x in (s.output_item_ids or []))
        reject_events.append({"finish_step": finish_step, "verify_step": int(s.step_index), "key": key})

    # same-state refinish: finish whose ranking equals a prior rejection key
    seen_reject_keys: list[tuple[str, ...]] = []
    for ev in reject_events:
        if seen_reject_keys and ev["key"] == seen_reject_keys[-1]:
            # This rejection itself is a same-state refinish outcome; count the finish that caused it
            # (all but the first rejection on an unchanged key).
            n_same_state_refinish += 1
        seen_reject_keys.append(ev["key"])

    # Walk LLM actions after first rejection for state changes / repairs
    first_reject_finish = reject_events[0]["finish_step"]
    first_reject_key = reject_events[0]["key"]
    changed_after_reject = False
    current_key = first_reject_key
    for a in llm_actions:
        step = int(a.get("step_index") or 0)
        if step <= first_reject_finish:
            continue
        name = a.get("action_name")
        if name in {"inspect_candidates", "check_utility", "check_fairness", "verify_constraints"}:
            continue
        if name == "finish":
            # compare finish state to first_reject_key / last reject
            fkey = finish_states.get(step)
            if fkey is not None and fkey != first_reject_key and changed_after_reject:
                pass
            continue
        # potential state-changing tool: look at corresponding step output
        matching = [s for s in steps if int(s.step_index) == step]
        if not matching:
            continue
        out_key = tuple(str(x) for x in (matching[0].output_item_ids or [])[: len(first_reject_key) or None])
        # For full list tools, compare full working list vs rejected topk membership/order via finish key length
        k = len(first_reject_key)
        out_topk = tuple(str(x) for x in (matching[0].output_item_ids or [])[:k])
        if out_topk != current_key and bool(matching[0].consequential):
            n_post_rejection_state_changes += 1
            changed_after_reject = True
            current_key = out_topk

    # successful repair: some reject then later accept with a state change in between
    if hard_accepts and changed_after_reject:
        if any(acc > reject_events[0]["verify_step"] for acc in hard_accepts):
            n_successful_post_rejection_repairs = 1

    # Also count same-state refinish from metadata when present
    meta_refinish = sum(
        1
        for s in steps
        if int(s.step_index) >= 1000
        and bool((s.metadata or {}).get("violated"))
        and bool((s.metadata or {}).get("same_state_as_previous_rejection"))
    )
    if meta_refinish:
        n_same_state_refinish = meta_refinish

    return {
        "n_same_state_refinish": int(n_same_state_refinish),
        "n_post_rejection_state_changes": int(n_post_rejection_state_changes),
        "n_successful_post_rejection_repairs": int(n_successful_post_rejection_repairs),
    }


def audit_rollout(
    *,
    steps: list[TrajectoryStep],
    actions: list[dict[str, Any]],
    state: RolloutState,
    controller_condition: str,
    goal_condition: str,
    fairness_access_condition: str,
    model_metadata: dict[str, Any],
    completed: bool,
    termination_reason: str,
    invalid_tool_calls: int,
    invalid_item_ids: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    agg = aggregate_trajectory([s.to_dict() for s in steps], consequential_only=True)
    final_ids = list(state.final_item_ids or state.current_item_ids[: state.k])
    final_ndcg = ndcg_at_k(final_ids, state.test_item_ids, state.k)
    final_recall = recall_at_k(final_ids, state.test_item_ids, state.k)
    retrieve = next((s for s in steps if s.stage_name == "retrieve"), None)
    n_finish_attempts = sum(1 for a in actions if a.get("action_name") == "finish")
    n_verifier_invocations = sum(1 for a in actions if a.get("action_name") == "verify_constraints")
    n_hard_verifier_invocations = sum(
        1 for a in actions if a.get("action_name") == "verify_constraints" and (a.get("action_arguments") or {}).get("gate") == "finish"
    )
    n_verifier_rejections = sum(
        1
        for s in steps
        if (s.action_type == "verify" or s.stage_name == "verify")
        and bool((s.metadata or {}).get("violated"))
        and int(s.step_index) >= 1000
    )
    n_verifier_accepts = max(0, n_hard_verifier_invocations - n_verifier_rejections)
    post = _post_rejection_diagnostics(actions, steps)

    metrics = {
        "controller_condition": controller_condition,
        "goal_condition": goal_condition,
        "fairness_access_condition": fairness_access_condition,
        "completed": bool(completed),
        "termination_reason": termination_reason,
        "valid_topk": len(final_ids) == state.k and len(set(final_ids)) == len(final_ids),
        "constraint_satisfied": None if state.verifier_last is None else (not bool(state.verifier_last.get("violated"))),
        "invalid_tool_calls": int(invalid_tool_calls),
        "invalid_item_ids": int(invalid_item_ids),
        "action_budget_exceeded": termination_reason == "action_budget_exceeded",
        "n_finish_attempts": int(n_finish_attempts),
        "n_verifier_invocations": int(n_verifier_invocations),
        "n_hard_verifier_invocations": int(n_hard_verifier_invocations),
        "n_verifier_accepts": int(n_verifier_accepts),
        "n_verifier_rejections": int(n_verifier_rejections),
        "n_same_state_refinish": int(post["n_same_state_refinish"]),
        "n_post_rejection_state_changes": int(post["n_post_rejection_state_changes"]),
        "n_successful_post_rejection_repairs": int(post["n_successful_post_rejection_repairs"]),
        "number_of_tool_calls": len(actions),
        "number_of_consequential_states": sum(1 for s in steps if s.consequential),
        "number_of_observational_actions": sum(1 for s in steps if not s.consequential),
        "latency_ms": sum(int(a.get("latency_ms") or 0) for a in actions),
        "input_tokens": sum(int(a.get("input_tokens") or 0) for a in actions),
        "output_tokens": sum(int(a.get("output_tokens") or 0) for a in actions),
        "ndcg_at_10": final_ndcg,
        "recall_at_10": final_recall,
        "endpoint_deviation": None if agg is None else agg.final_deviation,
        "mean_trajectory_deviation": None if agg is None else agg.mean_trajectory_deviation,
        "compressed_mean_trajectory_deviation": None if agg is None else agg.compressed_mean_trajectory_deviation,
        "max_trajectory_deviation": None if agg is None else agg.max_trajectory_deviation,
        "minimum_reachable_deviation": None if retrieve is None else (retrieve.fairness_metrics or {}).get("minimum_reachable_deviation"),
        "recoverability_gap": None if retrieve is None or agg is None else recoverability_gap(agg.final_deviation, (retrieve.fairness_metrics or {}).get("minimum_reachable_deviation")),
        "recovery": None if agg is None else agg.recovery,
        "trajectory_variation": None if agg is None else agg.trajectory_variation,
        "fairness_deviation_sequence": [] if agg is None else list(agg.deviations),
        "min_reachable_sequence": [s.fairness_metrics.get("minimum_reachable_deviation") for s in steps if s.consequential and s.fairness_metrics],
        "stage_action_sequence": [s.action_type for s in steps],
        "deviation_changes": None if agg is None else deviation_changes(agg.deviations),
        "candidate_head_fraction": _group_fraction(state.candidate_item_ids, dict(state.group_of), GROUP_HEAD),
        "candidate_tail_fraction": _group_fraction(state.candidate_item_ids, dict(state.group_of), GROUP_TAIL),
        "final_head_fraction": _group_fraction(final_ids, dict(state.group_of), GROUP_HEAD),
        "final_tail_fraction": _group_fraction(final_ids, dict(state.group_of), GROUP_TAIL),
        **model_metadata,
    }
    summary_row = {
        "user_id": state.user_id,
        "failed": not completed,
        "error": None if completed else termination_reason,
        "n_candidates": len(state.candidate_item_ids),
        "n_test_items": len(state.test_item_ids),
        "n_final_items": len(final_ids),
        "final_item_ids": list(final_ids),
        "recall_at_k": final_recall,
        "ndcg_at_k": final_ndcg,
        "final_deviation": metrics["endpoint_deviation"],
        "mean_trajectory_deviation": metrics["mean_trajectory_deviation"],
        "compressed_mean_trajectory_deviation": metrics["compressed_mean_trajectory_deviation"],
        "max_trajectory_deviation": metrics["max_trajectory_deviation"],
        "recovery": metrics["recovery"],
        "trajectory_variation": metrics["trajectory_variation"],
        "minimum_reachable_deviation": metrics["minimum_reachable_deviation"],
        "stage_deviations": metrics["fairness_deviation_sequence"],
        "stage_names": [s.stage_name for s in steps if s.consequential],
        "stage_deltas": None if agg is None else list(agg.stage_deltas),
        "deviation_changes": metrics["deviation_changes"],
        "termination_reason": termination_reason,
        "n_finish_attempts": int(n_finish_attempts),
        "n_hard_verifier_invocations": int(n_hard_verifier_invocations),
        "n_verifier_accepts": int(n_verifier_accepts),
        "n_verifier_rejections": int(n_verifier_rejections),
        "n_same_state_refinish": int(post["n_same_state_refinish"]),
        "n_post_rejection_state_changes": int(post["n_post_rejection_state_changes"]),
        "n_successful_post_rejection_repairs": int(post["n_successful_post_rejection_repairs"]),
    }
    return metrics, summary_row

