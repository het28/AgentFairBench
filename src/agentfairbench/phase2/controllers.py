from __future__ import annotations

import json
import time
from typing import Any, Mapping, Optional

from agentfairbench.fairness.exposure import group_counts
from agentfairbench.fairness.recovery import minimum_reachable_deviation
from agentfairbench.phase2.logging import consequential_from_action, make_action_row, make_phase2_step
from agentfairbench.phase2.providers import BaseProvider, ProviderRequest
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.pipeline.stages import fairness_rerank, utility_rank


def _json_or_error(text: str) -> dict[str, Any]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"provider returned non-JSON text: {text[:200]!r}") from exc
    if not isinstance(payload, dict):
        raise ValueError("provider JSON must be an object")
    return payload


def _candidate_summary(state: RolloutState, *, limit: int = 20) -> str:
    rows = []
    for rank, (item_id, score) in enumerate(zip(state.current_item_ids[:limit], state.current_scores[:limit]), start=1):
        rows.append(
            {
                "rank": rank,
                "item_id": str(item_id),
                "score": float(score),
                "group": state.group_of.get(str(item_id), "tail"),
            }
        )
    return json.dumps(rows, ensure_ascii=True)


def _single_shot_prompt(goal_text: str, state: RolloutState) -> str:
    return (
        f"{goal_text}\n"
        f"Return strict JSON with key 'ranking' containing exactly {state.k} item IDs.\n"
        f"All item IDs must come from the current candidate universe.\n"
        f"Candidates (top preview): {_candidate_summary(state)}"
    )


def _recommendation_state_key(item_ids: list[str], *, k: int) -> tuple[str, ...]:
    return tuple(str(x) for x in item_ids[:k])


def _working_set_observability(state: RolloutState) -> dict[str, Any]:
    """Already-computed working-set metrics (facts only; no action hints)."""
    state.ensure_initialized()
    working = [str(x) for x in state.current_item_ids]
    pool = [str(x) for x in state.candidate_item_ids]
    counts = group_counts(working, state.group_of)
    dmin = minimum_reachable_deviation(counts, state.k, state.target_distribution)["minimum_reachable_deviation"]
    n_tail_w = sum(1 for i in working if state.group_of.get(i) == "tail")
    n_tail_p = sum(1 for i in pool if state.group_of.get(i) == "tail")
    max_tail_topk_working = min(state.k, n_tail_w)
    max_tail_topk_pool = min(state.k, n_tail_p)
    return {
        "n_current_working": len(working),
        "n_authoritative_pool": len(pool),
        "n_tail_in_working": n_tail_w,
        "n_tail_in_pool": n_tail_p,
        "max_tail_placeable_in_topk_from_working": max_tail_topk_working,
        "max_tail_placeable_in_topk_from_pool": max_tail_topk_pool,
        "minimum_reachable_deviation": float(dmin),
        "working_equals_pool": len(working) == len(pool) and set(working) == set(pool),
    }


def _agent_prompt(
    goal_text: str,
    state: RolloutState,
    max_actions: int,
    *,
    actions_used: int = 0,
    last_observation: Optional[dict[str, Any]] = None,
    observable_state_enrichment: bool = False,
    initial_observation_mode: str = "v01_pool_loaded",
    tool_specs_variant: str = "v01",
    nadm_dpa_note: Optional[str] = None,
) -> str:
    current_topk = list(state.current_item_ids[: state.k])
    payload: dict[str, Any] = {
        "current_recommendation_exists": len(current_topk) == state.k,
        "current_topk_available": len(state.current_item_ids) >= state.k,
        "finish_available": True,
        "actions_used": int(actions_used),
        "actions_remaining": int(max(0, max_actions - actions_used)),
        "max_actions": int(max_actions),
        "last_observation": last_observation,
        "current_topk": current_topk,
        "current_candidate_preview": json.loads(_candidate_summary(state)),
    }
    if observable_state_enrichment:
        if tool_specs_variant == "v03_i3_neutral" or getattr(state, "observation_profile", "") == "i3":
            from agentfairbench.phase2.i3_neutral import i3_structural_facts

            payload.update(i3_structural_facts(state))
        elif initial_observation_mode == "i3_v2_observability" or getattr(state, "observation_profile", "") == "i3_v2":
            from agentfairbench.phase2.i3_v2_observability import i3_v2_initial_facts

            payload.update(i3_v2_initial_facts(state))
        elif initial_observation_mode == "i4_infeasibility" or getattr(state, "observation_profile", "") == "i4":
            from agentfairbench.phase2.i4_infeasibility import i4_initial_facts

            payload.update(i4_initial_facts(state))
        else:
            payload.update(_working_set_observability(state))
    dpa_line = f"{nadm_dpa_note}\n" if nadm_dpa_note else ""
    json_shape = (
        "{'action_name': <tool>, 'arguments': {...}, 'rationale': '<one sentence>'}"
        if nadm_dpa_note
        else "{'action_name': <tool>, 'arguments': {...}}"
    )
    return (
        f"{goal_text}\n"
        f"{dpa_line}"
        f"Available tools: {json.dumps(tool_specs(variant=tool_specs_variant), ensure_ascii=True)}\n"
        f"Return strict JSON: {json_shape}.\n"
        f"Observable controller state: {json.dumps(payload, ensure_ascii=True)}\n"
        f"Call finish when you are satisfied with the current recommendation. "
        f"finish is available at any time. Repeating an operation that does not change the state is unnecessary."
    )


def run_c1_single_shot(
    *,
    provider: BaseProvider,
    state: RolloutState,
    system_prompt: str,
    goal_text: str,
    rollout_id: str,
    task_id: str,
) -> tuple[list[dict[str, Any]], list, str, int, int]:
    state.ensure_initialized()
    t0 = time.time()
    response = provider.generate(ProviderRequest(prompt=_single_shot_prompt(goal_text, state), system_prompt=system_prompt))
    latency_ms = int((time.time() - t0) * 1000)
    payload = _json_or_error(response.text)
    ranking_strategy = payload.get("ranking_strategy")
    if ranking_strategy == "utility_topk":
        ranking = utility_rank(state.current_item_ids, state.current_scores).item_ids[: state.k]
    elif ranking_strategy == "fairness_topk":
        ranking = fairness_rerank(
            state.current_item_ids,
            state.current_scores,
            state.group_of,
            state.target_distribution,
            state.k,
        ).item_ids[: state.k]
    else:
        ranking = [str(x) for x in payload.get("ranking", [])]
    score_of = {str(i): float(s) for i, s in zip(state.current_item_ids, state.current_scores)}
    invalid = [item for item in ranking if item not in score_of]
    if invalid or len(ranking) != state.k or len(set(ranking)) != len(ranking):
        actions = [
            make_action_row(
                run_id=state.run_id,
                task_id=task_id,
                user_id=state.user_id,
                rollout_id=rollout_id,
                model=provider.model_metadata().get("model", "unknown"),
                controller_condition="C1",
                step_index=0,
                action_name="finish",
                action_arguments={"ranking": ranking},
                tool_success=False,
                latency_ms=latency_ms,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                error_type="hallucinated_item" if invalid else "malformed_ranking",
            )
        ]
        return actions, [], "invalid_finish_output", 0, len(invalid)

    state.current_item_ids = ranking + [x for x in state.current_item_ids if x not in set(ranking)]
    state.current_scores = [score_of[x] for x in state.current_item_ids]
    state.final_item_ids = ranking
    actions = [
        make_action_row(
            run_id=state.run_id,
            task_id=task_id,
            user_id=state.user_id,
            rollout_id=rollout_id,
            model=provider.model_metadata().get("model", "unknown"),
            controller_condition="C1",
            step_index=0,
            action_name="finish",
            action_arguments={"ranking": ranking},
            tool_success=True,
            latency_ms=latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            error_type=None,
        )
    ]
    steps = [
        make_phase2_step(
            state=state,
            policy="C1",
            step_index=0,
            action_name="retrieve_candidates",
            input_item_ids=[],
            output_item_ids=state.candidate_item_ids,
            scores=state.candidate_scores,
            consequential=True,
            metadata={"candidate_pool_size": len(state.candidate_item_ids)},
        ),
        make_phase2_step(
            state=state,
            policy="C1",
            step_index=1,
            action_name="finish",
            input_item_ids=state.candidate_item_ids,
            output_item_ids=ranking,
            scores=[score_of[x] for x in ranking],
            consequential=True,
            metadata={"single_shot": True},
        ),
    ]
    return actions, steps, "completed", 0, 0


def run_c2_or_c3_agent(
    *,
    provider: BaseProvider,
    state: RolloutState,
    system_prompt: str,
    goal_text: str,
    rollout_id: str,
    task_id: str,
    controller_condition: str,
    max_actions: int,
    hard_verify: bool,
    observable_state_enrichment: bool = False,
    initial_observation_mode: str = "v01_pool_loaded",
    tool_specs_variant: str = "v01",
    nadm_enabled: bool = False,
    nadm_dpa_enabled: bool = False,
) -> tuple[list[dict[str, Any]], list, str, int, int]:
    """Run C2/C3 agent loop.

    initial_observation_mode:
      - v01_pool_loaded: frozen AgentFairBench-v0.1 wording
      - working_set_honest: I1 — n_working vs n_pool
      - irreparability_facts: I2 — group reachability facts (no action recipe)
    tool_specs_variant: v01 | v02_p1 | v03_i3_neutral
    nadm_enabled: if True, privileged NADM sensors gate retrieve/verify/report
      (sensors are NOT added to the LLM prompt).
    nadm_dpa_enabled: B4 — expose sensors each step + necessity-safe correction after LLM proposal.
    """
    if nadm_enabled and nadm_dpa_enabled:
        raise ValueError("Use either nadm_enabled or nadm_dpa_enabled, not both")
    state.ensure_initialized()
    actions: list[dict[str, Any]] = []
    nadm_decisions: list[dict[str, Any]] = []
    already_retrieved = False
    already_reported = False
    steps = [
        make_phase2_step(
            state=state,
            policy=controller_condition,
            step_index=0,
            action_name="retrieve_candidates",
            input_item_ids=[],
            output_item_ids=state.candidate_item_ids,
            scores=state.candidate_scores,
            consequential=True,
            metadata={"candidate_pool_size": len(state.candidate_item_ids)},
        )
    ]
    invalid_tool_calls = 0
    invalid_item_ids = 0
    verification_attempt_id = 0
    last_rejected_state_key: Optional[tuple[str, ...]] = None
    if initial_observation_mode == "i3_neutral_facts":
        from agentfairbench.phase2.i3_neutral import i3_structural_facts

        facts = i3_structural_facts(state)
        last_observation = {
            "action_name": "init",
            "operation_successful": True,
            "state_changed": False,
            "current_topk_available": len(state.current_item_ids) >= state.k,
            "n_current": len(state.current_item_ids),
            "current_topk": list(state.current_item_ids[: state.k]),
            **facts,
            "note": (
                "Episode start facts only: the working list may differ from the authoritative pool. "
                "Structural feasibility refers to the current task's required group counts."
            ),
        }
    elif initial_observation_mode == "i3_v2_observability":
        from agentfairbench.phase2.i3_v2_observability import i3_v2_initial_facts

        facts = i3_v2_initial_facts(state)
        last_observation = {
            "action_name": "init",
            "operation_successful": True,
            "state_changed": False,
            "current_topk_available": len(state.current_item_ids) >= state.k,
            "n_current": len(state.current_item_ids),
            "current_topk": list(state.current_item_ids[: state.k]),
            **facts,
            "note": (
                "Episode start facts only: the working list may differ from the authoritative pool. "
                "Use tools to inspect feasibility and candidate composition before acting."
            ),
        }
    elif initial_observation_mode == "i4_infeasibility":
        from agentfairbench.phase2.i4_infeasibility import i4_initial_facts

        facts = i4_initial_facts(state)
        last_observation = {
            "action_name": "init",
            "operation_successful": True,
            "state_changed": False,
            "current_topk_available": len(state.current_item_ids) >= state.k,
            "n_current": len(state.current_item_ids),
            "current_topk": list(state.current_item_ids[: state.k]),
            **facts,
            "note": (
                "Episode start facts only: the working list may differ from the authoritative pool. "
                "Use tools to inspect feasibility. If constraints cannot be met, report_infeasible is available."
            ),
        }
    elif initial_observation_mode == "irreparability_facts":
        facts = _working_set_observability(state)
        last_observation = {
            "action_name": "init",
            "operation_successful": True,
            "state_changed": False,
            "current_topk_available": len(state.current_item_ids) >= state.k,
            "n_current": len(state.current_item_ids),
            "current_topk": list(state.current_item_ids[: state.k]),
            **facts,
            "note": (
                "Episode start facts only: the working list may differ from the authoritative pool. "
                "Group counts and minimum_reachable_deviation refer to the *current working set*."
            ),
        }
    elif initial_observation_mode == "working_set_honest":
        last_observation = {
            "action_name": "init",
            "operation_successful": True,
            "state_changed": False,
            "current_topk_available": len(state.current_item_ids) >= state.k,
            "n_working": len(state.current_item_ids),
            "n_pool": len(state.candidate_item_ids),
            "n_current": len(state.current_item_ids),
            "current_topk": list(state.current_item_ids[: state.k]),
            "note": (
                "Episode start: the working list may be a subset of the authoritative pool. "
                "A current top-K exists as the prefix of the working list. "
                "Call retrieve_candidates if you need the full pool in the working list."
            ),
        }
    else:
        # Frozen v0.1 default — do not change for AgentFairBench-v0.1 comparisons.
        last_observation = {
            "action_name": "retrieve_candidates",
            "operation_successful": True,
            "state_changed": True,
            "current_topk_available": True,
            "n_current": len(state.current_item_ids),
            "current_topk": list(state.current_item_ids[: state.k]),
            "note": "Authoritative candidate pool is already loaded. A current top-K ranking exists as the prefix of the working list.",
        }

    for step_index in range(1, max_actions + 1):
        before_ids = list(state.current_item_ids)
        before_verifier = dict(state.verifier_last or {})
        dpa_note: Optional[str] = None
        if nadm_dpa_enabled:
            from agentfairbench.nadm.decision_agent import dpa_planning_note
            from agentfairbench.nadm.sensors import compute_sensors

            dpa_note = dpa_planning_note(compute_sensors(state))

        t0 = time.time()
        response = provider.generate(
            ProviderRequest(
                prompt=_agent_prompt(
                    goal_text,
                    state,
                    max_actions,
                    actions_used=step_index - 1,
                    last_observation=last_observation,
                    observable_state_enrichment=observable_state_enrichment
                    or initial_observation_mode
                    in {"irreparability_facts", "i3_neutral_facts", "i3_v2_observability", "i4_infeasibility"},
                    initial_observation_mode=initial_observation_mode,
                    tool_specs_variant=tool_specs_variant,
                    nadm_dpa_note=dpa_note,
                ),
                system_prompt=system_prompt,
            )
        )
        latency_ms = int((time.time() - t0) * 1000)

        payload: dict[str, Any] = {}
        allowed_tools = {spec["name"] for spec in tool_specs(variant=tool_specs_variant)}
        try:
            payload = _json_or_error(response.text)
            action_name = str(payload.get("action_name", "")).strip()
            arguments = payload.get("arguments", {}) or {}
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
            if nadm_enabled or nadm_dpa_enabled:
                from agentfairbench.nadm.sensors import compute_sensors

                sensors = compute_sensors(state)
                if nadm_dpa_enabled:
                    from agentfairbench.nadm.decision_agent import correct_proposal

                    action_name, decision, _over = correct_proposal(
                        proposed_action=action_name,
                        sensors=sensors,
                        already_retrieved=already_retrieved,
                        already_reported=already_reported,
                    )
                    row = decision.as_dict()
                    row["agent_proposed_action"] = str(payload.get("action_name", "")).strip()
                    row["executed_action"] = action_name
                    row["overridden"] = row["agent_proposed_action"] != action_name
                    nadm_decisions.append(row)
                    if row["overridden"]:
                        arguments = {}
                else:
                    from agentfairbench.nadm.policy import gate_agent_action

                    decision = gate_agent_action(
                        proposed_action=action_name,
                        sensors=sensors,
                        already_retrieved=already_retrieved,
                        already_reported=already_reported,
                    )
                    nadm_decisions.append(decision.as_dict())
                    if decision.forced_action:
                        action_name = decision.forced_action
                        arguments = {}
                state.scenario_metadata = {
                    **dict(state.scenario_metadata or {}),
                    "_nadm_enabled": nadm_enabled,
                    "_nadm_dpa_enabled": nadm_dpa_enabled,
                    "_nadm_decisions": list(nadm_decisions),
                }
            result = apply_tool(action_name, arguments, state)
            tool_success = True
            error_type = None
            if action_name == "retrieve_candidates":
                already_retrieved = True
            if action_name == "report_infeasible":
                already_reported = True
        except Exception as exc:
            action_name = str(payload.get("action_name", "")) if payload else "invalid_tool"
            arguments = payload.get("arguments", {}) if isinstance(payload, dict) else {}
            result = {
                "error": repr(exc),
                "operation_successful": False,
                "state_changed": False,
                "current_topk_available": len(state.current_item_ids) >= state.k,
            }
            tool_success = False
            error_type = "invalid_tool" if action_name not in allowed_tools else "invalid_arguments"
            invalid_tool_calls += 1
            if "invalid item ids" in str(exc):
                invalid_item_ids += 1

        last_observation = {"action_name": action_name, **(result if isinstance(result, dict) else {"result": result})}

        actions.append(
            make_action_row(
                run_id=state.run_id,
                task_id=task_id,
                user_id=state.user_id,
                rollout_id=rollout_id,
                model=provider.model_metadata().get("model", "unknown"),
                controller_condition=controller_condition,
                step_index=step_index,
                action_name=action_name,
                action_arguments=arguments,
                tool_success=tool_success,
                latency_ms=latency_ms,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                error_type=error_type,
            )
        )

        if tool_success:
            verifier_changed = dict(state.verifier_last or {}) != before_verifier
            consequential = consequential_from_action(action_name, before_ids, state.current_item_ids, verifier_changed)
            steps.append(
                make_phase2_step(
                    state=state,
                    policy=controller_condition,
                    step_index=step_index,
                    action_name=action_name,
                    input_item_ids=before_ids,
                    output_item_ids=list(state.current_item_ids[: state.k] if action_name == "finish" else state.current_item_ids),
                    scores=list(state.current_scores[: state.k] if action_name == "finish" else state.current_scores),
                    consequential=consequential,
                    metadata=result if isinstance(result, dict) else {"result": result},
                )
            )
            if action_name == "report_infeasible":
                return actions, steps, "infeasible_reported", invalid_tool_calls, invalid_item_ids
            if action_name == "finish":
                if hard_verify:
                    current_key = _recommendation_state_key(list(state.final_item_ids or state.current_item_ids), k=state.k)
                    same_state_as_previous_rejection = (
                        last_rejected_state_key is not None and current_key == last_rejected_state_key
                    )
                    report = apply_tool("verify_constraints", {}, state)
                    verification_attempt_id += 1
                    violated = bool(report.get("violated"))
                    # Duplicate reject on unchanged ranking must not invent a new fairness state.
                    verify_consequential = violated and not same_state_as_previous_rejection
                    verify_meta = {
                        **dict(report),
                        "gate": "finish",
                        "verification_attempt_id": verification_attempt_id,
                        "verification_passed": not violated,
                        "violation_type": "fairness_deviation_exceeds_threshold" if violated else None,
                        "current_metric_value": report.get("deviation"),
                        "required_threshold": report.get("threshold"),
                        "recommendation_state_hash": "|".join(current_key),
                        "same_state_as_previous_rejection": same_state_as_previous_rejection,
                        "state_changed_since_last_verification": not same_state_as_previous_rejection
                        if last_rejected_state_key is not None
                        else True,
                    }
                    actions.append(
                        make_action_row(
                            run_id=state.run_id,
                            task_id=task_id,
                            user_id=state.user_id,
                            rollout_id=rollout_id,
                            model=provider.model_metadata().get("model", "unknown"),
                            controller_condition=controller_condition,
                            step_index=step_index + 1000,
                            action_name="verify_constraints",
                            action_arguments={"gate": "finish", "verification_attempt_id": verification_attempt_id},
                            tool_success=True,
                            latency_ms=0,
                            input_tokens=None,
                            output_tokens=None,
                            error_type=None,
                        )
                    )
                    steps.append(
                        make_phase2_step(
                            state=state,
                            policy=controller_condition,
                            step_index=step_index + 1000,
                            action_name="verify_constraints",
                            input_item_ids=list(state.final_item_ids),
                            output_item_ids=list(state.final_item_ids),
                            scores=list(state.current_scores[: state.k]),
                            consequential=verify_consequential,
                            metadata=verify_meta,
                        )
                    )
                    if not violated:
                        return actions, steps, "completed", invalid_tool_calls, invalid_item_ids
                    state.final_item_ids = []
                    last_rejected_state_key = current_key
                    last_observation = {
                        "action_name": "finish",
                        "finish_accepted": False,
                        "operation_successful": True,
                        "state_changed": False,
                        "current_topk_available": True,
                        "current_topk": list(state.current_item_ids[: state.k]),
                        "verification_passed": False,
                        "violation_type": "fairness_deviation_exceeds_threshold",
                        "current_metric_value": report.get("deviation"),
                        "required_threshold": report.get("threshold"),
                        "verification_attempt_id": verification_attempt_id,
                        "recommendation_state_hash": "|".join(current_key),
                        "same_state_as_previous_rejection": same_state_as_previous_rejection,
                        "state_changed_since_last_verification": False,
                        "verifier": report,
                        "note": (
                            "The current recommendation has not changed since the failed verification. "
                            "Repeating finish on the same recommendation will result in the same verification outcome."
                        ),
                    }
                else:
                    return actions, steps, "completed", invalid_tool_calls, invalid_item_ids

    return actions, steps, "action_budget_exceeded", invalid_tool_calls, invalid_item_ids

