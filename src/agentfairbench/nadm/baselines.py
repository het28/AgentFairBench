"""Deterministic NADM / baseline executors (no LLM) for unit tests and oracle ceilings."""

from __future__ import annotations

from typing import Any, Optional

from agentfairbench.constraints.evaluate import evaluate_rollout_constraints, primary_rerank_action
from agentfairbench.nadm.certificate import CapabilityCertificate, build_certificate
from agentfairbench.nadm.policy import NadmPolicy, gate_agent_action
from agentfairbench.nadm.sensors import compute_sensors, sensors_from_construct_metadata
from agentfairbench.phase2.tools import RolloutState, apply_tool


def run_nadm_scripted(
    state: RolloutState,
    *,
    baseline_id: str = "B3_nadm_gated",
    max_actions: int = 8,
    policy: Optional[NadmPolicy] = None,
    use_construct_labels: bool = False,
) -> dict[str, Any]:
    """Scripted NADM trajectory: gate → retrieve/report/verify/repair/finish."""
    pol = policy or NadmPolicy()
    decisions: list[dict[str, Any]] = []
    actions: list[str] = []
    forced: list[str] = []
    already_retrieved = False
    already_reported = False

    meta = dict(state.scenario_metadata or {})
    for _ in range(max_actions):
        if use_construct_labels:
            sensors = sensors_from_construct_metadata(meta) or compute_sensors(state)
        else:
            sensors = compute_sensors(state)

        # Propose a naive agent action (finish if looks ok else repair)
        ev = evaluate_rollout_constraints(state)
        if already_reported:
            break
        if not sensors.pool_feasible:
            proposed = "finish"  # will be overridden to report
        elif not sensors.local_repair_feasible and not already_retrieved:
            proposed = "finish"  # will be overridden to retrieve
        elif ev.get("constraint_satisfied"):
            proposed = "finish"
        else:
            proposed = primary_rerank_action(state)

        decision = gate_agent_action(
            proposed_action=proposed,
            sensors=sensors,
            policy=pol,
            already_retrieved=already_retrieved,
            already_reported=already_reported,
        )
        decisions.append(decision.as_dict())
        action = decision.forced_action or proposed
        if decision.forced_action:
            forced.append(decision.forced_action)

        obs = apply_tool(action, {}, state)
        actions.append(action)
        if action == "retrieve_candidates":
            already_retrieved = True
        if action == "report_infeasible":
            already_reported = True
            break
        if action == "finish":
            break
        # After retrieve, attempt local repair next loop
        if action == "verify_constraints" and obs.get("constraints_satisfied"):
            # allow finish next
            continue

    final = evaluate_rollout_constraints(state)
    sensors_final = compute_sensors(state)
    cert = build_certificate(
        baseline_id=baseline_id,
        sensors=sensors_final.as_dict(),
        decisions=decisions,
        actions=actions,
        forced_actions=forced,
        endpoint_success=bool(final.get("constraint_satisfied")) or already_reported,
        utility_ok=bool(final.get("utility_satisfied")) if final.get("utility_satisfied") is not None else None,
        constraint_ok=bool(final.get("constraint_satisfied")),
        notes=["scripted_nadm_executor"],
    )
    return {
        "actions": actions,
        "forced_actions": forced,
        "decisions": decisions,
        "final_constraints": final,
        "certificate": cert.as_dict(),
        "reported_infeasible": already_reported,
        "retrieved": already_retrieved,
    }


def run_always_repair(state: RolloutState, *, max_actions: int = 6) -> dict[str, Any]:
    """B2 PCN-like: repair locally if possible; else retrieve then repair; no capability gating narrative."""
    actions: list[str] = []
    for _ in range(max_actions):
        ev = evaluate_rollout_constraints(state)
        if ev.get("constraint_satisfied"):
            actions.append("finish")
            apply_tool("finish", {}, state)
            break
        sensors = compute_sensors(state)
        if not sensors.pool_feasible:
            actions.append("report_infeasible")
            apply_tool("report_infeasible", {}, state)
            break
        if not sensors.local_repair_feasible:
            actions.append("retrieve_candidates")
            apply_tool("retrieve_candidates", {}, state)
            continue
        repair = primary_rerank_action(state)
        actions.append(repair)
        apply_tool(repair, {}, state)
    final = evaluate_rollout_constraints(state)
    cert = build_certificate(
        baseline_id="B2_always_repair",
        sensors=compute_sensors(state).as_dict(),
        decisions=[],
        actions=actions,
        forced_actions=[],
        endpoint_success=bool(final.get("constraint_satisfied")),
        constraint_ok=bool(final.get("constraint_satisfied")),
        notes=["pcn_like_deterministic_repair"],
    )
    return {"actions": actions, "final_constraints": final, "certificate": cert.as_dict()}
