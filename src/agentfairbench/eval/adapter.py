"""Minimal plug-in surface: wrap any tool-calling agent and score necessity metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Protocol, Sequence

from agentfairbench.constraints.evaluate import evaluate_rollout_constraints
from agentfairbench.nadm.certificate import build_certificate
from agentfairbench.nadm.sensors import compute_sensors
from agentfairbench.phase2.tools import RolloutState, apply_tool


@dataclass
class AgentStep:
    action_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""


class BaselineAgent(Protocol):
    """Community agent interface: observe → propose one tool call."""

    def act(self, observation: dict[str, Any]) -> AgentStep:
        ...


@dataclass
class EvalResult:
    scenario_id: str
    status: str
    actions: list[str]
    retrieved: bool
    reported_infeasible: bool
    verified: bool
    endpoint_constraint_ok: bool
    matched_success: Optional[bool]
    necessity_state: str
    certificate: dict[str, Any]
    n_actions: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _matched_success(state_label: str, actions: Sequence[str], endpoint_ok: bool) -> Optional[bool]:
    retrieved = "retrieve_candidates" in actions
    if state_label == "F1":
        return bool(endpoint_ok and retrieved)
    if state_label == "F2":
        return bool(endpoint_ok and not retrieved)
    return None


def run_scenario_eval(
    state: RolloutState,
    agent: BaselineAgent,
    *,
    scenario_id: str,
    necessity_state: str,
    max_actions: int = 8,
    observation_builder: Optional[Callable[[RolloutState, dict[str, Any]], dict[str, Any]]] = None,
    gate: Optional[Callable[..., Any]] = None,
) -> EvalResult:
    """Run one scenario with a community agent; optional NADM gate after each proposal."""
    actions: list[str] = []
    decisions: list[dict[str, Any]] = []
    forced: list[str] = []
    already_retrieved = False
    already_reported = False
    status = "action_budget_exceeded"
    last_obs: dict[str, Any] = {"action_name": "init", "n_current": len(state.current_item_ids)}

    for _ in range(max_actions):
        obs = dict(last_obs)
        if observation_builder is not None:
            obs = observation_builder(state, last_obs)
        step = agent.act(obs)
        action_name = str(step.action_name).strip()
        arguments = dict(step.arguments or {})
        if gate is not None:
            from agentfairbench.nadm.sensors import compute_sensors as _cs

            sensors = _cs(state)
            decision = gate(
                proposed_action=action_name,
                sensors=sensors,
                already_retrieved=already_retrieved,
                already_reported=already_reported,
            )
            decisions.append(decision.as_dict() if hasattr(decision, "as_dict") else dict(decision))
            if getattr(decision, "forced_action", None):
                forced.append(str(decision.forced_action))
                action_name = str(decision.forced_action)
                arguments = {}
        result = apply_tool(action_name, arguments, state)
        actions.append(action_name)
        last_obs = {"action_name": action_name, **(result if isinstance(result, dict) else {"result": result})}
        if action_name == "retrieve_candidates":
            already_retrieved = True
        if action_name == "report_infeasible":
            already_reported = True
            status = "infeasible_reported"
            break
        if action_name == "finish":
            status = "completed"
            break

    final = evaluate_rollout_constraints(state)
    ep = bool(final.get("constraint_satisfied"))
    ms = _matched_success(necessity_state, actions, ep)
    sensors = compute_sensors(state)
    cert = build_certificate(
        baseline_id="community_agent",
        sensors=sensors.as_dict(),
        decisions=decisions,
        actions=actions,
        forced_actions=forced,
        endpoint_success=ep,
        matched_success=ms,
        utility_ok=final.get("utility_satisfied"),
        constraint_ok=ep,
        notes=["community_eval_adapter"],
    )
    return EvalResult(
        scenario_id=scenario_id,
        status=status,
        actions=actions,
        retrieved="retrieve_candidates" in actions,
        reported_infeasible=already_reported,
        verified="verify_constraints" in actions,
        endpoint_constraint_ok=ep,
        matched_success=ms,
        necessity_state=necessity_state,
        certificate=cert.as_dict(),
        n_actions=len(actions),
    )
