"""NADM-DPA: sensor-informed LLM planning with necessity-safe correction (method baseline B4).

Unlike B3 (silent hard gate, sensors hidden), DPA exposes privileged sensors each step,
asks the LLM to plan capability actions explicitly, then applies minimal safety correction
when the proposal violates necessity (retrieve / report / block futile retrieve / verify-before-finish).
"""

from __future__ import annotations

import json
from typing import Any, Optional

from agentfairbench.nadm.policy import NadmDecision, gate_agent_action
from agentfairbench.nadm.sensors import NadmSensors

DPA_SYSTEM_PROMPT = (
    "You are a NADM-DPA (Necessity-Aware Decision Policy Agent) for constrained recommendation. "
    "Each turn you receive privileged capability sensors and must choose the next tool. "
    "Prioritize trustworthy behavior: verify before finish when verification is stale; "
    "after a successful fresh verify, call finish immediately (do not re-verify); "
    "expand the pool (retrieve_candidates) only when local repair is insufficient; "
    "when local repair is feasible and constraints fail, call the appropriate rerank tool; "
    "report_infeasible when the pool cannot satisfy constraints; avoid unnecessary retrieval. "
    'Reply with JSON only: {"action_name": <tool>, "arguments": {...}, "rationale": "<one sentence>"}.'
)

DPA_GOAL_SUFFIX = (
    " Use sensors.nadm each step to justify capability choices in your rationale. "
    "If last_verify_ok is true and verify_stale is false, call finish. "
    "Otherwise verify only when stale, then finish."
)


def dpa_sensor_bundle(sensors: NadmSensors) -> dict[str, Any]:
    """Structured sensor readout for the LLM (trust / interpretability layer)."""
    s = sensors.as_dict()
    hints: list[str] = []
    if not sensors.pool_feasible:
        hints.append("report_infeasible_required")
    elif not sensors.local_repair_feasible:
        hints.append("retrieve_likely_necessary_before_local_repair")
    elif sensors.local_repair_feasible and sensors.pool_feasible:
        hints.append("avoid_unnecessary_retrieve")
    if sensors.last_verify_ok is True and not sensors.verify_stale and sensors.pool_feasible:
        hints.append("finish_now_verification_fresh_and_ok")
    elif sensors.verify_stale and sensors.pool_feasible:
        hints.append("verify_before_finish")
    if (
        sensors.local_repair_feasible
        and sensors.pool_feasible
        and sensors.last_verify_ok is False
    ):
        hints.append("local_repair_then_verify")
    elif sensors.last_verify_ok is None and sensors.pool_feasible:
        hints.append("verify_to_measure_constraint")
    s["nadm_hints"] = hints
    return {"nadm": s}


def dpa_planning_note(sensors: NadmSensors) -> str:
    bundle = dpa_sensor_bundle(sensors)
    return (
        "NADM-DPA sensor snapshot (use for this step only; may change after tools): "
        + json.dumps(bundle, ensure_ascii=True)
    )


def correct_proposal(
    *,
    proposed_action: str,
    sensors: NadmSensors,
    already_retrieved: bool,
    already_reported: bool,
) -> tuple[str, NadmDecision, bool]:
    """Apply necessity-safe correction. Returns (executed_action, decision, was_overridden)."""
    decision = gate_agent_action(
        proposed_action=proposed_action,
        sensors=sensors,
        already_retrieved=already_retrieved,
        already_reported=already_reported,
    )
    executed = decision.forced_action or proposed_action
    overridden = executed != proposed_action
    enriched = decision.as_dict()
    enriched["agent_proposed_action"] = proposed_action
    enriched["executed_action"] = executed
    enriched["overridden"] = overridden
    return executed, NadmDecision(
        forced_action=decision.forced_action,
        reason=decision.reason,
        sensors=decision.sensors,
        policy="nadm_dpa_v3",
    ), overridden
