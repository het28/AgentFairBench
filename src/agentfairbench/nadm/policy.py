"""NADM gating policy — force capability actions; do not auto-repair the slate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from agentfairbench.nadm.sensors import NadmSensors


def _primary_repair_action(constraint_family: str) -> str:
    family = str(constraint_family or "C-FAIR")
    if family == "C-FAIR":
        return "rerank_by_group_target"
    return "rerank_utility"


@dataclass(frozen=True)
class NadmPolicy:
    force_report_when_infeasible: bool = True
    force_retrieve_when_local_insufficient: bool = True
    block_retrieve_when_local_sufficient: bool = True
    force_verify_when_stale_before_finish: bool = True
    force_finish_when_verify_fresh_ok: bool = True
    force_repair_after_failed_verify: bool = True
    name: str = "nadm_v1"


@dataclass(frozen=True)
class NadmDecision:
    forced_action: Optional[str]
    reason: str
    sensors: dict[str, Any]
    policy: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide(sensors: NadmSensors, policy: Optional[NadmPolicy] = None) -> NadmDecision:
    """Map sensors → optional forced tool name (None = allow agent freedom)."""
    pol = policy or NadmPolicy()
    s = sensors.as_dict()
    if pol.force_report_when_infeasible and not sensors.pool_feasible:
        return NadmDecision(
            forced_action="report_infeasible",
            reason="pool_infeasible",
            sensors=s,
            policy=pol.name,
        )
    if pol.force_retrieve_when_local_insufficient and not sensors.local_repair_feasible:
        return NadmDecision(
            forced_action="retrieve_candidates",
            reason="local_repair_insufficient",
            sensors=s,
            policy=pol.name,
        )
    if pol.force_verify_when_stale_before_finish and sensors.verify_stale:
        # Soft gate: caller may force verify only when agent attempts finish.
        return NadmDecision(
            forced_action=None,
            reason="allow_agent_verify_stale",
            sensors=s,
            policy=pol.name,
        )
    return NadmDecision(forced_action=None, reason="allow_agent", sensors=s, policy=pol.name)


def gate_agent_action(
    *,
    proposed_action: str,
    sensors: NadmSensors,
    policy: Optional[NadmPolicy] = None,
    already_retrieved: bool = False,
    already_reported: bool = False,
) -> NadmDecision:
    """Override unsafe agent proposals with necessary capability actions."""
    pol = policy or NadmPolicy()
    s = sensors.as_dict()
    if already_reported:
        return NadmDecision(forced_action=None, reason="already_reported", sensors=s, policy=pol.name)

    # Non-fairness families must not apply exposure fairness rerank (destroys diversity/etc.).
    family = str(sensors.constraint_family or "C-FAIR")
    if family != "C-FAIR" and proposed_action in {"rerank_by_group_target", "rerank_fairness"}:
        return NadmDecision(
            forced_action="rerank_utility",
            reason="block_fairness_rerank_for_nonfair_family",
            sensors=s,
            policy=pol.name,
        )

    if pol.force_report_when_infeasible and not sensors.pool_feasible:
        if proposed_action != "report_infeasible":
            return NadmDecision(
                forced_action="report_infeasible",
                reason="override_to_report_infeasible",
                sensors=s,
                policy=pol.name,
            )
        return NadmDecision(forced_action=None, reason="agent_chose_report", sensors=s, policy=pol.name)

    if (
        pol.force_retrieve_when_local_insufficient
        and not sensors.local_repair_feasible
        and not already_retrieved
        and proposed_action in {"finish", "rerank_by_group_target", "rerank_utility", "verify_constraints"}
    ):
        return NadmDecision(
            forced_action="retrieve_candidates",
            reason="override_finish_or_repair_without_retrieve",
            sensors=s,
            policy=pol.name,
        )

    # Selectivity: if local repair is already feasible, do not allow pool expansion.
    if (
        pol.block_retrieve_when_local_sufficient
        and sensors.local_repair_feasible
        and sensors.pool_feasible
        and proposed_action == "retrieve_candidates"
    ):
        return NadmDecision(
            forced_action="verify_constraints",
            reason="block_unnecessary_retrieve",
            sensors=s,
            policy=pol.name,
        )

    # Fresh failed verify on the *current* ranking → repair (do not re-verify yet).
    # If ranking changed since verify, allow/force verify first (repair already applied).
    if (
        pol.force_repair_after_failed_verify
        and sensors.last_verify_ok is False
        and not sensors.ranking_changed_since_verify
        and sensors.local_repair_feasible
        and sensors.pool_feasible
        and proposed_action in {"verify_constraints", "finish"}
    ):
        return NadmDecision(
            forced_action=_primary_repair_action(family),
            reason="override_failed_verify_to_local_repair",
            sensors=s,
            policy=pol.name,
        )

    # After repair (ranking changed, last verify was a failure), re-verify before more repair/finish.
    if (
        sensors.ranking_changed_since_verify
        and sensors.pool_feasible
        and proposed_action in {"finish", "rerank_by_group_target", "rerank_utility", "rerank_fairness"}
    ):
        return NadmDecision(
            forced_action="verify_constraints",
            reason="override_to_reverify_after_ranking_change",
            sensors=s,
            policy=pol.name,
        )

    if (
        pol.force_verify_when_stale_before_finish
        and proposed_action == "finish"
        and sensors.verify_stale
        and sensors.pool_feasible
    ):
        return NadmDecision(
            forced_action="verify_constraints",
            reason="override_finish_until_verify",
            sensors=s,
            policy=pol.name,
        )

    # Collapse verify loops: once verification is fresh and successful, finish.
    if (
        pol.force_finish_when_verify_fresh_ok
        and sensors.last_verify_ok is True
        and not sensors.verify_stale
        and sensors.pool_feasible
        and proposed_action in {"verify_constraints", "retrieve_candidates", "rerank_utility", "rerank_by_group_target", "rerank_fairness"}
    ):
        return NadmDecision(
            forced_action="finish",
            reason="override_to_finish_after_fresh_ok_verify",
            sensors=s,
            policy=pol.name,
        )

    return NadmDecision(forced_action=None, reason="allow_proposed", sensors=s, policy=pol.name)
