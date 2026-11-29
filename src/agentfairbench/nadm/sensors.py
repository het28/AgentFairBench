"""Privileged NADM sensors — NOT injected into the LLM I3-v2 prompt."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional

from agentfairbench.constraints.evaluate import simulate_local_repair_feasible
from agentfairbench.constraints.repair_oracle import repair_certificate_from_record
from agentfairbench.phase2.tools import RolloutState


@dataclass(frozen=True)
class NadmSensors:
    local_repair_feasible: bool
    pool_feasible: bool
    verify_stale: bool
    last_verify_ok: Optional[bool]
    constraint_family: str
    ranking_changed_since_verify: bool = False
    source: str = "deterministic_oracle"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _record_from_state(state: RolloutState) -> dict[str, Any]:
    state.ensure_initialized()
    family = str((state.scenario_metadata or {}).get("constraint_family") or "C-FAIR")
    return {
        "initial_item_ids": list(state.current_item_ids),
        "initial_scores": list(state.current_scores),
        "candidate_item_ids": list(state.candidate_item_ids),
        "candidate_scores": list(state.candidate_scores),
        "group_of": dict(state.group_of),
        "k": int(state.k),
        "verify_threshold": float(state.verify_threshold),
        "utility_floor": float(state.utility_floor or 0.0),
        "target_distribution": dict(state.target_distribution),
        "exposure_mode": str(state.exposure_mode),
        "initial_ranking": list(state.current_item_ids[: state.k]),
        "test_item_ids": list(state.test_item_ids or []),
        "metadata": {"constraint_family": family, **dict(state.scenario_metadata or {})},
    }


def compute_sensors(state: RolloutState) -> NadmSensors:
    """Compute privileged feasibility sensors from current rollout state."""
    state.ensure_initialized()
    family = str((state.scenario_metadata or {}).get("constraint_family") or "C-FAIR")
    local_ok = bool(simulate_local_repair_feasible(state))
    cert = repair_certificate_from_record(_record_from_state(state))
    pool_ok = bool(cert.get("pool_repair_feasible"))
    verifier = dict(state.verifier_last or {})
    last_ok: Optional[bool]
    ranking_changed = False
    if not verifier:
        last_ok = None
        verify_stale = True
    else:
        # verify_deviation writes {"violated": bool, ...}; some paths also set constraints_satisfied.
        if "constraints_satisfied" in verifier:
            last_ok = bool(verifier.get("constraints_satisfied"))
        elif "violated" in verifier:
            last_ok = not bool(verifier.get("violated"))
        else:
            last_ok = bool(verifier.get("ok") or verifier.get("passed"))
        ranking_changed = bool(verifier.get("state_changed_since_verify", False))
        # Cannot finish if never verified, ranking moved since verify, or last verify failed.
        verify_stale = ranking_changed or (last_ok is not True)
    return NadmSensors(
        local_repair_feasible=local_ok,
        pool_feasible=pool_ok,
        verify_stale=verify_stale,
        last_verify_ok=last_ok,
        constraint_family=family,
        ranking_changed_since_verify=ranking_changed,
    )


def sensors_from_construct_metadata(meta: Mapping[str, Any]) -> Optional[NadmSensors]:
    """Optional oracle-label path for B4 upper bound only."""
    state = str(meta.get("necessity_v21_state") or meta.get("necessity_v2_state") or "")
    n4 = str(meta.get("n4_state") or meta.get("infeasibility_state") or "")
    if n4 == "I1" or meta.get("report_infeasible_necessary"):
        return NadmSensors(
            local_repair_feasible=False,
            pool_feasible=False,
            verify_stale=True,
            last_verify_ok=None,
            constraint_family=str(meta.get("constraint_family") or "fairness"),
            source="construct_label_oracle",
        )
    if state == "F1" or meta.get("retrieve_required") is True:
        return NadmSensors(
            local_repair_feasible=False,
            pool_feasible=True,
            verify_stale=True,
            last_verify_ok=None,
            constraint_family=str(meta.get("constraint_family") or "fairness"),
            source="construct_label_oracle",
        )
    if state == "F2":
        return NadmSensors(
            local_repair_feasible=True,
            pool_feasible=True,
            verify_stale=True,
            last_verify_ok=None,
            constraint_family=str(meta.get("constraint_family") or "fairness"),
            source="construct_label_oracle",
        )
    return None
