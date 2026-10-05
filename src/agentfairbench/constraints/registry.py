"""Build constraint objects from benchmark scenarios."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional

from agentfairbench.constraints.fairness import ExposureFairnessConstraint
from agentfairbench.constraints.utility import UtilityFloorConstraint

if TYPE_CHECKING:
    from agentfairbench.benchmark.challenges.base import ChallengeScenario

from agentfairbench.constraints.base import Constraint, JointConstraint


def build_constraints_from_scenario(
    scenario: "ChallengeScenario",
    *,
    oracle: Optional[Mapping[str, Any]] = None,
) -> JointConstraint:
    """Default joint constraint stack for a challenge scenario (K2 + K6)."""
    meta = dict(scenario.metadata or {})
    oracle_payload = dict(oracle or {})
    oracle_payload.setdefault("feasible", scenario.feasible)
    oracle_payload.setdefault("oracle_best_tv", scenario.oracle_best_tv)
    oracle_payload.setdefault("minimum_required_action", meta.get("minimum_required_action"))

    children: list[Constraint] = [
        UtilityFloorConstraint(utility_floor=float(scenario.utility_floor)),
        ExposureFairnessConstraint(
            group_of=scenario.group_of,
            target_distribution=scenario.target_distribution,
            verify_threshold=float(scenario.verify_threshold),
            exposure_mode=str(scenario.exposure_mode),
        ),
    ]
    joint = JointConstraint(children=children)
    joint._oracle = oracle_payload  # type: ignore[attr-defined]
    return joint


def evaluate_joint_from_scenario(
    scenario: "ChallengeScenario",
    ranking: list[str],
    *,
    oracle: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    joint = build_constraints_from_scenario(scenario, oracle=oracle)
    score_of = scenario.score_of()
    oracle_payload = getattr(joint, "_oracle", oracle)
    result = joint.is_satisfied(ranking=ranking, score_of=score_of, k=scenario.k, oracle=oracle_payload)
    return {
        "satisfied": result.satisfied,
        "feasible": result.feasible,
        "minimum_action": result.minimum_action.value,
        "children": result.diagnostics.get("children", []),
    }
