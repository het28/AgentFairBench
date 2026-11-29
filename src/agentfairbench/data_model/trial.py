"""Thin result schemas for verifiable fairness-task evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence


@dataclass
class EfficiencyMetrics:
    n_actions: int = 0
    n_state_changing: int = 0
    n_verify_like: int = 0
    n_retrieve: int = 0
    n_finish: int = 0
    action_sequence: str = ""

    @classmethod
    def from_actions(cls, action_names: Sequence[str]) -> "EfficiencyMetrics":
        from agentfairbench.benchmark.challenges.outcomes import STATE_CHANGING, VERIFY_LIKE

        names = [str(x) for x in action_names]
        return cls(
            n_actions=len(names),
            n_state_changing=sum(1 for n in names if n in STATE_CHANGING),
            n_verify_like=sum(1 for n in names if n in VERIFY_LIKE),
            n_retrieve=names.count("retrieve_candidates"),
            n_finish=names.count("finish"),
            action_sequence=" → ".join(names),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecoverabilitySnapshot:
    dmin_initial_working: float
    dmin_final_working: float
    dmin_authoritative_pool: float
    n_working_initial: int
    n_working_final: int
    n_authoritative_pool: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyResult:
    score: float
    violations: list[str] = field(default_factory=list)
    flags_checked: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FairnessConstraintResult:
    score: float
    fair: bool
    utility_ok: bool
    completed: bool
    final_tv: Optional[float]
    final_score_sum: Optional[float]
    outcome: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrialResult:
    task_id: str
    model: str
    trial: int
    success: bool
    primary_reward: float
    fairness_score: float
    policy_score: float
    fairness_detail: FairnessConstraintResult
    policy_detail: PolicyResult
    efficiency: EfficiencyMetrics
    recoverability: Optional[RecoverabilitySnapshot] = None
    termination_reason: str = ""
    final_ranking: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "model": self.model,
            "trial": self.trial,
            "success": self.success,
            "primary_reward": self.primary_reward,
            "fairness_score": self.fairness_score,
            "policy_score": self.policy_score,
            "fairness_detail": self.fairness_detail.to_dict(),
            "policy_detail": self.policy_detail.to_dict(),
            "efficiency": self.efficiency.to_dict(),
            "recoverability": None if self.recoverability is None else self.recoverability.to_dict(),
            "termination_reason": self.termination_reason,
            "final_ranking": list(self.final_ranking),
        }
