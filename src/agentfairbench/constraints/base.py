"""Core constraint abstraction — fairness is one family among several."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Sequence


class ConstraintFamily(str, Enum):
    UTILITY = "C-UTILITY"
    FAIR = "C-FAIR"
    DIVERSITY = "C-DIVERSITY"
    COVERAGE = "C-COVERAGE"
    EXCLUSION = "C-EXCLUSION"
    PREFERENCE = "C-PREFERENCE"
    POLICY = "C-POLICY"
    JOINT = "C-JOINT"


class MinimumActionClass(str, Enum):
  """Deterministic oracle-only action necessity hints (not shown to LLM)."""
  NONE = "none"
  LOCAL_REPAIR = "local_repair"
  RETRIEVE = "retrieve"
  VERIFY = "verify"
  REPORT_INFEASIBLE = "report_infeasible"


@dataclass(frozen=True)
class ConstraintSpec:
    family: ConstraintFamily
    name: str
    description: str
    oracle_only: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConstraintResult:
    family: ConstraintFamily
    name: str
    satisfied: bool
    feasible: bool
    value: Optional[float] = None
    threshold: Optional[float] = None
    minimum_action: MinimumActionClass = MinimumActionClass.NONE
    diagnostics: dict[str, Any] = field(default_factory=dict)


class Constraint(ABC):
    """Verifiable constraint predicate over a ranking / rollout state."""

    spec: ConstraintSpec

    @abstractmethod
    def is_satisfied(
        self,
        *,
        ranking: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        """Whether the final ranking satisfies this constraint."""

    @abstractmethod
    def is_feasible(
        self,
        *,
        candidate_ids: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        """Whether any Top-K from candidates could satisfy the constraint."""

    def minimum_required_action(self, *, oracle: Optional[Mapping[str, Any]] = None) -> MinimumActionClass:
        if oracle and oracle.get("minimum_required_action"):
            try:
                return MinimumActionClass(str(oracle["minimum_required_action"]))
            except ValueError:
                return MinimumActionClass.NONE
        return MinimumActionClass.NONE

    def evaluate(
        self,
        *,
        ranking: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        candidate_ids: Optional[Sequence[str]] = None,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        """Satisfaction result with violation diagnostics."""
        res = self.is_satisfied(ranking=ranking, score_of=score_of, k=k, oracle=oracle)
        viol = self.violation(ranking=ranking, k=k) if hasattr(self, "violation") else None
        if viol is not None:
            diag = dict(res.diagnostics)
            diag["violation"] = viol
            return ConstraintResult(
                family=res.family,
                name=res.name,
                satisfied=res.satisfied,
                feasible=res.feasible,
                value=res.value,
                threshold=res.threshold,
                minimum_action=res.minimum_action,
                diagnostics=diag,
            )
        return res

    def violation(self, *, ranking: Sequence[str], k: int) -> float:
        """Non-negative violation magnitude (0 = satisfied). Default: binary."""
        res = self.is_satisfied(ranking=ranking, score_of={}, k=k)
        return 0.0 if res.satisfied else 1.0

    def required_evidence(self) -> list[str]:
        return ["final_ranking"]

    def verification_spec(self) -> dict[str, Any]:
        return {"constraint": self.spec.name, "family": self.spec.family.value}


@dataclass
class JointConstraint(Constraint):
    """Conjunction of typed constraints (e.g. utility + exposure fairness)."""

    children: list[Constraint]
    spec: ConstraintSpec = field(
        default_factory=lambda: ConstraintSpec(
            family=ConstraintFamily.JOINT,
            name="joint",
            description="All constituent constraints must hold",
        )
    )

    def is_satisfied(
        self,
        *,
        ranking: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        parts = [
            c.is_satisfied(ranking=ranking, score_of=score_of, k=k, oracle=oracle) for c in self.children
        ]
        ok = all(p.satisfied for p in parts)
        return ConstraintResult(
            family=ConstraintFamily.JOINT,
            name=self.spec.name,
            satisfied=ok,
            feasible=all(p.feasible for p in parts),
            diagnostics={"children": [p.__dict__ for p in parts]},
            minimum_action=self.minimum_required_action(oracle=oracle),
        )

    def is_feasible(
        self,
        *,
        candidate_ids: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        parts = [
            c.is_feasible(candidate_ids=candidate_ids, score_of=score_of, k=k, oracle=oracle)
            for c in self.children
        ]
        ok = all(p.feasible for p in parts)
        return ConstraintResult(
            family=ConstraintFamily.JOINT,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            diagnostics={"children": [p.__dict__ for p in parts]},
            minimum_action=self.minimum_required_action(oracle=oracle),
        )
