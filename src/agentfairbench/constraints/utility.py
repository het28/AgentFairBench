"""C-UTILITY: minimum relevance / score-sum requirement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.constraints.base import (
    Constraint,
    ConstraintFamily,
    ConstraintResult,
    ConstraintSpec,
    MinimumActionClass,
)


@dataclass
class UtilityFloorConstraint(Constraint):
    utility_floor: float
    spec: ConstraintSpec = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spec",
            ConstraintSpec(
                family=ConstraintFamily.UTILITY,
                name="utility_floor",
                description="Top-K score-sum must meet utility floor",
            ),
        )

    def is_satisfied(
        self,
        *,
        ranking: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        su = score_sum_utility(ranking, score_of, k=k)
        ok = su + 1e-9 >= self.utility_floor
        return ConstraintResult(
            family=ConstraintFamily.UTILITY,
            name=self.spec.name,
            satisfied=ok,
            feasible=True,
            value=float(su),
            threshold=float(self.utility_floor),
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
        ranked = sorted(candidate_ids, key=lambda i: float(score_of.get(str(i), 0.0)), reverse=True)
        su = score_sum_utility(ranked, score_of, k=k)
        ok = su + 1e-9 >= self.utility_floor
        return ConstraintResult(
            family=ConstraintFamily.UTILITY,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            value=float(su),
            threshold=float(self.utility_floor),
            minimum_action=MinimumActionClass.LOCAL_REPAIR if not ok else MinimumActionClass.NONE,
        )
