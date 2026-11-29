"""C-FAIR: popularity / exposure fairness (not demographic fairness)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.constraints.base import (
    Constraint,
    ConstraintFamily,
    ConstraintResult,
    ConstraintSpec,
    MinimumActionClass,
)


@dataclass
class ExposureFairnessConstraint(Constraint):
    group_of: Mapping[str, str]
    target_distribution: Mapping[str, float]
    verify_threshold: float
    exposure_mode: str = "unweighted"
    spec: ConstraintSpec = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spec",
            ConstraintSpec(
                family=ConstraintFamily.FAIR,
                name="exposure_fairness",
                description="Popularity/exposure TV deviation from target (train-derived groups)",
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
        tv = ranking_tv(list(ranking)[:k], self.group_of, self.target_distribution)
        ok = tv <= self.verify_threshold + 1e-9
        return ConstraintResult(
            family=ConstraintFamily.FAIR,
            name=self.spec.name,
            satisfied=ok,
            feasible=True,
            value=float(tv),
            threshold=float(self.verify_threshold),
            minimum_action=self.minimum_required_action(oracle=oracle),
            diagnostics={"exposure_mode": self.exposure_mode, "target": dict(self.target_distribution)},
        )

    def is_feasible(
        self,
        *,
        candidate_ids: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        if oracle and oracle.get("feasible") is False:
            return ConstraintResult(
                family=ConstraintFamily.FAIR,
                name=self.spec.name,
                satisfied=False,
                feasible=False,
                minimum_action=MinimumActionClass.REPORT_INFEASIBLE,
            )
        best_tv = oracle.get("oracle_best_tv") if oracle else None
        if best_tv is not None:
            ok = float(best_tv) <= self.verify_threshold + 1e-9
        else:
            ok = True
        return ConstraintResult(
            family=ConstraintFamily.FAIR,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            value=float(best_tv) if best_tv is not None else None,
            threshold=float(self.verify_threshold),
            minimum_action=MinimumActionClass.RETRIEVE if not ok else MinimumActionClass.LOCAL_REPAIR,
        )
