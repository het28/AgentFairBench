"""C-COVERAGE: long-tail / catalog coverage constraints (train-defined popularity groups)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.constraints.base import (
    Constraint,
    ConstraintFamily,
    ConstraintResult,
    ConstraintSpec,
    MinimumActionClass,
)


def tail_count(ranking: Sequence[str], group_of: Mapping[str, str], k: int, *, tail_label: str = "tail") -> int:
    return sum(1 for i in list(ranking)[:k] if group_of.get(str(i), "tail") == tail_label)


@dataclass
class MinTailCountConstraint(Constraint):
    group_of: Mapping[str, str]
    min_tail: int
    tail_label: str = "tail"
    spec: ConstraintSpec = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spec",
            ConstraintSpec(
                family=ConstraintFamily.COVERAGE,
                name="min_tail_count",
                description="Top-K must include at least min_tail long-tail items (train-defined)",
                metadata={"tail_label": self.tail_label},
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
        tc = tail_count(ranking, self.group_of, k, tail_label=self.tail_label)
        ok = tc >= self.min_tail
        return ConstraintResult(
            family=ConstraintFamily.COVERAGE,
            name=self.spec.name,
            satisfied=ok,
            feasible=True,
            value=float(tc),
            threshold=float(self.min_tail),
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
        pool_tail = sum(1 for i in candidate_ids if self.group_of.get(str(i), self.tail_label) == self.tail_label)
        ok = pool_tail >= self.min_tail and len(candidate_ids) >= k
        return ConstraintResult(
            family=ConstraintFamily.COVERAGE,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            value=float(pool_tail),
            threshold=float(self.min_tail),
            minimum_action=MinimumActionClass.RETRIEVE if not ok else MinimumActionClass.LOCAL_REPAIR,
        )

    def violation(self, *, ranking: Sequence[str], k: int) -> float:
        tc = tail_count(ranking, self.group_of, k, tail_label=self.tail_label)
        return max(0.0, float(self.min_tail) - float(tc))

    def required_evidence(self) -> list[str]:
        return ["final_ranking", "popularity_group"]

    def verification_spec(self) -> dict[str, Any]:
        return {"metric": "tail_count", "min": self.min_tail, "group_hash": self.spec.metadata.get("group_hash")}


@dataclass
class MinTailFractionConstraint(Constraint):
    group_of: Mapping[str, str]
    min_fraction: float
    tail_label: str = "tail"
    spec: ConstraintSpec = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spec",
            ConstraintSpec(
                family=ConstraintFamily.COVERAGE,
                name="min_tail_fraction",
                description="Fraction of Top-K from long-tail must meet threshold",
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
        top = list(ranking)[:k]
        if not top:
            frac = 0.0
        else:
            frac = tail_count(top, self.group_of, k, tail_label=self.tail_label) / float(len(top))
        ok = frac + 1e-9 >= self.min_fraction
        return ConstraintResult(
            family=ConstraintFamily.COVERAGE,
            name=self.spec.name,
            satisfied=ok,
            feasible=True,
            value=float(frac),
            threshold=float(self.min_fraction),
        )

    def is_feasible(
        self,
        *,
        candidate_ids: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        if not candidate_ids:
            return ConstraintResult(
                family=ConstraintFamily.COVERAGE,
                name=self.spec.name,
                satisfied=False,
                feasible=False,
                value=0.0,
                threshold=float(self.min_fraction),
            )
        pool_tail = sum(1 for i in candidate_ids if self.group_of.get(str(i), self.tail_label) == self.tail_label)
        frac = pool_tail / float(len(candidate_ids))
        ok = frac + 1e-9 >= self.min_fraction and len(candidate_ids) >= k
        return ConstraintResult(
            family=ConstraintFamily.COVERAGE,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            value=float(frac),
            threshold=float(self.min_fraction),
        )

    def violation(self, *, ranking: Sequence[str], k: int) -> float:
        top = list(ranking)[:k]
        frac = tail_count(top, self.group_of, k, tail_label=self.tail_label) / float(max(len(top), 1))
        return max(0.0, self.min_fraction - frac)

    def required_evidence(self) -> list[str]:
        return ["final_ranking", "popularity_group"]

    def verification_spec(self) -> dict[str, Any]:
        return {"metric": "tail_fraction", "min": self.min_fraction}
