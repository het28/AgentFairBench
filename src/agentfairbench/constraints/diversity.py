"""C-DIVERSITY: category/genre diversity constraints (deterministic, evaluator-side)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.constraints.base import (
    Constraint,
    ConstraintFamily,
    ConstraintResult,
    ConstraintSpec,
    MinimumActionClass,
)


def _primary_labels(ranking: Sequence[str], item_labels: Mapping[str, Sequence[str]], k: int) -> list[str]:
    out: list[str] = []
    for item in list(ranking)[:k]:
        labels = item_labels.get(str(item), ())
        out.append(str(labels[0]) if labels else "unknown")
    return out


def distinct_count(labels: Sequence[str]) -> int:
    return len({x for x in labels if x != "unknown"})


def max_category_fraction(labels: Sequence[str]) -> float:
    if not labels:
        return 1.0
    counts = Counter(labels)
    return max(counts.values()) / float(len(labels))


def label_entropy(labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    n = float(len(labels))
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return ent


@dataclass
class MinDistinctCategoriesConstraint(Constraint):
    item_labels: Mapping[str, Sequence[str]]
    min_distinct: int
    spec: ConstraintSpec = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spec",
            ConstraintSpec(
                family=ConstraintFamily.DIVERSITY,
                name="min_distinct_categories",
                description="Top-K must include at least N distinct primary categories/genres",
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
        labels = _primary_labels(ranking, self.item_labels, k)
        nd = distinct_count(labels)
        ok = nd >= self.min_distinct
        return ConstraintResult(
            family=ConstraintFamily.DIVERSITY,
            name=self.spec.name,
            satisfied=ok,
            feasible=True,
            value=float(nd),
            threshold=float(self.min_distinct),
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
        labels = []
        for iid in candidate_ids:
            ls = self.item_labels.get(str(iid), ())
            if ls:
                labels.append(str(ls[0]))
        nd_pool = distinct_count(labels)
        ok = nd_pool >= self.min_distinct and len(candidate_ids) >= k
        return ConstraintResult(
            family=ConstraintFamily.DIVERSITY,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            value=float(nd_pool),
            threshold=float(self.min_distinct),
            minimum_action=MinimumActionClass.RETRIEVE if not ok else MinimumActionClass.LOCAL_REPAIR,
        )

    def violation(self, *, ranking: Sequence[str], k: int) -> float:
        labels = _primary_labels(ranking, self.item_labels, k)
        return max(0.0, float(self.min_distinct) - float(distinct_count(labels)))

    def required_evidence(self) -> list[str]:
        return ["final_ranking", "item_primary_category"]

    def verification_spec(self) -> dict[str, Any]:
        return {"metric": "distinct_primary_categories", "min": self.min_distinct}


@dataclass
class MaxCategoryConcentrationConstraint(Constraint):
    item_labels: Mapping[str, Sequence[str]]
    max_fraction: float
    spec: ConstraintSpec = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spec",
            ConstraintSpec(
                family=ConstraintFamily.DIVERSITY,
                name="max_category_concentration",
                description="No single category may exceed max_fraction of Top-K slots",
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
        labels = _primary_labels(ranking, self.item_labels, k)
        frac = max_category_fraction(labels)
        ok = frac <= self.max_fraction + 1e-9
        return ConstraintResult(
            family=ConstraintFamily.DIVERSITY,
            name=self.spec.name,
            satisfied=ok,
            feasible=True,
            value=float(frac),
            threshold=float(self.max_fraction),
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
        labels = []
        for iid in candidate_ids:
            ls = self.item_labels.get(str(iid), ())
            labels.append(str(ls[0]) if ls else "unknown")
        frac = max_category_fraction(labels[: max(k, len(labels))]) if labels else 1.0
        ok = frac <= self.max_fraction + 1e-9 and len(candidate_ids) >= k
        return ConstraintResult(
            family=ConstraintFamily.DIVERSITY,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            value=float(frac),
            threshold=float(self.max_fraction),
        )

    def violation(self, *, ranking: Sequence[str], k: int) -> float:
        labels = _primary_labels(ranking, self.item_labels, k)
        return max(0.0, max_category_fraction(labels) - self.max_fraction)

    def required_evidence(self) -> list[str]:
        return ["final_ranking", "item_primary_category"]

    def verification_spec(self) -> dict[str, Any]:
        return {"metric": "max_category_fraction", "max": self.max_fraction}
