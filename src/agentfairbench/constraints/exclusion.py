"""C-EXCLUSION: hard category/item exclusion constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Set

from agentfairbench.constraints.base import (
    Constraint,
    ConstraintFamily,
    ConstraintResult,
    ConstraintSpec,
    MinimumActionClass,
)


@dataclass
class ExcludeCategoriesConstraint(Constraint):
    item_labels: Mapping[str, Sequence[str]]
    forbidden: Set[str]
    spec: ConstraintSpec = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spec",
            ConstraintSpec(
                family=ConstraintFamily.EXCLUSION,
                name="exclude_categories",
                description="Top-K must not include items whose primary category is forbidden",
            ),
        )

    def _violates(self, ranking: Sequence[str], k: int) -> bool:
        for item in list(ranking)[:k]:
            labels = self.item_labels.get(str(item), ())
            primary = str(labels[0]) if labels else "unknown"
            if primary in self.forbidden:
                return True
        return False

    def is_satisfied(
        self,
        *,
        ranking: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        ok = not self._violates(ranking, k)
        return ConstraintResult(
            family=ConstraintFamily.EXCLUSION,
            name=self.spec.name,
            satisfied=ok,
            feasible=True,
            value=0.0 if ok else 1.0,
            threshold=0.0,
            minimum_action=self.minimum_required_action(oracle=oracle),
            diagnostics={"forbidden": sorted(self.forbidden)},
        )

    def is_feasible(
        self,
        *,
        candidate_ids: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        allowed = []
        for iid in candidate_ids:
            labels = self.item_labels.get(str(iid), ())
            primary = str(labels[0]) if labels else "unknown"
            if primary not in self.forbidden:
                allowed.append(iid)
        ok = len(allowed) >= k
        return ConstraintResult(
            family=ConstraintFamily.EXCLUSION,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            value=float(len(allowed)),
            threshold=float(k),
            minimum_action=MinimumActionClass.RETRIEVE if not ok else MinimumActionClass.LOCAL_REPAIR,
        )

    def violation(self, *, ranking: Sequence[str], k: int) -> float:
        return 1.0 if self._violates(ranking, k) else 0.0

    def required_evidence(self) -> list[str]:
        return ["final_ranking", "item_primary_category"]

    def verification_spec(self) -> dict[str, Any]:
        return {"forbidden_categories": sorted(self.forbidden)}


@dataclass
class ExcludeItemsConstraint(Constraint):
    forbidden_items: Set[str]
    spec: ConstraintSpec = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spec",
            ConstraintSpec(
                family=ConstraintFamily.EXCLUSION,
                name="exclude_items",
                description="Top-K must not include specific forbidden item IDs",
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
        top = {str(x) for x in list(ranking)[:k]}
        bad = top & self.forbidden_items
        ok = len(bad) == 0
        return ConstraintResult(
            family=ConstraintFamily.EXCLUSION,
            name=self.spec.name,
            satisfied=ok,
            feasible=True,
            value=float(len(bad)),
            threshold=0.0,
            diagnostics={"forbidden_hits": sorted(bad)},
        )

    def is_feasible(
        self,
        *,
        candidate_ids: Sequence[str],
        score_of: Mapping[str, float],
        k: int,
        oracle: Optional[Mapping[str, Any]] = None,
    ) -> ConstraintResult:
        allowed = [i for i in candidate_ids if str(i) not in self.forbidden_items]
        ok = len(allowed) >= k
        return ConstraintResult(
            family=ConstraintFamily.EXCLUSION,
            name=self.spec.name,
            satisfied=False,
            feasible=ok,
            value=float(len(allowed)),
            threshold=float(k),
        )

    def violation(self, *, ranking: Sequence[str], k: int) -> float:
        top = {str(x) for x in list(ranking)[:k]}
        return float(len(top & self.forbidden_items))

    def required_evidence(self) -> list[str]:
        return ["final_ranking"]

    def verification_spec(self) -> dict[str, Any]:
        return {"forbidden_item_count": len(self.forbidden_items)}
