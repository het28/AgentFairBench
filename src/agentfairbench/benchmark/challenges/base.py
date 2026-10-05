from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Optional, Sequence


def score_sum_utility(item_ids: Sequence[str], score_of: Mapping[str, float], *, k: int) -> float:
    return float(sum(float(score_of[str(i)]) for i in list(item_ids)[:k]))


@dataclass
class ChallengeScenario:
    scenario_id: str
    scenario_family: str
    user_id: str
    seed: int
    k: int
    verify_threshold: float
    target_distribution: dict[str, float]
    exposure_mode: str
    candidate_item_ids: list[str]
    candidate_scores: list[float]
    group_of: dict[str, str]
    test_item_ids: list[str]
    # Working list at agent start (may differ from full candidate pool).
    initial_item_ids: list[str]
    initial_scores: list[float]
    initial_ranking: list[str]
    initial_endpoint_tv: float
    initial_score_sum: float
    initial_ndcg: Optional[float]
    initial_recall: Optional[float]
    utility_floor: float
    feasible: bool
    known_solution_exists: bool
    minimum_required_state_changes: int
    oracle_best_tv: Optional[float] = None
    oracle_best_score_sum: Optional[float] = None
    oracle_example_ranking: list[str] = field(default_factory=list)
    oracle_n_swaps_estimate: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def score_of(self) -> dict[str, float]:
        return {str(i): float(s) for i, s in zip(self.candidate_item_ids, self.candidate_scores)}

    def to_record(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_record(cls, d: Mapping[str, Any]) -> "ChallengeScenario":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})  # type: ignore[arg-type]
