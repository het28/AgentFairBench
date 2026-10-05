"""First-class utility metrics for benchmark reporting."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k


def utility_bundle(
    *,
    ranking: Sequence[str],
    score_of: Mapping[str, float],
    relevant: Sequence[str],
    k: int,
    utility_floor: float,
    baseline_score_sum: Optional[float] = None,
) -> dict[str, Optional[float]]:
    """NDCG@K, Recall@K, score-sum, and delta vs baseline ranker."""
    top = list(ranking)[:k]
    su = score_sum_utility(top, score_of, k=k)
    ndcg = ndcg_at_k(top, relevant, k)
    recall = recall_at_k(top, relevant, k)
    delta = None
    if baseline_score_sum is not None:
        delta = float(su) - float(baseline_score_sum)
    return {
        "score_sum": float(su),
        "ndcg_at_k": ndcg,
        "recall_at_k": recall,
        "utility_floor": float(utility_floor),
        "utility_ok": float(su) + 1e-9 >= float(utility_floor),
        "utility_delta_vs_baseline": delta,
    }
