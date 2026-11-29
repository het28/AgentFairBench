from __future__ import annotations

from typing import Mapping, Optional, Sequence

from agentfairbench.fairness.exposure import exposure_distribution, tv_deviation


def endpoint_deviation(
    item_ids: Sequence[str],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    *,
    mode: str = "unweighted",
    unknown_group: str = "tail",
    group_names: Optional[Sequence[str]] = None,
) -> dict[str, float]:
    """Deviation of a final ranking or candidate list from the target distribution.

    ``final_deviation`` is D of this list. It is a target-distribution deviation,
    not a claim of universal fairness.
    """
    exposure = exposure_distribution(
        item_ids,
        group_of,
        mode=mode,
        unknown_group=unknown_group,
        group_names=group_names,
    )
    return {
        "final_deviation": tv_deviation(exposure, target_distribution),
        **{f"exposure_{name}": value for name, value in exposure.items()},
    }


def recall_at_k(recommended: Sequence[str], relevant: Sequence[str], k: int) -> Optional[float]:
    """Recall@K on the produced ranking. None if the user has no ground-truth items."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant_set = {str(x) for x in relevant}
    if not relevant_set:
        return None
    top = [str(x) for x in recommended[:k]]
    return len(set(top) & relevant_set) / float(len(relevant_set))


def ndcg_at_k(recommended: Sequence[str], relevant: Sequence[str], k: int) -> Optional[float]:
    """NDCG@K with binary relevance. None if the user has no ground-truth items."""
    import math

    if k <= 0:
        raise ValueError("k must be positive")
    relevant_set = {str(x) for x in relevant}
    if not relevant_set:
        return None
    top = [str(x) for x in recommended[:k]]
    dcg = 0.0
    for rank, item in enumerate(top, start=1):
        if item in relevant_set:
            dcg += 1.0 / math.log2(rank + 1)
    n_ideal = min(k, len(relevant_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, n_ideal + 1))
    if idcg <= 0:
        return 0.0
    return dcg / idcg
