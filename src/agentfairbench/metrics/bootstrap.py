"""Bootstrap confidence intervals for mean reliability scores."""

from __future__ import annotations

import numpy as np
from scipy.stats import bootstrap as scipy_bootstrap


def bootstrap_ci(
    scores: list[float],
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    method: str = "BCa",
) -> tuple[float, float]:
    """BCa bootstrap CI for the mean. Degenerate when all scores equal."""
    if not scores:
        return (0.0, 0.0)
    if len(set(scores)) == 1:
        return (float(scores[0]), float(scores[0]))

    data = np.asarray(scores, dtype=float)
    result = scipy_bootstrap(
        (data,),
        statistic=np.mean,
        confidence_level=confidence,
        n_resamples=n_resamples,
        method=method,
    )
    return (float(result.confidence_interval.low), float(result.confidence_interval.high))
