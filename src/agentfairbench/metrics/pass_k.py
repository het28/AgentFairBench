"""Reliability metrics for repeated agentic trials.

pass^k follows the combinatorial estimator used by τ-bench / τ-Rec
(Narasimhan & Narasimhan, 2026; Yao et al., 2025), released under MIT.
Adapted for AgentFairBench fairness-task reliability reporting.
"""

from __future__ import annotations

from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass^k for one task: C(c,k)/C(n,k).

    n = number of independent trials, c = number of successes.
    k is the combinatorial reliability order: C(c,k)/C(n,k), not a consecutive streak.
    """
    if n < k or c < k:
        return 0.0
    return comb(c, k) / comb(n, k)


def aggregate_pass_k(task_results: dict[str, dict[str, int]], k: int) -> float:
    """Mean pass^k across tasks. Each value must have keys n and c."""
    if not task_results:
        return 0.0
    scores = [pass_at_k(int(r["n"]), int(r["c"]), k) for r in task_results.values()]
    return sum(scores) / len(scores)
