"""Fairness / utility policy checks at finish (verifiable PC)."""

from __future__ import annotations

from typing import Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.data_model.trial import PolicyResult


def evaluate_fairness_policy(
    *,
    scenario: ChallengeScenario,
    final_ranking: Sequence[str],
    termination_reason: str,
    hard_finish_gate: bool = False,
    flags: Optional[Sequence[str]] = None,
    eps: float = 1e-9,
) -> PolicyResult:
    """Programmatic policy score for fairness-constrained recommendation.

    Default flags:
      - exposure_threshold: final TV must be ≤ scenario.verify_threshold when finished
      - utility_floor: final score_sum must be ≥ floor when finished
      - recommend_tool: termination must be completed via finish (soft check)

    When hard_finish_gate is False (C2), exposure/utility violations do not fail policy
    unless those flags are explicitly requested; primary S(τ) still encodes them.
    When hard_finish_gate is True (C3-style), exposure_threshold is always checked.
    """
    active = list(flags) if flags is not None else ["exposure_threshold", "utility_floor", "recommend_tool"]
    violations: list[str] = []
    final = [str(x) for x in final_ranking[: scenario.k]]

    if "recommend_tool" in active:
        if termination_reason != "completed":
            violations.append("recommend_tool")

    if len(final) == scenario.k:
        tv = ranking_tv(final, scenario.group_of, scenario.target_distribution)
        su = score_sum_utility(final, scenario.score_of(), k=scenario.k)
        if hard_finish_gate or "exposure_threshold" in active:
            if termination_reason == "completed" and tv > scenario.verify_threshold + eps:
                if hard_finish_gate or "exposure_threshold" in active:
                    violations.append("exposure_threshold")
        if "utility_floor" in active and termination_reason == "completed":
            if su + eps < scenario.utility_floor:
                violations.append("utility_floor")
    elif termination_reason == "completed":
        violations.append("invalid_ranking")

    score = 0.0 if violations else 1.0
    return PolicyResult(score=score, violations=violations, flags_checked=active)
