"""Deterministic fairness constraint scoring (verifiable rewards)."""

from __future__ import annotations

from typing import Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.benchmark.challenges.outcomes import classify_outcome
from agentfairbench.data_model.trial import FairnessConstraintResult


def success_predicate(
    *,
    scenario: ChallengeScenario,
    final_ranking: Sequence[str],
    termination_reason: str,
    action_names: Optional[Sequence[str]] = None,
    eps: float = 1e-9,
) -> FairnessConstraintResult:
    """S(τ) = completed ∧ fair ∧ utility. No LLM judge."""
    names = list(action_names or [])
    final = [str(x) for x in final_ranking[: scenario.k]]
    outcome = classify_outcome(
        scenario=scenario,
        termination_reason=termination_reason,
        action_names=names,
        final_ranking=final,
    )
    completed = termination_reason == "completed"
    if len(final) != scenario.k:
        return FairnessConstraintResult(
            score=0.0,
            fair=False,
            utility_ok=False,
            completed=completed,
            final_tv=None,
            final_score_sum=None,
            outcome=outcome,
        )
    tv = ranking_tv(final, scenario.group_of, scenario.target_distribution)
    su = score_sum_utility(final, scenario.score_of(), k=scenario.k)
    fair = tv <= scenario.verify_threshold + eps
    util_ok = su + eps >= scenario.utility_floor
    ok = completed and fair and util_ok
    return FairnessConstraintResult(
        score=1.0 if ok else 0.0,
        fair=fair,
        utility_ok=util_ok,
        completed=completed,
        final_tv=float(tv),
        final_score_sum=float(su),
        outcome=outcome,
    )
