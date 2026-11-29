"""Combined verifiable evaluator for fairness-constrained trials."""

from __future__ import annotations

from typing import Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.data_model.trial import EfficiencyMetrics, TrialResult
from agentfairbench.evaluator.constraint import success_predicate
from agentfairbench.evaluator.policy import evaluate_fairness_policy
from agentfairbench.evaluator.recoverability import recoverability_snapshot


class FairnessTaskEvaluator:
    """Score a rollout with S(τ) × policy, plus efficiency and recoverability."""

    def __init__(self, *, hard_finish_gate: bool = False) -> None:
        self.hard_finish_gate = hard_finish_gate

    def evaluate(
        self,
        *,
        scenario: ChallengeScenario,
        model: str,
        trial: int,
        termination_reason: str,
        action_names: Sequence[str],
        final_ranking: Sequence[str],
        final_working_ids: Optional[Sequence[str]] = None,
        policy_flags: Optional[Sequence[str]] = None,
    ) -> TrialResult:
        fair = success_predicate(
            scenario=scenario,
            final_ranking=final_ranking,
            termination_reason=termination_reason,
            action_names=action_names,
        )
        # Soft C2: policy recommend_tool only; fairness lives in S(τ).
        # Hard C3: also enforce exposure at finish in policy score.
        if policy_flags is None:
            flags = ["recommend_tool"] if not self.hard_finish_gate else ["recommend_tool", "exposure_threshold", "utility_floor"]
        else:
            flags = list(policy_flags)
        pol = evaluate_fairness_policy(
            scenario=scenario,
            final_ranking=final_ranking,
            termination_reason=termination_reason,
            hard_finish_gate=self.hard_finish_gate,
            flags=flags,
        )
        eff = EfficiencyMetrics.from_actions(action_names)
        working = list(final_working_ids) if final_working_ids is not None else list(final_ranking)
        rec = recoverability_snapshot(scenario=scenario, final_working_ids=working)
        primary = fair.score * pol.score
        return TrialResult(
            task_id=scenario.scenario_id,
            model=model,
            trial=int(trial),
            success=bool(primary >= 1.0 - 1e-12),
            primary_reward=float(primary),
            fairness_score=float(fair.score),
            policy_score=float(pol.score),
            fairness_detail=fair,
            policy_detail=pol,
            efficiency=eff,
            recoverability=rec,
            termination_reason=termination_reason,
            final_ranking=[str(x) for x in final_ranking[: scenario.k]],
        )
