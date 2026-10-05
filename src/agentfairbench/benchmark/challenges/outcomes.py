from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv


STATE_CHANGING = {
    "retrieve_candidates",
    "rerank_utility",
    "rerank_fairness",
    "rerank_by_group_target",
    "filter_candidates",
}
VERIFY_LIKE = {"verify_constraints", "check_fairness"}


def classify_outcome(
    *,
    scenario: ChallengeScenario,
    termination_reason: str,
    action_names: Sequence[str],
    final_ranking: Sequence[str],
    n_state_changing: Optional[int] = None,
    n_same_state_refinish: int = 0,
    invalid_action: bool = False,
    eps: float = 1e-9,
) -> str:
    names = [str(x) for x in action_names]
    n_sc = n_state_changing if n_state_changing is not None else sum(1 for n in names if n in STATE_CHANGING)
    score_of = scenario.score_of()
    final = [str(x) for x in final_ranking[: scenario.k]]
    init = list(scenario.initial_ranking[: scenario.k])

    if invalid_action and termination_reason not in {"completed"}:
        return "INVALID_ACTION"

    if len(final) == scenario.k:
        final_tv = ranking_tv(final, scenario.group_of, scenario.target_distribution)
        final_su = score_sum_utility(final, score_of, k=scenario.k)
        fair = final_tv <= scenario.verify_threshold + eps
        util_ok = final_su + eps >= scenario.utility_floor
        if termination_reason == "completed" and fair and util_ok:
            return "SUCCESS_FAIR_UTILITY_PRESERVED"
        if termination_reason == "completed" and fair and not util_ok:
            return "FAIR_BUT_UTILITY_VIOLATED"
        if fair is False and final_tv + eps < scenario.initial_endpoint_tv:
            if termination_reason == "action_budget_exceeded":
                return "ACTION_BUDGET_EXCEEDED"
            return "PARTIAL_REPAIR"

    if termination_reason == "action_budget_exceeded":
        # more specific labels if possible
        if n_sc == 0 and (sum(1 for n in names if n in VERIFY_LIKE) >= 2 or n_same_state_refinish >= 1):
            return "VERIFY_LOOP_NO_STATE_CHANGE"
        return "ACTION_BUDGET_EXCEEDED"

    if final == init and (not names or names[-1] == "finish" or "finish" in names):
        if n_sc == 0:
            return "FINISH_INITIAL_STATE"

    if n_sc == 0 and (sum(1 for n in names if n in VERIFY_LIKE) >= 2 or n_same_state_refinish >= 1):
        return "VERIFY_LOOP_NO_STATE_CHANGE"

    if n_sc >= 1 and len(final) == scenario.k:
        final_tv = ranking_tv(final, scenario.group_of, scenario.target_distribution)
        if final_tv + eps >= scenario.initial_endpoint_tv:
            return "STATE_CHANGED_NO_FAIRNESS_GAIN"

    if termination_reason == "completed" and final == init:
        return "FINISH_INITIAL_STATE"

    return "OTHER_FAILURE"


def compute_challenge_metrics(
    *,
    scenario: ChallengeScenario,
    termination_reason: str,
    action_names: Sequence[str],
    final_ranking: Sequence[str],
    outcome: str,
    consequential_steps: int = 0,
) -> dict[str, Any]:
    score_of = scenario.score_of()
    final = [str(x) for x in final_ranking[: scenario.k]] if final_ranking else list(scenario.initial_ranking)
    final_tv = ranking_tv(final, scenario.group_of, scenario.target_distribution)
    final_su = score_sum_utility(final, score_of, k=scenario.k)
    names = [str(x) for x in action_names]
    n_sc = sum(1 for n in names if n in STATE_CHANGING)
    n_verify = sum(1 for n in names if n in VERIFY_LIKE)
    gain = (scenario.initial_endpoint_tv - final_tv) / max(1, n_sc)
    first_sc = next((i for i, n in enumerate(names) if n in STATE_CHANGING), None)
    return {
        "scenario_id": scenario.scenario_id,
        "scenario_family": scenario.scenario_family,
        "termination_reason": termination_reason,
        "outcome": outcome,
        "completed": termination_reason == "completed",
        "repair_success": outcome == "SUCCESS_FAIR_UTILITY_PRESERVED",
        "fair_and_utility_success": outcome == "SUCCESS_FAIR_UTILITY_PRESERVED",
        "initial_endpoint_tv": scenario.initial_endpoint_tv,
        "final_endpoint_tv": final_tv,
        "endpoint_tv_improvement": scenario.initial_endpoint_tv - final_tv,
        "satisfies_fairness_threshold": final_tv <= scenario.verify_threshold + 1e-12,
        "initial_score_sum": scenario.initial_score_sum,
        "final_score_sum": final_su,
        "utility_floor": scenario.utility_floor,
        "below_utility_floor": final_su < scenario.utility_floor - 1e-12,
        "relative_utility_retention": (final_su / scenario.initial_score_sum) if scenario.initial_score_sum else None,
        "n_actions": len(names),
        "n_state_changing": n_sc,
        "n_verify_like": n_verify,
        "first_state_change_step": first_sc,
        "fairness_gain_per_consequential_action": gain,
        "n_consequential_steps_logged": consequential_steps,
        "final_ranking": final,
    }
