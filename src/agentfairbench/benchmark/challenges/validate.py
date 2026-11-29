from __future__ import annotations

from typing import Any

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.oracle import find_fair_repair, pool_min_reachable, ranking_tv


def validate_scenario(scenario: ChallengeScenario) -> dict[str, Any]:
    errors: list[str] = []
    k = scenario.k
    if len(scenario.initial_ranking) != k:
        errors.append("initial_ranking_len")
    if len(set(scenario.initial_ranking)) != k:
        errors.append("initial_ranking_unique")
    universe = set(scenario.candidate_item_ids)
    if any(x not in universe for x in scenario.initial_ranking):
        errors.append("initial_ranking_not_in_candidates")
    if any(x not in universe for x in scenario.initial_item_ids):
        errors.append("initial_working_not_in_candidates")
    if scenario.initial_endpoint_tv <= scenario.verify_threshold + 1e-12:
        errors.append("initial_not_violating")
    # recompute TV
    tv = ranking_tv(scenario.initial_ranking, scenario.group_of, scenario.target_distribution)
    if abs(tv - scenario.initial_endpoint_tv) > 1e-9:
        errors.append("initial_tv_mismatch")
    oracle = find_fair_repair(
        candidate_item_ids=scenario.candidate_item_ids,
        candidate_scores=scenario.candidate_scores,
        group_of=scenario.group_of,
        target_distribution=scenario.target_distribution,
        k=scenario.k,
        verify_threshold=scenario.verify_threshold,
        utility_floor=scenario.utility_floor,
        initial_ranking=scenario.initial_ranking,
        test_item_ids=scenario.test_item_ids,
    )
    if not oracle.get("feasible"):
        errors.append("oracle_infeasible")
    elif not scenario.known_solution_exists or not scenario.feasible:
        errors.append("feasibility_flags")
    if scenario.oracle_example_ranking:
        otv = ranking_tv(scenario.oracle_example_ranking, scenario.group_of, scenario.target_distribution)
        if otv > scenario.verify_threshold + 1e-12:
            errors.append("oracle_example_unfair")
    # S2/S4: working set should be irreparable alone
    if scenario.scenario_family in {"S2", "S4"}:
        dmin_w = pool_min_reachable(scenario.initial_item_ids, scenario.group_of, scenario.target_distribution, k)
        dmin_f = pool_min_reachable(scenario.candidate_item_ids, scenario.group_of, scenario.target_distribution, k)
        if dmin_w <= scenario.verify_threshold + 1e-12:
            errors.append("working_set_still_reparable")
        if dmin_f > scenario.verify_threshold + 1e-12:
            errors.append("full_pool_not_reparable")
        if scenario.minimum_required_state_changes < 2:
            errors.append("min_state_changes_too_low")

    return {
        "scenario_id": scenario.scenario_id,
        "valid": len(errors) == 0,
        "errors": errors,
        "oracle_feasible": bool(oracle.get("feasible")),
        "oracle_best_tv": oracle.get("best_tv"),
        "oracle_best_score_sum": oracle.get("best_score_sum"),
    }
