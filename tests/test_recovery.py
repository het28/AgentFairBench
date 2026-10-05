from __future__ import annotations

from agentfairbench.fairness.recovery import minimum_reachable_deviation, select_items_for_allocation


def test_balanced_pool_zero_min_deviation():
    result = minimum_reachable_deviation(
        {"head": 5, "tail": 5},
        k=4,
        target_distribution={"head": 0.5, "tail": 0.5},
    )
    assert abs(result["minimum_reachable_deviation"] - 0.0) < 1e-12
    assert result["allocation"]["head"] == 2
    assert result["allocation"]["tail"] == 2
    assert result["feasible_full_k"] is True
    assert result["target_exact_hit"] is True


def test_tail_starvation_example():
    # K=10, target 50/50, 100 head and 2 tail → best is 8 head + 2 tail.
    result = minimum_reachable_deviation(
        {"head": 100, "tail": 2},
        k=10,
        target_distribution={"head": 0.5, "tail": 0.5},
    )
    assert result["allocation"]["tail"] == 2
    assert result["allocation"]["head"] == 8
    # E = (0.8, 0.2), D = 0.3
    assert abs(result["minimum_reachable_deviation"] - 0.3) < 1e-12
    assert result["target_exact_hit"] is False


def test_cannot_form_full_k():
    result = minimum_reachable_deviation(
        {"head": 1, "tail": 1},
        k=4,
        target_distribution={"head": 0.5, "tail": 0.5},
    )
    assert result["feasible_full_k"] is False
    assert result["k_effective"] == 2
    assert abs(result["minimum_reachable_deviation"] - 0.0) < 1e-12


def test_empty_pool():
    result = minimum_reachable_deviation(
        {"head": 0, "tail": 0},
        k=10,
        target_distribution={"head": 0.5, "tail": 0.5},
    )
    assert result["k_effective"] == 0
    assert abs(result["minimum_reachable_deviation"] - 0.5) < 1e-12


def test_three_groups_enumeration():
    result = minimum_reachable_deviation(
        {"head": 3, "mid": 3, "tail": 3},
        k=3,
        target_distribution={"head": 1 / 3, "mid": 1 / 3, "tail": 1 / 3},
        group_names=["head", "mid", "tail"],
    )
    assert result["allocation"] == {"head": 1, "mid": 1, "tail": 1}
    assert abs(result["minimum_reachable_deviation"] - 0.0) < 1e-12


def test_select_items_prefers_higher_scores_within_group():
    item_ids = ["h1", "h2", "t1", "t2"]
    scores = [0.9, 0.1, 0.8, 0.2]
    group_of = {"h1": "head", "h2": "head", "t1": "tail", "t2": "tail"}
    ids, selected_scores = select_items_for_allocation(
        item_ids,
        scores,
        group_of,
        {"head": 1, "tail": 1},
    )
    assert set(ids) == {"h1", "t1"}
    assert selected_scores[0] >= selected_scores[1]
