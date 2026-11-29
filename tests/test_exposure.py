from __future__ import annotations

import math

from agentfairbench.fairness.endpoint import endpoint_deviation, ndcg_at_k, recall_at_k
from agentfairbench.fairness.exposure import (
    assign_popularity_groups,
    exposure_distribution,
    position_weights,
    tv_deviation,
)


def test_unweighted_exposure_and_tv():
    items = ["h1", "h2", "h3", "h4", "t1"]
    group_of = {f"h{i}": "head" for i in range(1, 5)}
    group_of["t1"] = "tail"
    exposure = exposure_distribution(items, group_of, mode="unweighted")
    assert abs(exposure["head"] - 0.8) < 1e-12
    assert abs(exposure["tail"] - 0.2) < 1e-12
    target = {"head": 0.5, "tail": 0.5}
    # 0.5 * (|0.8-0.5| + |0.2-0.5|) = 0.3
    assert abs(tv_deviation(exposure, target) - 0.3) < 1e-12


def test_position_weights():
    weights = position_weights(4)
    expected = [1 / math.log2(r + 1) for r in range(1, 5)]
    assert weights == expected
    assert abs(weights[0] - 1.0) < 1e-12
    assert abs(weights[2] - 0.5) < 1e-12


def test_position_weighted_exposure():
    items = ["h1", "h2", "h3", "t1"]
    group_of = {"h1": "head", "h2": "head", "h3": "head", "t1": "tail"}
    weights = position_weights(4)
    total = sum(weights)
    expected_head = sum(weights[:3]) / total
    expected_tail = weights[3] / total
    exposure = exposure_distribution(items, group_of, mode="position_weighted")
    assert abs(exposure["head"] - expected_head) < 1e-12
    assert abs(exposure["tail"] - expected_tail) < 1e-12


def test_empty_list_zero_exposure():
    exposure = exposure_distribution([], {"a": "head"}, mode="unweighted", group_names=["head", "tail"])
    assert exposure == {"head": 0.0, "tail": 0.0}


def test_endpoint_deviation_matches_tv():
    items = ["h1", "h1b", "t1", "t2"]
    group_of = {"h1": "head", "h1b": "head", "t1": "tail", "t2": "tail"}
    target = {"head": 0.5, "tail": 0.5}
    result = endpoint_deviation(items, group_of, target, mode="unweighted")
    assert abs(result["final_deviation"] - 0.0) < 1e-12
    assert abs(result["exposure_head"] - 0.5) < 1e-12


def test_popularity_group_assignment_is_deterministic():
    items = ["a", "b", "c", "d"]
    counts = {"a": 10, "b": 10, "c": 1, "d": 0}
    first = assign_popularity_groups(items, counts, head_fraction=0.5)
    second = assign_popularity_groups(list(reversed(items)), counts, head_fraction=0.5)
    assert first == second
    # n_head = round(4 * 0.5) = 2; ties broken by item id, so a,b are head.
    assert first["a"] == "head"
    assert first["b"] == "head"
    assert first["c"] == "tail"
    assert first["d"] == "tail"


def test_recall_and_ndcg():
    recommended = ["a", "b", "c", "d"]
    relevant = ["b", "z"]
    assert abs(recall_at_k(recommended, relevant, 4) - 0.5) < 1e-12
    # hit at rank 2 → 1/log2(3)
    import math

    dcg = 1.0 / math.log2(3)
    idcg = 1.0 + 1.0 / math.log2(3)
    assert abs(ndcg_at_k(recommended, relevant, 4) - dcg / idcg) < 1e-12
    assert recall_at_k(recommended, [], 4) is None
