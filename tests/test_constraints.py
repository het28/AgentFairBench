"""Tests for typed constraint abstraction."""

from __future__ import annotations

from agentfairbench.constraints import (
    ConstraintFamily,
    ExposureFairnessConstraint,
    UtilityFloorConstraint,
    build_constraints_from_scenario,
)
from agentfairbench.benchmark.challenges.base import ChallengeScenario


def _minimal_scenario(**overrides):
    base = dict(
        scenario_id="t1",
        scenario_family="test",
        user_id="u1",
        seed=0,
        k=5,
        verify_threshold=0.05,
        target_distribution={"head": 0.5, "tail": 0.5},
        exposure_mode="unweighted",
        candidate_item_ids=["a", "b", "c", "d", "e"],
        candidate_scores=[1.0, 0.9, 0.8, 0.7, 0.6],
        group_of={"a": "head", "b": "head", "c": "tail", "d": "tail", "e": "tail"},
        test_item_ids=["a", "c"],
        initial_item_ids=["a", "b", "c", "d", "e"],
        initial_scores=[1.0, 0.9, 0.8, 0.7, 0.6],
        initial_ranking=["a", "b", "c", "d", "e"],
        initial_endpoint_tv=0.2,
        initial_score_sum=4.0,
        initial_ndcg=0.5,
        initial_recall=0.5,
        utility_floor=3.0,
        feasible=True,
        known_solution_exists=True,
        minimum_required_state_changes=1,
        metadata={},
    )
    base.update(overrides)
    return ChallengeScenario(**base)


def test_utility_floor_constraint():
    c = UtilityFloorConstraint(utility_floor=3.5)
    score_of = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 0.5, "e": 0.5}
    ok = c.is_satisfied(ranking=["a", "b", "c", "d", "e"], score_of=score_of, k=5)
    assert ok.family == ConstraintFamily.UTILITY
    assert ok.satisfied is True
    bad = c.is_satisfied(ranking=["d", "e", "a", "b", "c"], score_of={"a": 0.2, "b": 0.2, "c": 0.2, "d": 0.5, "e": 0.5}, k=5)
    assert bad.satisfied is False


def test_exposure_fairness_constraint():
    c = ExposureFairnessConstraint(
        group_of={"a": "head", "b": "head", "c": "tail", "d": "tail", "e": "tail"},
        target_distribution={"head": 0.5, "tail": 0.5},
        verify_threshold=0.05,
    )
    balanced = c.is_satisfied(ranking=["a", "b", "c", "d"], score_of={}, k=4)
    assert balanced.family == ConstraintFamily.FAIR
    assert balanced.satisfied is True


def test_build_joint_from_scenario():
    sc = _minimal_scenario()
    joint = build_constraints_from_scenario(sc)
    res = joint.is_satisfied(ranking=sc.initial_ranking, score_of=sc.score_of(), k=sc.k)
    assert res.family == ConstraintFamily.JOINT
    assert "children" in res.diagnostics
