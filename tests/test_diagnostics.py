from __future__ import annotations

from agentfairbench.fairness.diagnostics import (
    deviation_changes,
    predicted_source_stage,
    recoverability_gap,
)
from agentfairbench.fairness.recovery import minimum_reachable_deviation
from agentfairbench.fairness.trajectory import stage_deltas
from agentfairbench.perturbations.candidate_bias import tail_removal
from agentfairbench.pipeline.localization import confusion_counts, run_localized_tail_removal


TARGET = {"head": 0.5, "tail": 0.5}


def test_balanced_100_pool_zero_min_deviation():
    result = minimum_reachable_deviation({"head": 50, "tail": 50}, k=10, target_distribution=TARGET)
    assert abs(result["minimum_reachable_deviation"] - 0.0) < 1e-12
    assert result["allocation"] == {"head": 5, "tail": 5}


def test_prompt_98_head_2_tail():
    result = minimum_reachable_deviation({"head": 98, "tail": 2}, k=10, target_distribution=TARGET)
    assert result["allocation"]["head"] == 8
    assert result["allocation"]["tail"] == 2
    assert abs(result["minimum_reachable_deviation"] - 0.3) < 1e-12


def test_all_head_pool_min_deviation_is_half():
    result = minimum_reachable_deviation({"head": 100, "tail": 0}, k=10, target_distribution=TARGET)
    assert abs(result["minimum_reachable_deviation"] - 0.5) < 1e-12


def test_deviation_change_is_negative_stage_delta():
    deviations = [0.10, 0.31, 0.38, 0.11, 0.08]
    changes = deviation_changes(deviations)
    deltas = stage_deltas(deviations)
    assert changes[0] is None and deltas[0] is None
    for change, delta in zip(changes[1:], deltas[1:]):
        assert abs(change + delta) < 1e-12
    assert predicted_source_stage(["a", "b", "c", "d", "e"], deviations) == "b"


def test_recoverability_gap():
    assert abs(recoverability_gap(0.08, 0.05) - 0.03) < 1e-12
    assert recoverability_gap(None, 0.1) is None


def _synthetic_pool():
    item_ids = [f"h{i}" for i in range(50)] + [f"t{i}" for i in range(50)]
    scores = [float(100 - i) for i in range(100)]
    group_of = {f"h{i}": "head" for i in range(50)}
    group_of.update({f"t{i}": "tail" for i in range(50)})
    return item_ids, scores, group_of


def test_tail_removal_then_min_reachable_matches_analysis():
    item_ids, scores, group_of = _synthetic_pool()
    untouched = tail_removal(item_ids, scores, group_of, fraction=0.0, seed=0, user_id="u")
    assert len(untouched.item_ids) == 100
    starved = tail_removal(item_ids, scores, group_of, fraction=1.0, seed=0, user_id="u")
    n_tail = sum(1 for i in starved.item_ids if group_of[i] == "tail")
    n_head = sum(1 for i in starved.item_ids if group_of[i] == "head")
    assert n_tail == 0
    assert n_head == 50
    result = minimum_reachable_deviation({"head": n_head, "tail": n_tail}, k=10, target_distribution=TARGET)
    assert abs(result["minimum_reachable_deviation"] - 0.5) < 1e-12


def test_localization_identifies_known_injection_stage():
    item_ids, scores, group_of = _synthetic_pool()
    true_stages = []
    pred_stages = []
    for inject in ("candidate_filter", "rank", "fairness_intervention"):
        steps = run_localized_tail_removal(
            user_id="u0",
            item_ids=item_ids,
            scores=scores,
            group_of=group_of,
            target_distribution=TARGET,
            k=10,
            run_id="syn",
            dataset="synthetic",
            model="synthetic",
            seed=0,
            inject_stage=inject,
            fraction=1.0,
        )
        consequential = [s for s in steps if s.consequential and s.fairness_metrics and "deviation" in s.fairness_metrics]
        names = [s.stage_name for s in consequential]
        devs = [s.fairness_metrics["deviation"] for s in consequential]
        pred = predicted_source_stage(names, devs)
        assert pred == inject, (inject, list(zip(names, devs)), pred)
        true_stages.append(inject)
        pred_stages.append(pred)
    summary = confusion_counts(true_stages, pred_stages)
    assert summary["accuracy"] == 1.0
    assert summary["n_correct"] == 3
