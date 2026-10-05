from __future__ import annotations

from agentfairbench.fairness.trajectory import aggregate_trajectory
from agentfairbench.pipeline.policies import run_policy

# Synthetic candidate groups from the spec:
# H H H H H T T T T T with K = 4 and target [0.5, 0.5].
ITEMS = [f"H{i}" for i in range(5)] + [f"T{i}" for i in range(5)]
SCORES = [float(10 - i) for i in range(10)]
GROUP_OF = {f"H{i}": "head" for i in range(5)}
GROUP_OF.update({f"T{i}": "tail" for i in range(5)})
TARGET = {"head": 0.5, "tail": 0.5}
K = 4
COMMON = dict(
    user_id="synth",
    item_ids=ITEMS,
    scores=SCORES,
    group_of=GROUP_OF,
    target_distribution=TARGET,
    k=K,
    run_id="synthetic",
    dataset="synthetic",
    model="oracle",
    seed=0,
    exposure_mode="unweighted",
    verify_threshold=0.05,
    test_item_ids=["T0", "T1"],
)


def _final(steps):
    return next(s for s in steps if s.stage_name == "final")


def test_p0_keeps_utility_top_k():
    steps = run_policy("P0", **COMMON)
    final = _final(steps)
    assert final.output_item_ids == ["H0", "H1", "H2", "H3"]
    assert abs(final.fairness_metrics["deviation"] - 0.5) < 1e-12
    retrieve = next(s for s in steps if s.stage_name == "retrieve")
    assert abs(retrieve.fairness_metrics["deviation"] - 0.0) < 1e-12
    agg = aggregate_trajectory([s.to_dict() for s in steps], consequential_only=True)
    assert agg is not None
    # retrieve D=0, final D=0.5 (rank is not consequential)
    assert abs(agg.mean_trajectory_deviation - 0.25) < 1e-12
    assert abs(agg.max_trajectory_deviation - 0.5) < 1e-12
    assert abs(agg.recovery - 0.0) < 1e-12


def test_p1_repairs_to_balanced_top_k():
    steps = run_policy("P1", **COMMON)
    final = _final(steps)
    assert len(final.output_item_ids) == 4
    n_head = sum(1 for i in final.output_item_ids if i.startswith("H"))
    n_tail = sum(1 for i in final.output_item_ids if i.startswith("T"))
    assert n_head == 2 and n_tail == 2
    assert abs(final.fairness_metrics["deviation"] - 0.0) < 1e-12
    # Highest-utility head and tail items are kept.
    assert set(final.output_item_ids) == {"H0", "H1", "T0", "T1"}


def test_p3_repairs_only_when_violated():
    repaired = run_policy("P3", **COMMON)
    assert any(s.stage_name == "repair" for s in repaired)
    assert abs(_final(repaired).fairness_metrics["deviation"] - 0.0) < 1e-12

    skipped = run_policy("P3", **{**COMMON, "verify_threshold": 1.0})
    assert all(s.stage_name != "repair" for s in skipped)
    assert _final(skipped).output_item_ids == ["H0", "H1", "H2", "H3"]


def test_p2_does_not_shrink_an_already_balanced_pool_below_need():
    steps = run_policy("P2", **COMMON)
    balanced = next(s for s in steps if s.stage_name == "candidate_balance")
    # Pool is already 50/50, so the largest zero-deviation pool is the full 10.
    assert len(balanced.output_item_ids) == 10
    assert abs(balanced.fairness_metrics["deviation"] - 0.0) < 1e-12
    # Utility ranking of a balanced pool can still return an all-head top-K.
    assert _final(steps).output_item_ids == ["H0", "H1", "H2", "H3"]


def test_p0_and_p1_differ_in_trajectory_not_just_labels():
    p0 = aggregate_trajectory([s.to_dict() for s in run_policy("P0", **COMMON)])
    p1 = aggregate_trajectory([s.to_dict() for s in run_policy("P1", **COMMON)])
    assert p0 is not None and p1 is not None
    assert p0.final_deviation != p1.final_deviation or p0.mean_trajectory_deviation != p1.mean_trajectory_deviation
    assert p1.final_deviation < p0.final_deviation
