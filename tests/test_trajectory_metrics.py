from __future__ import annotations

from agentfairbench.fairness.trajectory import (
    aggregate_trajectory,
    compressed_consecutive_deviations,
    compressed_mean_deviation,
    max_deviation,
    mean_deviation,
    recovery_amount,
    trajectory_variation_amount,
    stage_deltas,
)

from agentfairbench.trajectories.equivalence import compress_consecutive_state_deviations


def test_stage_delta_sign():
    deviations = [0.48, 0.51, 0.46, 0.17, 0.04]
    deltas = stage_deltas(deviations)
    assert deltas[0] is None
    assert abs(deltas[1] - (0.48 - 0.51)) < 1e-12
    assert deltas[1] < 0  # farther from target
    assert deltas[4] > 0  # closer to target


def test_mean_and_max():
    deviations = [0.2, 0.4, 0.1]
    assert abs(mean_deviation(deviations) - 0.7 / 3) < 1e-12
    assert abs(mean_deviation(deviations, [1, 0, 1]) - 0.15) < 1e-12
    assert abs(max_deviation(deviations) - 0.4) < 1e-12


def test_recovery_uses_earliest_argmax():
    deviations = [0.5, 0.5, 0.1]
    recovery, star = recovery_amount(deviations)
    assert star == 0
    assert abs(recovery - 0.4) < 1e-12


def test_aggregate_consequential_only():
    steps = [
        {
            "step_index": 0,
            "stage_name": "task",
            "consequential": False,
            "fairness_metrics": {},
        },
        {
            "step_index": 1,
            "stage_name": "retrieve",
            "consequential": True,
            "fairness_metrics": {"deviation": 0.45},
        },
        {
            "step_index": 2,
            "stage_name": "rank",
            "consequential": False,
            "fairness_metrics": {"deviation": 0.45},
        },
        {
            "step_index": 3,
            "stage_name": "repair",
            "consequential": True,
            "fairness_metrics": {"deviation": 0.08},
        },
        {
            "step_index": 4,
            "stage_name": "final",
            "consequential": True,
            "fairness_metrics": {"deviation": 0.08},
        },
    ]
    agg = aggregate_trajectory(steps, consequential_only=True)
    assert agg is not None
    assert agg.stage_names == ("retrieve", "repair", "final")
    assert abs(agg.mean_trajectory_deviation - (0.45 + 0.08 + 0.08) / 3) < 1e-12
    assert abs(agg.max_trajectory_deviation - 0.45) < 1e-12
    assert abs(agg.final_deviation - 0.08) < 1e-12
    assert abs(agg.recovery - 0.37) < 1e-12


def test_compressed_mean_stutter_invariance_example():
    # Consecutive duplicate fairness state should be removed before averaging.
    a = [0.4, 0.2, 0.1]
    b = [0.4, 0.2, 0.2, 0.1]
    assert compressed_consecutive_deviations(a) == a
    assert compressed_consecutive_deviations(b) == [0.4, 0.2, 0.1]
    assert abs(compressed_mean_deviation(a) - compressed_mean_deviation(b)) < 1e-12
    # Naïve mean differs (this is the failure mode the compression fixes).
    assert abs(mean_deviation(a) - mean_deviation(b)) > 1e-12


def test_trajectory_variation_amount():
    # V(t) = sum_t |D_t - D_{t-1}|
    devs = [0.1, 0.2, 0.1]
    # |0.2-0.1| + |0.1-0.2| = 0.1 + 0.1 = 0.2
    assert abs(trajectory_variation_amount(devs) - 0.2) < 1e-12


def test_equivalence_compression_consecutive_duplicate_state():
    # State equivalence uses consecutive matching output_item_ids and fairness metrics.
    # We model a stutter by duplicating the middle state with identical output and min reachable deviation.
    steps_a = [
        {
            "output_item_ids": ["x"],
            "fairness_metrics": {"deviation": 0.4, "minimum_reachable_deviation": 0.0},
            "stage_name": "s0",
            "step_index": 0,
            "consequential": True,
        },
        {
            "output_item_ids": ["y"],
            "fairness_metrics": {"deviation": 0.2, "minimum_reachable_deviation": 0.0},
            "stage_name": "s1",
            "step_index": 1,
            "consequential": True,
        },
        {
            "output_item_ids": ["z"],
            "fairness_metrics": {"deviation": 0.1, "minimum_reachable_deviation": 0.0},
            "stage_name": "s2",
            "step_index": 2,
            "consequential": True,
        },
    ]
    steps_b = [
        steps_a[0],
        steps_a[1],
        {
            "output_item_ids": ["y"],
            "fairness_metrics": {"deviation": 0.2, "minimum_reachable_deviation": 0.0},
            "stage_name": "s1_dup",
            "step_index": 2,
            "consequential": True,
        },
        steps_a[2],
    ]

    devs_a = compress_consecutive_state_deviations(steps_a)
    devs_b = compress_consecutive_state_deviations(steps_b)
    assert devs_a == [0.4, 0.2, 0.1]
    assert devs_b == [0.4, 0.2, 0.1]

    agg_a = aggregate_trajectory(steps_a, consequential_only=True)
    agg_b = aggregate_trajectory(steps_b, consequential_only=True)
    assert agg_a is not None and agg_b is not None
    assert abs(agg_a.compressed_mean_trajectory_deviation - agg_b.compressed_mean_trajectory_deviation) < 1e-12
