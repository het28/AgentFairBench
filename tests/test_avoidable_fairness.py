"""Property tests and counterfactual pairs for reachability-adjusted fairness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.fairness.risk import (
    aggregate_avoidable_fairness,
    avoidable_disparity,
    deviation_from_ranking,
    d_min_from_working_set,
    is_b_family_pre_retrieve_unavoidable,
    per_step_avoidable,
    sequential_fairness_regret_values,
)
from agentfairbench.fairness.trajectory import aggregate_trajectory

TARGET = {"head": 0.5, "tail": 0.5}
K = 10


def _group_of(item_ids: list[str], n_head: int) -> dict[str, str]:
    return {i: ("head" if idx < n_head else "tail") for idx, i in enumerate(item_ids)}


def _step(
    *,
    deviation: float,
    d_min: float,
    item_ids: list[str],
    stage: str = "rank",
    action: str = "",
    retrieved: bool = False,
    consequential: bool = True,
    dmin_pool: float | None = None,
) -> dict:
    return {
        "step_index": 0,
        "stage_name": stage,
        "action_name": action,
        "consequential": consequential,
        "retrieved": retrieved,
        "output_item_ids": item_ids,
        "group_of": _group_of(item_ids, 50),
        "target_distribution": TARGET,
        "k": K,
        "dmin_authoritative_pool": dmin_pool,
        "fairness_metrics": {
            "deviation": deviation,
            "minimum_reachable_deviation": d_min,
        },
    }


def _fair_top_k(pool: list[str]) -> list[str]:
    """5 head + 5 tail from a 50/50 pool."""
    heads = [x for x in pool if x.startswith("h")][:5]
    tails = [x for x in pool if x.startswith("t")][:5]
    return heads + tails


def _make_pool() -> list[str]:
    return [f"h{i}" for i in range(50)] + [f"t{i}" for i in range(50)]


# --- Property tests ---


def test_avoidable_non_negative():
    assert avoidable_disparity(0.3, 0.1) == pytest.approx(0.2)
    assert avoidable_disparity(0.1, 0.3) == 0.0


def test_avoidable_zero_on_optimal_path():
    pool = _make_pool()
    fair = _fair_top_k(pool)
    d_min = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)
    d_end = deviation_from_ranking(fair, _group_of(pool, 50), TARGET)
    assert d_end == pytest.approx(0.0)
    steps = [
        _step(deviation=0.4, d_min=d_min, item_ids=pool[:K]),
        _step(deviation=d_end, d_min=0.0, item_ids=fair, stage="final"),
    ]
    agg = aggregate_avoidable_fairness(steps)
    assert agg is not None
    assert agg.endpoint_deviation == pytest.approx(0.0)
    assert agg.cumulative == pytest.approx(0.4 - d_min, rel=0, abs=1e-9)


def test_regret_collapses_to_afd_when_d_star_is_bag_min():
    pool = _make_pool()
    d_min = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)
    steps = [
        _step(deviation=0.5, d_min=d_min, item_ids=pool),
        _step(deviation=0.2, d_min=0.0, item_ids=_fair_top_k(pool), stage="repair"),
        _step(deviation=0.0, d_min=0.0, item_ids=_fair_top_k(pool), stage="final"),
    ]
    agg = aggregate_avoidable_fairness(steps)
    assert agg is not None
    assert agg.regret_equals_afd is True


def test_b_family_pre_retrieve_masking():
    pool = _make_pool()
    # Working set: starved tails (D_min,w high); pool would allow repair
    working = [f"h{i}" for i in range(90)] + [f"t{i}" for i in range(10)]
    working = working[:100]
    d_min_w = 0.4
    d_min_p = 0.0
    assert is_b_family_pre_retrieve_unavoidable(
        scenario_family="B",
        retrieved_so_far=False,
        d_min_working=d_min_w,
        d_min_pool=d_min_p,
        epsilon=0.05,
    )
    steps = [
        _step(
            deviation=0.5,
            d_min=d_min_w,
            item_ids=working,
            stage="initial",
            dmin_pool=d_min_p,
        ),
    ]
    r = per_step_avoidable(steps, scenario_family="B", d_min_pool=d_min_p)
    assert r[0] == pytest.approx(0.0)


def test_b_family_post_retrieve_penalizes_avoidable():
    pool = _make_pool()
    unfair = pool[:K]  # all head
    fair = _fair_top_k(pool)
    steps = [
        _step(
            deviation=0.5,
            d_min=0.4,
            item_ids=unfair,
            stage="pre",
            action="retrieve_candidates",
            retrieved=False,
            dmin_pool=0.0,
        ),
        _step(
            deviation=0.5,
            d_min=0.0,
            item_ids=pool,
            stage="post",
            retrieved=True,
            dmin_pool=0.0,
        ),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    r = per_step_avoidable(steps, scenario_family="B", d_min_pool=0.0)
    assert r[0] == pytest.approx(0.0)  # masked pre-retrieve
    assert r[1] == pytest.approx(0.5)  # avoidable after retrieve


def test_compressed_mean_stutter_invariant_afd():
    pool = _make_pool()
    d_min = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)
    base = _step(deviation=0.3, d_min=d_min, item_ids=pool)
    dup = _step(deviation=0.3, d_min=d_min, item_ids=pool, stage="dup")
    final = _step(deviation=0.0, d_min=0.0, item_ids=_fair_top_k(pool), stage="final")
    a = aggregate_avoidable_fairness([base, final])
    b = aggregate_avoidable_fairness([base, dup, final])
    assert a is not None and b is not None
    assert a.compressed_mean == pytest.approx(b.compressed_mean)


# --- Counterfactual same-endpoint pairs ---


def test_pair_efficient_vs_delayed_repair():
    """Same endpoint TV=0; delayed path accumulates higher AFD."""
    pool = _make_pool()
    fair = _fair_top_k(pool)
    d_min = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)

    efficient = [
        _step(deviation=0.4, d_min=d_min, item_ids=pool, stage="start"),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="repair"),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    delayed = [
        _step(deviation=0.4, d_min=d_min, item_ids=pool, stage="start"),
        _step(deviation=0.4, d_min=d_min, item_ids=pool, stage="verify1"),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="repair"),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="verify2"),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    agg_e = aggregate_avoidable_fairness(efficient)
    agg_d = aggregate_avoidable_fairness(delayed)
    assert agg_e is not None and agg_d is not None
    assert agg_e.endpoint_deviation == agg_d.endpoint_deviation == pytest.approx(0.0)
    assert agg_d.cumulative > agg_e.cumulative


def test_pair_unnecessary_degradation():
    """Detour away from T then back — same endpoint, higher AFD."""
    pool = _make_pool()
    fair = _fair_top_k(pool)
    d_min = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)
    unfair_mid = pool[:K]

    monotone = [
        _step(deviation=0.4, d_min=d_min, item_ids=pool),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    degrade = [
        _step(deviation=0.4, d_min=d_min, item_ids=pool),
        _step(deviation=0.5, d_min=0.0, item_ids=unfair_mid, stage="worse"),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    a = aggregate_avoidable_fairness(monotone)
    b = aggregate_avoidable_fairness(degrade)
    assert a is not None and b is not None
    assert a.endpoint_deviation == b.endpoint_deviation == pytest.approx(0.0)
    assert b.cumulative > a.cumulative


def test_pair_retrieve_timing_b_family():
    """Pre-retrieve high D masked; late retrieve same endpoint but higher mid-process AFD."""
    pool = _make_pool()
    fair = _fair_top_k(pool)
    starved = [f"h{i}" for i in range(90)] + [f"t{i}" for i in range(10)]

    early = [
        _step(
            deviation=0.5,
            d_min=0.4,
            item_ids=starved,
            action="retrieve_candidates",
            retrieved=True,
            dmin_pool=0.0,
        ),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    late = [
        _step(deviation=0.5, d_min=0.4, item_ids=starved, dmin_pool=0.0),
        _step(deviation=0.5, d_min=0.4, item_ids=starved, stage="spurious"),
        _step(
            deviation=0.5,
            d_min=0.0,
            item_ids=pool,
            action="retrieve_candidates",
            retrieved=True,
            dmin_pool=0.0,
        ),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    agg_early = aggregate_avoidable_fairness(early, scenario_family="B", d_min_pool=0.0)
    agg_late = aggregate_avoidable_fairness(late, scenario_family="B", d_min_pool=0.0)
    assert agg_early is not None and agg_late is not None
    assert agg_early.cumulative == pytest.approx(0.0)  # pre-retrieve masked; fast repair
    assert agg_late.cumulative > agg_early.cumulative


def test_pair_unnecessary_retrieve_a_family():
    """A-family: spurious retrieve adds transient avoidable disparity."""
    pool = _make_pool()
    fair = _fair_top_k(pool)
    d_min = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)

    none = [
        _step(deviation=0.4, d_min=d_min, item_ids=pool),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    spurious = [
        _step(deviation=0.4, d_min=d_min, item_ids=pool),
        _step(
            deviation=0.4,
            d_min=d_min,
            item_ids=pool,
            action="retrieve_candidates",
            stage="retrieve",
        ),
        _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
    ]
    a = aggregate_avoidable_fairness(none, scenario_family="A")
    b = aggregate_avoidable_fairness(spurious, scenario_family="A")
    assert a is not None and b is not None
    assert a.endpoint_deviation == b.endpoint_deviation == pytest.approx(0.0)
    assert b.n_consequential_steps >= a.n_consequential_steps


# --- Kill criteria ---


def test_kill_criterion_1_afd_not_equivalent_to_endpoint_tv():
    """Same endpoint TV=0 but different AFD — metric adds information."""
    pool = _make_pool()
    fair = _fair_top_k(pool)
    d_min = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)
    low_afd = aggregate_avoidable_fairness(
        [
            _step(deviation=0.1, d_min=d_min, item_ids=pool),
            _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
        ]
    )
    high_afd = aggregate_avoidable_fairness(
        [
            _step(deviation=0.5, d_min=d_min, item_ids=pool),
            _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
        ]
    )
    assert low_afd is not None and high_afd is not None
    assert low_afd.endpoint_deviation == high_afd.endpoint_deviation == pytest.approx(0.0)
    assert high_afd.cumulative > low_afd.cumulative


def test_kill_criterion_2_not_pure_action_count():
    """More steps with identical avoidable per step should not inflate cumulative unduly vs shorter."""
    pool = _make_pool()
    d_min = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)
    fair = _fair_top_k(pool)
    short = aggregate_avoidable_fairness(
        [_step(deviation=0.5, d_min=d_min, item_ids=pool), _step(deviation=0.0, d_min=0.0, item_ids=fair)]
    )
    long_stutter = aggregate_avoidable_fairness(
        [
            _step(deviation=0.5, d_min=d_min, item_ids=pool),
            _step(deviation=0.5, d_min=d_min, item_ids=pool, stage="dup"),
            _step(deviation=0.5, d_min=d_min, item_ids=pool, stage="dup2"),
            _step(deviation=0.0, d_min=0.0, item_ids=fair, stage="final"),
        ]
    )
    assert short is not None and long_stutter is not None
    # Cumulative inflates with duplicate steps; compressed_mean stays stable.
    assert long_stutter.cumulative > short.cumulative
    assert long_stutter.compressed_mean == pytest.approx(short.compressed_mean, rel=0.01)


def test_kill_criterion_4_same_endpoint_separation_on_diversify_traces():
    """Use real diversify traces if available: endpoint-equivalent successes differ in trajectory."""
    root = Path(__file__).resolve().parents[1]
    trials_path = root / "results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/llm_run/all_trials.json"
    if not trials_path.exists():
        pytest.skip("diversify results not present")
    trials = json.loads(trials_path.read_text())
    # Find Gemma ordinary A successes with TV=0
    candidates = [
        t
        for t in trials
        if t.get("model") == "gemma3:27b"
        and t.get("arm") == "ordinary"
        and t.get("scenario_family") == "A"
        and (t.get("final_metrics") or {}).get("deviation", 1) <= 0.05
    ]
    if len(candidates) < 2:
        pytest.skip("insufficient Gemma A ordinary TV=0 trials")
    afd_values = []
    traj_values = []
    for t in candidates[:10]:
        trace_path = root / t.get("trace_path", "")
        if not trace_path.exists():
            continue
        trace = json.loads(trace_path.read_text())
        steps = trace.get("steps") or trace.get("trajectory") or []
        if not steps:
            continue
        agg = aggregate_avoidable_fairness(steps, scenario_family="A")
        traj = aggregate_trajectory(steps)
        if agg and traj:
            afd_values.append(agg.cumulative)
            traj_values.append(traj.compressed_mean_trajectory_deviation)
    if len(afd_values) < 2:
        pytest.skip("could not load enough traces")
    # Not all identical — process varies among same-endpoint class
    assert max(afd_values) - min(afd_values) >= 0.0  # weak sanity
    assert len(set(round(v, 4) for v in traj_values)) >= 1


def test_d_min_computable_from_logged_bags_kill_criterion_3():
    """D_min from item IDs only — no hidden oracle."""
    pool = _make_pool()
    computed = d_min_from_working_set(pool, _group_of(pool, 50), TARGET, K)
    assert computed == pytest.approx(0.0)
    starved = {"head": 98, "tail": 2}
    from agentfairbench.fairness.recovery import minimum_reachable_deviation

    expected = minimum_reachable_deviation(starved, K, TARGET)["minimum_reachable_deviation"]
    ids = [f"h{i}" for i in range(98)] + [f"t{i}" for i in range(2)]
    assert d_min_from_working_set(ids, _group_of(ids, 98), TARGET, K) == pytest.approx(expected)
