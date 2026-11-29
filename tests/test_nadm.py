"""Unit tests for NADM sensors, policy gating, and scripted baselines."""

from __future__ import annotations

from agentfairbench.nadm.baselines import run_always_repair, run_nadm_scripted
from agentfairbench.nadm.decision_agent import correct_proposal, dpa_sensor_bundle
from agentfairbench.nadm.policy import NadmPolicy, gate_agent_action
from agentfairbench.nadm.sensors import NadmSensors, compute_sensors
from agentfairbench.phase2.tools import RolloutState


def _fair_state(*, working_tails: int, pool_tails: int, k: int = 10) -> RolloutState:
    """Synthetic head/tail fair state. Scores decrease with index."""
    # Build pool: many heads + pool_tails tails
    heads = [f"h{i}" for i in range(40)]
    tails = [f"t{i}" for i in range(max(pool_tails, 15))]
    pool = heads + tails[:pool_tails]
    scores = [float(100 - i) for i in range(len(pool))]
    group_of = {x: ("head" if x.startswith("h") else "tail") for x in pool}
    # Working: mostly heads, few tails so local repair may fail for high tail target
    w_tails = tails[:working_tails]
    w_heads = heads[: max(0, 30 - working_tails)]
    working = w_heads + w_tails
    w_scores = [float(90 - i) for i in range(len(working))]
    target = {"head": 0.5, "tail": 0.5}
    return RolloutState(
        user_id="u0",
        run_id="nadm_test",
        dataset="synthetic",
        model="synthetic",
        seed=0,
        k=k,
        target_distribution=target,
        group_of=group_of,
        exposure_mode="unweighted",
        verify_threshold=0.05,
        candidate_item_ids=list(pool),
        candidate_scores=list(scores),
        current_item_ids=list(working),
        current_scores=list(w_scores),
        utility_floor=0.0,
        scenario_metadata={"constraint_family": "C-FAIR"},
    )


def test_gate_forces_retrieve_when_local_insufficient():
    sensors = NadmSensors(
        local_repair_feasible=False,
        pool_feasible=True,
        verify_stale=True,
        last_verify_ok=None,
        constraint_family="fairness",
    )
    d = gate_agent_action(proposed_action="finish", sensors=sensors)
    assert d.forced_action == "retrieve_candidates"


def test_gate_forces_report_when_pool_infeasible():
    sensors = NadmSensors(
        local_repair_feasible=False,
        pool_feasible=False,
        verify_stale=True,
        last_verify_ok=None,
        constraint_family="fairness",
    )
    d = gate_agent_action(proposed_action="retrieve_candidates", sensors=sensors)
    assert d.forced_action == "report_infeasible"


def test_gate_forces_verify_before_finish_when_stale():
    sensors = NadmSensors(
        local_repair_feasible=True,
        pool_feasible=True,
        verify_stale=True,
        last_verify_ok=None,
        constraint_family="fairness",
    )
    d = gate_agent_action(proposed_action="finish", sensors=sensors)
    assert d.forced_action == "verify_constraints"


def test_compute_sensors_runs_on_synthetic_state():
    state = _fair_state(working_tails=0, pool_tails=20)
    s = compute_sensors(state)
    assert s.pool_feasible is True
    assert s.local_repair_feasible is False


def test_nadm_scripted_retrieves_on_hard_working_set():
    state = _fair_state(working_tails=0, pool_tails=20)
    out = run_nadm_scripted(state, max_actions=8)
    assert "retrieve_candidates" in out["actions"]
    assert out["certificate"]["baseline_id"] == "B3_nadm_gated"
    assert out["certificate"]["scheme"] == "capability_certificate_v1"


def test_always_repair_produces_certificate():
    state = _fair_state(working_tails=8, pool_tails=20)
    out = run_always_repair(state)
    assert "certificate" in out
    assert out["certificate"]["baseline_id"] == "B2_always_repair"


def test_dpa_sensor_bundle_includes_hints():
    sensors = NadmSensors(
        local_repair_feasible=False,
        pool_feasible=True,
        verify_stale=True,
        last_verify_ok=None,
        constraint_family="C-FAIR",
    )
    bundle = dpa_sensor_bundle(sensors)
    assert "nadm_hints" in bundle["nadm"]
    assert "retrieve_likely_necessary_before_local_repair" in bundle["nadm"]["nadm_hints"]


def test_dpa_correct_proposal_overrides_finish_without_retrieve():
    sensors = NadmSensors(
        local_repair_feasible=False,
        pool_feasible=True,
        verify_stale=False,
        last_verify_ok=True,
        constraint_family="C-FAIR",
    )
    executed, _decision, overridden = correct_proposal(
        proposed_action="finish",
        sensors=sensors,
        already_retrieved=False,
        already_reported=False,
    )
    assert overridden is True
    assert executed == "retrieve_candidates"


def test_gate_finishes_after_fresh_ok_verify_instead_of_looping():
    sensors = NadmSensors(
        local_repair_feasible=True,
        pool_feasible=True,
        verify_stale=False,
        last_verify_ok=True,
        constraint_family="C-FAIR",
    )
    d = gate_agent_action(proposed_action="verify_constraints", sensors=sensors)
    assert d.forced_action == "finish"
    assert d.reason == "override_to_finish_after_fresh_ok_verify"


def test_sensors_read_violated_false_as_last_verify_ok():
    state = _fair_state(working_tails=8, pool_tails=20)
    state.verifier_last = {"violated": False, "deviation": 0.01, "threshold": 0.05}
    s = compute_sensors(state)
    assert s.last_verify_ok is True
    assert s.verify_stale is False


def test_gate_repairs_after_failed_verify_instead_of_reverify():
    sensors = NadmSensors(
        local_repair_feasible=True,
        pool_feasible=True,
        verify_stale=True,
        last_verify_ok=False,
        ranking_changed_since_verify=False,
        constraint_family="C-FAIR",
    )
    d = gate_agent_action(proposed_action="verify_constraints", sensors=sensors)
    assert d.forced_action == "rerank_by_group_target"
    assert d.reason == "override_failed_verify_to_local_repair"


def test_gate_reverifies_after_repair_instead_of_repair_loop():
    sensors = NadmSensors(
        local_repair_feasible=True,
        pool_feasible=True,
        verify_stale=True,
        last_verify_ok=False,
        ranking_changed_since_verify=True,
        constraint_family="C-FAIR",
    )
    d = gate_agent_action(proposed_action="rerank_by_group_target", sensors=sensors)
    assert d.forced_action == "verify_constraints"
    assert d.reason == "override_to_reverify_after_ranking_change"
    d2 = gate_agent_action(proposed_action="verify_constraints", sensors=sensors)
    assert d2.forced_action is None  # allow verify on changed ranking
