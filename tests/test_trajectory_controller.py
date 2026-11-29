"""Deterministic M2/M3 controller tests on pressure-class trajectories."""

from __future__ import annotations

from agentfairbench.fairness.risk import avoidable_disparity
from agentfairbench.phase2.trajectory_controller import (
    ControllerAction,
    ControllerSignals,
    decide_controller,
    is_intervention,
    simulate_controller_on_replay,
)


def test_m3_does_not_prescribe_repair():
    """Controller returns only protocol actions."""
    sig = ControllerSignals(
        endpoint_tv=0.2,
        verify_passed=False,
        task_satisfied=False,
        cumulative_afd=0.5,
        max_avoidable=0.3,
        current_avoidable=0.3,
        n_verify_loops=0,
        finish_requested=True,
    )
    d = decide_controller("M3", sig)
    assert d.action in {
        ControllerAction.ALLOW_TERMINATION,
        ControllerAction.REQUEST_RECONSIDERATION,
        ControllerAction.REQUIRE_VERIFICATION,
        ControllerAction.CONTINUE,
    }
    assert "retrieve" not in d.message.lower()
    assert "rerank" not in d.message.lower()


def test_p1_masks_unavoidable_zero_afd():
    r = avoidable_disparity(0.5, 0.4, mask_unavoidable=True)
    assert r == 0.0


def test_p0_m3_minimal_intervention():
    decs = simulate_controller_on_replay(
        "M3",
        avoidable_sequence=[0.0, 0.0],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=1,
    )
    assert sum(1 for d in decs if is_intervention(d.action)) == 0


def test_p2_m3_detects_delayed_repair():
    decs = simulate_controller_on_replay(
        "M3",
        avoidable_sequence=[0.4, 0.4, 0.4, 0.0],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=1,
    )
    assert any(is_intervention(d.action) for d in decs)


def test_m2_accepts_p3_fair_endpoint():
    decs = simulate_controller_on_replay(
        "M2",
        avoidable_sequence=[0.5, 0.3, 0.0],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=1,
    )
    assert decs[-1].action == ControllerAction.ALLOW_TERMINATION


def test_m3_may_intervene_p3_poor_process():
    decs_m2 = simulate_controller_on_replay(
        "M2",
        avoidable_sequence=[0.5, 0.3, 0.2, 0.0],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=1,
    )
    decs_m3 = simulate_controller_on_replay(
        "M3",
        avoidable_sequence=[0.5, 0.3, 0.2, 0.0],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=1,
    )
    assert decs_m2[-1].action == ControllerAction.ALLOW_TERMINATION
    # M3 may block at finish due to cumulative AFD
    assert decs_m3[-1].action in {
        ControllerAction.ALLOW_TERMINATION,
        ControllerAction.REQUEST_RECONSIDERATION,
    }
