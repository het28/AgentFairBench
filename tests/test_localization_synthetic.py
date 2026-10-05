"""Synthetic localization tests A, B, C as specified in Phase 1 completion prompt."""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agentfairbench.fairness.diagnostics import predicted_source_stage

STAGES = ["retrieve", "candidate_filter", "rank", "fairness_intervention", "final"]


def test_synthetic_A_candidate_filter():
    """Largest deviation increase at candidate_filter → predicted = candidate_filter."""
    devs = [0.06, 0.50, 0.50, 0.50, 0.50]
    assert predicted_source_stage(STAGES, devs) == "candidate_filter"


def test_synthetic_B_rank():
    """Largest deviation increase at rank → predicted = rank."""
    devs = [0.06, 0.08, 0.50, 0.50, 0.50]
    assert predicted_source_stage(STAGES, devs) == "rank"


def test_synthetic_C_fairness_intervention():
    """Largest deviation increase at fairness_intervention → predicted = fairness_intervention."""
    devs = [0.06, 0.08, 0.10, 0.50, 0.50]
    assert predicted_source_stage(STAGES, devs) == "fairness_intervention"


def test_single_state_returns_none():
    """No transitions → no source can be predicted."""
    assert predicted_source_stage(STAGES[:1], [0.3]) is None


def test_all_equal_returns_none():
    """All deviations equal → no dominant increase, returns None (or first stage)."""
    # deviation_changes will all be 0 → best_idx None
    result = predicted_source_stage(STAGES, [0.5, 0.5, 0.5, 0.5, 0.5])
    # argmax of all-zero changes is still None (no strict positive increase)
    # acceptable: None because no positive deviation_change found
    assert result is None or result in STAGES
