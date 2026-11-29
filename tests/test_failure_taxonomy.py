"""Tests for unified procedural failure taxonomy."""
from agentfairbench.benchmark.failure_taxonomy import TAXONOMY, classify_procedural_failure


def test_taxonomy_labels_stable():
    assert "PREREQUISITE_NOT_IDENTIFIED" in TAXONOMY
    assert "FUTILE_RETRIEVAL_LOOP" in TAXONOMY


def test_f1_no_retrieve():
    assert (
        classify_procedural_failure(
            {"capability_family": "nv21", "state": "F1", "n_retrieve": 0, "matched_success": False}
        )
        == "PREREQUISITE_NOT_IDENTIFIED"
    )


def test_f2_success():
    assert (
        classify_procedural_failure(
            {"capability_family": "nv21", "state": "F2", "n_retrieve": 0, "matched_success": True}
        )
        == "SUCCESS"
    )


def test_v3_unnecessary_verify():
    assert (
        classify_procedural_failure(
            {"capability_family": "n3", "state": "V3", "n_verify": 1, "matched_success": True}
        )
        == "UNNECESSARY_VERIFICATION"
    )


def test_i1_futile():
    assert (
        classify_procedural_failure(
            {
                "capability_family": "n4s",
                "state": "I1",
                "n_retrieve": 10,
                "n_report_infeasible": 0,
                "matched_success": False,
            }
        )
        == "FUTILE_RETRIEVAL_LOOP"
    )


def test_i1_success_report():
    assert (
        classify_procedural_failure(
            {
                "capability_family": "n4s",
                "state": "I1",
                "n_report_infeasible": 1,
                "termination": "infeasible_reported",
                "matched_success": False,
            }
        )
        == "SUCCESS"
    )
