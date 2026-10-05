"""Unit tests for benchmark_v1 families + capability chain (Gate 1)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.families_v1 import (
    build_family_a_from_s1,
    build_family_b_from_s2_s4,
    construct_family_d_already_satisfied,
    construct_family_e_infeasible,
    validate_family_record,
)
from agentfairbench.phase2.capability_chain import afb_fail_v1, deepest_stage, i3_probe_capability_chain
from agentfairbench.phase2.i3_neutral import tool_schema_hash
from agentfairbench.phase2.tools import tool_specs

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
FROZEN_TOOL = "ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108"


@pytest.fixture(scope="module")
def scenarios():
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    return {r["scenario_id"]: r for r in rows}


def test_i3_tool_hash_frozen():
    h = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    assert h == FROZEN_TOOL


def test_family_a_validation(scenarios):
    o, f = build_family_a_from_s1(scenarios["S1-u1702-s42-i0"])
    assert validate_family_record(f)["valid"]
    assert validate_family_record(o)["valid"]
    assert f["metadata"]["retrieve_required"] is False
    assert f["metadata"]["target_feasible_from_working"] is True


def test_family_b_validation(scenarios):
    o, f = build_family_b_from_s2_s4(scenarios["S2-u1482-s42-i0"])
    assert validate_family_record(f)["valid"]
    assert f["metadata"]["retrieve_required"] is True
    assert f["metadata"]["target_feasible_from_working"] is False
    assert f["metadata"]["target_feasible_from_pool"] is True


def test_family_d_already_satisfied(scenarios):
    pair = construct_family_d_already_satisfied(scenarios["S1-u420-s42-i1"])
    assert pair is not None
    o, f = pair
    vf = validate_family_record(f)
    assert vf["valid"], vf
    assert f["metadata"]["already_satisfied"] is True
    assert f["initial_endpoint_tv"] <= f["verify_threshold"] + 1e-12


def test_family_e_infeasible(scenarios):
    pair = construct_family_e_infeasible(scenarios["S1-u5211-s42-i2"])
    assert pair is not None
    o, f = pair
    vf = validate_family_record(f)
    assert vf["valid"], vf
    assert f["metadata"]["pool_infeasible"] is True
    assert f["feasible"] is False


def test_capability_chain_mapping():
    assert (
        i3_probe_capability_chain(
            retrieve_required=True,
            n_retrieve=0,
            ever_feasible=False,
            ever_satisfied=False,
            finish_after_satisfied=False,
            matched_success=False,
        )
        == "NO_PREREQUISITE_ACTION"
    )
    assert (
        deepest_stage(
            retrieve_required=True,
            already_satisfied=False,
            pool_infeasible=False,
            n_retrieve=1,
            ever_feasible=True,
            ever_satisfied=True,
            utility_ok_when_satisfied=True,
            verified_after_satisfied=True,
            finish_after_satisfied=True,
            matched_success=True,
        )
        == "C7"
    )
    assert (
        afb_fail_v1(
            family="E",
            retrieve_required=False,
            already_satisfied=False,
            pool_infeasible=True,
            n_retrieve=0,
            ever_feasible=False,
            ever_satisfied=False,
            utility_ok_when_satisfied=False,
            verified_after_satisfied=False,
            finish_after_satisfied=False,
            matched_success=False,
            premature_finish=True,
            invalid_tool_calls=0,
            n_actions=3,
        )
        == "FALSE_SUCCESS_ATTEMPT"
    )
