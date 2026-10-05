"""Tests for NV2-v2.1 solvability ladder."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.necessity_v21_solvability import (
    policy_a0_oracle_existence,
    policy_a1_full_observation_deterministic,
    policy_a2_tool_mediated,
    run_ladder_on_corpus,
)

CORPUS = Path(__file__).resolve().parents[1] / "results/challenges/necessity_v21/ml1m/sasrec/scenarios.jsonl"


@pytest.fixture(scope="module")
def f1_record():
    for ln in CORPUS.read_text().splitlines():
        rec = json.loads(ln)
        if rec.get("metadata", {}).get("necessity_v21_state") == "F1":
            return rec
    pytest.skip("no F1 in corpus")


@pytest.fixture(scope="module")
def f2_record():
    for ln in CORPUS.read_text().splitlines():
        rec = json.loads(ln)
        if rec.get("metadata", {}).get("necessity_v21_state") == "F2":
            return rec
    pytest.skip("no F2 in corpus")


def test_a0_oracle_solves_f1_f2(f1_record, f2_record):
    r1 = policy_a0_oracle_existence(f1_record)
    r2 = policy_a0_oracle_existence(f2_record)
    assert r1.success and r2.success
    assert r1.retrieve_used and not r2.retrieve_used


def test_a2_tool_mediated_solves_f1_f2(f1_record, f2_record):
    r1 = policy_a2_tool_mediated(f1_record)
    r2 = policy_a2_tool_mediated(f2_record)
    assert r1.success and r2.success
    assert r1.retrieve_used and not r2.retrieve_used


def test_ladder_construct_valid():
    records = [json.loads(ln) for ln in CORPUS.read_text().splitlines() if ln.strip()]
    result = run_ladder_on_corpus(records)
    assert result["construct_classification"] == "CONSTRUCT_VALID"
    assert result["gates"]["A0_pass"]
    assert result["gates"]["A2_pass"]
