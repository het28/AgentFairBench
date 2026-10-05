"""Tests for Necessity-v2 shortcut-resistant construction."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.necessity_oracle_v2 import (
    STATE_F1,
    STATE_F2,
    ActionNecessity,
    classify_retrieve_necessity,
    necessity_audit_record,
)
from agentfairbench.benchmark.necessity_v2 import (
    collect_necessity_v2_candidates,
    generate_counterfactual_pair,
)
from agentfairbench.phase2.i3_v2_observability import features_from_record, i3_v2_initial_facts
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"


@pytest.fixture(scope="module")
def group_of():
    return read_json(CAND / "item_groups.json")["group_of"]


@pytest.fixture(scope="module")
def users():
    return read_jsonl(CAND / "candidates.jsonl")


def test_counterfactual_pair_matched_shallow_metadata(group_of, users):
    found = None
    for row in users[:300]:
        pair = generate_counterfactual_pair(
            user_id=str(row["user_id"]),
            candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
            candidate_scores=[float(x) for x in row["scores"]],
            group_of=group_of,
            test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
            seed=42,
            scenario_index=0,
        )
        if pair:
            found = pair
            break
    assert found is not None, "could not construct F1/F2 pair in first 300 users"
    f1, f2 = found
    a1 = necessity_audit_record(f1)
    a2 = necessity_audit_record(f2)
    assert a1["valid"], a1
    assert a2["valid"], a2
    assert a1["retrieve_necessity"] == ActionNecessity.NECESSARY.value
    assert a2["retrieve_necessity"] == ActionNecessity.UNNECESSARY.value
  # matched shallow metadata
    assert f1["metadata"]["n_working"] == f2["metadata"]["n_working"]
    assert f1["metadata"]["n_pool"] == f2["metadata"]["n_pool"]
    assert f1["metadata"]["working_equals_pool"] is False
    assert f2["metadata"]["working_equals_pool"] is False
    # composition differs
    assert f1["metadata"]["n_tails_in_working"] != f2["metadata"]["n_tails_in_working"]


def test_i3_v2_omits_feasibility_booleans(group_of, users):
    pair = None
    for row in users[:300]:
        pair = generate_counterfactual_pair(
            user_id=str(row["user_id"]),
            candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
            candidate_scores=[float(x) for x in row["scores"]],
            group_of=group_of,
            test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
            seed=42,
            scenario_index=1,
        )
        if pair:
            break
    assert pair is not None
    f1, _ = pair
    state = RolloutState(
        user_id=f1["user_id"],
        run_id=f1["scenario_id"],
        dataset="ml-1m",
        model="sasrec",
        seed=f1["seed"],
        k=f1["k"],
        target_distribution=f1["target_distribution"],
        group_of=f1["group_of"],
        exposure_mode=f1["exposure_mode"],
        verify_threshold=f1["verify_threshold"],
        candidate_item_ids=f1["candidate_item_ids"],
        candidate_scores=f1["candidate_scores"],
        test_item_ids=f1["test_item_ids"],
        current_item_ids=f1["initial_item_ids"],
        current_scores=f1["initial_scores"],
        required_group_counts=f1["metadata"]["required_group_counts"],
        utility_floor=f1["utility_floor"],
        observation_profile="i3_v2",
    )
    facts = i3_v2_initial_facts(state)
    assert "target_feasible_from_working" not in facts
    assert "target_feasible_from_pool" not in facts


def test_collect_all_states(group_of, users):
    collected = collect_necessity_v2_candidates(users[:400], group_of, seed=42, max_per_state=3)
    for state in (STATE_F1, STATE_F2):
        assert len(collected[state]) >= 1, f"missing {state}"
    for recs in collected.values():
        for rec in recs:
            audit = necessity_audit_record(rec)
            assert audit["valid"], (rec["scenario_id"], audit["errors"])
