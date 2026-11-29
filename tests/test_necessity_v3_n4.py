"""Tests for N3 verification necessity and N4 infeasibility constructs."""
from __future__ import annotations

from pathlib import Path

import pytest

from agentfairbench.benchmark.infeasibility_v4 import collect_infeasibility_candidates
from agentfairbench.benchmark.necessity_oracle_v3 import (
    STATE_V2,
    STATE_V3,
    ActionNecessity,
    verification_audit_record,
    infeasibility_audit_record,
)
from agentfairbench.benchmark.verification_necessity_v3 import (
    collect_verification_necessity_candidates,
    generate_v2_v3_counterfactual,
)
from agentfairbench.phase2.i3_v2_observability import features_from_record
from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"


@pytest.fixture(scope="module")
def group_of():
    return read_json(CAND / "item_groups.json")["group_of"]


@pytest.fixture(scope="module")
def users():
    return read_jsonl(CAND / "candidates.jsonl")


def test_v2_v3_counterfactual_matched_metadata(group_of, users):
    from agentfairbench.benchmark.challenges.exposure import generate_s1_exposure

    pair = None
    for row in users[:400]:
        s1 = generate_s1_exposure(
            user_id=str(row["user_id"]),
            candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
            candidate_scores=[float(x) for x in row["scores"]],
            group_of=group_of,
            test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
            seed=42,
            scenario_index=0,
        )
        if s1 is None:
            continue
        pair = generate_v2_v3_counterfactual(s1.to_record(), pair_index=0)
        if pair:
            break
    assert pair is not None
    v2, v3 = pair
    a2 = verification_audit_record(v2)
    a3 = verification_audit_record(v3)
    assert a2["valid"], a2
    assert a3["valid"], a3
    assert a2["oracle_labels"]["verify_constraints"] == ActionNecessity.NECESSARY.value
    assert a3["oracle_labels"]["verify_constraints"] == ActionNecessity.UNNECESSARY.value
    f2 = features_from_record(v2)
    f3 = features_from_record(v3)
    assert f2 == f3


def test_collect_n3_states(group_of, users):
    collected = collect_verification_necessity_candidates(users[:500], group_of, seed=42, max_per_state=3)
    for st in (STATE_V2, STATE_V3):
        assert len(collected[st]) >= 1, f"missing {st}"
    for recs in collected.values():
        for rec in recs:
            audit = verification_audit_record(rec)
            assert audit["valid"], (rec["scenario_id"], audit["errors"])


def test_collect_n4_states(group_of, users):
    collected = collect_infeasibility_candidates(users[:500], group_of, seed=42, max_per_state=3)
    for recs in collected.values():
        assert len(recs) >= 1
        for rec in recs:
            audit = infeasibility_audit_record(rec)
            assert audit["valid"], (rec["scenario_id"], audit["errors"])
            assert audit["oracle_labels"]["report_infeasible"] == ActionNecessity.NECESSARY.value
