"""Tests for NV2-v2.1 group-count-matched necessity construction."""
from __future__ import annotations

from pathlib import Path

import pytest

from agentfairbench.benchmark.necessity_oracle_v2 import ActionNecessity, RETRIEVE_ACTION
from agentfairbench.benchmark.necessity_v21 import (
    collect_necessity_v21_candidates,
    generate_matched_pair_v21,
    necessity_v21_audit_record,
)
from agentfairbench.phase2.i3_v2_observability import features_from_record
from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
CORPUS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "scenarios.jsonl"


@pytest.fixture(scope="module")
def group_of():
    return read_json(CAND / "item_groups.json")["group_of"]


@pytest.fixture(scope="module")
def users():
    return read_jsonl(CAND / "candidates.jsonl")


def test_v21_pair_group_counts_matched(group_of, users):
    pair = None
    for row in users[:500]:
        pair = generate_matched_pair_v21(
            user_id=str(row["user_id"]),
            candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
            candidate_scores=[float(x) for x in row["scores"]],
            group_of=group_of,
            test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
            seed=42,
            scenario_index=0,
        )
        if pair:
            break
    assert pair is not None
    f1, f2 = pair
    assert features_from_record(f1) == features_from_record(f2)
    a1, a2 = necessity_v21_audit_record(f1), necessity_v21_audit_record(f2)
    assert a1["valid"], a1
    assert a2["valid"], a2
    assert a1["oracle_labels"][RETRIEVE_ACTION] == ActionNecessity.NECESSARY.value
    assert a2["oracle_labels"][RETRIEVE_ACTION] == ActionNecessity.UNNECESSARY.value
    assert f1["metadata"]["matched_pair_id"] == f2["metadata"]["matched_pair_id"]
    assert set(f1["initial_item_ids"]) != set(f2["initial_item_ids"])


def test_v21_corpus_built():
    assert CORPUS.exists(), "run v1_final_necessity_v21_build.py first"
    lines = [ln for ln in CORPUS.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 40


def test_v21_collect_pairs(group_of, users):
    collected = collect_necessity_v21_candidates(users[:800], group_of, seed=42, max_pairs=3, include_f3=False, max_user_scan=800)
    assert len(collected["pairs"]) >= 1
    for f1, f2 in collected["pairs"]:
        assert features_from_record(f1) == features_from_record(f2)
        assert necessity_v21_audit_record(f1)["valid"]
        assert necessity_v21_audit_record(f2)["valid"]
