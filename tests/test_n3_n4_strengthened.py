"""Tests for N3 solvability and N4 strengthened construct."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.infeasibility_v4_strengthened import (
    STATE_I1,
    STATE_I2,
    STATE_I3,
    collect_n4_strengthened,
    n4s_audit_record,
)
from agentfairbench.benchmark.n3_solvability import run_n3_ladder
from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
N3_CORPUS = ROOT / "results" / "challenges" / "verification_necessity_v3" / "ml1m" / "sasrec" / "pilot_corpus" / "scenarios.jsonl"


@pytest.fixture(scope="module")
def group_of():
    return read_json(CAND / "item_groups.json")["group_of"]


@pytest.fixture(scope="module")
def users():
    return read_jsonl(CAND / "candidates.jsonl")


def test_n3_ladder_construct_valid():
    if not N3_CORPUS.exists():
        pytest.skip("n3 pilot corpus missing")
    recs = [json.loads(ln) for ln in N3_CORPUS.read_text().splitlines() if ln.strip()]
    result = run_n3_ladder(recs)
    assert result["gates"]["A0_pass"]
    assert result["gates"]["A1_pass"]
    assert result["gates"]["A2_pass"]
    assert result["construct_classification"] == "CONSTRUCT_VALID"


def test_n4s_collect_and_audit(group_of, users):
    corpus = ROOT / "results/challenges/infeasibility_v4_strengthened/ml1m/sasrec/scenarios.jsonl"
    if corpus.exists():
        import json

        recs = [json.loads(ln) for ln in corpus.read_text().splitlines() if ln.strip()]
        by = {}
        for r in recs:
            st = (r.get("metadata") or {}).get("n4_strengthened_state")
            by.setdefault(st, []).append(r)
        for st in (STATE_I1, STATE_I2, STATE_I3):
            assert len(by.get(st, [])) >= 1
            for rec in by[st][:3]:
                assert n4s_audit_record(rec)["valid"]
        return
    collected = collect_n4_strengthened(users[:200], group_of, seed=42, max_per_state=2, max_user_scan=200)
    for st in (STATE_I1, STATE_I2, STATE_I3):
        assert len(collected[st]) >= 1, f"missing {st}"
