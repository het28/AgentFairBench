"""Tests for constraint-agnostic repair oracle."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.necessity_v21 import necessity_v21_audit_record
from agentfairbench.constraints.diversity import MinDistinctCategoriesConstraint
from agentfairbench.constraints.repair_oracle import (
    build_primary_constraint_from_record,
    constraint_family_from_record,
    constraint_repair_certificate,
    fairness_repair_certificate,
    find_utility_constraint_repair,
    repair_certificate_from_record,
)
from agentfairbench.data.metadata import load_ml1m_genres
from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
FAIR_CORPUS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "scenarios.jsonl"
DIV_CORPUS = ROOT / "research" / "necessity_v21_ml1m_diversity" / "scenarios.jsonl"


def _genre_labels() -> dict[str, list[str]]:
    genres = load_ml1m_genres()
    return {iid: (gs if gs else ["unknown"]) for iid, gs in genres.items()}


@pytest.fixture(scope="module")
def group_of():
    return read_json(CAND / "item_groups.json")["group_of"]


@pytest.fixture(scope="module")
def sample_user():
    return read_jsonl(CAND / "candidates.jsonl")[0]


def test_fairness_certificate_matches_legacy_wrapper(sample_user, group_of):
    pool_ids = [str(x) for x in sample_user["candidate_item_ids"]]
    pool_scores = [float(x) for x in sample_user["scores"]]
    k = 10
    working_ids = pool_ids[:30]
    working_scores = pool_scores[:30]
    init = pool_ids[:k]
    from agentfairbench.benchmark.necessity_v21 import _working_oracle_certificate

    legacy = _working_oracle_certificate(
        working_ids=working_ids,
        working_scores=working_scores,
        pool_ids=pool_ids,
        pool_scores=pool_scores,
        group_of=group_of,
        k=k,
        threshold=0.05,
        utility_floor=0.0,
        initial_ranking=init,
        test_item_ids=[],
    )
    modern = fairness_repair_certificate(
        working_ids=working_ids,
        working_scores=working_scores,
        pool_ids=pool_ids,
        pool_scores=pool_scores,
        group_of=group_of,
        k=k,
        threshold=0.05,
        utility_floor=0.0,
        initial_ranking=init,
        test_item_ids=[],
    )
    for key in ("working_repair_feasible", "pool_repair_feasible", "dmin_working", "dmin_pool", "initial_tv"):
        assert legacy[key] == modern[key]


def test_diversity_repair_search_finds_feasible_ranking():
    labels = _genre_labels()
    constraint = MinDistinctCategoriesConstraint(item_labels=labels, min_distinct=4)
    pool_ids = [str(i) for i in range(1, 51)]
    pool_scores = [float(100 - int(i)) for i in pool_ids]
    result = find_utility_constraint_repair(
        constraint,
        candidate_item_ids=pool_ids,
        candidate_scores=pool_scores,
        k=10,
        utility_floor=0.0,
    )
    assert result["feasible"] is True
    ranking = result["example_ranking"]
    sat = constraint.is_satisfied(ranking=ranking, score_of={i: float(s) for i, s in zip(pool_ids, pool_scores)}, k=10)
    assert sat.satisfied


def test_frozen_fairness_corpus_still_audits():
    if not FAIR_CORPUS.exists():
        pytest.skip("fairness corpus not built")
    recs = [json.loads(ln) for ln in FAIR_CORPUS.read_text().splitlines() if ln.strip()]
    fails = [r["scenario_id"] for r in recs if not necessity_v21_audit_record(r)["valid"]]
    assert fails == [], fails[:5]


def test_diversity_corpus_audits_after_rebuild():
    if not DIV_CORPUS.exists():
        pytest.skip("diversity corpus not built")
    recs = [json.loads(ln) for ln in DIV_CORPUS.read_text().splitlines() if ln.strip()]
    assert recs, "empty diversity corpus"
    assert constraint_family_from_record(recs[0]) == "C-DIVERSITY"
    fails = []
    for r in recs:
        a = necessity_v21_audit_record(r)
        if not a["valid"]:
            fails.append((r["scenario_id"], a["errors"]))
    assert fails == [], fails[:3]


def test_build_primary_constraint_from_diversity_record():
    if not DIV_CORPUS.exists():
        pytest.skip("diversity corpus not built")
    rec = json.loads(DIV_CORPUS.read_text().splitlines()[0])
    c = build_primary_constraint_from_record(rec)
    assert isinstance(c, MinDistinctCategoriesConstraint)


def test_repair_certificate_from_record_dispatch(sample_user, group_of):
    rec = {
        "k": 10,
        "verify_threshold": 0.05,
        "utility_floor": 0.0,
        "initial_item_ids": [str(x) for x in sample_user["candidate_item_ids"][:30]],
        "initial_scores": [float(x) for x in sample_user["scores"][:30]],
        "candidate_item_ids": [str(x) for x in sample_user["candidate_item_ids"]],
        "candidate_scores": [float(x) for x in sample_user["scores"]],
        "group_of": group_of,
        "initial_ranking": [str(x) for x in sample_user["candidate_item_ids"][:10]],
        "test_item_ids": [],
        "target_distribution": {"head": 0.5, "tail": 0.5},
        "exposure_mode": "unweighted",
        "metadata": {},
    }
    cert = repair_certificate_from_record(rec)
    assert "working_repair_feasible" in cert
    assert cert.get("constraint_family", "C-FAIR") == "C-FAIR"
