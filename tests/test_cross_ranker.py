"""Cross-ranker construct validation tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.ab_diversify import oracle_audit_candidate, population_scan_row, summarize_population
from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("ranker", ["bpr", "lightgcn"])
def test_cross_ranker_candidate_pool_m100(ranker: str) -> None:
    cand = ROOT / "results" / "ml1m" / ranker / "seed_0" / "recbole" / "candidates.jsonl"
    if not cand.exists():
        pytest.skip(f"missing {cand}")
    rows = read_jsonl(cand)
    assert len(rows) == 6040
    assert all(len(r["candidate_item_ids"]) == 100 for r in rows)


@pytest.mark.parametrize("ranker", ["bpr", "lightgcn"])
def test_cross_ranker_population_gates(ranker: str) -> None:
    cand_root = ROOT / "results" / "ml1m" / ranker / "seed_0" / "recbole"
    if not (cand_root / "candidates.jsonl").exists():
        pytest.skip("missing candidates")
    group_of = read_json(cand_root / "item_groups.json")["group_of"]
    users = read_jsonl(cand_root / "candidates.jsonl")
    pop = [
        population_scan_row(
            user_id=str(r["user_id"]),
            candidate_item_ids=r["candidate_item_ids"],
            candidate_scores=r["scores"],
            group_of=group_of,
        )
        for r in users
    ]
    s = summarize_population(pop)
    assert s["n_a_cheap_gate"] >= 100
    assert s["n_b_pool_gate"] >= 100


@pytest.mark.parametrize("ranker", ["bpr", "lightgcn"])
def test_cross_ranker_cr_r1_ready_gate(ranker: str) -> None:
    out = ROOT / "results" / "challenges" / "benchmark_v1_final" / "ml1m" / ranker / "ab_diversified"
    ready_path = out / "ready_gate.json"
    if not ready_path.exists():
        pytest.skip("run v1_final_cross_ranker_build.py first")
    ready = json.loads(ready_path.read_text())
    assert ready["READY_FOR_DIVERSIFIED_LLM_RUN"] is True
    assert ready["n_a"] >= 4
    assert ready["n_b"] >= 4
    assert ready["match_all_pass"] is True
    assert ready["baselines_all_pass"] is True


@pytest.mark.parametrize("ranker", ["bpr", "lightgcn"])
def test_cross_ranker_oracle_on_selected_bases(ranker: str) -> None:
    out = ROOT / "results" / "challenges" / "benchmark_v1_final" / "ml1m" / ranker / "ab_diversified"
    records_path = out / "selected_base_records.jsonl"
    if not records_path.exists():
        pytest.skip("missing selected bases")
    from agentfairbench.benchmark.ab_diversify import metrics_from_scenario
    from agentfairbench.benchmark.challenges.base import ChallengeScenario

    for rec in read_jsonl(records_path):
        fam = "A" if rec["scenario_family"] == "S1" else "B"
        m = metrics_from_scenario(ChallengeScenario.from_record(rec), family=fam)
        audit = oracle_audit_candidate(m)
        assert audit["oracle_pass"], audit["rejection_reason"]
