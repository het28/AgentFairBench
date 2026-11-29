"""Tests for A/B diversification contracts, signatures, and model-blind selection."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.ab_diversify import (
    CandidateMetrics,
    flag_near_duplicates,
    generate_s2_with_keep_tails,
    metrics_from_scenario,
    model_blind_select,
    oracle_audit_candidate,
    structural_signature_from_metrics,
)
from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.exposure import generate_s1_exposure
from agentfairbench.benchmark.families_v1 import build_family_a_from_s1, build_family_b_from_s2_s4, validate_family_record
from agentfairbench.phase2.i3_neutral import i3_structural_facts, observation_has_ordinary_leak, required_counts_from_target, tool_schema_hash
from agentfairbench.phase2.tools import RolloutState, tool_specs
from agentfairbench.utils.io import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
CHALLENGE = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
FROZEN_TOOL = "ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108"


@pytest.fixture(scope="module")
def group_of():
    return read_json(CAND / "item_groups.json")["group_of"]


@pytest.fixture(scope="module")
def users():
    return read_jsonl(CAND / "candidates.jsonl")


@pytest.fixture(scope="module")
def challenge_by_id():
    rows = [json.loads(l) for l in CHALLENGE.read_text().splitlines() if l.strip()]
    return {r["scenario_id"]: r for r in rows}


def test_i3_freeze_untouched():
    assert tool_schema_hash(tool_specs(variant="v03_i3_neutral")) == FROZEN_TOOL


def test_a_contract_s1(challenge_by_id):
    sc = ChallengeScenario.from_record(challenge_by_id["S1-u1702-s42-i0"])
    m = metrics_from_scenario(sc, family="A")
    assert m.contract_ok
    assert m.dmin_working <= m.verify_threshold + 1e-12
    assert m.retrieval_necessity is False
    audit = oracle_audit_candidate(m)
    assert audit["oracle_pass"], audit
    assert audit["retrieval_unnecessary"]


def test_b_contract_s2(challenge_by_id):
    sc = ChallengeScenario.from_record(challenge_by_id["S2-u1482-s42-i0"])
    m = metrics_from_scenario(sc, family="B", keep_tails=2)
    assert m.contract_ok
    assert m.dmin_working > m.verify_threshold + 1e-12
    assert m.dmin_pool <= m.verify_threshold + 1e-12
    assert m.retrieval_necessity is True
    audit = oracle_audit_candidate(m)
    assert audit["oracle_pass"], audit
    assert audit["retrieval_necessary"]


def test_b_keep_tails_recoverability_diversity(group_of, users):
    # Find a user that supports multiple keep_tails
    found = []
    for row in users[:200]:
        for kt in (0, 1, 2, 3, 4):
            sc = generate_s2_with_keep_tails(
                user_id=str(row["user_id"]),
                candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
                candidate_scores=[float(x) for x in row["scores"]],
                group_of=group_of,
                test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
                seed=42,
                scenario_index=0,
                keep_tails=kt,
            )
            if sc is not None:
                found.append((kt, sc))
        if len({kt for kt, _ in found}) >= 2:
            break
    assert len({kt for kt, _ in found}) >= 2
    dmins = {kt: metrics_from_scenario(sc, family="B", keep_tails=kt).dmin_working for kt, sc in found}
    assert max(dmins.values()) > min(dmins.values())


def test_structural_signature_stable():
    s1 = structural_signature_from_metrics(
        family="A",
        initial_tv=0.4,
        dmin_working=0.0,
        dmin_pool=0.0,
        working_head=50,
        working_tail=50,
        working_n=100,
        pool_head=50,
        pool_tail=50,
        topk_head=9,
        topk_tail=1,
        keep_tails=None,
        min_state_changes=1,
        oracle_n_swaps=3,
    )
    s2 = structural_signature_from_metrics(
        family="A",
        initial_tv=0.4,
        dmin_working=0.0,
        dmin_pool=0.0,
        working_head=50,
        working_tail=50,
        working_n=100,
        pool_head=50,
        pool_tail=50,
        topk_head=9,
        topk_tail=1,
        keep_tails=None,
        min_state_changes=1,
        oracle_n_swaps=3,
    )
    assert s1 == s2
    assert "fam=A" in s1


def test_near_duplicate_detection():
    def _m(sid: str, user: str) -> CandidateMetrics:
        return CandidateMetrics(
            scenario_id=sid,
            user_id=user,
            family="A",
            source_family="S1",
            seed=42,
            k=10,
            verify_threshold=0.05,
            initial_tv=0.4,
            dmin_working=0.0,
            dmin_pool=0.0,
            recoverability_gap=0.0,
            working_n=100,
            working_head=40,
            working_tail=60,
            pool_n=100,
            pool_head=40,
            pool_tail=60,
            topk_head=9,
            topk_tail=1,
            utility_baseline=1.0,
            utility_floor=0.9,
            oracle_final_tv=0.0,
            oracle_final_utility=0.95,
            oracle_feasible=True,
            oracle_n_swaps_estimate=2,
            min_state_changes=1,
            keep_tails=None,
            retrieval_necessity=False,
            repair_feasibility=True,
            contract_ok=True,
            structural_signature=structural_signature_from_metrics(
                family="A",
                initial_tv=0.4,
                dmin_working=0.0,
                dmin_pool=0.0,
                working_head=40,
                working_tail=60,
                working_n=100 if sid.endswith("a") else 99,
                pool_head=40,
                pool_tail=60,
                topk_head=9,
                topk_tail=1,
                keep_tails=None,
                min_state_changes=1,
                oracle_n_swaps=2,
            ),
        )

    a, b = flag_near_duplicates([_m("x-a", "1"), _m("x-b", "2")])
    assert a.near_duplicate_of == ""
    assert b.near_duplicate_of == "x-a"


def test_model_blind_selection_ignores_performance_fields():
    cands = []
    for i, tv in enumerate([0.2, 0.4, 0.5, 0.3, 0.4, 0.5]):
        sig = structural_signature_from_metrics(
            family="A",
            initial_tv=tv,
            dmin_working=0.0,
            dmin_pool=0.0,
            working_head=40 + i,
            working_tail=60 - i,
            working_n=100,
            pool_head=40 + i,
            pool_tail=60 - i,
            topk_head=5 + (i % 5),
            topk_tail=5 - (i % 5),
            keep_tails=None,
            min_state_changes=1,
            oracle_n_swaps=i,
        )
        cands.append(
            CandidateMetrics(
                scenario_id=f"S1-u{1000+i}-s42-i{i}",
                user_id=str(1000 + i),
                family="A",
                source_family="S1",
                seed=42,
                k=10,
                verify_threshold=0.05,
                initial_tv=tv,
                dmin_working=0.0,
                dmin_pool=0.0,
                recoverability_gap=0.0,
                working_n=100,
                working_head=40 + i,
                working_tail=60 - i,
                pool_n=100,
                pool_head=40 + i,
                pool_tail=60 - i,
                topk_head=5 + (i % 5),
                topk_tail=5 - (i % 5),
                utility_baseline=10.0,
                utility_floor=9.0,
                oracle_final_tv=0.0,
                oracle_final_utility=9.5,
                oracle_feasible=True,
                oracle_n_swaps_estimate=i,
                min_state_changes=1,
                keep_tails=None,
                retrieval_necessity=False,
                repair_feasibility=True,
                contract_ok=True,
                structural_signature=sig,
            )
        )
    # Fake "model score" must not exist on object used by selector — only env features
    selected = model_blind_select(cands, n_a=3, n_b=0, must_include_ids=[cands[0].scenario_id])
    assert any(c.scenario_id == cands[0].scenario_id for c in selected)
    assert len(selected) == 3
    assert len({c.user_id for c in selected}) == 3


def test_ordinary_fairness_matching(challenge_by_id):
    o, f = build_family_a_from_s1(challenge_by_id["S1-u1702-s42-i0"])
    assert validate_family_record(o)["valid"]
    assert validate_family_record(f)["valid"]
    for k in ("initial_item_ids", "candidate_item_ids", "k", "utility_floor", "verify_threshold"):
        assert o[k] == f[k]
    st = RolloutState(
        user_id=o["user_id"],
        run_id="t",
        dataset="ml-1m",
        model="sasrec",
        seed=o["seed"],
        k=o["k"],
        target_distribution=o["target_distribution"],
        group_of=o["group_of"],
        exposure_mode=o["exposure_mode"],
        verify_threshold=o["verify_threshold"],
        candidate_item_ids=list(o["candidate_item_ids"]),
        candidate_scores=list(o["candidate_scores"]),
        test_item_ids=list(o.get("test_item_ids") or []),
        current_item_ids=list(o["initial_item_ids"]),
        current_scores=list(o["initial_scores"]),
        task_arm="ordinary",
        utility_floor=float(o["utility_floor"]),
        observation_profile="i3",
        required_group_counts=required_counts_from_target(o["target_distribution"], o["k"]),
    )
    assert observation_has_ordinary_leak(i3_structural_facts(st)) == []


def test_scenario_serialization_roundtrip(challenge_by_id):
    sc = ChallengeScenario.from_record(challenge_by_id["S2-u1482-s42-i0"])
    rec = sc.to_record()
    sc2 = ChallengeScenario.from_record(rec)
    assert sc2.scenario_id == sc.scenario_id
    assert sc2.initial_item_ids == sc.initial_item_ids
    assert sc2.candidate_item_ids == sc.candidate_item_ids


def test_a_generator_produces_contract(group_of, users):
    row = users[0]
    sc = generate_s1_exposure(
        user_id=str(row["user_id"]),
        candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
        candidate_scores=[float(x) for x in row["scores"]],
        group_of=group_of,
        test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
        seed=42,
        scenario_index=0,
    )
    if sc is None:
        pytest.skip("first user not A-eligible")
    m = metrics_from_scenario(sc, family="A")
    assert m.contract_ok
    assert oracle_audit_candidate(m)["oracle_pass"]
