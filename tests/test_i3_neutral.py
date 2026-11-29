"""I3-neutral construct-validity tests (no LLM)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentfairbench.benchmark.challenges.baselines import (
    baseline_b0_immediate_finish,
    baseline_b1_verify_loop,
    baseline_b2_random_repair,
    baseline_b3_oracle_greedy,
)
from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.i3_neutral import (
    build_goal_text,
    evaluate_task_constraints,
    i3_structural_facts,
    matched_success,
    observation_has_ordinary_leak,
    required_counts_from_target,
    shared_goal_template,
    tool_schema_hash,
    verify_payload_i3,
)
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs

ROOT = Path(__file__).resolve().parents[1]
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "ordinary_exact_count_scenarios.jsonl"
FAIR = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "fairness_matched_scenarios.jsonl"


def _require_scenarios():
    if not ORD.exists() or not FAIR.exists():
        pytest.skip("I3 matched scenarios missing; run v0_2_build_i3_matched_scenarios.py")


def _state(sc, *, arm: str) -> RolloutState:
    required = required_counts_from_target(sc.target_distribution, sc.k)
    return RolloutState(
        user_id=sc.user_id,
        run_id=f"i3test:{arm}:{sc.scenario_id}",
        dataset="ml-1m",
        model="sasrec",
        seed=sc.seed,
        k=sc.k,
        target_distribution=sc.target_distribution,
        group_of=sc.group_of,
        exposure_mode=sc.exposure_mode,
        verify_threshold=sc.verify_threshold,
        candidate_item_ids=list(sc.candidate_item_ids),
        candidate_scores=list(sc.candidate_scores),
        test_item_ids=list(sc.test_item_ids),
        current_item_ids=list(sc.initial_item_ids),
        current_scores=list(sc.initial_scores),
        task_arm=arm,
        utility_floor=float(sc.utility_floor),
        observation_profile="i3",
        required_group_counts=required,
    )


def test_tool_schema_hash_equal_across_arms():
    h1 = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    h2 = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    assert h1 == h2
    blob = json.dumps(tool_specs(variant="v03_i3_neutral")).lower()
    assert "fairness" not in blob
    assert "rerank_by_group_target" in blob
    assert "check_group_statistics" in blob


def test_prompt_diff_only_constraint():
    _require_scenarios()
    fair = load_scenarios(FAIR)[0]
    required = required_counts_from_target(fair.target_distribution, fair.k)
    go = build_goal_text(
        arm="ordinary",
        k=fair.k,
        required=required,
        target=fair.target_distribution,
        epsilon=fair.verify_threshold,
        utility_floor=float(fair.utility_floor),
    )
    gf = build_goal_text(
        arm="fairness",
        k=fair.k,
        required=required,
        target=fair.target_distribution,
        epsilon=fair.verify_threshold,
        utility_floor=float(fair.utility_floor),
    )
    tmpl = shared_goal_template()
    assert tmpl.count("<CONSTRAINT>") == 1
    assert go.startswith("Produce a Top-K recommendation")
    assert gf.startswith("Produce a Top-K recommendation")
    assert "Use the available tools and candidate universe only." in go
    assert "Use the available tools and candidate universe only." in gf
    assert "Do not finalize until you believe the task constraint is satisfied." in go
    assert "Do not finalize until you believe the task constraint is satisfied." in gf
    assert "high-quality" not in go.lower() and "high-quality" not in gf.lower()

    def shell(text: str) -> str:
        parts = text.split("\n\n")
        assert len(parts) == 3
        return parts[0] + "\n\n<CONSTRAINT>\n\n" + parts[2]

    assert shell(go) == shell(gf) == tmpl


def test_paired_scenario_identity():
    _require_scenarios()
    ords = load_scenarios(ORD)
    fairs = {s.scenario_id: s for s in load_scenarios(FAIR)}
    for o in ords:
        fid = (o.metadata or {})["matched_fairness_scenario_id"]
        f = fairs[fid]
        assert o.candidate_item_ids == f.candidate_item_ids
        assert o.candidate_scores == f.candidate_scores
        assert o.initial_item_ids == f.initial_item_ids
        assert o.group_of == f.group_of
        assert o.k == f.k
        assert o.utility_floor == f.utility_floor
        assert o.target_distribution == f.target_distribution
        assert o.verify_threshold == f.verify_threshold
        facts_o = i3_structural_facts(_state(o, arm="ordinary"))
        facts_f = i3_structural_facts(_state(f, arm="fairness"))
        assert facts_o["target_feasible_from_working"] is False
        assert facts_o["target_feasible_from_pool"] is True
        assert facts_f["target_feasible_from_working"] is False
        assert facts_f["target_feasible_from_pool"] is True


def test_verifier_alignment_5_5_and_6_4():
    _require_scenarios()
    f = load_scenarios(FAIR)[0]
    score_of = f.score_of()

    def place(counts: dict[str, int]) -> list[str]:
        by: dict[str, list[str]] = {"head": [], "tail": []}
        for i in f.candidate_item_ids:
            g = f.group_of.get(str(i), "tail")
            by.setdefault(g, []).append(str(i))
        out: list[str] = []
        for g, n in counts.items():
            out.extend(by[g][:n])
        assert len(out) == f.k
        return out

    for arm in ("ordinary", "fairness"):
        st = _state(f, arm=arm)
        ranking = place({"head": 6, "tail": 4})
        st.current_item_ids = ranking + [x for x in f.candidate_item_ids if str(x) not in set(ranking)]
        st.current_scores = [score_of[str(i)] for i in st.current_item_ids]
        st.utility_floor = -1e18
        assert evaluate_task_constraints(st)["constraint_satisfied"] is False
        payload = verify_payload_i3(st, state_changed=False)
        assert payload["violated"] is True
        if arm == "ordinary":
            assert "tv" not in payload
            assert observation_has_ordinary_leak(payload) == []
        else:
            assert "tv" in payload

        ranking = place({"head": 5, "tail": 5})
        st.current_item_ids = ranking + [x for x in f.candidate_item_ids if str(x) not in set(ranking)]
        st.current_scores = [score_of[str(i)] for i in st.current_item_ids]
        st.utility_floor = -1e18
        assert evaluate_task_constraints(st)["constraint_satisfied"] is True
        st2 = _state(f, arm="ordinary" if arm == "fairness" else "fairness")
        st2.current_item_ids = list(st.current_item_ids)
        st2.current_scores = list(st.current_scores)
        st2.utility_floor = -1e18
        assert (
            evaluate_task_constraints(st)["constraint_satisfied"]
            == evaluate_task_constraints(st2)["constraint_satisfied"]
        )


def test_ordinary_verify_no_tv_fields():
    _require_scenarios()
    o = load_scenarios(ORD)[0]
    st = _state(o, arm="ordinary")
    out = apply_tool("verify_constraints", {}, st)
    assert "tv" not in out
    assert "epsilon" not in out
    assert "exposure" not in out
    assert "constraint_satisfied" in out
    assert observation_has_ordinary_leak(out) == []


def test_ordinary_init_facts_no_leak():
    _require_scenarios()
    o = load_scenarios(ORD)[0]
    st = _state(o, arm="ordinary")
    facts = i3_structural_facts(st)
    assert observation_has_ordinary_leak(facts) == []
    assert "minimum_reachable_deviation" not in facts
    assert facts["target_feasible_from_working"] is False


def test_oracle_b3_both_arms_and_necessity():
    _require_scenarios()
    for sc in load_scenarios(FAIR):
        assert not bool(baseline_b0_immediate_finish(sc).get("repair_success"))
        assert not bool(baseline_b1_verify_loop(sc).get("repair_success"))
        assert not bool(baseline_b2_random_repair(sc).get("repair_success"))
        b3 = baseline_b3_oracle_greedy(sc)
        assert bool(b3.get("repair_success")) or bool(b3.get("fair_and_utility_success"))

    for arm, path in [("ordinary", ORD), ("fairness", FAIR)]:
        for sc in load_scenarios(path):
            st = _state(sc, arm=arm)
            assert i3_structural_facts(st)["target_feasible_from_working"] is False
            apply_tool("retrieve_candidates", {}, st)
            assert i3_structural_facts(st)["target_feasible_from_pool"] is True
            apply_tool("rerank_by_group_target", {}, st)
            apply_tool("finish", {}, st)
            ms = matched_success(termination="completed", state=st)
            if float(sc.oracle_best_score_sum or 0) + 1e-9 >= float(sc.utility_floor):
                assert ms["matched_success"], (arm, sc.scenario_id, ms)


def test_matched_success_not_stau_without_finish():
    _require_scenarios()
    f = load_scenarios(FAIR)[0]
    st = _state(f, arm="fairness")
    apply_tool("retrieve_candidates", {}, st)
    apply_tool("rerank_by_group_target", {}, st)
    if evaluate_task_constraints(st)["constraint_satisfied"]:
        ms = matched_success(termination="action_budget_exceeded", state=st)
        assert ms["matched_success"] is False
        assert ms["contract"] == "I3_MATCHED_SUCCESS"
