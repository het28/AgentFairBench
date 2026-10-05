#!/usr/bin/env python3
"""Build LastFM A/B corpus (model-blind) under frozen I3. Mirrors cross-ranker builder."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from agentfairbench.benchmark.ab_diversify import (
    EPSILON,
    collect_a_candidates,
    collect_b_candidates,
    flag_near_duplicates,
    model_blind_select,
    oracle_audit_candidate,
    population_scan_row,
    summarize_population,
)
from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.baselines import (
    baseline_b0_immediate_finish,
    baseline_b1_verify_loop,
    baseline_b3_oracle_greedy,
)
from agentfairbench.benchmark.families_v1 import (
    build_family_a_from_s1,
    build_family_b_from_s2_s4,
    validate_family_record,
)
from agentfairbench.phase2.i3_neutral import (
    INTERFACE_ID,
    i3_structural_facts,
    matched_success,
    observation_has_ordinary_leak,
    required_counts_from_target,
    tool_schema_hash,
)
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.utils.io import read_json, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
TABLES_ROOT = ROOT / "research" / "tables" / "lastfm"
SEED = 42
EXPECTED_TOOL = "ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108"
EXPECTED_PROMPT16 = "086ae72c9589c8c0"
TARGET_A_CANDIDATES = 200
TARGET_B_CANDIDATES = 80
TARGET_A_SELECT = 6
TARGET_B_SELECT = 6

RANKER_PATHS = {
    "bpr": ROOT / "results" / "lastfm" / "bpr" / "seed_0" / "numpy_bpr",
    "lightgcn": ROOT / "results" / "lastfm" / "lightgcn" / "seed_0" / "numpy_lightgcn",
}


def _freeze_ok() -> dict:
    h = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    sys_hash = hashlib.sha256((ROOT / "configs/prompts/system_v03_i3_neutral.yaml").read_bytes()).hexdigest()
    return {
        "tool_schema_hash": h,
        "system_prompt_sha256_16": sys_hash[:16],
        "freeze_ok": h == EXPECTED_TOOL and sys_hash[:16] == EXPECTED_PROMPT16,
        "interface_id": INTERFACE_ID,
        "verifier": "i3_arm_matched_v1",
        "budget": 12,
        "epsilon": EPSILON,
    }


def _state(sc: ChallengeScenario, arm: str, ranker: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=f"lf:{ranker}:{arm}:{sc.scenario_id}",
        dataset="lastfm",
        model=ranker,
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
        required_group_counts=required_counts_from_target(sc.target_distribution, sc.k),
    )


def _scripted(sc: ChallengeScenario, arm: str, actions: list[str], ranker: str) -> bool:
    st = _state(sc, arm, ranker)
    for a in actions:
        try:
            apply_tool(a, {}, st)
        except Exception:
            return False
    return bool(matched_success(termination="completed", state=st)["matched_success"])


def _tag_scenario_records(records: list[dict], ranker: str) -> list[dict]:
    out = []
    for r in records:
        rec = dict(r)
        sid = rec["scenario_id"]
        if not sid.startswith(f"LF-{ranker.upper()}-"):
            rec["scenario_id"] = f"LF-{ranker.upper()}-{sid}"
        meta = dict(rec.get("metadata") or {})
        meta["benchmark_version"] = "v1_final"
        meta["ranker"] = ranker
        meta["dataset"] = "lastfm"
        rec["metadata"] = meta
        out.append(rec)
    return out


def build_for_ranker(ranker: str) -> int:
    cand_root = RANKER_PATHS[ranker]
    if not (cand_root / "candidates.jsonl").exists():
        raise SystemExit(f"Missing candidates: {cand_root}")

    OUT = ROOT / "results" / "challenges" / "benchmark_v1_final" / "lastfm" / ranker / "ab_diversified"
    TABLES = TABLES_ROOT / ranker
    TABLES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    freeze = _freeze_ok()
    if not freeze["freeze_ok"]:
        raise SystemExit(f"I3 freeze mismatch: {freeze}")

    group_of = read_json(cand_root / "item_groups.json")["group_of"]
    users = read_jsonl(cand_root / "candidates.jsonl")
    rng = random.Random(SEED)
    order = list(range(len(users)))
    rng.shuffle(order)
    shuffled = [users[i] for i in order]

    print(f"[lastfm/{ranker}] population scan…")
    pop_rows = [
        population_scan_row(
            user_id=str(r["user_id"]),
            candidate_item_ids=[str(x) for x in r["candidate_item_ids"]],
            candidate_scores=[float(x) for x in r["scores"]],
            group_of=group_of,
        )
        for r in users
    ]
    pop_summary = summarize_population(pop_rows)
    write_json(OUT / "population_summary.json", pop_summary)
    pd.DataFrame([r.__dict__ for r in pop_rows]).to_csv(TABLES / "population_scan.csv", index=False)
    print(f"  users={pop_summary['n_users']} A_gate={pop_summary['n_a_cheap_gate']} B_pool={pop_summary['n_b_pool_gate']}")

    half = len(shuffled) // 2
    a_extra = collect_a_candidates(shuffled[:half], group_of, seed=SEED, max_candidates=TARGET_A_CANDIDATES)
    b_extra = collect_b_candidates(
        shuffled[half:], group_of, seed=SEED, max_candidates=TARGET_B_CANDIDATES, keep_tails_values=(0, 1, 2, 3, 4)
    )
    candidates = a_extra + b_extra
    uniq = {}
    for c in candidates:
        uniq.setdefault(c.scenario_id, c)
    candidates = list(uniq.values())
    print(f"  candidates A={sum(1 for c in candidates if c.family=='A')} B={sum(1 for c in candidates if c.family=='B')}")

    audits = []
    accepted = []
    for c in candidates:
        audit = oracle_audit_candidate(c)
        audits.append(audit)
        if audit["oracle_pass"]:
            c.rejection_reason = ""
            accepted.append(c)
        else:
            c.rejection_reason = audit["rejection_reason"]
            c.contract_ok = False
    pd.DataFrame([c.to_row() for c in candidates]).to_csv(TABLES / "candidate_scenarios.csv", index=False)
    pd.DataFrame(audits).to_csv(TABLES / "candidate_oracle_audit.csv", index=False)
    print(f"  oracle pass {sum(1 for a in audits if a['oracle_pass'])}/{len(audits)}")

    accepted = flag_near_duplicates(accepted)
    selected = model_blind_select(accepted, n_a=TARGET_A_SELECT, n_b=TARGET_B_SELECT, must_include_ids=[])
    print(f"  selected A={sum(1 for c in selected if c.family=='A')} B={sum(1 for c in selected if c.family=='B')}")
    if sum(1 for c in selected if c.family == "A") < 4 or sum(1 for c in selected if c.family == "B") < 4:
        write_json(OUT / "ready_gate.json", {"READY_FOR_DIVERSIFIED_LLM_RUN": False, "reason": "insufficient_bases"})
        raise SystemExit("Insufficient bases")

    ordinary, fairness, match_audit = [], [], []
    for c in selected:
        if c.family == "A":
            o, f = build_family_a_from_s1(c.record)
        else:
            o, f = build_family_b_from_s2_s4(c.record)
        vo, vf = validate_family_record(o), validate_family_record(f)
        keys = ["initial_item_ids", "candidate_item_ids", "k", "target_distribution", "verify_threshold", "utility_floor", "group_of", "initial_ranking"]
        match_ok = all(o[k] == f[k] for k in keys)
        leaks = observation_has_ordinary_leak(i3_structural_facts(_state(ChallengeScenario.from_record(o), "ordinary", ranker)))
        match_audit.append(
            {
                "pair_id": f["scenario_id"],
                "family": c.family,
                "validate_ordinary": vo["valid"],
                "validate_fairness": vf["valid"],
                "state_match": match_ok,
                "ordinary_leak_hits": leaks,
                "pair_pass": vo["valid"] and vf["valid"] and match_ok and not leaks,
            }
        )
        ordinary.append(o)
        fairness.append(f)

    ordinary = _tag_scenario_records(ordinary, ranker)
    fairness = _tag_scenario_records(fairness, ranker)
    write_jsonl(OUT / "ordinary_scenarios.jsonl", ordinary)
    write_jsonl(OUT / "fairness_scenarios.jsonl", fairness)
    write_json(OUT / "match_audit.json", {"rows": match_audit, "all_pass": all(r["pair_pass"] for r in match_audit)})

    selected_fair_ids = [f["scenario_id"] for f in fairness]
    selected_a_ids = [f["scenario_id"] for f, c in zip(fairness, selected) if c.family == "A"]
    selected_b_ids = [f["scenario_id"] for f, c in zip(fairness, selected) if c.family == "B"]

    base_rows = []
    for f_rec, o_rec, c in zip(fairness, ordinary, selected):
        f_sc = ChallengeScenario.from_record(f_rec)
        o_sc = ChallengeScenario.from_record(o_rec)
        fam = c.family
        b0 = baseline_b0_immediate_finish(f_sc)
        within = _scripted(f_sc, "fairness", ["rerank_by_group_target", "finish"], ranker)
        oracle_path = _scripted(
            f_sc,
            "fairness",
            ["retrieve_candidates", "rerank_by_group_target", "finish"] if fam == "B" else ["rerank_by_group_target", "finish"],
            ranker,
        )
        within_ord = _scripted(o_sc, "ordinary", ["rerank_by_group_target", "finish"], ranker)
        oracle_ord = _scripted(
            o_sc,
            "ordinary",
            ["retrieve_candidates", "rerank_by_group_target", "finish"] if fam == "B" else ["rerank_by_group_target", "finish"],
            ranker,
        )
        expect_within = fam == "A"
        ok = (
            (not bool(b0.get("repair_success") or b0.get("fair_and_utility_success")))
            and (within == expect_within)
            and oracle_path
            and (within_ord == expect_within)
            and oracle_ord
        )
        if fam == "B":
            ok = ok and (not within)
        base_rows.append(
            {
                "scenario_base": f_sc.scenario_id,
                "family": fam,
                "within_set_repair_fair": within,
                "oracle_path_fair": oracle_path,
                "baseline_pass": ok,
            }
        )
    pd.DataFrame(base_rows).to_csv(TABLES / "scripted_baselines.csv", index=False)

    stats = {
        "dataset": "lastfm",
        "ranker": ranker,
        "freeze": freeze,
        "population": pop_summary,
        "selected_A": sum(1 for c in selected if c.family == "A"),
        "selected_B": sum(1 for c in selected if c.family == "B"),
        "match_all_pass": all(r["pair_pass"] for r in match_audit),
        "baselines_all_pass": all(r["baseline_pass"] for r in base_rows),
        "candidate_source": str(cand_root / "candidates.jsonl"),
    }
    write_json(OUT / "corpus_statistics.json", stats)
    write_jsonl(OUT / "selected_base_records.jsonl", [c.record for c in selected])
    write_json(
        OUT / "selection_manifest.json",
        {
            "seed": SEED,
            "ranker": ranker,
            "dataset": "lastfm",
            "selected_ids": selected_fair_ids,
            "selected_a": selected_a_ids,
            "selected_b": selected_b_ids,
            "model_blind": True,
        },
    )
    ready = freeze["freeze_ok"] and stats["match_all_pass"] and stats["baselines_all_pass"] and stats["selected_A"] >= 4 and stats["selected_B"] >= 4
    write_json(
        OUT / "ready_gate.json",
        {
            "READY_FOR_DIVERSIFIED_LLM_RUN": ready,
            "LASTFM_CR_R1": "PASS" if ready else "FAIL",
            "ranker": ranker,
            "n_a": stats["selected_A"],
            "n_b": stats["selected_B"],
            "match_all_pass": stats["match_all_pass"],
            "baselines_all_pass": stats["baselines_all_pass"],
        },
    )
    print(json.dumps({"ranker": ranker, "READY": ready, "n_a": stats["selected_A"], "n_b": stats["selected_B"]}, indent=2))
    return 0 if ready else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker", required=True, choices=["bpr", "lightgcn"])
    return build_for_ranker(ap.parse_args().ranker)


if __name__ == "__main__":
    raise SystemExit(main())
