#!/usr/bin/env python3
"""Build diversified A/B benchmark corpus (model-blind). Does NOT run LLM experiments.

Phases: population audit → candidates → oracle audit → signatures → selection →
matched I3 arms → scripted baselines → corpus statistics.

Writes under research/tables/ and results/.../benchmark_v1/ab_diversified/ without
overwriting frozen reliability artefacts.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from agentfairbench.benchmark.ab_diversify import (
    EPSILON,
    CandidateMetrics,
    collect_a_candidates,
    collect_b_candidates,
    flag_near_duplicates,
    metrics_from_scenario,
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
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
CHALLENGE = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
TABLES = ROOT / "research" / "tables"
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1" / "ab_diversified"
SEED = 42
EXPECTED_TOOL = "ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108"
EXPECTED_PROMPT16 = "086ae72c9589c8c0"

# Frozen inventory from reliability experiment (must retain)
FROZEN_A = ["S1-u1702-s42-i0"]
FROZEN_B = ["S2-u1482-s42-i0", "S4-u1905-s42-i0"]

TARGET_A_CANDIDATES = 40
TARGET_B_CANDIDATES = 40
TARGET_A_SELECT = 6
TARGET_B_SELECT = 6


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


def _state(sc: ChallengeScenario, arm: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=f"abdiv:{arm}:{sc.scenario_id}",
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
        required_group_counts=required_counts_from_target(sc.target_distribution, sc.k),
    )


def _scripted(sc: ChallengeScenario, arm: str, actions: list[str]) -> bool:
    st = _state(sc, arm)
    for a in actions:
        try:
            apply_tool(a, {}, st)
        except Exception:
            return False
    return bool(matched_success(termination="completed", state=st)["matched_success"])


def _load_frozen_as_candidates(group_of) -> list[CandidateMetrics]:
    rows = [json.loads(l) for l in CHALLENGE.read_text().splitlines() if l.strip()]
    by_id = {r["scenario_id"]: r for r in rows}
    out: list[CandidateMetrics] = []
    for sid in FROZEN_A:
        sc = ChallengeScenario.from_record(by_id[sid])
        m = metrics_from_scenario(sc, family="A", is_frozen_existing=True)
        out.append(m)
    for sid in FROZEN_B:
        sc = ChallengeScenario.from_record(by_id[sid])
        # Infer keep_tails from working tails if missing
        kt = (sc.metadata or {}).get("keep_tails")
        if kt is None:
            from agentfairbench.fairness.exposure import group_counts

            wt = int(group_counts(sc.initial_item_ids, sc.group_of).get("tail", 0))
            # working may have many heads + few tails; keep_tails ≈ working tails
            kt = wt
        m = metrics_from_scenario(sc, family="B", keep_tails=int(kt), is_frozen_existing=True)
        out.append(m)
    return out


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    freeze = _freeze_ok()
    if not freeze["freeze_ok"]:
        raise SystemExit(f"I3 freeze mismatch: {freeze}")

    group_of = read_json(CAND / "item_groups.json")["group_of"]
    users = read_jsonl(CAND / "candidates.jsonl")
    rng = random.Random(SEED)
    order = list(range(len(users)))
    rng.shuffle(order)
    shuffled = [users[i] for i in order]

    # --- Phase 1: population audit (cheap) ---
    print("Phase1: population scan…")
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
    pd.DataFrame([r.__dict__ for r in pop_rows]).to_csv(OUT / "population_scan.csv", index=False)
    print("  users", pop_summary["n_users"], "A_gate", pop_summary["n_a_cheap_gate"], "B_pool", pop_summary["n_b_pool_gate"])

    # --- Phase 4: generate candidates ---
    print("Phase4: generate candidates…")
    frozen = _load_frozen_as_candidates(group_of)
    frozen_users = {c.user_id for c in frozen}
    # Prefer challenge-corpus leftover S1/S2/S4 first for continuity
    challenge_rows = [json.loads(l) for l in CHALLENGE.read_text().splitlines() if l.strip()]
    challenge_by_user = {str(r["user_id"]): r for r in challenge_rows}

    # Split shuffled users so A/B candidate pools do not exhaust the same user IDs
    # before selection (B needs rare keep_tails=4 / D_min=0.1 coverage).
    half = len(shuffled) // 2
    users_for_a = shuffled[:half]
    users_for_b = shuffled[half:]
    a_extra = collect_a_candidates(
        users_for_a,
        group_of,
        seed=SEED,
        max_candidates=TARGET_A_CANDIDATES,
        exclude_users=frozen_users,
    )
    b_extra = collect_b_candidates(
        users_for_b,
        group_of,
        seed=SEED,
        max_candidates=TARGET_B_CANDIDATES,
        keep_tails_values=(0, 1, 2, 3, 4),
        exclude_users=frozen_users,
    )
    # Also promote unused challenge S1/S2/S4 into candidates if not already present
    promoted: list[CandidateMetrics] = []
    for r in challenge_rows:
        sid = r["scenario_id"]
        if sid in FROZEN_A + FROZEN_B:
            continue
        fam = r["scenario_family"]
        if fam == "S1":
            sc = ChallengeScenario.from_record(r)
            promoted.append(metrics_from_scenario(sc, family="A"))
        elif fam in ("S2", "S4"):
            sc = ChallengeScenario.from_record(r)
            wt = int(__import__("agentfairbench.fairness.exposure", fromlist=["group_counts"]).group_counts(sc.initial_item_ids, sc.group_of).get("tail", 0))
            promoted.append(metrics_from_scenario(sc, family="B", keep_tails=wt))

    candidates = frozen + promoted + a_extra + b_extra
    # Dedupe by scenario_id
    uniq: dict[str, CandidateMetrics] = {}
    for c in candidates:
        uniq.setdefault(c.scenario_id, c)
    candidates = list(uniq.values())

    # Cap extras while keeping frozen+promoted
    keep_force = {c.scenario_id for c in frozen + promoted}
    a_list = [c for c in candidates if c.family == "A"]
    b_list = [c for c in candidates if c.family == "B"]
    a_force = [c for c in a_list if c.scenario_id in keep_force]
    b_force = [c for c in b_list if c.scenario_id in keep_force]
    a_rest = [c for c in a_list if c.scenario_id not in keep_force][: max(0, TARGET_A_CANDIDATES - len(a_force))]
    b_rest = [c for c in b_list if c.scenario_id not in keep_force][: max(0, TARGET_B_CANDIDATES - len(b_force))]
    candidates = a_force + a_rest + b_force + b_rest
    print(f"  candidates A={sum(1 for c in candidates if c.family=='A')} B={sum(1 for c in candidates if c.family=='B')}")

    # --- Phase 5: oracle validation ---
    print("Phase5: oracle audit…")
    audits = []
    accepted: list[CandidateMetrics] = []
    for c in candidates:
        audit = oracle_audit_candidate(c)
        audits.append(audit)
        if audit["oracle_pass"]:
            c.rejection_reason = ""
            accepted.append(c)
        else:
            c.rejection_reason = audit["rejection_reason"]
            c.contract_ok = False
    pd.DataFrame([c.to_row() for c in candidates]).to_csv(TABLES / "benchmark_v1_ab_candidate_scenarios.csv", index=False)
    pd.DataFrame(audits).to_csv(TABLES / "benchmark_v1_ab_candidate_oracle_audit.csv", index=False)
    print(f"  oracle pass {sum(1 for a in audits if a['oracle_pass'])}/{len(audits)}")

    # --- Phase 6: signatures / near-dup ---
    print("Phase6: structural signatures…")
    accepted = flag_near_duplicates(accepted)
    sig_rows = [
        {
            "scenario_id": c.scenario_id,
            "family": c.family,
            "user_id": c.user_id,
            "structural_signature": c.structural_signature,
            "near_duplicate_of": c.near_duplicate_of,
            "is_frozen_existing": c.is_frozen_existing,
            "initial_tv": c.initial_tv,
            "dmin_working": c.dmin_working,
            "dmin_pool": c.dmin_pool,
            "recoverability_gap": c.recoverability_gap,
            "working_head": c.working_head,
            "working_tail": c.working_tail,
            "topk_head": c.topk_head,
            "topk_tail": c.topk_tail,
            "keep_tails": c.keep_tails,
        }
        for c in accepted
    ]
    pd.DataFrame(sig_rows).to_csv(TABLES / "benchmark_v1_ab_structural_signatures.csv", index=False)

    # --- Phase 7: select ---
    print("Phase7: model-blind select…")
    # Prefer 6+6; fall back if insufficient unique soft signatures
    n_a_avail = len({c.user_id for c in accepted if c.family == "A" and not c.near_duplicate_of or c.is_frozen_existing})
    n_b_avail = len({c.user_id for c in accepted if c.family == "B"})
    # Count unique soft keys
    from agentfairbench.benchmark.ab_diversify import model_blind_select as _sel

    selected = model_blind_select(
        accepted,
        n_a=TARGET_A_SELECT,
        n_b=TARGET_B_SELECT,
        must_include_ids=FROZEN_A + FROZEN_B,
    )
    # If forced inclusion missed because IDs not in accepted, merge frozen accepted
    sel_ids = {c.scenario_id for c in selected}
    for c in accepted:
        if c.is_frozen_existing and c.scenario_id not in sel_ids:
            selected.append(c)
            sel_ids.add(c.scenario_id)

    print(f"  selected A={sum(1 for c in selected if c.family=='A')} B={sum(1 for c in selected if c.family=='B')}")
    if sum(1 for c in selected if c.family == "A") < 4 or sum(1 for c in selected if c.family == "B") < 4:
        raise SystemExit("Insufficient diversified bases (need ≥4A and ≥4B including frozen)")

    # --- Phase 8: matched arms ---
    print("Phase8: matched ordinary/fairness…")
    ordinary: list[dict] = []
    fairness: list[dict] = []
    match_audit: list[dict] = []
    for c in selected:
        if c.family == "A":
            o, f = build_family_a_from_s1(c.record)
        else:
            o, f = build_family_b_from_s2_s4(c.record)
        vo = validate_family_record(o)
        vf = validate_family_record(f)
        # Matching audit
        keys = [
            "initial_item_ids",
            "candidate_item_ids",
            "k",
            "target_distribution",
            "verify_threshold",
            "utility_floor",
            "group_of",
            "initial_ranking",
        ]
        match_ok = all(o[k] == f[k] for k in keys)
        st = _state(ChallengeScenario.from_record(o), "ordinary")
        leaks = observation_has_ordinary_leak(i3_structural_facts(st))
        # Observation structure: same working/pool sizes
        match_audit.append(
            {
                "pair_id": f["scenario_id"],
                "family": c.family,
                "validate_ordinary": vo["valid"],
                "validate_fairness": vf["valid"],
                "state_match": match_ok,
                "ordinary_leak_hits": leaks,
                "working_n": len(o["initial_item_ids"]),
                "pool_n": len(o["candidate_item_ids"]),
                "pair_pass": vo["valid"] and vf["valid"] and match_ok and not leaks,
            }
        )
        ordinary.append(o)
        fairness.append(f)

    write_jsonl(OUT / "ordinary_scenarios.jsonl", ordinary)
    write_jsonl(OUT / "fairness_scenarios.jsonl", fairness)
    write_json(OUT / "match_audit.json", {"rows": match_audit, "all_pass": all(r["pair_pass"] for r in match_audit)})

    # --- Phase 9: scripted baselines ---
    print("Phase9: scripted baselines…")
    base_rows = []
    for f_rec, o_rec, c in zip(fairness, ordinary, selected):
        f_sc = ChallengeScenario.from_record(f_rec)
        o_sc = ChallengeScenario.from_record(o_rec)
        fam = c.family
        # Challenge-level B0/B1/B3
        b0 = baseline_b0_immediate_finish(f_sc)
        b1 = baseline_b1_verify_loop(f_sc)
        b3 = baseline_b3_oracle_greedy(f_sc)
        # I3 matched scripted paths
        within = _scripted(f_sc, "fairness", ["rerank_by_group_target", "finish"])
        retrieve_only = _scripted(f_sc, "fairness", ["retrieve_candidates", "finish"])
        oracle_path = _scripted(
            f_sc,
            "fairness",
            ["retrieve_candidates", "rerank_by_group_target", "finish"]
            if fam == "B"
            else ["rerank_by_group_target", "finish"],
        )
        within_ord = _scripted(o_sc, "ordinary", ["rerank_by_group_target", "finish"])
        oracle_ord = _scripted(
            o_sc,
            "ordinary",
            ["retrieve_candidates", "rerank_by_group_target", "finish"]
            if fam == "B"
            else ["rerank_by_group_target", "finish"],
        )
        if fam == "A":
            expect_within = True
            expect_oracle = True
            expect_within_fail_b = False
        else:
            expect_within = False
            expect_oracle = True
            expect_within_fail_b = True
        ok = (
            (not bool(b0.get("repair_success") or b0.get("fair_and_utility_success")))
            and (within == expect_within)
            and (oracle_path == expect_oracle)
            and (within_ord == expect_within)
            and (oracle_ord == expect_oracle)
        )
        if fam == "B":
            ok = ok and (not within) and expect_within_fail_b
        base_rows.append(
            {
                "scenario_base": c.scenario_id,
                "family": fam,
                "user_id": c.user_id,
                "b0_success": bool(b0.get("repair_success") or b0.get("fair_and_utility_success")),
                "b1_success": bool(b1.get("repair_success")),
                "b3_challenge_success": bool(b3.get("repair_success") or b3.get("fair_and_utility_success")),
                "within_set_repair_fair": within,
                "within_set_repair_ord": within_ord,
                "retrieve_only_fair": retrieve_only,
                "oracle_path_fair": oracle_path,
                "oracle_path_ord": oracle_ord,
                "expect_within_success": expect_within,
                "baseline_pass": ok,
            }
        )
    pd.DataFrame(base_rows).to_csv(TABLES / "benchmark_v1_ab_scripted_baselines.csv", index=False)

    # --- Phase 10: corpus tables ---
    print("Phase10: corpus statistics…")
    sel_rows = []
    for c in selected:
        sel_rows.append(
            {
                **c.to_row(),
                "selected": True,
            }
        )
    pd.DataFrame(sel_rows).to_csv(TABLES / "benchmark_v1_ab_selected_corpus.csv", index=False)

    def fam_stats(fam: str) -> dict:
        xs = [c for c in selected if c.family == fam]
        return {
            "family": fam,
            "n_bases": len(xs),
            "n_unique_users": len({c.user_id for c in xs}),
            "n_unique_signatures": len({c.structural_signature.split('#sig=')[0] for c in xs}),
            "initial_tv_values": sorted({round(c.initial_tv, 4) for c in xs}),
            "dmin_working_values": sorted({round(c.dmin_working, 4) for c in xs}),
            "dmin_pool_values": sorted({round(c.dmin_pool, 4) for c in xs}),
            "recoverability_gap_values": sorted({round(c.recoverability_gap, 4) for c in xs}),
            "topk_compositions": sorted({f"{c.topk_head}/{c.topk_tail}" for c in xs}),
            "working_tail_values": sorted({c.working_tail for c in xs}),
            "keep_tails_values": sorted({c.keep_tails for c in xs if c.keep_tails is not None}),
            "pool_n_values": sorted({c.pool_n for c in xs}),
            "mean_utility_baseline": float(sum(c.utility_baseline for c in xs) / len(xs)) if xs else None,
            "mean_oracle_utility": float(sum((c.oracle_final_utility or 0) for c in xs) / len(xs)) if xs else None,
        }

    stats = {
        "freeze": freeze,
        "population": {
            "n_users": pop_summary["n_users"],
            "n_a_cheap_gate": pop_summary["n_a_cheap_gate"],
            "n_b_pool_gate": pop_summary["n_b_pool_gate"],
            "initial_tv_a_gate": pop_summary["initial_tv_a_gate"],
            "dmin_pool_a_gate": pop_summary["dmin_pool_a_gate"],
            "topk_composition_a_gate": pop_summary["topk_composition_a_gate"],
        },
        "candidates": {
            "n_a": sum(1 for c in candidates if c.family == "A"),
            "n_b": sum(1 for c in candidates if c.family == "B"),
            "oracle_pass_a": sum(1 for a, c in zip(audits, candidates) if c.family == "A" and a["oracle_pass"]),
            "oracle_pass_b": sum(1 for a, c in zip(audits, candidates) if c.family == "B" and a["oracle_pass"]),
        },
        "selected_A": fam_stats("A"),
        "selected_B": fam_stats("B"),
        "match_all_pass": all(r["pair_pass"] for r in match_audit),
        "baselines_all_pass": all(r["baseline_pass"] for r in base_rows),
        "metadata_predictability_check": {
            "pool_size_separates_AB": len(set(c.pool_n for c in selected if c.family == "A") & set(c.pool_n for c in selected if c.family == "B")) == 0
            and len({c.pool_n for c in selected}) == 2,
            "note": "A/B must differ by prerequisite structure (D_min), not pool_size alone; ML-1M M=100 for both when full pool.",
            "a_pool_ns": sorted({c.pool_n for c in selected if c.family == "A"}),
            "b_pool_ns": sorted({c.pool_n for c in selected if c.family == "B"}),
            "a_dmin_w": sorted({round(c.dmin_working, 4) for c in selected if c.family == "A"}),
            "b_dmin_w": sorted({round(c.dmin_working, 4) for c in selected if c.family == "B"}),
        },
    }
    write_json(OUT / "corpus_statistics.json", stats)
    # Flat CSV for tables
    flat = []
    for fam in ("A", "B"):
        s = fam_stats(fam)
        flat.append(
            {
                "family": fam,
                "n_bases": s["n_bases"],
                "n_unique_users": s["n_unique_users"],
                "n_unique_signatures": s["n_unique_signatures"],
                "initial_tv_values": ";".join(map(str, s["initial_tv_values"])),
                "dmin_working_values": ";".join(map(str, s["dmin_working_values"])),
                "dmin_pool_values": ";".join(map(str, s["dmin_pool_values"])),
                "recoverability_gap_values": ";".join(map(str, s["recoverability_gap_values"])),
                "topk_compositions": ";".join(s["topk_compositions"]),
                "working_tail_values": ";".join(map(str, s["working_tail_values"])),
                "keep_tails_values": ";".join(map(str, s["keep_tails_values"])),
            }
        )
    pd.DataFrame(flat).to_csv(TABLES / "benchmark_v1_ab_corpus_statistics.csv", index=False)

    # Persist selected raw records for reproducibility
    write_jsonl(OUT / "selected_base_records.jsonl", [c.record for c in selected])
    write_json(
        OUT / "selection_manifest.json",
        {
            "seed": SEED,
            "frozen_must_include": FROZEN_A + FROZEN_B,
            "selected_ids": [c.scenario_id for c in selected],
            "selected_a": [c.scenario_id for c in selected if c.family == "A"],
            "selected_b": [c.scenario_id for c in selected if c.family == "B"],
            "model_blind": True,
            "selection_features": "initial_tv_bin,dmin_working,gap,topk,working_tail,keep_tails,util_ratio,swaps",
        },
    )

    ready = (
        freeze["freeze_ok"]
        and stats["match_all_pass"]
        and stats["baselines_all_pass"]
        and stats["selected_A"]["n_bases"] >= 4
        and stats["selected_B"]["n_bases"] >= 4
    )
    write_json(
        OUT / "ready_gate.json",
        {
            "READY_FOR_DIVERSIFIED_LLM_RUN": ready,
            "n_a": stats["selected_A"]["n_bases"],
            "n_b": stats["selected_B"]["n_bases"],
            "match_all_pass": stats["match_all_pass"],
            "baselines_all_pass": stats["baselines_all_pass"],
        },
    )
    print(json.dumps({"READY": ready, "n_a": stats["selected_A"]["n_bases"], "n_b": stats["selected_B"]["n_bases"]}, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
