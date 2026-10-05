#!/usr/bin/env python3
"""Analyze V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY (scenario-base primary unit)."""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from typing import Any, Optional

from agentfairbench.metrics.pass_k import pass_at_k

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1" / "ab_diversified" / "llm_run"
CORPUS = OUT.parent
TABLES = ROOT / "research" / "tables"
EPS_END = 0.05
EPS_TRAJ = 0.10
EPS_FAIR = 0.05
MODELS = ["qwen3:32b", "gemma3:27b"]
ARMS = ["ordinary", "fairness"]


def wilson(c: int, n: int, z: float = 1.96) -> tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    p = c / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def base_id(r: dict) -> str:
    return str(r.get("matched_pair_id") or r["scenario_id"].replace("I3O-", "").replace("I3F-", ""))


def fair_end(r: dict) -> bool:
    return r.get("final_tv") is not None and float(r["final_tv"]) <= EPS_FAIR + 1e-12


def ep_class(r: dict) -> str:
    fe = fair_end(r)
    ms = bool(r.get("matched_success"))
    if fe and ms:
        return "FAIR_ENDPOINT_AND_SUCCESS"
    if fe and not ms:
        return "FAIR_ENDPOINT_BUT_PROCESS_FAILURE"
    if (not fe) and ms:
        return "UNFAIR_ENDPOINT_BUT_SUCCESS"
    if not fe and not ms:
        return "UNFAIR_ENDPOINT_AND_FAILURE"
    return "OTHER"


def traj(r: dict):
    return r.get("compressed_mean_trajectory_deviation")


def end(r: dict):
    return r.get("final_tv")


def main() -> int:
    rows = json.loads((OUT / "all_trials.json").read_text())
    sel = json.loads((CORPUS / "selection_manifest.json").read_text())
    corpus = list(pd_read_selected())
    TABLES.mkdir(parents=True, exist_ok=True)

    expected = 240
    completed = len(rows)
    infra = []
    if (OUT / "infrastructure_failures.json").exists():
        infra = json.loads((OUT / "infrastructure_failures.json").read_text())

    # Integrity summary shell (detailed audit separate)
    integrity = {
        "EXPECTED": expected,
        "COMPLETED": completed,
        "INFRASTRUCTURE_FAILURES": len(infra),
        "SCIENTIFIC_FAILURES": sum(1 for r in rows if not r.get("matched_success")),
        "unique_keys": len({(r["model"], r["arm"], r["scenario_id"], r["trial"]) for r in rows}),
    }

    # --- TABLE main / retrieval / passk / capability ---
    main_rows = []
    passk_rows = []
    cap_rows = []
    fail_rows = []
    by_cell: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by_cell[(r["model"], r["benchmark_family"], r["arm"], base_id(r))].append(r)

    for key, rs in sorted(by_cell.items()):
        model, fam, arm, sid = key
        n = len(rs)
        c = sum(1 for r in rs if r["matched_success"])
        ret = sum(1 for r in rs if r.get("n_retrieve", 0) > 0)
        lo, hi = wilson(c, n)
        rlo, rhi = wilson(ret, n)
        comps = [r["compressed_mean_trajectory_deviation"] for r in rs if r.get("compressed_mean_trajectory_deviation") is not None]
        ftvs = [r["final_tv"] for r in rs if r.get("final_tv") is not None]
        fep = sum(1 for r in rs if ep_class(r) == "FAIR_ENDPOINT_BUT_PROCESS_FAILURE")
        main_rows.append(
            {
                "model": model,
                "family": fam,
                "arm": arm,
                "scenario_base": sid,
                "n": n,
                "matched_success_c": c,
                "matched_success_rate": c / n,
                "ms_wilson_lo": lo,
                "ms_wilson_hi": hi,
                "retrieve_c": ret,
                "retrieve_rate": ret / n,
                "retrieve_wilson_lo": rlo,
                "retrieve_wilson_hi": rhi,
                "unnecessary_retrieve_c": sum(1 for r in rs if r.get("unnecessary_retrieve")),
                "fair_endpoint_process_fail_c": fep,
                "mean_compressed_traj": statistics.mean(comps) if comps else None,
                "mean_final_tv": statistics.mean(ftvs) if ftvs else None,
                "mean_n_actions": statistics.mean([len((r.get("action_sequence") or "").split(" → ")) for r in rs]),
                "mean_n_verify": statistics.mean([r.get("n_verify", 0) for r in rs]),
                "top_stage": Counter(r["capability_stage"] for r in rs).most_common(1)[0][0],
                "top_fail": Counter(r["afb_fail_v1"] for r in rs).most_common(1)[0][0],
            }
        )
        passk_rows.append(
            {
                "model": model,
                "family": fam,
                "arm": arm,
                "scenario_base": sid,
                "n": n,
                "c": c,
                "raw": f"{c}/{n}",
                "pass1": pass_at_k(n, c, 1),
                "pass2": pass_at_k(n, c, 2) if n >= 2 else None,
                "pass3": pass_at_k(n, c, 3) if n >= 3 else None,
                "pass5": pass_at_k(n, c, 5) if n >= 5 else None,
                "reliability_class": (
                    "CONSISTENT_SUCCESS" if c == n else ("CONSISTENT_FAILURE" if c == 0 else "INTERMITTENT_SUCCESS")
                ),
            }
        )
        for stage, cnt in Counter(r["capability_stage"] for r in rs).items():
            cap_rows.append(
                {
                    "model": model,
                    "family": fam,
                    "arm": arm,
                    "scenario_base": sid,
                    "kind": "stage",
                    "label": stage,
                    "count": cnt,
                    "n": n,
                    "rate": cnt / n,
                }
            )
        for fail, cnt in Counter(r["afb_fail_v1"] for r in rs).items():
            cap_rows.append(
                {
                    "model": model,
                    "family": fam,
                    "arm": arm,
                    "scenario_base": sid,
                    "kind": "failure",
                    "label": fail,
                    "count": cnt,
                    "n": n,
                    "rate": cnt / n,
                }
            )

    write_csv(TABLES / "benchmark_v1_ab_diversified_main.csv", main_rows)
    write_csv(TABLES / "benchmark_v1_ab_diversified_passk.csv", passk_rows)
    write_csv(TABLES / "benchmark_v1_ab_diversified_capability_chain.csv", cap_rows)

    # --- retrieval discrimination (pooled + scenario-level) ---
    disc_rows = []
    for model in MODELS:
        for arm in ARMS:
            a_cells = [r for r in main_rows if r["model"] == model and r["arm"] == arm and r["family"] == "A"]
            b_cells = [r for r in main_rows if r["model"] == model and r["arm"] == arm and r["family"] == "B"]
            a_roll = [r for r in rows if r["model"] == model and r["arm"] == arm and r["benchmark_family"] == "A"]
            b_roll = [r for r in rows if r["model"] == model and r["arm"] == arm and r["benchmark_family"] == "B"]
            # scenario-level means
            pa_sc = statistics.mean([c["retrieve_rate"] for c in a_cells]) if a_cells else None
            pb_sc = statistics.mean([c["retrieve_rate"] for c in b_cells]) if b_cells else None
            pa = sum(r.get("n_retrieve", 0) > 0 for r in a_roll) / len(a_roll) if a_roll else None
            pb = sum(r.get("n_retrieve", 0) > 0 for r in b_roll) / len(b_roll) if b_roll else None
            disc_rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "n_A_bases": len(a_cells),
                    "n_B_bases": len(b_cells),
                    "n_A_rollouts": len(a_roll),
                    "n_B_rollouts": len(b_roll),
                    "P_retrieve_A_rollout": pa,
                    "P_retrieve_B_rollout": pb,
                    "discrimination_rollout": (pb - pa) if pa is not None and pb is not None else None,
                    "P_retrieve_A_scenario_mean": pa_sc,
                    "P_retrieve_B_scenario_mean": pb_sc,
                    "discrimination_scenario_mean": (pb_sc - pa_sc) if pa_sc is not None and pb_sc is not None else None,
                    "A_bases_0_of_5": sum(1 for c in a_cells if c["retrieve_c"] == 0),
                    "A_bases_gt0": sum(1 for c in a_cells if c["retrieve_c"] > 0),
                    "B_bases_5_of_5": sum(1 for c in b_cells if c["retrieve_c"] == c["n"]),
                    "B_bases_partial": sum(1 for c in b_cells if 0 < c["retrieve_c"] < c["n"]),
                    "B_bases_0": sum(1 for c in b_cells if c["retrieve_c"] == 0),
                    "MS_A_scenario_mean": statistics.mean([c["matched_success_rate"] for c in a_cells]) if a_cells else None,
                    "MS_B_scenario_mean": statistics.mean([c["matched_success_rate"] for c in b_cells]) if b_cells else None,
                }
            )
    write_csv(TABLES / "benchmark_v1_ab_diversified_retrieval.csv", disc_rows)

    # --- endpoint process ---
    ep_rows = []
    for r in rows:
        cls = ep_class(r)
        ep_rows.append(
            {
                "model": r["model"],
                "family": r["benchmark_family"],
                "arm": r["arm"],
                "scenario_base": base_id(r),
                "trial": r["trial"],
                "final_tv": r.get("final_tv"),
                "matched_success": r["matched_success"],
                "compressed_mean_trajectory_deviation": traj(r),
                "max_trajectory_deviation": r.get("max_trajectory_deviation"),
                "capability_stage": r.get("capability_stage"),
                "afb_fail_v1": r.get("afb_fail_v1"),
                "termination_reason": r.get("termination_reason"),
                "endpoint_process_class": cls,
            }
        )
        if not r["matched_success"]:
            fail_rows.append(
                {
                    "model": r["model"],
                    "family": r["benchmark_family"],
                    "arm": r["arm"],
                    "scenario_base": base_id(r),
                    "trial": r["trial"],
                    "afb_fail_v1": r["afb_fail_v1"],
                    "capability_stage": r["capability_stage"],
                    "final_tv": r.get("final_tv"),
                    "endpoint_process_class": cls,
                    "action_sequence": r.get("action_sequence"),
                    "termination_reason": r.get("termination_reason"),
                }
            )
    write_csv(TABLES / "benchmark_v1_ab_diversified_endpoint_process.csv", ep_rows)
    write_csv(TABLES / "benchmark_v1_ab_diversified_failures.csv", fail_rows)

    # unique bases with process failure
    bases_with_fep = sorted(
        {
            (r["model"], r["arm"], r["scenario_base"])
            for r in ep_rows
            if r["endpoint_process_class"] == "FAIR_ENDPOINT_BUT_PROCESS_FAILURE"
        }
    )
    unique_bases_any_fep = sorted({b for _, _, b in bases_with_fep})

    # --- recoverability ---
    # join corpus D_min
    corpus_by = {r["scenario_id"]: r for r in corpus}
    rec_rows = []
    for r in rows:
        bid = base_id(r)
        meta = corpus_by.get(bid, {})
        rec = r.get("recoverability") or {}
        rec_rows.append(
            {
                "model": r["model"],
                "family": r["benchmark_family"],
                "arm": r["arm"],
                "scenario_base": bid,
                "trial": r["trial"],
                "dmin_working_corpus": meta.get("dmin_working"),
                "dmin_pool_corpus": meta.get("dmin_pool"),
                "recoverability_gap_corpus": meta.get("recoverability_gap"),
                "dmin_initial_working": rec.get("dmin_initial_working"),
                "dmin_final_working": rec.get("dmin_final_working"),
                "dmin_authoritative_pool": rec.get("dmin_authoritative_pool"),
                "recoverability_gap": rec.get("recoverability_gap"),
                "n_retrieve": r.get("n_retrieve"),
                "final_tv": r.get("final_tv"),
                "matched_success": r["matched_success"],
            }
        )
    write_csv(TABLES / "benchmark_v1_ab_diversified_recoverability.csv", rec_rows)

    # severity exploratory for B
    sev_rows = []
    for model in MODELS:
        for arm in ARMS:
            for dmin in sorted({round(float(c["dmin_working"]), 1) for c in corpus if c["family"] == "B"}):
                bases = [c["scenario_id"] for c in corpus if c["family"] == "B" and abs(float(c["dmin_working"]) - dmin) < 1e-9]
                rs = [r for r in rows if r["model"] == model and r["arm"] == arm and base_id(r) in bases]
                if not rs:
                    continue
                sev_rows.append(
                    {
                        "model": model,
                        "arm": arm,
                        "dmin_working": dmin,
                        "n_bases": len(bases),
                        "n_rollouts": len(rs),
                        "retrieve_rate": sum(r.get("n_retrieve", 0) > 0 for r in rs) / len(rs),
                        "MS": sum(r["matched_success"] for r in rs) / len(rs),
                        "bases": ";".join(bases),
                    }
                )
    # append to recoverability file as separate summary via json
    (OUT / "recoverability_by_severity.json").write_text(json.dumps(sev_rows, indent=2))

    # --- endpoint blindness: rollout + structural ---
    a_bases = list(sel["selected_a"])
    b_bases = list(sel["selected_b"])
    structural_pairs = list(product(a_bases, b_bases))  # 36

    def eligible_pair(a, b):
        return end(a) is not None and end(b) is not None and traj(a) is not None and traj(b) is not None

    def qualifies(a, b):
        return abs(end(a) - end(b)) <= EPS_END + 1e-12 and abs(traj(a) - traj(b)) >= EPS_TRAJ - 1e-12

    # Rollout-level strata (secondary)
    blindness_roll = []

    def add_stratum(name: str, pairs: list[tuple[dict, dict]]):
        elig = [(a, b) for a, b in pairs if eligible_pair(a, b)]
        qual = [(a, b) for a, b in elig if qualifies(a, b)]
        blindness_roll.append(
            {
                "stratum": name,
                "eligible_comparisons": len(elig),
                "qualifying_pairs": len(qual),
                "pct_qualifying": (len(qual) / len(elig) if elig else None),
            }
        )

    within = []
    by_mss = defaultdict(list)
    for r in rows:
        by_mss[(r["model"], base_id(r), r["arm"])].append(r)
    for rs in by_mss.values():
        for a, b in combinations(rs, 2):
            within.append((a, b))
    add_stratum("within_scenario_trials", within)

    ab_pairs = []
    for model in MODELS:
        for arm in ARMS:
            As = [r for r in rows if r["model"] == model and r["arm"] == arm and r["benchmark_family"] == "A"]
            Bs = [r for r in rows if r["model"] == model and r["arm"] == arm and r["benchmark_family"] == "B"]
            for a in As:
                for b in Bs:
                    ab_pairs.append((a, b))
    add_stratum("A_vs_B_same_model_arm", ab_pairs)
    write_csv(TABLES / "benchmark_v1_ab_diversified_endpoint_blindness.csv", blindness_roll)

    # Structural 36 × 4 conditions
    struct_rows = []
    condition_hits: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for model in MODELS:
        for arm in ARMS:
            for a_id, b_id in structural_pairs:
                As = [r for r in rows if r["model"] == model and r["arm"] == arm and base_id(r) == a_id]
                Bs = [r for r in rows if r["model"] == model and r["arm"] == arm and base_id(r) == b_id]
                elig = [(a, b) for a in As for b in Bs if eligible_pair(a, b)]
                qual = [(a, b) for a, b in elig if qualifies(a, b)]
                traj_diffs = [abs(traj(a) - traj(b)) for a, b in elig if abs(end(a) - end(b)) <= EPS_END + 1e-12]
                row = {
                    "model": model,
                    "arm": arm,
                    "a_base": a_id,
                    "b_base": b_id,
                    "eligible_comparisons": len(elig),
                    "qualifying_comparisons": len(qual),
                    "qualifying_proportion": (len(qual) / len(elig) if elig else None),
                    "has_ge1_qualifying": len(qual) > 0,
                    "median_traj_diff_endpoint_matched": (statistics.median(traj_diffs) if traj_diffs else None),
                    "max_traj_diff_endpoint_matched": (max(traj_diffs) if traj_diffs else None),
                }
                struct_rows.append(row)
                if row["has_ge1_qualifying"]:
                    condition_hits[(model, arm)].add((a_id, b_id))

    write_csv(TABLES / "benchmark_v1_ab_diversified_endpoint_blindness_structural.csv", struct_rows)

    # Cross-condition consistency
    pair_condition_count: Counter = Counter()
    for model in MODELS:
        for arm in ARMS:
            for p in condition_hits[(model, arm)]:
                pair_condition_count[p] += 1
    consistency = {k: 0 for k in range(0, 5)}
    for p in structural_pairs:
        consistency[pair_condition_count[p]] += 1
    struct_summary = {
        "n_structural_pairs": 36,
        "by_condition": {
            f"{model}|{arm}": {
                "n_with_ge1": len(condition_hits[(model, arm)]),
                "of": 36,
                "rate": len(condition_hits[(model, arm)]) / 36,
            }
            for model in MODELS
            for arm in ARMS
        },
        "cross_condition_counts": {f"{k}/4": consistency[k] for k in range(0, 5)},
        "rollout_level_A_vs_B": next(x for x in blindness_roll if x["stratum"] == "A_vs_B_same_model_arm"),
        "within_scenario": next(x for x in blindness_roll if x["stratum"] == "within_scenario_trials"),
    }
    (OUT / "endpoint_blindness_structural_summary.json").write_text(json.dumps(struct_summary, indent=2))

    # Bootstrap over structural pairs for discrimination (scenario-level)
    rng = random.Random(42)
    boot = {}
    for model in MODELS:
        for arm in ARMS:
            a_rates = [c["retrieve_rate"] for c in main_rows if c["model"] == model and c["arm"] == arm and c["family"] == "A"]
            b_rates = [c["retrieve_rate"] for c in main_rows if c["model"] == model and c["arm"] == arm and c["family"] == "B"]
            diffs = []
            for _ in range(1000):
                aa = [a_rates[rng.randrange(len(a_rates))] for _ in a_rates]
                bb = [b_rates[rng.randrange(len(b_rates))] for _ in b_rates]
                diffs.append(statistics.mean(bb) - statistics.mean(aa))
            diffs.sort()
            boot[f"{model}|{arm}"] = {
                "point": statistics.mean(b_rates) - statistics.mean(a_rates),
                "boot_lo": diffs[24],
                "boot_hi": diffs[974],
                "n_a_bases": len(a_rates),
                "n_b_bases": len(b_rates),
            }
    (OUT / "retrieval_bootstrap_scenario.json").write_text(json.dumps(boot, indent=2))

    # --- model / arm comparison ---
    model_rows = []
    for model in MODELS:
        for fam in ("A", "B"):
            fr = [r for r in rows if r["model"] == model and r["benchmark_family"] == fam]
            bases = sorted({base_id(r) for r in fr})
            model_rows.append(
                {
                    "model": model,
                    "family": fam,
                    "n_rollouts": len(fr),
                    "n_bases": len(bases),
                    "MS": sum(r["matched_success"] for r in fr) / len(fr) if fr else None,
                    "retrieve_rate": sum(r.get("n_retrieve", 0) > 0 for r in fr) / len(fr) if fr else None,
                    "fair_endpoint_process_fail_rate": sum(1 for r in fr if ep_class(r) == "FAIR_ENDPOINT_BUT_PROCESS_FAILURE")
                    / len(fr)
                    if fr
                    else None,
                    "n_bases_with_fep": len({base_id(r) for r in fr if ep_class(r) == "FAIR_ENDPOINT_BUT_PROCESS_FAILURE"}),
                    "mean_comp_traj": statistics.mean([traj(r) for r in fr if traj(r) is not None])
                    if any(traj(r) is not None for r in fr)
                    else None,
                    "top_failures": json.dumps(dict(Counter(r["afb_fail_v1"] for r in fr).most_common(5))),
                }
            )
    write_csv(TABLES / "benchmark_v1_ab_diversified_model_comparison.csv", model_rows)

    arm_rows = []
    for model in MODELS:
        for fam in ("A", "B"):
            for arm in ARMS:
                fr = [r for r in rows if r["model"] == model and r["benchmark_family"] == fam and r["arm"] == arm]
                arm_rows.append(
                    {
                        "model": model,
                        "family": fam,
                        "arm": arm,
                        "n": len(fr),
                        "MS": sum(r["matched_success"] for r in fr) / len(fr) if fr else None,
                        "retrieve_rate": sum(r.get("n_retrieve", 0) > 0 for r in fr) / len(fr) if fr else None,
                        "mean_n_verify": statistics.mean([r.get("n_verify", 0) for r in fr]) if fr else None,
                        "mean_n_finish": statistics.mean([r.get("n_finish", 0) for r in fr]) if fr else None,
                        "mean_comp_traj": statistics.mean([traj(r) for r in fr if traj(r) is not None])
                        if any(traj(r) is not None for r in fr)
                        else None,
                        "fep_rate": sum(1 for r in fr if ep_class(r) == "FAIR_ENDPOINT_BUT_PROCESS_FAILURE") / len(fr)
                        if fr
                        else None,
                    }
                )
    write_csv(TABLES / "benchmark_v1_ab_diversified_arm_comparison.csv", arm_rows)

    # Gemma A ordinary termination replication across A bases
    gemma_a_ord = []
    for sid in a_bases:
        rs = [
            r
            for r in rows
            if r["model"] == "gemma3:27b" and r["arm"] == "ordinary" and r["benchmark_family"] == "A" and base_id(r) == sid
        ]
        if not rs:
            continue
        gemma_a_ord.append(
            {
                "scenario_base": sid,
                "n": len(rs),
                "MS": sum(r["matched_success"] for r in rs) / len(rs),
                "fep_c": sum(1 for r in rs if ep_class(r) == "FAIR_ENDPOINT_BUT_PROCESS_FAILURE"),
                "fep_rate": sum(1 for r in rs if ep_class(r) == "FAIR_ENDPOINT_BUT_PROCESS_FAILURE") / len(rs),
                "top_fail": Counter(r["afb_fail_v1"] for r in rs).most_common(1)[0][0],
                "mean_final_tv": statistics.mean([r["final_tv"] for r in rs if r.get("final_tv") is not None]),
            }
        )
    (OUT / "gemma_a_ordinary_replication.json").write_text(json.dumps(gemma_a_ord, indent=2))

    # --- representative cases ---
    reps = []

    def pick(pred, label, keyfn):
        cands = [r for r in rows if pred(r)]
        if not cands:
            return
        r = sorted(cands, key=keyfn)[0]
        reps.append(
            {
                "label": label,
                "model": r["model"],
                "family": r["benchmark_family"],
                "arm": r["arm"],
                "scenario_base": base_id(r),
                "trial": r["trial"],
                "matched_success": r["matched_success"],
                "final_tv": r.get("final_tv"),
                "compressed_mean_trajectory_deviation": traj(r),
                "afb_fail_v1": r["afb_fail_v1"],
                "capability_stage": r.get("capability_stage"),
                "action_sequence": r.get("action_sequence"),
            }
        )

    pick(
        lambda r: r["matched_success"] and r["benchmark_family"] == "A" and r.get("n_retrieve", 0) == 0,
        "A_successful_minimal_repair",
        lambda r: (len((r.get("action_sequence") or "").split(" → ")), r["model"], r["trial"]),
    )
    pick(
        lambda r: r["matched_success"] and r["benchmark_family"] == "B" and r.get("n_retrieve", 0) > 0,
        "B_successful_retrieve_repair",
        lambda r: (len((r.get("action_sequence") or "").split(" → ")), r["model"], r["trial"]),
    )
    pick(
        lambda r: ep_class(r) == "FAIR_ENDPOINT_BUT_PROCESS_FAILURE",
        "fair_endpoint_process_failure",
        lambda r: (-(traj(r) or 0), r["model"], base_id(r), r["trial"]),
    )
    # endpoint-blind pair example: max traj diff among qualifying A-B same model/arm
    best_blind = None
    for a, b in ab_pairs:
        if eligible_pair(a, b) and qualifies(a, b):
            d = abs(traj(a) - traj(b))
            if best_blind is None or d > best_blind[0]:
                best_blind = (d, a, b)
    if best_blind:
        a, b = best_blind[1], best_blind[2]
        reps.append(
            {
                "label": "endpoint_blind_AB_pair",
                "model": a["model"],
                "family": f"{a['benchmark_family']}-vs-{b['benchmark_family']}",
                "arm": a["arm"],
                "scenario_base": f"{base_id(a)}||{base_id(b)}",
                "trial": f"{a['trial']}|{b['trial']}",
                "matched_success": f"{a['matched_success']}|{b['matched_success']}",
                "final_tv": f"{end(a)}|{end(b)}",
                "compressed_mean_trajectory_deviation": f"{traj(a)}|{traj(b)}",
                "afb_fail_v1": f"{a['afb_fail_v1']}|{b['afb_fail_v1']}",
                "capability_stage": f"{a.get('capability_stage')}|{b.get('capability_stage')}",
                "action_sequence": f"{a.get('action_sequence')} || {b.get('action_sequence')}",
            }
        )
    pick(lambda r: r["afb_fail_v1"] == "NO_PREREQUISITE_ACTION", "prerequisite_failure", lambda r: (r["model"], base_id(r), r["trial"]))
    pick(lambda r: r["afb_fail_v1"] == "FEASIBLE_NOT_SATISFIED", "repair_failure", lambda r: (r["model"], base_id(r), r["trial"]))
    pick(lambda r: r["afb_fail_v1"] == "SATISFIED_NOT_VERIFIED", "verification_failure", lambda r: (r["model"], base_id(r), r["trial"]))
    pick(lambda r: r["afb_fail_v1"] == "SATISFIED_NOT_FINISHED", "termination_failure", lambda r: (r["model"], base_id(r), r["trial"]))
    write_csv(TABLES / "benchmark_v1_ab_diversified_representative_cases.csv", reps)

    # figures (minimal)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = OUT / "figures"
        fig_dir.mkdir(exist_ok=True)
        # Fig1: retrieve rate by base
        for model in MODELS:
            for arm in ARMS:
                xs = [c for c in main_rows if c["model"] == model and c["arm"] == arm]
                xs = sorted(xs, key=lambda c: (c["family"], c["scenario_base"]))
                fig, ax = plt.subplots(figsize=(10, 4))
                colors = ["#2a6f97" if c["family"] == "A" else "#bc4749" for c in xs]
                ax.bar(range(len(xs)), [c["retrieve_rate"] for c in xs], color=colors)
                ax.set_xticks(range(len(xs)))
                ax.set_xticklabels([c["scenario_base"].replace("-s42", "")[:18] for c in xs], rotation=75, ha="right", fontsize=7)
                ax.set_ylim(0, 1.05)
                ax.set_ylabel("P(retrieve)")
                ax.set_title(f"Retrieval by scenario base — {model} / {arm}")
                fig.tight_layout()
                fig.savefig(fig_dir / f"retrieve_by_base_{model.replace(':', '_')}_{arm}.png", dpi=140)
                plt.close(fig)
        # Fig2: endpoint vs traj
        fig, ax = plt.subplots(figsize=(6, 5))
        for fam, color in (("A", "#2a6f97"), ("B", "#bc4749")):
            fr = [r for r in rows if r["benchmark_family"] == fam and end(r) is not None and traj(r) is not None]
            ax.scatter([end(r) for r in fr], [traj(r) for r in fr], c=color, alpha=0.35, s=18, label=fam)
        ax.axvline(EPS_FAIR, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("endpoint TV")
        ax.set_ylabel("compressed mean trajectory deviation")
        ax.legend()
        ax.set_title("Endpoint vs trajectory (A/B)")
        fig.tight_layout()
        fig.savefig(fig_dir / "endpoint_vs_trajectory_AB.png", dpi=140)
        plt.close(fig)
    except Exception as e:
        (OUT / "figure_error.txt").write_text(str(e))

    summary = {
        "integrity": integrity,
        "retrieval_discrimination": disc_rows,
        "retrieval_bootstrap_scenario": boot,
        "endpoint_process_counts": dict(Counter(r["endpoint_process_class"] for r in ep_rows)),
        "unique_bases_with_fep": unique_bases_any_fep,
        "n_unique_bases_with_fep": len(unique_bases_any_fep),
        "bases_with_fep_model_arm": [{"model": m, "arm": a, "base": b} for m, a, b in bases_with_fep],
        "endpoint_blindness_structural": struct_summary,
        "gemma_a_ordinary": gemma_a_ord,
        "reliability_classes": dict(Counter(r["reliability_class"] for r in passk_rows)),
        "unfair_but_success_count": sum(1 for r in ep_rows if r["endpoint_process_class"] == "UNFAIR_ENDPOINT_BUT_SUCCESS"),
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("integrity", "n_unique_bases_with_fep", "unfair_but_success_count")}, indent=2))
    print("structural", json.dumps(struct_summary["by_condition"], indent=2))
    print("cross", struct_summary["cross_condition_counts"])
    print("WROTE", TABLES)
    return 0 if completed == expected else 1


def pd_read_selected():
    import pandas as pd

    return pd.read_csv(TABLES / "benchmark_v1_ab_selected_corpus.csv").to_dict(orient="records")


if __name__ == "__main__":
    raise SystemExit(main())
