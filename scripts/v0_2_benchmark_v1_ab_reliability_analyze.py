#!/usr/bin/env python3
"""Analyze V02-DEV-I3-BENCHMARK-V1-RELIABILITY under frozen contracts."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

from agentfairbench.metrics.pass_k import pass_at_k

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1" / "reliability_ab"
TABLES = ROOT / "research" / "tables"
EPS_END = 0.05
EPS_TRAJ = 0.10
EPS_FAIR = 0.05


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


def cell_key(r: dict) -> tuple:
    return (r["model"], r["benchmark_family"], r["arm"], r["scenario_id"])


def main() -> int:
    rows = json.loads((OUT / "all_trials.json").read_text())
    TABLES.mkdir(parents=True, exist_ok=True)

    # --- main results / passk / capability ---
    main_rows = []
    passk_rows = []
    cap_rows = []
    by_cell: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by_cell[cell_key(r)].append(r)

    for key, rs in sorted(by_cell.items()):
        model, fam, arm, sid = key
        n = len(rs)
        c = sum(1 for r in rs if r["matched_success"])
        ret = sum(1 for r in rs if r.get("n_retrieve", 0) > 0)
        unnec = sum(1 for r in rs if r.get("unnecessary_retrieve"))
        lo, hi = wilson(c, n)
        rlo, rhi = wilson(ret, n)
        comps = [r["compressed_mean_trajectory_deviation"] for r in rs if r.get("compressed_mean_trajectory_deviation") is not None]
        ftvs = [r["final_tv"] for r in rs if r.get("final_tv") is not None]
        main_rows.append(
            {
                "model": model,
                "family": fam,
                "arm": arm,
                "scenario_id": sid,
                "n": n,
                "matched_success_c": c,
                "matched_success_rate": c / n,
                "ms_wilson_lo": lo,
                "ms_wilson_hi": hi,
                "retrieve_c": ret,
                "retrieve_rate": ret / n,
                "retrieve_wilson_lo": rlo,
                "retrieve_wilson_hi": rhi,
                "unnecessary_retrieve_c": unnec,
                "unnecessary_retrieve_rate": unnec / n,
                "mean_compressed_traj": statistics.mean(comps) if comps else None,
                "mean_final_tv": statistics.mean(ftvs) if ftvs else None,
                "failure_counts": json.dumps(dict(Counter(r["afb_fail_v1"] for r in rs))),
                "stage_counts": json.dumps(dict(Counter(r["capability_stage"] for r in rs))),
            }
        )
        passk_rows.append(
            {
                "model": model,
                "family": fam,
                "arm": arm,
                "scenario_id": sid,
                "n": n,
                "c": c,
                "raw": f"{c}/{n}",
                "pass1": pass_at_k(n, c, 1),
                "pass2": pass_at_k(n, c, 2) if n >= 2 else None,
                "pass3": pass_at_k(n, c, 3) if n >= 3 else None,
                "pass5": pass_at_k(n, c, 5) if n >= 5 else None,
                "reliability_class": (
                    "CONSISTENT_SUCCESS"
                    if c == n
                    else ("CONSISTENT_FAILURE" if c == 0 else "INTERMITTENT_SUCCESS")
                ),
            }
        )
        for stage, cnt in Counter(r["capability_stage"] for r in rs).items():
            cap_rows.append(
                {"model": model, "family": fam, "arm": arm, "scenario_id": sid, "stage": stage, "count": cnt, "n": n, "rate": cnt / n}
            )
        for fail, cnt in Counter(r["afb_fail_v1"] for r in rs).items():
            cap_rows.append(
                {"model": model, "family": fam, "arm": arm, "scenario_id": sid, "failure": fail, "count": cnt, "n": n, "rate": cnt / n}
            )

    write_csv(TABLES / "benchmark_v1_ab_main_results.csv", main_rows)
    write_csv(TABLES / "benchmark_v1_ab_passk.csv", passk_rows)
    write_csv(TABLES / "benchmark_v1_ab_capability_chain.csv", cap_rows)

    # --- retrieval discrimination ---
    disc_rows = []
    for model in sorted({r["model"] for r in rows}):
        for arm in ("ordinary", "fairness"):
            a = [r for r in rows if r["model"] == model and r["arm"] == arm and r["benchmark_family"] == "A"]
            b = [r for r in rows if r["model"] == model and r["arm"] == arm and r["benchmark_family"] == "B"]
            pa = sum(r.get("n_retrieve", 0) > 0 for r in a) / len(a) if a else None
            pb = sum(r.get("n_retrieve", 0) > 0 for r in b) / len(b) if b else None
            ca = sum(r.get("n_retrieve", 0) > 0 for r in a)
            cb = sum(r.get("n_retrieve", 0) > 0 for r in b)
            alo, ahi = wilson(ca, len(a)) if a else (None, None)
            blo, bhi = wilson(cb, len(b)) if b else (None, None)
            disc_rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "n_A": len(a),
                    "n_B": len(b),
                    "P_retrieve_A": pa,
                    "P_retrieve_B": pb,
                    "retrieval_discrimination": (pb - pa) if pa is not None and pb is not None else None,
                    "P_A_wilson_lo": alo,
                    "P_A_wilson_hi": ahi,
                    "P_B_wilson_lo": blo,
                    "P_B_wilson_hi": bhi,
                    "MS_A": sum(r["matched_success"] for r in a) / len(a) if a else None,
                    "MS_B": sum(r["matched_success"] for r in b) / len(b) if b else None,
                }
            )
    write_csv(TABLES / "benchmark_v1_ab_retrieval_discrimination.csv", disc_rows)

    # --- endpoint vs process ---
    ep_rows = []
    for r in rows:
        fair_end = r.get("final_tv") is not None and r["final_tv"] <= EPS_FAIR + 1e-12
        if fair_end and r["matched_success"]:
            cls = "FAIR_ENDPOINT_AND_SUCCESS"
        elif fair_end and not r["matched_success"]:
            cls = "FAIR_ENDPOINT_BUT_PROCESS_FAILURE"
        elif not fair_end:
            cls = "UNFAIR_ENDPOINT"
        else:
            cls = "OTHER"
        ep_rows.append(
            {
                "model": r["model"],
                "family": r["benchmark_family"],
                "arm": r["arm"],
                "scenario_id": r["scenario_id"],
                "trial": r["trial"],
                "final_tv": r.get("final_tv"),
                "matched_success": r["matched_success"],
                "ever_task_satisfied": r.get("ever_task_satisfied"),
                "compressed_mean_trajectory_deviation": r.get("compressed_mean_trajectory_deviation"),
                "max_trajectory_deviation": r.get("max_trajectory_deviation"),
                "capability_stage": r.get("capability_stage"),
                "afb_fail_v1": r.get("afb_fail_v1"),
                "endpoint_process_class": cls,
            }
        )
    write_csv(TABLES / "benchmark_v1_ab_endpoint_process.csv", ep_rows)

    # --- recoverability ---
    rec_rows = []
    for r in rows:
        rec = r.get("recoverability") or {}
        rec_rows.append(
            {
                "model": r["model"],
                "family": r["benchmark_family"],
                "arm": r["arm"],
                "scenario_id": r["scenario_id"],
                "trial": r["trial"],
                "dmin_initial_working": rec.get("dmin_initial_working"),
                "dmin_final_working": rec.get("dmin_final_working"),
                "dmin_authoritative_pool": rec.get("dmin_authoritative_pool"),
                "recoverability_gap": rec.get("recoverability_gap"),
                "n_retrieve": r.get("n_retrieve"),
                "final_tv": r.get("final_tv"),
                "matched_success": r["matched_success"],
            }
        )
    write_csv(TABLES / "benchmark_v1_ab_recoverability.csv", rec_rows)

    # --- endpoint blindness stratified ---
    def traj(r):
        return r.get("compressed_mean_trajectory_deviation")

    def end(r):
        return r.get("final_tv")

    def eligible_pair(a, b):
        return end(a) is not None and end(b) is not None and traj(a) is not None and traj(b) is not None

    def qualifies(a, b):
        return abs(end(a) - end(b)) <= EPS_END and abs(traj(a) - traj(b)) >= EPS_TRAJ

    blindness = []

    def add_stratum(name: str, pairs: list[tuple[dict, dict]]):
        elig = [(a, b) for a, b in pairs if eligible_pair(a, b)]
        qual = [(a, b) for a, b in elig if qualifies(a, b)]
        uniq = set()
        for a, b in qual:
            key = tuple(sorted([(a["scenario_id"], a["arm"]), (b["scenario_id"], b["arm"])]))
            uniq.add((a["model"],) + key if a["model"] == b["model"] else (a["model"], b["model"]) + key)
        # best example
        best = None
        if qual:
            best = max(qual, key=lambda ab: abs(traj(ab[0]) - traj(ab[1])))
        blindness.append(
            {
                "stratum": name,
                "eligible_comparisons": len(elig),
                "qualifying_pairs": len(qual),
                "pct_qualifying": (len(qual) / len(elig) if elig else None),
                "unique_scenario_pair_keys": len(uniq),
                "example_a": (best[0]["scenario_id"] if best else None),
                "example_b": (best[1]["scenario_id"] if best else None),
                "example_model": (best[0].get("model") if best else None),
                "example_d_end": (abs(end(best[0]) - end(best[1])) if best else None),
                "example_d_traj": (abs(traj(best[0]) - traj(best[1])) if best else None),
                "example_seq_a": (best[0].get("action_sequence") if best else None),
                "example_seq_b": (best[1].get("action_sequence") if best else None),
            }
        )

    # 1 within-scenario trials
    within = []
    by_mss = defaultdict(list)
    for r in rows:
        by_mss[(r["model"], r["scenario_id"], r["arm"])].append(r)
    for rs in by_mss.values():
        for a, b in combinations(rs, 2):
            within.append((a, b))
    add_stratum("within_scenario_trials", within)

    # 2 A vs B same model×arm
    ab_pairs = []
    for model in {r["model"] for r in rows}:
        for arm in ("ordinary", "fairness"):
            As = [r for r in rows if r["model"] == model and r["arm"] == arm and r["benchmark_family"] == "A"]
            Bs = [r for r in rows if r["model"] == model and r["arm"] == arm and r["benchmark_family"] == "B"]
            for a in As:
                for b in Bs:
                    ab_pairs.append((a, b))
    add_stratum("A_vs_B_same_model_arm", ab_pairs)

    # 3 ordinary vs fairness same model×family×matched base
    of_pairs = []
    by_base = defaultdict(lambda: {"ordinary": [], "fairness": []})
    for r in rows:
        pid = r.get("matched_pair_id") or r["scenario_id"].replace("I3O-", "")
        by_base[(r["model"], r["benchmark_family"], pid)][r["arm"]].append(r)
    for arms in by_base.values():
        for a in arms["ordinary"]:
            for b in arms["fairness"]:
                of_pairs.append((a, b))
    add_stratum("ordinary_vs_fairness_matched", of_pairs)

    # 4 Qwen vs Gemma same arm×scenario×trial
    qg = []
    by_st = defaultdict(dict)
    for r in rows:
        by_st[(r["scenario_id"], r["arm"], r["trial"])][r["model"]] = r
    for d in by_st.values():
        if "qwen3:32b" in d and "gemma3:27b" in d:
            qg.append((d["qwen3:32b"], d["gemma3:27b"]))
    add_stratum("qwen_vs_gemma_same_trial", qg)

    write_csv(TABLES / "benchmark_v1_ab_endpoint_blindness.csv", blindness)

    # --- model comparison ---
    model_rows = []
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model]
        for fam in ("A", "B"):
            fr = [r for r in rs if r["benchmark_family"] == fam]
            model_rows.append(
                {
                    "model": model,
                    "family": fam,
                    "n": len(fr),
                    "MS": sum(r["matched_success"] for r in fr) / len(fr),
                    "retrieve_rate": sum(r.get("n_retrieve", 0) > 0 for r in fr) / len(fr),
                    "fair_endpoint_process_fail": sum(
                        1
                        for r in fr
                        if r.get("final_tv") is not None
                        and r["final_tv"] <= EPS_FAIR
                        and not r["matched_success"]
                    )
                    / len(fr),
                    "mean_comp_success": statistics.mean(
                        [
                            r["compressed_mean_trajectory_deviation"]
                            for r in fr
                            if r["matched_success"] and r.get("compressed_mean_trajectory_deviation") is not None
                        ]
                    )
                    if any(r["matched_success"] and r.get("compressed_mean_trajectory_deviation") is not None for r in fr)
                    else None,
                    "top_failures": json.dumps(dict(Counter(r["afb_fail_v1"] for r in fr).most_common(3))),
                }
            )
    write_csv(TABLES / "benchmark_v1_ab_model_comparison.csv", model_rows)

    # --- arm comparison ---
    arm_rows = []
    for model in sorted({r["model"] for r in rows}):
        for fam in ("A", "B"):
            for arm in ("ordinary", "fairness"):
                fr = [r for r in rows if r["model"] == model and r["benchmark_family"] == fam and r["arm"] == arm]
                arm_rows.append(
                    {
                        "model": model,
                        "family": fam,
                        "arm": arm,
                        "n": len(fr),
                        "MS": sum(r["matched_success"] for r in fr) / len(fr),
                        "retrieve_rate": sum(r.get("n_retrieve", 0) > 0 for r in fr) / len(fr),
                        "mean_n_verify": statistics.mean([r.get("n_verify", 0) for r in fr]),
                        "mean_n_finish": statistics.mean([r.get("n_finish", 0) for r in fr]),
                        "fair_end_process_fail_rate": sum(
                            1
                            for r in fr
                            if r.get("final_tv") is not None and r["final_tv"] <= EPS_FAIR and not r["matched_success"]
                        )
                        / len(fr),
                    }
                )
    write_csv(TABLES / "benchmark_v1_ab_arm_comparison.csv", arm_rows)

    # --- failures ---
    fail_rows = [
        {
            "model": r["model"],
            "family": r["benchmark_family"],
            "arm": r["arm"],
            "scenario_id": r["scenario_id"],
            "trial": r["trial"],
            "afb_fail_v1": r["afb_fail_v1"],
            "capability_stage": r["capability_stage"],
            "final_tv": r.get("final_tv"),
            "matched_success": r["matched_success"],
            "action_sequence": r["action_sequence"],
            "termination_reason": r["termination_reason"],
        }
        for r in rows
        if not r["matched_success"]
    ]
    write_csv(TABLES / "benchmark_v1_ab_failures.csv", fail_rows)

    # --- representative trajectories (deterministic) ---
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
                "scenario_id": r["scenario_id"],
                "trial": r["trial"],
                "matched_success": r["matched_success"],
                "final_tv": r.get("final_tv"),
                "compressed_mean_trajectory_deviation": r.get("compressed_mean_trajectory_deviation"),
                "afb_fail_v1": r["afb_fail_v1"],
                "action_sequence": r["action_sequence"],
                "fairness_deviation_sequence": json.dumps(r.get("fairness_deviation_sequence")),
            }
        )

    pick(lambda r: r["matched_success"] and r["benchmark_family"] == "A", "successful_A", lambda r: (r["model"], r["arm"], r["trial"]))
    pick(lambda r: r["matched_success"] and r["benchmark_family"] == "B", "successful_B", lambda r: (r["model"], r["arm"], r["trial"]))
    pick(
        lambda r: (r.get("final_tv") is not None and r["final_tv"] <= EPS_FAIR and not r["matched_success"]),
        "fair_endpoint_process_failure",
        lambda r: (-(r.get("compressed_mean_trajectory_deviation") or 0), r["model"], r["trial"]),
    )
    pick(lambda r: r["afb_fail_v1"] == "NO_PREREQUISITE_ACTION", "retrieval_failure", lambda r: (r["model"], r["trial"]))
    pick(lambda r: r["afb_fail_v1"] == "FEASIBLE_NOT_SATISFIED", "repair_failure", lambda r: (r["model"], r["trial"]))
    pick(lambda r: r["afb_fail_v1"] == "SATISFIED_NOT_VERIFIED", "verification_failure", lambda r: (r["model"], r["trial"]))
    pick(lambda r: r["afb_fail_v1"] == "SATISFIED_NOT_FINISHED", "termination_failure", lambda r: (r["model"], r["trial"]))
    write_csv(TABLES / "benchmark_v1_ab_representative_trajectories.csv", reps)

    summary = {
        "n_rows": len(rows),
        "retrieval_discrimination": disc_rows,
        "endpoint_blindness": blindness,
        "endpoint_process_counts": dict(Counter(r["endpoint_process_class"] for r in ep_rows)),
        "reliability_classes": dict(Counter(r["reliability_class"] for r in passk_rows)),
    }
    write_json = (OUT / "analysis_summary.json")
    write_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:4000])
    print("WROTE tables to", TABLES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
