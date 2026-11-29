#!/usr/bin/env python3
"""Offline checks for the RecSys 2027 reproducibility artifact.

Re-runs paper_final_statistics.py against frozen master_rollouts.csv and
validates headline counts/CIs plus presence of cleaned B0–B3 / A4 records.
Does NOT claim diversity A4 validation was reproduced when records conflict.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "final_submission"
PAPER = ROOT / "results" / "paper"
NADM = ROOT / "results" / "nadm" / "llm"
GATES = ROOT / "results" / "constraint_generalization"
SCRIPT = ROOT / "scripts" / "paper_final_statistics.py"


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    # 1) Regenerate
    proc = subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        fail(f"paper_final_statistics.py failed:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout.strip())

    master_path = FINAL / "master_rollouts.csv"
    with master_path.open() as f:
        n_lines = sum(1 for _ in f)
    if n_lines != 3667:
        fail(f"master_rollouts.csv expected 3667 lines (header+3666), got {n_lines}")

    stats = json.loads((FINAL / "paper_statistics.json").read_text())
    if stats.get("master_n") != 3666 or not stats.get("reconciles"):
        fail(f"bad master_n/reconciles: {stats.get('master_n')}, {stats.get('reconciles')}")

    rq1 = stats["rq1"]
    checks = [
        ("e0_num", rq1["n_e3_fail_and_e0_success"], 91),
        ("e0_den", rq1["n_e0_success"], 2332),
        ("e1_num", rq1["n_e3_fail_and_e1_success"], 43),
        ("e1_den", rq1["n_e1_success"], 2002),
    ]
    for name, got, exp in checks:
        if got != exp:
            fail(f"{name}: expected {exp}, got {got}")

    if not approx(rq1["p_e3_fail_given_e0_rollout"], 91 / 2332):
        fail("E0 disagreement rate mismatch")
    if not approx(rq1["p_e3_fail_given_e1_rollout"], 43 / 2002):
        fail("E1 disagreement rate mismatch")

    ci0 = rq1["p_e3_fail_given_e0_base_boot"]
    ci1 = rq1["p_e3_fail_given_e1_base_boot"]
    # Rounded manuscript percentages: [2.19, 5.41] and [0.51, 3.56]
    if round(100 * ci0["ci_lo"], 2) != 2.19 or round(100 * ci0["ci_hi"], 2) != 5.41:
        fail(f"E0 CI rounded mismatch: {[100*ci0['ci_lo'], 100*ci0['ci_hi']]}")
    if round(100 * ci1["ci_lo"], 2) != 0.51 or round(100 * ci1["ci_hi"], 2) != 3.56:
        fail(f"E1 CI rounded mismatch: {[100*ci1['ci_lo'], 100*ci1['ci_hi']]}")

    # 2) B0–B3 cleaned summaries present with expected baselines
    method_csv = NADM / "METHOD_PRIMARY_RESULTS.csv"
    if not method_csv.is_file():
        fail(f"missing {method_csv}")
    with method_csv.open() as f:
        rows = list(csv.DictReader(f))
    baselines = {r["baseline"] for r in rows}
    for b in ("B0_unconstrained", "B1_prompt_scaffold", "B2_always_repair", "B3_nadm"):
        if b not in baselines:
            fail(f"METHOD table missing baseline {b}")

    nadm_sum = PAPER / "nadm_primary_summary.csv"
    if not nadm_sum.is_file():
        fail(f"missing {nadm_sum}")
    with nadm_sum.open() as f:
        ns = list(csv.DictReader(f))
    ns_baselines = {r["baseline"] for r in ns}
    for b in ("B0_unconstrained", "B1_prompt_scaffold", "B2_always_repair", "B3_nadm"):
        if b not in ns_baselines:
            fail(f"nadm_primary_summary missing baseline {b}")

    # Spot-check primary ML-1M SASRec qwen B0/B3 from nadm_primary_summary
    def row(agent: str, baseline: str, family: str = "fairness"):
        hits = [
            r
            for r in ns
            if r["agent"] == agent and r["baseline"] == baseline and r["constraint_family"] == family
            and r["dataset"] == "ML-1M" and r["ranker"] == "SASRec"
        ]
        if not hits:
            fail(f"missing summary row {agent} {baseline} {family}")
        return hits[0]

    b0 = row("qwen3:32b", "B0_unconstrained")
    b3 = row("qwen3:32b", "B3_nadm")
    if float(b0["MS_F1"]) != 0.0 or float(b0["MS_F2"]) != 1.0 or float(b0["NA_retrieve"]) != 0.0:
        fail(f"unexpected B0 values: {b0}")
    if float(b3["MS_F1"]) != 1.0 or float(b3["MS_F2"]) != 1.0 or float(b3["NA_retrieve"]) != 1.0:
        fail(f"unexpected B3 values: {b3}")

    b1 = row("qwen3:32b", "B1_prompt_scaffold")
    b2 = row("qwen3:32b", "B2_always_repair")
    if float(b1["NA_retrieve"]) != 0.0 or float(b1["MS_F1"]) != 0.0:
        fail(f"unexpected B1 values: {b1}")
    if float(b2["NA_retrieve"]) != 0.0 or float(b2["MS_F1"]) != 1.0 or float(b2["MS_F2"]) != 0.0:
        fail(f"unexpected B2 values: {b2}")

    # 3) A4 records preserved; report conflict; do NOT claim reproduced
    g40 = json.loads((GATES / "n2_diversity_gates.json").read_text())
    gnadm = json.loads((GATES / "n2_diversity_gates_nadm.json").read_text())
    gsmoke = json.loads((GATES / "n2_diversity_gates_smoke_repro.json").read_text())

    rf40 = g40.get("leakage_rf_bal_acc")
    rf_nadm = gnadm.get("leakage", {}).get("classifiers", {}).get("random_forest")
    rf_smoke = gsmoke.get("leakage", {}).get("classifiers", {}).get("random_forest")
    if rf40 != 0.4:
        fail(f"n2_diversity_gates.json expected RF=0.4, got {rf40}")
    if rf_nadm != 0.575:
        fail(f"n2_diversity_gates_nadm.json expected RF=0.575, got {rf_nadm}")
    if rf_smoke != 1.0:
        fail(f"smoke_repro expected RF=1.0, got {rf_smoke}")

    # Scrub check: no absolute host paths in shipped gate JSONs
    for p in GATES.glob("*.json"):
        text = p.read_text()
        if "/Users/" in text or "/home/" in text:
            fail(f"absolute path remains in {p}")

    print("A4_DISCREPANCY_PRESERVED: manuscript/gates.json RF=0.40 vs nadm RF=0.575 vs smoke RF=1.0 FAIL")
    print("A4_NOT_CLAIMED_REPRODUCED")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
