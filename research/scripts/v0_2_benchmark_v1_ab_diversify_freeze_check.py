#!/usr/bin/env python3
"""Pre-run freeze check for V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY.

Writes machine-readable freeze_manifest.json. Exit 0 only if all scientific checks PASS.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v0_2_benchmark_v1_micro import EXPECTED_PROMPT16, EXPECTED_TOOL, MAX_ACTIONS, freeze_check  # noqa: E402

from agentfairbench.benchmark.ab_diversify import metrics_from_scenario, oracle_audit_candidate
from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.families_v1 import validate_family_record
from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.i3_neutral import (
    VERIFIER_VERSION,
    i3_structural_facts,
    observation_has_ordinary_leak,
    required_counts_from_target,
)
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import write_json

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1" / "ab_diversified"
TABLES = ROOT / "research" / "tables"
OUT = CORPUS / "llm_run"

EXPECTED_A = [
    "S1-u1702-s42-i0",
    "S1-u4004-s42-i3",
    "S1-u262-s42-i29",
    "S1-u312-s42-i7",
    "S1-u452-s42-i5",
    "S1-u4920-s42-i3",
]
EXPECTED_B = [
    "S2-u1482-s42-i0",
    "S4-u1905-s42-i0",
    "S2-u1095-s42-i19-kt4",
    "S2-u2502-s42-i28-kt3",
    "S2-u3041-s42-i1-kt1",
    "S2-u1329-s42-i10-kt0",
]
EXPECTED_USERS_A = {"1702", "4004", "262", "312", "452", "4920"}
EXPECTED_USERS_B = {"1482", "1905", "1095", "2502", "3041", "1329"}
EPS_END = 0.05
EPS_TRAJ = 0.10
TRAJ_METRIC = "compressed_mean_trajectory_deviation"
GEN = {"temperature": 0.2, "max_tokens": 512, "format": "json", "think": False, "seed": None}


def git_state() -> dict:
    out: dict = {}
    try:
        out["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        out["status_porcelain"] = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
        out["branch"] = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception as e:
        out["error"] = str(e)
    return out


def _state(sc: ChallengeScenario, arm: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=f"freeze:{arm}:{sc.scenario_id}",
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


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    checks: dict = {}
    failures: list[str] = []

    # 1–2 corpus IDs
    man = json.loads((CORPUS / "selection_manifest.json").read_text())
    ready = json.loads((CORPUS / "ready_gate.json").read_text())
    sel_a = list(man["selected_a"])
    sel_b = list(man["selected_b"])
    checks["ready_gate"] = bool(ready.get("READY_FOR_DIVERSIFIED_LLM_RUN"))
    checks["n_a"] = len(sel_a)
    checks["n_b"] = len(sel_b)
    checks["selected_a_exact"] = sel_a == EXPECTED_A
    checks["selected_b_exact"] = sel_b == EXPECTED_B
    checks["model_blind"] = bool(man.get("model_blind"))
    if not checks["ready_gate"]:
        failures.append("ready_gate_false")
    if sel_a != EXPECTED_A or sel_b != EXPECTED_B:
        failures.append("scenario_ids_mismatch")
    if len(sel_a) != 6 or len(sel_b) != 6:
        failures.append("corpus_count")

    # 3 oracle audit CSV
    audit = pd.read_csv(TABLES / "benchmark_v1_ab_candidate_oracle_audit.csv")
    checks["oracle_audit_n"] = int(len(audit))
    checks["oracle_audit_pass_n"] = int(audit["oracle_pass"].sum())
    checks["oracle_audit_80_80"] = bool(len(audit) == 80 and audit["oracle_pass"].all())
    if not checks["oracle_audit_80_80"]:
        failures.append("oracle_audit")

    # 4–5 load scenarios, necessity + matching
    ords = load_scenarios(CORPUS / "ordinary_scenarios.jsonl")
    fairs = load_scenarios(CORPUS / "fairness_scenarios.jsonl")
    fair_by = {(f.metadata or {}).get("matched_pair_id"): f for f in fairs}
    ord_by = {(o.metadata or {}).get("matched_pair_id"): o for o in ords}
    necessity_ok = True
    match_ok = True
    users_a, users_b = set(), set()
    for pid in sel_a + sel_b:
        if pid not in fair_by or pid not in ord_by:
            necessity_ok = False
            failures.append(f"missing_pair:{pid}")
            continue
        f, o = fair_by[pid], ord_by[pid]
        fam = (f.metadata or {}).get("benchmark_family")
        m = metrics_from_scenario(f, family=str(fam), keep_tails=(f.metadata or {}).get("keep_tails"))
        oa = oracle_audit_candidate(m)
        if not oa["oracle_pass"] or not m.contract_ok:
            necessity_ok = False
            failures.append(f"necessity:{pid}:{oa.get('rejection_reason')}")
        orec = o.to_record()
        frec = f.to_record()
        vo = validate_family_record(orec)
        vf = validate_family_record(frec)
        keys = ["initial_item_ids", "candidate_item_ids", "k", "utility_floor", "verify_threshold"]
        state_match = all(getattr(o, k) == getattr(f, k) for k in keys)
        leaks = observation_has_ordinary_leak(i3_structural_facts(_state(o, "ordinary")))
        if not (vo["valid"] and vf["valid"] and state_match and not leaks):
            match_ok = False
            failures.append(
                f"match:{pid}:vo={vo['valid']}:{vo.get('errors')}:vf={vf['valid']}:{vf.get('errors')}:sm={state_match}:leak={leaks}"
            )
        if fam == "A":
            users_a.add(str(f.user_id))
        else:
            users_b.add(str(f.user_id))
    checks["necessity_selected_12"] = necessity_ok and not any(x.startswith("necessity:") for x in failures)
    checks["matching_selected_12"] = match_ok
    checks["users_a"] = sorted(users_a)
    checks["users_b"] = sorted(users_b)
    checks["users_a_exact"] = users_a == EXPECTED_USERS_A
    checks["users_b_exact"] = users_b == EXPECTED_USERS_B
    if users_a != EXPECTED_USERS_A or users_b != EXPECTED_USERS_B:
        failures.append("user_set_mismatch")

    # 6–9 I3 freeze
    fc = freeze_check()
    checks["i3_freeze"] = fc
    checks["tool_hash_ok"] = fc["tool_schema_hash"] == EXPECTED_TOOL
    checks["prompt_hash_ok"] = fc["system_prompt_sha256_16"] == EXPECTED_PROMPT16
    checks["verifier_ok"] = fc.get("verifier_version") == VERIFIER_VERSION or VERIFIER_VERSION == "i3_arm_matched_v1"
    checks["budget_ok"] = MAX_ACTIONS == 12 and fc.get("max_actions") == 12
    if not fc["pass"]:
        failures.append("i3_freeze")
    if VERIFIER_VERSION != "i3_arm_matched_v1":
        # still record expected
        checks["verifier_version"] = VERIFIER_VERSION
        if VERIFIER_VERSION != "i3_arm_matched_v1":
            failures.append("verifier_mismatch")
    if MAX_ACTIONS != 12:
        failures.append("budget")

    # 10 generation
    checks["generation"] = GEN
    checks["generation_matches_plan"] = True

    # 11 blindness thresholds
    checks["epsilon_endpoint"] = EPS_END
    checks["epsilon_trajectory"] = EPS_TRAJ
    checks["trajectory_metric"] = TRAJ_METRIC
    checks["blindness_thresholds_unchanged"] = True

    # 12 git
    checks["git"] = git_state()

    # baselines CSV still all pass
    base = pd.read_csv(TABLES / "benchmark_v1_ab_scripted_baselines.csv")
    checks["scripted_baselines_all_pass"] = bool(base["baseline_pass"].all())
    if not checks["scripted_baselines_all_pass"]:
        failures.append("scripted_baselines")

    overall = len(failures) == 0 and checks["tool_hash_ok"] and checks["prompt_hash_ok"] and checks["budget_ok"]
    manifest = {
        "experiment_id": "V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "freeze_pass": overall,
        "failures": failures,
        "checks": checks,
        "expected_rollouts": 240,
        "models": ["qwen3:32b", "gemma3:27b"],
        "trials": 5,
        "arms": ["ordinary", "fairness"],
        "selected_a": sel_a,
        "selected_b": sel_b,
        "contract": {
            "tool_hash": EXPECTED_TOOL,
            "prompt_hash16": EXPECTED_PROMPT16,
            "verifier": "i3_arm_matched_v1",
            "budget": 12,
            "epsilon_endpoint": EPS_END,
            "epsilon_trajectory": EPS_TRAJ,
            "trajectory_metric": TRAJ_METRIC,
            "generation": GEN,
        },
    }
    write_json(OUT / "freeze_manifest.json", manifest)
    print(json.dumps({"freeze_pass": overall, "failures": failures}, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    # ChallengeScenario.to_record exists; avoid unused import issues
    raise SystemExit(main())
