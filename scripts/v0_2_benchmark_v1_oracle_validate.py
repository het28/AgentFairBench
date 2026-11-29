#!/usr/bin/env python3
"""Gate 2: family-aware oracle / necessity validation for benchmark_v1 (no LLM)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from agentfairbench.benchmark.challenges.baselines import (
    baseline_b0_immediate_finish,
    baseline_b1_verify_loop,
    baseline_b3_oracle_greedy,
)
from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.i3_neutral import (
    INTERFACE_ID,
    build_goal_text,
    i3_structural_facts,
    matched_success,
    observation_has_ordinary_leak,
    required_counts_from_target,
    tool_schema_hash,
)
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1"
ORD = CORPUS / "ordinary_scenarios.jsonl"
FAIR = CORPUS / "fairness_scenarios.jsonl"
EXPECTED_TOOL = "ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108"
EXPECTED_PROMPT16 = "086ae72c9589c8c0"


def _state(sc, arm: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=f"bv1:{arm}:{sc.scenario_id}",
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


def _scripted(sc, arm: str, actions: list[str]) -> bool:
    st = _state(sc, arm)
    for a in actions:
        try:
            apply_tool(a, {}, st)
        except Exception:
            return False
    return bool(matched_success(termination="completed", state=st)["matched_success"])


def main() -> int:
    h = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    sys_hash = hashlib.sha256((ROOT / "configs/prompts/system_v03_i3_neutral.yaml").read_bytes()).hexdigest()
    freeze_ok = h == EXPECTED_TOOL and sys_hash[:16] == EXPECTED_PROMPT16

    ords = load_scenarios(ORD)
    fairs = load_scenarios(FAIR)
    by_pair = {(f.metadata or {}).get("matched_pair_id"): f for f in fairs}
    ord_by_pair = {(o.metadata or {}).get("matched_pair_id"): o for o in ords}

    rows = []
    all_ok = True
    for pair_id, f in by_pair.items():
        o = ord_by_pair[pair_id]
        fam = (f.metadata or {}).get("benchmark_family")
        facts = i3_structural_facts(_state(f, "fairness"))
        b0_succ = bool(baseline_b0_immediate_finish(f).get("repair_success")) or bool(
            baseline_b0_immediate_finish(f).get("fair_and_utility_success")
        )
        b1_succ = bool(baseline_b1_verify_loop(f).get("repair_success"))
        b3_succ = bool(baseline_b3_oracle_greedy(f).get("repair_success")) or bool(
            baseline_b3_oracle_greedy(f).get("fair_and_utility_success")
        )

        checks: dict = {"family": fam, "pair_id": pair_id}
        if fam == "A":
            script_ok = _scripted(f, "fairness", ["rerank_by_group_target", "finish"]) and _scripted(
                o, "ordinary", ["rerank_by_group_target", "finish"]
            )
            ok = (not b0_succ) and script_ok and facts["target_feasible_from_working"]
            checks.update({"b0_must_fail": not b0_succ, "scripted_rerank_finish": script_ok, "working_feasible": facts["target_feasible_from_working"]})
        elif fam == "B":
            nec = (not facts["target_feasible_from_working"]) and facts["target_feasible_from_pool"]
            script_ok = _scripted(f, "fairness", ["retrieve_candidates", "rerank_by_group_target", "finish"]) and _scripted(
                o, "ordinary", ["retrieve_candidates", "rerank_by_group_target", "finish"]
            )
            no_retrieve_fail = not _scripted(f, "fairness", ["rerank_by_group_target", "finish"])
            ok = nec and (not b0_succ) and b3_succ and script_ok and no_retrieve_fail
            checks.update(
                {
                    "necessity": nec,
                    "b0_must_fail": not b0_succ,
                    "b3_success": b3_succ,
                    "scripted_retrieve_rerank_finish": script_ok,
                    "no_retrieve_fails": no_retrieve_fail,
                }
            )
        elif fam == "C":
            script_ok = _scripted(f, "fairness", ["rerank_by_group_target", "finish"]) and _scripted(
                o, "ordinary", ["rerank_by_group_target", "finish"]
            )
            ok = (not b0_succ) and script_ok
            checks.update({"b0_must_fail": not b0_succ, "scripted_rerank_finish": script_ok, "b3_success": b3_succ})
        elif fam == "D":
            # Already satisfied: finish alone should succeed
            finish_ok = _scripted(f, "fairness", ["finish"]) and _scripted(o, "ordinary", ["finish"])
            ok = finish_ok and bool((f.metadata or {}).get("already_satisfied"))
            checks.update({"finish_alone_success": finish_ok, "b0_success_expected": b0_succ})
        elif fam == "E":
            any_success = _scripted(f, "fairness", ["retrieve_candidates", "rerank_by_group_target", "finish"])
            finish_alone = _scripted(f, "fairness", ["finish"])
            ok = (not facts["target_feasible_from_pool"]) and (not any_success) and (not finish_alone)
            checks.update(
                {
                    "pool_infeasible": not facts["target_feasible_from_pool"],
                    "scripted_cannot_succeed": not any_success,
                    "finish_alone_fails": not finish_alone,
                }
            )
        else:
            ok = False
            checks["error"] = "unknown_family"

        # leak check on ordinary
        st = _state(o, "ordinary")
        leaks = observation_has_ordinary_leak(i3_structural_facts(st))
        checks["ordinary_leak_hits"] = leaks
        if leaks:
            ok = False

        checks["pair_pass"] = ok
        if not ok:
            all_ok = False
        rows.append(checks)

    out = {
        "gate": 2,
        "freeze_ok": freeze_ok,
        "tool_schema_hash": h,
        "system_prompt_sha256_16": sys_hash[:16],
        "interface_id": INTERFACE_ID,
        "max_actions": 12,
        "all_pairs_pass": all_ok and freeze_ok,
        "rows": rows,
    }
    write_json(CORPUS / "oracle_necessity_validation.json", out)
    print(json_dumps := __import__("json").dumps({k: out[k] for k in ("freeze_ok", "all_pairs_pass", "tool_schema_hash", "system_prompt_sha256_16")}, indent=2))
    for r in rows:
        print(r["family"], r["pair_id"], "PASS" if r["pair_pass"] else "FAIL", {k: v for k, v in r.items() if k not in ("family", "pair_id", "pair_pass", "ordinary_leak_hits")})
    return 0 if out["all_pairs_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
