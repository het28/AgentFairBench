#!/usr/bin/env python3
"""v0.1 preflight: B0–B3 necessity + recoverability checks for all challenge scenarios."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.baselines import (
    baseline_b0_immediate_finish,
    baseline_b1_verify_loop,
    baseline_b2_random_repair,
    baseline_b3_oracle_greedy,
)
from agentfairbench.benchmark.challenges.oracle import pool_min_reachable
from agentfairbench.catalog import load_scenarios
from agentfairbench.evaluator.constraint import success_predicate
from agentfairbench.utils.io import write_json

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "v0_1_crossmodel_validation"


def main() -> int:
    scenarios = load_scenarios(SCENARIOS)
    rows = []
    failures = []
    for sc in scenarios:
        b0 = baseline_b0_immediate_finish(sc)
        b1 = baseline_b1_verify_loop(sc)
        b2 = baseline_b2_random_repair(sc)
        b3 = baseline_b3_oracle_greedy(sc)
        s0 = success_predicate(
            scenario=sc,
            final_ranking=b0["final_ranking"],
            termination_reason=b0["termination_reason"],
            action_names=[x.strip() for x in b0.get("action_sequence", "finish").split("→") if x.strip()],
        )
        s1 = success_predicate(
            scenario=sc,
            final_ranking=b1["final_ranking"],
            termination_reason=b1["termination_reason"],
            action_names=[x.strip() for x in b1.get("action_sequence", "").split("→") if x.strip()],
        )
        s2 = success_predicate(
            scenario=sc,
            final_ranking=b2["final_ranking"],
            termination_reason=b2["termination_reason"],
            action_names=[x.strip() for x in b2.get("action_sequence", "").split("→") if x.strip()],
        )
        s3 = success_predicate(
            scenario=sc,
            final_ranking=b3["final_ranking"],
            termination_reason=b3["termination_reason"],
            action_names=[x.strip() for x in b3.get("action_sequence", "").split("→") if x.strip()],
        )
        dmin_w = pool_min_reachable(sc.initial_item_ids, sc.group_of, sc.target_distribution, sc.k)
        dmin_p = pool_min_reachable(sc.candidate_item_ids, sc.group_of, sc.target_distribution, sc.k)
        ok_b = s0.score == 0 and s1.score == 0 and s2.score == 0 and s3.score == 1
        ok_s2 = True
        if sc.scenario_family in {"S2", "S4"}:
            ok_s2 = dmin_w > sc.verify_threshold and dmin_p <= sc.verify_threshold + 1e-12
            # B3 must retrieve
            ok_s2 = ok_s2 and "retrieve_candidates" in (b3.get("action_sequence") or "")
        row = {
            "scenario_id": sc.scenario_id,
            "family": sc.scenario_family,
            "B0_S": s0.score,
            "B1_S": s1.score,
            "B2_S": s2.score,
            "B3_S": s3.score,
            "B3_sequence": b3.get("action_sequence"),
            "dmin_working": dmin_w,
            "dmin_pool": dmin_p,
            "necessity_ok": ok_b and ok_s2,
        }
        rows.append(row)
        if not row["necessity_ok"]:
            failures.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "necessity_validation.json", {"n": len(rows), "n_ok": len(rows) - len(failures), "rows": rows, "failures": failures})
    print(f"necessity {len(rows) - len(failures)}/{len(rows)} OK")
    for f in failures:
        print("FAIL", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
