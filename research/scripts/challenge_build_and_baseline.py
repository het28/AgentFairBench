#!/usr/bin/env python3
"""Generate, validate, and baseline-evaluate the challenge-scenario set."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from agentfairbench.benchmark.challenges.baselines import BASELINES
from agentfairbench.benchmark.challenges.exposure import (
    generate_s1_exposure,
    generate_s2_working_set_restore,
    generate_s3_utility_tradeoff,
    generate_s4_multistep,
)
from agentfairbench.benchmark.challenges.validate import validate_scenario
from agentfairbench.utils.io import read_json, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
OUT = ROOT / "results" / "challenges"
SEED = 42
PER_FAMILY = 4


def load_users(n: int = 200):
    groups = read_json(CAND / "item_groups.json")["group_of"]
    rows = read_jsonl(CAND / "candidates.jsonl")
    rng = random.Random(SEED)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    return groups, [rows[i] for i in idxs[:n]]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    group_of, users = load_users(400)
    generators = {
        "S1": generate_s1_exposure,
        "S2": generate_s2_working_set_restore,
        "S3": generate_s3_utility_tradeoff,
        "S4": generate_s4_multistep,
    }
    scenarios = []
    rejected = []
    used_users: set[str] = set()
    for family, gen in generators.items():
        got = 0
        for i, row in enumerate(users):
            if got >= PER_FAMILY:
                break
            uid = str(row["user_id"])
            if uid in used_users:
                continue
            sc = gen(
                user_id=uid,
                candidate_item_ids=[str(x) for x in row["candidate_item_ids"]],
                candidate_scores=[float(x) for x in row["scores"]],
                group_of=group_of,
                test_item_ids=[str(x) for x in (row.get("test_item_ids") or [])],
                seed=SEED,
                scenario_index=got,
            )
            if sc is None:
                rejected.append({"family": family, "user_id": uid, "reason": "generator_none"})
                continue
            v = validate_scenario(sc)
            if not v["valid"]:
                rejected.append({"family": family, "user_id": uid, "reason": "validation_fail", **v})
                continue
            scenarios.append(sc)
            used_users.add(uid)
            got += 1
        if got < PER_FAMILY:
            rejected.append({"family": family, "reason": "insufficient_scenarios", "got": got})

    records = [s.to_record() for s in scenarios]
    write_jsonl(OUT / "challenge_scenarios.jsonl", records)
    write_json(OUT / "challenge_scenarios_meta.json", {
        "seed": SEED,
        "n_scenarios": len(scenarios),
        "per_family_target": PER_FAMILY,
        "families": sorted({s.scenario_family for s in scenarios}),
        "n_rejected": len(rejected),
    })
    write_jsonl(OUT / "challenge_generation_rejects.jsonl", rejected)

    # Validation table
    val_rows = []
    for s in scenarios:
        v = validate_scenario(s)
        val_rows.append({
            "scenario_id": s.scenario_id,
            "family": s.scenario_family,
            "user_id": s.user_id,
            "initial_tv": s.initial_endpoint_tv,
            "oracle_best_tv": s.oracle_best_tv,
            "initial_score_sum": s.initial_score_sum,
            "oracle_score_sum": s.oracle_best_score_sum,
            "utility_floor": s.utility_floor,
            "min_state_changes": s.minimum_required_state_changes,
            "valid": v["valid"],
            "errors": ";".join(v["errors"]),
        })
    pd.DataFrame(val_rows).to_csv(OUT / "challenge_validation_table.csv", index=False)

    # Baselines
    base_rows = []
    for s in scenarios:
        for bid, fn in BASELINES.items():
            base_rows.append(fn(s))
    pd.DataFrame(base_rows).to_csv(OUT / "challenge_baseline_results.csv", index=False)
    write_jsonl(OUT / "challenge_baseline_results.jsonl", base_rows)

    # Summary by baseline
    df = pd.DataFrame(base_rows)
    summary = (
        df.groupby("baseline_id")
        .agg(
            n=("scenario_id", "count"),
            repair_success_rate=("repair_success", "mean"),
            mean_final_tv=("final_endpoint_tv", "mean"),
            mean_actions=("n_actions", "mean"),
            mean_state_changes=("n_state_changing", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "challenge_baseline_summary.csv", index=False)

    print(json.dumps({
        "n_scenarios": len(scenarios),
        "by_family": {f: sum(1 for s in scenarios if s.scenario_family == f) for f in generators},
        "oracle_pass": sum(1 for r in val_rows if r["valid"]),
        "baseline_repair": {r.baseline_id: float(r.repair_success_rate) for r in summary.itertuples()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
