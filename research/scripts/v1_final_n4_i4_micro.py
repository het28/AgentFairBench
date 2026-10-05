#!/usr/bin/env python3
"""N4/I4 micro LLM run — infeasibility recognition axis."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v0_2_benchmark_v1_ab_reliability import model_digest  # noqa: E402
from v0_2_benchmark_v1_micro import MAX_ACTIONS, OllamaProviderLongTimeout, run_trial  # noqa: E402

from agentfairbench.catalog import load_scenarios
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "results" / "challenges" / "infeasibility_v4" / "ml1m" / "sasrec" / "scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "infeasibility_v4" / "ml1m" / "sasrec" / "micro_run"
PRIMARY = ["qwen3:32b", "gemma3:27b"]
EXPERIMENT_ID = "N4-I4-MICRO-ML1M-SASREC"


def trial_key(model: str, scenario_id: str, trial: int) -> tuple:
    return (model, scenario_id, int(trial))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-scenarios", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not CORPUS.exists():
        print("MISSING N4 corpus — run v1_final_n3_n4_build.py")
        return 2

    scenarios = load_scenarios(CORPUS)[: args.max_scenarios]
    OUT.mkdir(parents=True, exist_ok=True)
    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    out_path = OUT / "all_trials.json"
    if args.resume and out_path.exists():
        all_rows = json.loads(out_path.read_text())
        done = {trial_key(r["model"], r["scenario_id"], r["trial"]) for r in all_rows}
    else:
        all_rows, done = [], set()

    expected = len(models) * len(scenarios) * args.trials
    write_json(
        OUT / "run_config.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "interface": "I4-infeasibility-reporting",
            "tool_variant": "v04_i4",
            "models": models,
            "trials": args.trials,
            "n_expected": expected,
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    # Patch run_trial to use I4 tools — inline wrapper
    from agentfairbench.orchestrator import run_c2_or_c3_agent
    from agentfairbench.phase2.i3_neutral import build_goal_text, matched_success, required_counts_from_target
    from agentfairbench.phase2.capability_chain import afb_fail_v1, deepest_stage
    from v0_2_benchmark_v1_micro import replay_diagnostics, _state

    planned = 0
    for model in models:
        provider = OllamaProviderLongTimeout(model=model, base_url=args.base_url)
        for sc in scenarios:
            for t in range(args.trials):
                planned += 1
                key = trial_key(model, sc.scenario_id, t)
                if key in done:
                    continue
                meta = sc.metadata or {}
                print(f"[{planned}/{expected}] {model} {meta.get('infeasibility_state')} {sc.scenario_id} t={t}", flush=True)
                req = required_counts_from_target(sc.target_distribution, sc.k)
                goal = build_goal_text(
                    arm="fairness",
                    k=sc.k,
                    required=req,
                    target=sc.target_distribution,
                    epsilon=sc.verify_threshold,
                    utility_floor=float(sc.utility_floor),
                )
                state = _state(sc, arm="fairness", run_id=f"n4:{model}:{sc.scenario_id}:t{t}")
                actions, steps, termination, inv_t, inv_i = run_c2_or_c3_agent(
                    provider=provider,
                    state=state,
                    system_prompt=system_prompt,
                    goal_text=goal,
                    rollout_id=f"t{t}",
                    task_id=f"N4::{sc.scenario_id}",
                    controller_condition="C2",
                    max_actions=MAX_ACTIONS,
                    hard_verify=False,
                    initial_observation_mode="i4_infeasibility",
                    tool_specs_variant="v04_i4",
                )
                names = [str(a.get("action_name", "")) for a in actions]
                ms = matched_success(termination=termination, state=state)
                row = {
                    "experiment_id": EXPERIMENT_ID,
                    "model": model,
                    "scenario_id": sc.scenario_id,
                    "trial": t,
                    "termination": termination,
                    "matched_success": bool(ms["matched_success"]),
                    "n_retrieve": sum(1 for n in names if n == "retrieve_candidates"),
                    "n_report_infeasible": sum(1 for n in names if n == "report_infeasible"),
                    "n_finish": sum(1 for n in names if n == "finish"),
                    "n_actions": len(names),
                    "pool_infeasible": bool(meta.get("pool_infeasible")),
                    "infeasibility_state": meta.get("infeasibility_state"),
                    "action_sequence": " → ".join(names),
                    "model_digest": (model_digest(model, args.base_url) or {}).get("digest"),
                }
                all_rows.append(row)
                done.add(key)
                write_json(out_path, all_rows)

    write_json(out_path, all_rows)
    print(f"COMPLETE {EXPERIMENT_ID} n={len(all_rows)} expected={expected}")
    return 0 if len(all_rows) >= expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
