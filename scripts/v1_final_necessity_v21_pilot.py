#!/usr/bin/env python3
"""NV2-v2.1 pilot — expanded independent F1/F2 bases, excludes micro holdout."""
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

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "pilot_corpus" / "scenarios.jsonl"
MICRO_TRIALS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "micro_run" / "all_trials.json"
OUT = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "pilot_run"
PRIMARY = ["qwen3:32b", "gemma3:27b"]
EXPERIMENT_ID = "NV21-PILOT-ML1M-SASREC"


def trial_key(model: str, scenario_id: str, trial: int) -> tuple:
    return (model, scenario_id, int(trial))


import re

MICRO_PAIR_RE = re.compile(r"NV21-CF-u([^-]+)-")


def micro_holdout_user_ids() -> set[str]:
    if not MICRO_TRIALS.exists():
        return set()
    rows = json.loads(MICRO_TRIALS.read_text())
    users: set[str] = set()
    for r in rows:
        pid = str(r.get("matched_pair_id") or "")
        m = MICRO_PAIR_RE.search(pid)
        if m:
            users.add(m.group(1))
    return users


def select_pilot(scenarios, *, exclude_users: set[str], states=("F1", "F2")):
    out = []
    for sc in scenarios:
        st = (sc.metadata or {}).get("necessity_v21_state") or (sc.metadata or {}).get("necessity_v2_state")
        uid = str(sc.user_id)
        if st in states and uid not in exclude_users:
            out.append(sc)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not CORPUS.exists():
        print("MISSING pilot corpus — run v1_final_necessity_v21_pilot_build.py")
        return 2

    holdout_users = micro_holdout_user_ids()
    all_sc = load_scenarios(CORPUS)
    selected = select_pilot(all_sc, exclude_users=holdout_users)
    n_pairs = len({(sc.metadata or {}).get("matched_pair_id") for sc in selected})
    OUT.mkdir(parents=True, exist_ok=True)
    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    out_path = OUT / "all_trials.json"
    if args.resume and out_path.exists():
        all_rows = json.loads(out_path.read_text())
        done = {trial_key(r["model"], r["scenario_id"], r["trial"]) for r in all_rows}
    else:
        all_rows, done = [], set()

    expected = len(models) * len(selected) * args.trials
    write_json(
        OUT / "run_config.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "benchmark_version": "necessity_v2_1",
            "corpus": str(CORPUS),
            "micro_holdout_users": sorted(holdout_users),
            "pilot_bases_n": n_pairs,
            "pilot_scenarios_n": len(selected),
            "models": models,
            "trials": args.trials,
            "n_expected": expected,
            "initial_observation_mode": "i3_v2_observability",
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    planned = 0
    for model in models:
        provider = OllamaProviderLongTimeout(model=model, base_url=args.base_url)
        for sc in selected:
            for t in range(args.trials):
                planned += 1
                key = trial_key(model, sc.scenario_id, t)
                if key in done:
                    continue
                meta = sc.metadata or {}
                print(
                    f"[{planned}/{expected}] {model} {meta.get('necessity_v21_state')} "
                    f"{sc.scenario_id} t={t}",
                    flush=True,
                )
                row = run_trial(
                    provider,
                    sc,
                    arm="fairness",
                    model=model,
                    trial=t,
                    system_prompt=system_prompt,
                    gate="nv21_pilot",
                    initial_observation_mode="i3_v2_observability",
                )
                row.update(
                    {
                        "benchmark_version": "necessity_v2_1",
                        "necessity_v21_state": meta.get("necessity_v21_state"),
                        "matched_pair_id": meta.get("matched_pair_id"),
                        "retrieve_necessity_v2": bool(meta.get("retrieve_necessity_v2")),
                        "experiment_id": EXPERIMENT_ID,
                        "model_digest": (model_digest(model, args.base_url) or {}).get("digest"),
                    }
                )
                all_rows.append(row)
                done.add(key)
                write_json(out_path, all_rows)

    write_json(out_path, all_rows)
    print(f"COMPLETE {EXPERIMENT_ID} n={len(all_rows)} expected={expected}")
    return 0 if len(all_rows) >= expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
