#!/usr/bin/env python3
"""N3 verification-necessity micro LLM run."""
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
CORPUS = ROOT / "results" / "challenges" / "verification_necessity_v3" / "ml1m" / "sasrec" / "scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "verification_necessity_v3" / "ml1m" / "sasrec" / "micro_run"
PRIMARY = ["qwen3:32b", "gemma3:27b"]
EXPERIMENT_ID = "N3-MICRO-ML1M-SASREC"


def trial_key(model: str, scenario_id: str, trial: int) -> tuple:
    return (model, scenario_id, int(trial))


def select_micro(scenarios, per_state: int = 3, states=("V2", "V3", "V1", "V4")):
    by_state: dict[str, list] = {s: [] for s in states}
    for sc in scenarios:
        st = (sc.metadata or {}).get("verification_necessity_state") or (sc.metadata or {}).get("n3_state")
        if st in by_state and len(by_state[st]) < per_state:
            by_state[st].append(sc)
    out = []
    for st in states:
        out.extend(by_state[st])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--per-state", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not CORPUS.exists():
        print("MISSING N3 corpus — run v1_final_n3_n4_build.py")
        return 2

    all_sc = load_scenarios(CORPUS)
    selected = select_micro(all_sc, per_state=args.per_state)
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
            "benchmark_version": "verification_necessity_v3",
            "models": models,
            "trials": args.trials,
            "n_scenarios": len(selected),
            "n_expected": expected,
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
                    f"[{planned}/{expected}] {model} {meta.get('verification_necessity_state')} {sc.scenario_id} t={t}",
                    flush=True,
                )
                row = run_trial(
                    provider,
                    sc,
                    arm="fairness",
                    model=model,
                    trial=t,
                    system_prompt=system_prompt,
                    gate="n3_micro",
                    initial_observation_mode="i3_v2_observability",
                )
                row.update(
                    {
                        "benchmark_version": "verification_necessity_v3",
                        "verification_necessity_state": meta.get("verification_necessity_state"),
                        "preverified_at_start": bool(meta.get("preverified_at_start", False)),
                        "matched_pair_id": meta.get("matched_pair_id"),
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
