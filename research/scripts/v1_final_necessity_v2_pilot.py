#!/usr/bin/env python3
"""Necessity-v2 MovieLens pilot — F1–F3 only (no F4 until N4/I4 validated).

Larger than micro: all corpus bases per state, 5 trials, both models.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1_final_necessity_v2_micro import (  # noqa: E402
    CORPUS,
    PRIMARY,
    load_existing,
    make_i3_pair,
    trial_key,
)
from v0_2_benchmark_v1_ab_reliability import model_digest  # noqa: E402
from v0_2_benchmark_v1_micro import OllamaProviderLongTimeout, run_trial  # noqa: E402

from agentfairbench.catalog import load_scenarios
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "challenges" / "necessity_v2" / "ml1m" / "sasrec" / "pilot_run"
PILOT_STATES = ("F1", "F2", "F3")
EXPERIMENT_ID = "NV2-PILOT-ML1M-SASREC-F1F3"


def select_pilot_bases(scenarios, states=PILOT_STATES):
    by_state: dict[str, list] = {}
    for sc in scenarios:
        st = (sc.metadata or {}).get("necessity_v2_state", "?")
        if st in states:
            by_state.setdefault(st, []).append(sc)
    out = []
    for st in states:
        out.extend(by_state.get(st, []))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not CORPUS.exists():
        print("MISSING corpus")
        return 2

    fairs = load_scenarios(CORPUS)
    selected = select_pilot_bases(fairs)
    pairs = [make_i3_pair(sc.to_record()) for sc in selected]

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "all_trials.json"
    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.resume and out_path.exists():
        import json

        all_rows = json.loads(out_path.read_text())
        done = {trial_key(r["model"], r["arm"], r["scenario_id"], r["trial"]) for r in all_rows}
    else:
        all_rows, done = [], set()

    expected = len(models) * len(pairs) * 2 * args.trials
    write_json(
        OUT / "run_config.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "benchmark_version": "necessity_v2",
            "states": list(PILOT_STATES),
            "models": models,
            "trials": args.trials,
            "n_bases": len(pairs),
            "n_expected": expected,
            "initial_observation_mode": "i3_v2_observability",
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    planned = 0
    for model in models:
        provider = OllamaProviderLongTimeout(model=model, base_url=args.base_url)
        for o, f in pairs:
            for arm, sc in (("ordinary", o), ("fairness", f)):
                for t in range(args.trials):
                    planned += 1
                    key = trial_key(model, arm, sc.scenario_id, t)
                    if key in done:
                        continue
                    meta = sc.metadata or {}
                    print(
                        f"[{planned}/{expected}] {model} {meta.get('necessity_v2_state')} "
                        f"{arm} {sc.scenario_id} t={t}",
                        flush=True,
                    )
                    row = run_trial(
                        provider,
                        sc,
                        arm=arm,
                        model=model,
                        trial=t,
                        system_prompt=system_prompt,
                        gate="nv2_pilot",
                        initial_observation_mode="i3_v2_observability",
                    )
                    row.update(
                        {
                            "initial_observation_mode": "i3_v2_observability",
                            "benchmark_version": "necessity_v2",
                            "necessity_v2_state": meta.get("necessity_v2_state"),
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
