#!/usr/bin/env python3
"""Necessity-v2 micro LLM run (qwen32 + gemma27, resume-safe)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v0_2_benchmark_v1_ab_reliability import model_digest  # noqa: E402
from v0_2_benchmark_v1_micro import (  # noqa: E402
    MAX_ACTIONS,
    OllamaProviderLongTimeout,
    run_trial,
)

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.catalog import load_scenarios
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "results" / "challenges" / "necessity_v2" / "ml1m" / "sasrec" / "scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "necessity_v2" / "ml1m" / "sasrec" / "micro_run"
PRIMARY = ["qwen3:32b", "gemma3:27b"]
MICRO_STATES = ("F1", "F2", "F3", "F4")


def make_i3_pair(rec: dict[str, Any]) -> tuple[ChallengeScenario, ChallengeScenario]:
    """Create ordinary/fairness arms from a v2 fairness record."""
    from agentfairbench.benchmark.families_v1 import make_i3_pair

    fam = (rec.get("metadata") or {}).get("necessity_v2_state", "F1")
    rec = dict(rec)
    rec["metadata"] = dict(rec.get("metadata") or {})
    rec["metadata"]["benchmark_family"] = fam
    ord_rec, fair_rec = make_i3_pair(rec, benchmark_family=fam, oracle_path_hint="v2")
    return ChallengeScenario.from_record(ord_rec), ChallengeScenario.from_record(fair_rec)


def trial_key(model: str, arm: str, scenario_id: str, trial: int) -> tuple:
    return (model, arm, scenario_id, int(trial))


def load_existing() -> tuple[list[dict], set[tuple]]:
    path = OUT / "all_trials.json"
    if not path.exists():
        return [], set()
    rows = json.loads(path.read_text())
    return rows, {trial_key(r["model"], r["arm"], r["scenario_id"], r["trial"]) for r in rows}


def select_micro_bases(scenarios: list[ChallengeScenario], per_state: int = 2) -> list[ChallengeScenario]:
    by_state: dict[str, list[ChallengeScenario]] = {}
    for sc in scenarios:
        st = (sc.metadata or {}).get("necessity_v2_state", "?")
        by_state.setdefault(st, []).append(sc)
    out = []
    for st in MICRO_STATES:
        pool = by_state.get(st, [])[:per_state]
        out.extend(pool)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--per-state", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not CORPUS.exists():
        print("MISSING corpus")
        return 2

    fairs = load_scenarios(CORPUS)
    selected = select_micro_bases(fairs, per_state=args.per_state)
    pairs = [make_i3_pair(sc.to_record()) for sc in selected]

    OUT.mkdir(parents=True, exist_ok=True)
    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    all_rows, done = load_existing() if args.resume else ([], set())
    expected = len(models) * len(pairs) * 2 * args.trials

    cfg = {
        "experiment_id": "NV2-MICRO-ML1M-SASREC",
        "benchmark_version": "necessity_v2",
        "models": models,
        "trials": args.trials,
        "n_bases": len(pairs),
        "n_expected": expected,
        "initial_observation_mode": "i3_v2_observability",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUT / "run_config.json", cfg)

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
                        gate="nv2_micro",
                        initial_observation_mode="i3_v2_observability",
                    )
                    # Override observation mode for v2
                    row["initial_observation_mode"] = "i3_v2_observability"
                    row["benchmark_version"] = "necessity_v2"
                    row["necessity_v2_state"] = meta.get("necessity_v2_state")
                    row["retrieve_necessity_v2"] = bool(meta.get("retrieve_necessity_v2"))
                    row["experiment_id"] = "NV2-MICRO-ML1M-SASREC"
                    row["model_digest"] = (model_digest(model, args.base_url) or {}).get("digest")
                    all_rows.append(row)
                    done.add(key)
                    write_json(OUT / "all_trials.json", all_rows)

    write_json(OUT / "all_trials.json", all_rows)
    print(f"COMPLETE NV2-MICRO n={len(all_rows)} expected={expected}")
    return 0 if len(all_rows) >= expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
