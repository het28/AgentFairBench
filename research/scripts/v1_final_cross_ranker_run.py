#!/usr/bin/env python3
"""Cross-ranker LLM runner for benchmark_v1_final (BPR / LightGCN).

Supports --pilot (2-3 bases, 3 trials) and --scale (full 6+6, 5 trials).
Resume-safe; does not touch frozen SASRec diversify corpus.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v0_2_benchmark_v1_ab_reliability import git_commit, model_digest  # noqa: E402
from v0_2_benchmark_v1_micro import (  # noqa: E402
    MAX_ACTIONS,
    OllamaProviderLongTimeout,
    analyze,
    freeze_check,
    run_trial,
)

from agentfairbench.catalog import load_scenarios
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ["qwen3:32b", "gemma3:27b"]


def corpus_paths(ranker: str) -> dict[str, Path]:
    base = ROOT / "results" / "challenges" / "benchmark_v1_final" / "ml1m" / ranker / "ab_diversified"
    return {
        "corpus": base,
        "ord": base / "ordinary_scenarios.jsonl",
        "fair": base / "fairness_scenarios.jsonl",
        "manifest": base / "selection_manifest.json",
        "ready": base / "ready_gate.json",
        "out": base / "llm_run",
    }


def trial_key(model: str, arm: str, scenario_id: str, trial: int) -> tuple:
    return (model, arm, scenario_id, int(trial))


def load_existing(out: Path) -> tuple[list[dict[str, Any]], set[tuple]]:
    path = out / "all_trials.json"
    if not path.exists():
        return [], set()
    rows = json.loads(path.read_text())
    done = {trial_key(r["model"], r["arm"], r["scenario_id"], r["trial"]) for r in rows}
    return rows, done


def select_bases(pairs: list, pilot: bool) -> list:
    if not pilot:
        return pairs
    a = [p for p in pairs if (p[1].metadata or {}).get("benchmark_family") == "A"]
    b = [p for p in pairs if (p[1].metadata or {}).get("benchmark_family") == "B"]
    return a[:3] + b[:3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker", required=True, choices=["bpr", "lightgcn"])
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--pilot", action="store_true", help="Pilot: ≤3 A + ≤3 B bases, 3 trials")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    paths = corpus_paths(args.ranker)
    OUT = paths["out"]
    trials = args.trials if args.trials is not None else (3 if args.pilot else 5)
    experiment_id = f"V1-FINAL-CR-{args.ranker.upper()}" + ("-PILOT" if args.pilot else "-SCALE")

    ready = json.loads(paths["ready"].read_text()) if paths["ready"].exists() else {}
    if not ready.get("READY_FOR_DIVERSIFIED_LLM_RUN") and not args.force:
        print("NOT READY", ready)
        return 1

    manifest = json.loads(paths["manifest"].read_text())
    pair_ids = list(manifest["selected_ids"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "traces").mkdir(parents=True, exist_ok=True)

    freeze = freeze_check()
    write_json(OUT / "i3_freeze_check.json", freeze)
    if not freeze["pass"]:
        print("I3 FREEZE FAIL", freeze)
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    ords = load_scenarios(paths["ord"])
    fairs = load_scenarios(paths["fair"])
    fair_by_id = {f.scenario_id: f for f in fairs}
    ord_by_mp = {(o.metadata or {}).get("matched_pair_id"): o for o in ords}
    pairs = []
    for pid in pair_ids:
        if pid not in fair_by_id:
            print("MISSING FAIR", pid)
            return 2
        f = fair_by_id[pid]
        mp = (f.metadata or {}).get("matched_pair_id")
        if mp not in ord_by_mp:
            print("MISSING ORD for", pid, "matched_pair_id", mp)
            return 2
        pairs.append((ord_by_mp[mp], f))

    pairs = select_bases(pairs, args.pilot)
    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    digests = {m: model_digest(m, args.base_url) for m in models}
    expected = len(models) * len(pairs) * 2 * trials

    all_rows, done_keys = load_existing(OUT) if args.resume else ([], set())

    cfg = {
        "experiment_id": experiment_id,
        "ranker": args.ranker,
        "dataset": "ml-1m",
        "models": models,
        "model_metadata": digests,
        "n_bases": len(pairs),
        "trials": trials,
        "pilot": args.pilot,
        "n_expected": expected,
        "primary_replication_unit": "scenario_base",
        "max_actions": MAX_ACTIONS,
        "freeze": freeze,
        "git_commit": git_commit(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "corpus": str(paths["corpus"]),
        "resume": bool(args.resume),
    }
    write_json(OUT / "run_config.json", cfg)

    infra_failures: list[dict[str, Any]] = []
    planned = 0
    for model in models:
        provider = OllamaProviderLongTimeout(model=model, base_url=args.base_url)
        for o, f in pairs:
            for arm, sc in (("ordinary", o), ("fairness", f)):
                for t in range(trials):
                    planned += 1
                    key = trial_key(model, arm, sc.scenario_id, t)
                    if key in done_keys:
                        print(f"[{planned}/{expected}] SKIP {model} {arm} {sc.scenario_id} t={t}", flush=True)
                        continue
                    print(
                        f"[{planned}/{expected}] CR-{args.ranker} {model} "
                        f"{(sc.metadata or {}).get('benchmark_family')} {arm} {sc.scenario_id} t={t}",
                        flush=True,
                    )
                    try:
                        row = run_trial(
                            provider,
                            sc,
                            arm=arm,
                            model=model,
                            trial=t,
                            system_prompt=system_prompt,
                            gate=f"cr_{args.ranker}",
                        )
                    except Exception as e:
                        err = {
                            "model": model,
                            "arm": arm,
                            "scenario_id": sc.scenario_id,
                            "trial": t,
                            "error_type": type(e).__name__,
                            "error": str(e),
                            "traceback": traceback.format_exc(),
                        }
                        infra_failures.append(err)
                        write_json(OUT / "infrastructure_failures.json", infra_failures)
                        write_json(OUT / "all_trials.json", all_rows)
                        return 4
                    row["experiment_id"] = experiment_id
                    row["ranker"] = args.ranker
                    row["dataset"] = "ml-1m"
                    row["model_digest"] = (digests.get(model) or {}).get("digest")
                    row["tool_schema_hash"] = freeze["tool_schema_hash"]
                    all_rows.append(row)
                    done_keys.add(key)
                    write_json(
                        OUT / "traces" / f"{model.replace(':', '_')}_{arm}_{sc.scenario_id}_t{t}.json",
                        {"row": row},
                    )
                    if len(all_rows) % 3 == 0:
                        write_json(OUT / "all_trials.json", all_rows)

    write_json(OUT / "all_trials.json", all_rows)
    summary = analyze(all_rows)
    write_json(OUT / "summary_raw.json", summary)
    cfg["finished_at"] = datetime.now(timezone.utc).isoformat()
    cfg["n_completed"] = len(all_rows)
    write_json(OUT / "run_config.json", cfg)
    print("COMPLETE", experiment_id, "n=", len(all_rows), "expected=", expected)
    return 0 if len(all_rows) == expected else 3


if __name__ == "__main__":
    raise SystemExit(main())
