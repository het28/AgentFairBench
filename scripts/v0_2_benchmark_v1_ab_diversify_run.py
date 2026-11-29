#!/usr/bin/env python3
"""V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY — LLM runner.

5 trials × 2 models × 2 arms × diversified A/B bases under frozen I3.
Supports resume: skips completed (model, arm, scenario_id, trial) without duplicating.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v0_2_benchmark_v1_ab_reliability import model_digest, git_commit  # noqa: E402
from v0_2_benchmark_v1_micro import (  # noqa: E402
    MAX_ACTIONS,
    OllamaProviderLongTimeout,
    analyze,
    freeze_check,
    run_trial,
)

from agentfairbench.catalog import load_scenarios
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1" / "ab_diversified"
ORD = CORPUS / "ordinary_scenarios.jsonl"
FAIR = CORPUS / "fairness_scenarios.jsonl"
MANIFEST = CORPUS / "selection_manifest.json"
READY = CORPUS / "ready_gate.json"
FREEZE_MANIFEST = CORPUS / "llm_run" / "freeze_manifest.json"
OUT = CORPUS / "llm_run"
EXPERIMENT_ID = "V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY"
PRIMARY = ["qwen3:32b", "gemma3:27b"]
TRIALS = 5


def trial_key(model: str, arm: str, scenario_id: str, trial: int) -> tuple:
    return (model, arm, scenario_id, int(trial))


def load_existing() -> tuple[list[dict[str, Any]], set[tuple]]:
    path = OUT / "all_trials.json"
    if not path.exists():
        return [], set()
    rows = json.loads(path.read_text())
    done = {trial_key(r["model"], r["arm"], r["scenario_id"], r["trial"]) for r in rows}
    return rows, done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--force", action="store_true", help="Run even if ready_gate/freeze is false")
    ap.add_argument("--resume", action="store_true", help="Skip completed trials from all_trials.json")
    args = ap.parse_args()

    ready = json.loads(READY.read_text()) if READY.exists() else {}
    if not ready.get("READY_FOR_DIVERSIFIED_LLM_RUN") and not args.force:
        print("NOT READY", ready)
        return 1

    if FREEZE_MANIFEST.exists():
        fm = json.loads(FREEZE_MANIFEST.read_text())
        if not fm.get("freeze_pass") and not args.force:
            print("FREEZE MANIFEST FAIL", fm.get("failures"))
            return 1
    elif not args.force:
        print("Missing freeze_manifest.json — run freeze_check first")
        return 1

    manifest = json.loads(MANIFEST.read_text())
    pair_ids = list(manifest["selected_ids"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "traces").mkdir(parents=True, exist_ok=True)

    freeze = freeze_check()
    write_json(OUT / "i3_freeze_check.json", freeze)
    if not freeze["pass"]:
        print("I3 FREEZE FAIL", freeze)
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    ords = load_scenarios(ORD)
    fairs = load_scenarios(FAIR)
    fair_by = {(f.metadata or {}).get("matched_pair_id"): f for f in fairs}
    ord_by = {(o.metadata or {}).get("matched_pair_id"): o for o in ords}
    pairs = []
    for pid in pair_ids:
        if pid not in fair_by or pid not in ord_by:
            print("MISSING PAIR", pid)
            return 2
        fam = (fair_by[pid].metadata or {}).get("benchmark_family")
        if fam not in {"A", "B"}:
            print("PAIR NOT A/B", pid, fam)
            return 2
        pairs.append((ord_by[pid], fair_by[pid]))

    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    digests = {m: model_digest(m, args.base_url) for m in models}
    expected = len(models) * len(pairs) * 2 * args.trials

    all_rows, done_keys = load_existing() if args.resume else ([], set())
    resume_log: list[dict[str, Any]] = []
    if args.resume and done_keys:
        resume_log.append(
            {
                "resumed_at": datetime.now(timezone.utc).isoformat(),
                "n_existing": len(done_keys),
                "note": "Skipping completed trial identities; no duplicates",
            }
        )
        write_json(OUT / "resume_log.json", resume_log)

    cfg = {
        "experiment_id": EXPERIMENT_ID,
        "models": models,
        "model_metadata": digests,
        "pair_ids": pair_ids,
        "n_a": sum(1 for _, f in pairs if (f.metadata or {}).get("benchmark_family") == "A"),
        "n_b": sum(1 for _, f in pairs if (f.metadata or {}).get("benchmark_family") == "B"),
        "trials": args.trials,
        "n_expected": expected,
        "primary_replication_unit": "scenario_base",
        "generation": {"temperature": 0.2, "max_tokens": 512, "format": "json", "think": False, "seed": None},
        "max_actions": MAX_ACTIONS,
        "epsilon_endpoint": 0.05,
        "epsilon_trajectory": 0.10,
        "trajectory_metric": "compressed_mean_trajectory_deviation",
        "freeze": freeze,
        "machine": {"platform": platform.platform(), "machine": platform.machine()},
        "git_commit": git_commit(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "corpus": str(CORPUS),
        "resume": bool(args.resume),
        "n_already_done": len(done_keys),
        "note": "Scenario-diversity replication; 5 trials for scenario-level estimates",
    }
    write_json(OUT / "run_config.json", cfg)

    infra_failures: list[dict[str, Any]] = []
    planned = 0
    for model in models:
        provider = OllamaProviderLongTimeout(model=model, base_url=args.base_url)
        for o, f in pairs:
            for arm, sc in (("ordinary", o), ("fairness", f)):
                for t in range(args.trials):
                    planned += 1
                    key = trial_key(model, arm, sc.scenario_id, t)
                    if key in done_keys:
                        print(
                            f"[{planned}/{expected}] SKIP {model} "
                            f"{(sc.metadata or {}).get('benchmark_family')} {arm} {sc.scenario_id} t={t}",
                            flush=True,
                        )
                        continue
                    print(
                        f"[{planned}/{expected}] DIV {model} {(sc.metadata or {}).get('benchmark_family')} "
                        f"{arm} {sc.scenario_id} t={t}",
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
                            gate="ab_diversify",
                        )
                    except Exception as e:
                        # Infrastructure / runtime — do not fabricate success; record and continue
                        err = {
                            "model": model,
                            "arm": arm,
                            "scenario_id": sc.scenario_id,
                            "trial": t,
                            "error_type": type(e).__name__,
                            "error": str(e),
                            "traceback": traceback.format_exc(),
                            "at": datetime.now(timezone.utc).isoformat(),
                        }
                        infra_failures.append(err)
                        write_json(OUT / "infrastructure_failures.json", infra_failures)
                        print("INFRA_FAIL", err["error_type"], err["error"], flush=True)
                        # Stop on infra failure so resume can retry same identity later
                        write_json(OUT / "all_trials.json", all_rows)
                        cfg["stopped_for_infra"] = True
                        cfg["n_completed"] = len(all_rows)
                        write_json(OUT / "run_config.json", cfg)
                        return 4
                    row["experiment_id"] = EXPERIMENT_ID
                    row["model_digest"] = (digests.get(model) or {}).get("digest")
                    row["generation"] = cfg["generation"]
                    row["tool_schema_hash"] = freeze["tool_schema_hash"]
                    row["system_prompt_sha256_16"] = freeze["system_prompt_sha256_16"]
                    row["git_commit"] = cfg["git_commit"]
                    all_rows.append(row)
                    done_keys.add(key)
                    write_json(
                        OUT
                        / "traces"
                        / f"{model.replace(':', '_')}_{arm}_{sc.scenario_id}_t{t}.json",
                        {"row": row},
                    )
                    if len(all_rows) % 5 == 0:
                        write_json(OUT / "all_trials.json", all_rows)

    write_json(OUT / "all_trials.json", all_rows)
    if infra_failures:
        write_json(OUT / "infrastructure_failures.json", infra_failures)
    summary = analyze(all_rows)
    write_json(OUT / "summary_raw.json", summary)
    cfg["finished_at"] = datetime.now(timezone.utc).isoformat()
    cfg["n_completed"] = len(all_rows)
    cfg["n_infra_failures"] = len(infra_failures)
    write_json(OUT / "run_config.json", cfg)
    print("COMPLETE", EXPERIMENT_ID, "n=", len(all_rows), "expected=", expected)
    return 0 if len(all_rows) == expected else 3


if __name__ == "__main__":
    raise SystemExit(main())
