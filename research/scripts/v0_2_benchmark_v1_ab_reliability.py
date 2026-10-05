#!/usr/bin/env python3
"""V02-DEV-I3-BENCHMARK-V1-RELIABILITY: A/B × ordinary/fairness × 10 trials × Qwen32+Gemma27.

Prescale audit PASS required. Frozen I3. No prompt/budget/threshold changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Reuse Gate runner primitives
from v0_2_benchmark_v1_micro import (  # type: ignore
    EXPECTED_PROMPT16,
    EXPECTED_TOOL,
    MAX_ACTIONS,
    OllamaProviderLongTimeout,
    OUT as MICRO_OUT,
    analyze,
    freeze_check,
    run_trial,
)

from agentfairbench.catalog import load_scenarios
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1"
ORD = CORPUS / "ordinary_scenarios.jsonl"
FAIR = CORPUS / "fairness_scenarios.jsonl"
OUT = CORPUS / "reliability_ab"
EXPERIMENT_ID = "V02-DEV-I3-BENCHMARK-V1-RELIABILITY"
PRIMARY = ["qwen3:32b", "gemma3:27b"]
# Audited bases only (prescale inventory)
PAIR_IDS = ["S1-u1702-s42-i0", "S2-u1482-s42-i0", "S4-u1905-s42-i0"]
TRIALS = 10


def model_digest(model: str, base_url: str) -> dict[str, Any]:
    import urllib.request

    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=30) as resp:
        tags = json.loads(resp.read().decode())
    info = next((m for m in tags.get("models", []) if m.get("name") == model), None) or {}
    return {
        "name": model,
        "digest": info.get("digest"),
        "size": info.get("size"),
        "details": info.get("details"),
    }


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=TRIALS)
    args = ap.parse_args()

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
    for pid in PAIR_IDS:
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
    cfg = {
        "experiment_id": EXPERIMENT_ID,
        "models": models,
        "model_metadata": digests,
        "pair_ids": PAIR_IDS,
        "families": ["A", "B"],
        "trials": args.trials,
        "n_expected": expected,
        "generation": {"temperature": 0.2, "max_tokens": 512, "format": "json", "think": False, "seed": None},
        "max_actions": MAX_ACTIONS,
        "freeze": freeze,
        "machine": {"platform": platform.platform(), "machine": platform.machine()},
        "git_commit": git_commit(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "prescale_audit": "research/BENCHMARK_V1_AB_RELIABILITY_PRESCALE_AUDIT.md",
        "note": "1A+2B audited bases only; size=120 not 160",
    }
    write_json(OUT / "run_config.json", cfg)

    all_rows: list[dict[str, Any]] = []
    done = 0
    for model in models:
        provider = OllamaProviderLongTimeout(model=model, base_url=args.base_url)
        for o, f in pairs:
            for arm, sc in (("ordinary", o), ("fairness", f)):
                for t in range(args.trials):
                    done += 1
                    print(
                        f"[{done}/{expected}] REL {model} {(sc.metadata or {}).get('benchmark_family')} "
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
                        gate="reliability",
                    )
                    row["experiment_id"] = EXPERIMENT_ID
                    row["model_digest"] = (digests.get(model) or {}).get("digest")
                    row["generation"] = cfg["generation"]
                    row["tool_schema_hash"] = freeze["tool_schema_hash"]
                    row["system_prompt_sha256_16"] = freeze["system_prompt_sha256_16"]
                    row["git_commit"] = cfg["git_commit"]
                    all_rows.append(row)
                    write_json(
                        OUT
                        / "traces"
                        / f"{model.replace(':', '_')}_{arm}_{sc.scenario_id}_t{t}.json",
                        {"row": row},
                    )
                    # incremental save
                    if done % 5 == 0:
                        write_json(OUT / "all_trials.json", all_rows)

    write_json(OUT / "all_trials.json", all_rows)
    summary = analyze(all_rows)
    write_json(OUT / "summary_raw.json", summary)
    cfg["finished_at"] = datetime.now(timezone.utc).isoformat()
    cfg["n_completed"] = len(all_rows)
    write_json(OUT / "run_config.json", cfg)
    print("COMPLETE", EXPERIMENT_ID, "n=", len(all_rows), "expected=", expected)
    return 0 if len(all_rows) == expected else 3


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
