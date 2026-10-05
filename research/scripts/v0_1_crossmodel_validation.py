#!/usr/bin/env python3
"""Drive AgentFairBench-v0.1 cross-model validation matrix (3×16×5)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from agentfairbench.cli import main as cli_main
from agentfairbench.metrics import aggregate_pass_k, bootstrap_ci, pass_at_k
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "phase2" / "v0_1_crossmodel_validation.yaml"


def _summarize(out_root: Path, models: list[str]) -> None:
    all_trials = []
    for model in models:
        path = out_root / model.replace(":", "_") / "trial_results.json"
        if path.exists():
            all_trials.extend(json.loads(path.read_text()))
    if not all_trials:
        print("no trials to summarize")
        return

    # per model × scenario
    cell = defaultdict(list)
    for t in all_trials:
        cell[(t["model"], t["task_id"])].append(t)

    rows = []
    for (model, task_id), trials in sorted(cell.items()):
        n = len(trials)
        c = sum(1 for x in trials if x.get("success"))
        family = task_id.split("-")[0] if task_id.startswith("S") else "?"
        # recover family from task_id like S1-u1702...
        family = task_id[:2]
        outcomes = Counter(x.get("fairness_detail", {}).get("outcome", "?") for x in trials)
        tvs = [x.get("fairness_detail", {}).get("final_tv") for x in trials]
        tvs = [float(v) for v in tvs if v is not None]
        rows.append(
            {
                "model": model,
                "scenario_id": task_id,
                "family": family,
                "n": n,
                "c": c,
                "success_rate": c / n if n else 0.0,
                "pass_1": pass_at_k(n, c, 1),
                "pass_2": pass_at_k(n, c, 2),
                "pass_3": pass_at_k(n, c, 3),
                "mean_final_tv": sum(tvs) / len(tvs) if tvs else None,
                "outcomes": dict(outcomes),
                "mean_n_retrieve": sum(x.get("efficiency", {}).get("n_retrieve", 0) for x in trials) / n,
                "mean_n_actions": sum(x.get("efficiency", {}).get("n_actions", 0) for x in trials) / n,
            }
        )

    df = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "by_model_scenario.csv", index=False)

    # model × family
    fam_rows = []
    for (model, family), g in df.groupby(["model", "family"]):
        # aggregate pass^k across scenarios in family
        nc = {r.scenario_id: {"n": int(r.n), "c": int(r.c)} for r in g.itertuples()}
        fam_rows.append(
            {
                "model": model,
                "family": family,
                "n_scenarios": len(g),
                "mean_success_rate": float(g.success_rate.mean()),
                "pass_1": aggregate_pass_k(nc, 1),
                "pass_2": aggregate_pass_k(nc, 2),
                "pass_3": aggregate_pass_k(nc, 3),
                "mean_n_retrieve": float(g.mean_n_retrieve.mean()),
                "mean_final_tv": float(g.mean_final_tv.mean()) if g.mean_final_tv.notna().any() else None,
            }
        )
    fam = pd.DataFrame(fam_rows)
    fam.to_csv(out_root / "by_model_family.csv", index=False)

    # model overall
    model_rows = []
    for model, g in df.groupby("model"):
        nc = {r.scenario_id: {"n": int(r.n), "c": int(r.c)} for r in g.itertuples()}
        per = [pass_at_k(int(r.n), int(r.c), 1) for r in g.itertuples()]
        lo, hi = bootstrap_ci(per, n_resamples=2000) if per else (0.0, 0.0)
        model_rows.append(
            {
                "model": model,
                "n_task_cells": len(g),
                "mean_success_rate": float(g.success_rate.mean()),
                "pass_1": aggregate_pass_k(nc, 1),
                "pass_1_ci_lo": lo,
                "pass_1_ci_hi": hi,
                "pass_2": aggregate_pass_k(nc, 2),
                "pass_3": aggregate_pass_k(nc, 3),
                "mean_n_retrieve": float(g.mean_n_retrieve.mean()),
            }
        )
    summary = pd.DataFrame(model_rows)
    summary.to_csv(out_root / "by_model.csv", index=False)

    # outcome taxonomy by model × family
    tax = []
    for t in all_trials:
        tax.append(
            {
                "model": t["model"],
                "scenario_id": t["task_id"],
                "family": t["task_id"][:2],
                "success": t.get("success"),
                "outcome": t.get("fairness_detail", {}).get("outcome"),
                "n_retrieve": t.get("efficiency", {}).get("n_retrieve"),
                "action_sequence": t.get("efficiency", {}).get("action_sequence"),
            }
        )
    pd.DataFrame(tax).to_csv(out_root / "trial_taxonomy.csv", index=False)
    write_json(out_root / "all_trials.json", all_trials)
    print(summary.to_string(index=False))
    print(fam.to_string(index=False))


def main() -> int:
    cfg = load_yaml(CFG)
    out_root = ROOT / cfg["output"]
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(out_root / "config_snapshot.json", {**cfg, "status": "RUNNING"})
    models = list(cfg["models"])
    trials = int(cfg["trials"])
    scenarios = str(ROOT / cfg["scenarios_path"])

    for model in models:
        model_out = out_root / model.replace(":", "_")
        # skip if already complete
        if (model_out / "task_results.json").exists():
            existing = json.loads((model_out / "trial_results.json").read_text())
            if len(existing) >= 16 * trials:
                print(f"skip complete {model} ({len(existing)} trials)", flush=True)
                continue
        print(f"=== RUN {model} ===", flush=True)
        rc = cli_main(
            [
                "run",
                "--model",
                model,
                "--scenarios",
                scenarios,
                "--trials",
                str(trials),
                "--max-actions",
                str(cfg["max_actions"]),
                "--output",
                str(model_out),
                "--base-url",
                str(cfg["base_url"]),
                "--system-prompt",
                str(ROOT / cfg["system_prompt"]),
                "--goal-prompt",
                str(ROOT / cfg["goal_prompt"]),
            ]
        )
        if rc != 0:
            write_json(out_root / "config_snapshot.json", {**cfg, "status": "FAILED", "failed_model": model})
            return rc

    _summarize(out_root, models)
    write_json(out_root / "config_snapshot.json", {**cfg, "status": "COMPLETE", "n_models": len(models)})
    print("COMPLETE", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
