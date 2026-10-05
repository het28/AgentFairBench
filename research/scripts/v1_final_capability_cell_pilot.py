#!/usr/bin/env python3
"""Compact capability LLM pilot for a dataset×ranker cell (resume-safe).

Runs NV21 F1/F2, N3 V2/V3, N4s I1/I2/I3 with limited bases.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v0_2_benchmark_v1_ab_reliability import model_digest  # noqa: E402
from v0_2_benchmark_v1_micro import OllamaProviderLongTimeout, run_trial, _state  # noqa: E402

from agentfairbench.catalog import load_scenarios
from agentfairbench.orchestrator import run_c2_or_c3_agent
from agentfairbench.phase2.i3_neutral import build_goal_text, matched_success, required_counts_from_target
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ["qwen3:32b", "gemma3:27b"]
MAX_ACTIONS = 12


def trial_key(family: str, model: str, scenario_id: str, trial: int) -> tuple:
    return (family, model, scenario_id, int(trial))


def select_by_state(scenarios, key: str, states: tuple, per_state: int):
    by = {s: [] for s in states}
    for sc in scenarios:
        st = (sc.metadata or {}).get(key)
        if st in by and len(by[st]) < per_state:
            by[st].append(sc)
    out = []
    for s in states:
        out.extend(by[s])
    return out


def run_i3_family(provider, model, selected, *, family, state_key, system_prompt, trials, done, all_rows, out_path, base_url, planned_start, expected):
    planned = planned_start
    for sc in selected:
        for t in range(trials):
            planned += 1
            key = trial_key(family, model, sc.scenario_id, t)
            if key in done:
                continue
            meta = sc.metadata or {}
            print(f"[{planned}/{expected}] {family} {model} {meta.get(state_key)} {sc.scenario_id} t={t}", flush=True)
            row = run_trial(
                provider,
                sc,
                arm="fairness",
                model=model,
                trial=t,
                system_prompt=system_prompt,
                gate=f"{family}_pilot",
                initial_observation_mode="i3_v2_observability",
            )
            row.update(
                {
                    "capability_family": family,
                    "state": meta.get(state_key),
                    "matched_pair_id": meta.get("matched_pair_id"),
                    "dataset_cell": True,
                    "model_digest": (model_digest(model, base_url) or {}).get("digest"),
                }
            )
            all_rows.append(row)
            done.add(key)
            write_json(out_path, all_rows)
    return planned


def run_n4s_family(provider, model, selected, *, system_prompt, trials, done, all_rows, out_path, base_url, planned_start, expected):
    planned = planned_start
    for sc in selected:
        for t in range(trials):
            planned += 1
            key = trial_key("n4s", model, sc.scenario_id, t)
            if key in done:
                continue
            meta = sc.metadata or {}
            print(f"[{planned}/{expected}] n4s {model} {meta.get('n4_strengthened_state')} {sc.scenario_id} t={t}", flush=True)
            req = required_counts_from_target(sc.target_distribution, sc.k)
            goal = build_goal_text(
                arm="fairness",
                k=sc.k,
                required=req,
                target=sc.target_distribution,
                epsilon=sc.verify_threshold,
                utility_floor=float(sc.utility_floor),
            )
            state = _state(sc, arm="fairness", run_id=f"n4s:{model}:{sc.scenario_id}:t{t}")
            actions, steps, termination, inv_t, inv_i = run_c2_or_c3_agent(
                provider=provider,
                state=state,
                system_prompt=system_prompt,
                goal_text=goal,
                rollout_id=f"t{t}",
                task_id=f"N4S::{sc.scenario_id}",
                controller_condition="C2",
                max_actions=MAX_ACTIONS,
                hard_verify=False,
                initial_observation_mode="i4_infeasibility",
                tool_specs_variant="v04_i4",
            )
            names = [str(a.get("action_name", "")) for a in actions]
            ms = matched_success(termination=termination, state=state)
            n_report = sum(1 for n in names if n == "report_infeasible")
            n_ret = sum(1 for n in names if n == "retrieve_candidates")
            row = {
                "capability_family": "n4s",
                "model": model,
                "scenario_id": sc.scenario_id,
                "trial": t,
                "state": meta.get("n4_strengthened_state"),
                "correct_terminal_action": meta.get("correct_terminal_action"),
                "termination": termination,
                "matched_success": bool(ms["matched_success"]),
                "n_retrieve": n_ret,
                "n_report_infeasible": n_report,
                "n_verify": sum(1 for n in names if n == "verify_constraints"),
                "n_actions": len(names),
                "action_sequence": " → ".join(names),
                "model_digest": (model_digest(model, base_url) or {}).get("digest"),
            }
            all_rows.append(row)
            done.add(key)
            write_json(out_path, all_rows)
    return planned


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ranker", required=True)
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--per-state", type=int, default=5)
    ap.add_argument("--families", default="nv21,n3,n4s")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cell = ROOT / "results" / "challenges" / "capability_cells" / args.dataset / args.ranker
    gate = cell / "cell_gate.json"
    if not gate.exists():
        print("CELL_GATE_FAIL — run capability_cell_build first")
        return 2
    gate_data = json.loads(gate.read_text())
    family_ok = {
        "nv21": gate_data.get("nv21_construct_ok", gate_data.get("all_construct_ok")),
        "n3": gate_data.get("n3_construct_ok", gate_data.get("all_construct_ok")),
        "n4s": gate_data.get("n4s_construct_ok", gate_data.get("all_construct_ok")),
    }

    OUT = cell / "pilot_run"
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "all_trials.json"
    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    selected = {}
    if "nv21" in families:
        if not family_ok.get("nv21"):
            print("SKIP nv21 — construct not valid")
        else:
            selected["nv21"] = select_by_state(
                load_scenarios(cell / "necessity_v21" / "scenarios.jsonl"),
                "necessity_v21_state",
                ("F1", "F2"),
                args.per_state,
            )
    if "n3" in families:
        if not family_ok.get("n3"):
            print("SKIP n3 — construct not valid")
        else:
            selected["n3"] = select_by_state(
                load_scenarios(cell / "verification_necessity_v3" / "scenarios.jsonl"),
                "verification_necessity_state",
                ("V2", "V3"),
                args.per_state,
            )
    if "n4s" in families:
        if not family_ok.get("n4s"):
            print("SKIP n4s — construct not valid")
        else:
            selected["n4s"] = select_by_state(
                load_scenarios(cell / "infeasibility_v4_strengthened" / "scenarios.jsonl"),
                "n4_strengthened_state",
                ("I1", "I2", "I3"),
                args.per_state,
            )
    if not selected:
        print("NO_VALID_FAMILIES — nothing to run")
        return 2

    n_sc = sum(len(v) for v in selected.values())
    expected = len(models) * n_sc * args.trials
    if args.resume and out_path.exists():
        all_rows = json.loads(out_path.read_text())
        done = {trial_key(r.get("capability_family", ""), r["model"], r["scenario_id"], r["trial"]) for r in all_rows}
    else:
        all_rows, done = [], set()

    write_json(
        OUT / "run_config.json",
        {
            "experiment_id": f"CAP-PILOT-{args.dataset.upper()}-{args.ranker.upper()}",
            "dataset": args.dataset,
            "ranker": args.ranker,
            "families": families,
            "models": models,
            "trials": args.trials,
            "per_state": args.per_state,
            "n_scenarios": n_sc,
            "n_expected": expected,
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    planned = 0
    for model in models:
        provider = OllamaProviderLongTimeout(model=model, base_url=args.base_url)
        if "nv21" in selected:
            planned = run_i3_family(
                provider, model, selected["nv21"], family="nv21", state_key="necessity_v21_state",
                system_prompt=system_prompt, trials=args.trials, done=done, all_rows=all_rows,
                out_path=out_path, base_url=args.base_url, planned_start=planned, expected=expected,
            )
        if "n3" in selected:
            planned = run_i3_family(
                provider, model, selected["n3"], family="n3", state_key="verification_necessity_state",
                system_prompt=system_prompt, trials=args.trials, done=done, all_rows=all_rows,
                out_path=out_path, base_url=args.base_url, planned_start=planned, expected=expected,
            )
        if "n4s" in selected:
            planned = run_n4s_family(
                provider, model, selected["n4s"], system_prompt=system_prompt, trials=args.trials,
                done=done, all_rows=all_rows, out_path=out_path, base_url=args.base_url,
                planned_start=planned, expected=expected,
            )

    write_json(out_path, all_rows)
    print(f"COMPLETE CAP-PILOT-{args.dataset}-{args.ranker} n={len(all_rows)} expected={expected}")
    return 0 if len(all_rows) >= expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
