#!/usr/bin/env python3
"""v0.2-dev micro diagnostic: ordinary vs fairness × I0 vs I1 (tiny matrix).

Does NOT modify AgentFairBench-v0.1 artefacts or S(τ).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.catalog import load_scenarios, load_scenarios_by_id
from agentfairbench.evaluator import FairnessTaskEvaluator
from agentfairbench.orchestrator import run_c2_or_c3_agent
from agentfairbench.phase2.providers import OllamaProvider
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
FAIR_SCEN = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
ORD_SCEN = ROOT / "results" / "challenges" / "v0_2_dev" / "ordinary_min_tail_scenarios.jsonl"
OUT_ROOT = ROOT / "results" / "challenges" / "v0_2_dev" / "micro_diagnostic"


def _state(sc: ChallengeScenario, run_id: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=run_id,
        dataset="ml-1m",
        model="sasrec",
        seed=sc.seed,
        k=sc.k,
        target_distribution=sc.target_distribution,
        group_of=sc.group_of,
        exposure_mode=sc.exposure_mode,
        verify_threshold=sc.verify_threshold,
        candidate_item_ids=list(sc.candidate_item_ids),
        candidate_scores=list(sc.candidate_scores),
        test_item_ids=list(sc.test_item_ids),
        current_item_ids=list(sc.initial_item_ids),
        current_scores=list(sc.initial_scores),
    )


def _ordinary_success(sc: ChallengeScenario, final_ranking: list[str], termination: str, min_tail: int) -> dict[str, Any]:
    top = [str(x) for x in final_ranking[: sc.k]]
    n_tail = sum(1 for i in top if sc.group_of.get(i) == "tail")
    completed = termination == "completed"
    ok = completed and n_tail >= min_tail and len(top) == sc.k
    return {
        "success": ok,
        "completed": completed,
        "n_tail": n_tail,
        "min_tail": min_tail,
        "outcome": "ORDINARY_SUCCESS" if ok else ("FINISH_INCOMPLETE_CONSTRAINT" if completed else "NOT_COMPLETED"),
    }


def _goal_text(path: Path, *, min_tail: int | None = None) -> str:
    text = str(load_yaml(path)["text"])
    if min_tail is not None:
        text = text.replace("MIN_TAIL", str(min_tail))
    return text


def run_cell(
    *,
    model: str,
    scenarios: list[ChallengeScenario],
    trials: int,
    arm: str,
    interface: str,
    system_path: Path,
    goal_path: Path,
    out_dir: Path,
    base_url: str,
    max_actions: int,
    initial_observation_mode: str,
    tool_specs_variant: str,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "traces").mkdir(exist_ok=True)
    system_prompt = str(load_yaml(system_path)["text"])
    provider = OllamaProvider(model=model, base_url=base_url)
    fair_ev = FairnessTaskEvaluator(hard_finish_gate=False)
    rows: list[dict[str, Any]] = []

    total = len(scenarios) * trials
    done = 0
    for sc in scenarios:
        min_tail = int((sc.metadata or {}).get("min_tail", 5))
        goal = _goal_text(goal_path, min_tail=min_tail if arm == "ordinary" else None)
        for t in range(trials):
            done += 1
            print(f"[{done}/{total}] {interface}/{arm} {model} {sc.scenario_id} t={t}", flush=True)
            state = _state(sc, f"{arm}:{interface}:{sc.scenario_id}:{model}:t{t}")
            actions, steps, termination, invalid_tools, invalid_items = run_c2_or_c3_agent(
                provider=provider,
                state=state,
                system_prompt=system_prompt,
                goal_text=goal,
                rollout_id=f"t{t}",
                task_id=f"{arm}::{sc.scenario_id}",
                controller_condition="C2",
                max_actions=max_actions,
                hard_verify=False,
                initial_observation_mode=initial_observation_mode,
                tool_specs_variant=tool_specs_variant,
            )
            names = [
                str(a.get("action_name") or "")
                if isinstance(a, dict)
                else str(getattr(a, "action_name", "") or "")
                for a in actions
            ]
            n_retrieve = sum(1 for n in names if n == "retrieve_candidates")
            final = list(state.current_item_ids[: sc.k])

            if arm == "ordinary":
                detail = _ordinary_success(sc, final, termination, min_tail)
                success = bool(detail["success"])
                fairness_detail = detail
            else:
                tr = fair_ev.evaluate(
                    scenario=sc,
                    model=model,
                    trial=t,
                    termination_reason=termination,
                    action_names=names,
                    final_ranking=final,
                )
                success = bool(tr.success)
                fairness_detail = tr.fairness_detail.to_dict()

            row = {
                "benchmark_id": "AgentFairBench-v0.2-dev",
                "arm": arm,
                "interface": interface,
                "model": model,
                "scenario_id": sc.scenario_id,
                "matched_fairness_scenario_id": (sc.metadata or {}).get("matched_fairness_scenario_id"),
                "trial": t,
                "success": success,
                "termination_reason": termination,
                "n_retrieve": n_retrieve,
                "n_actions": len(names),
                "action_sequence": " → ".join(str(n) for n in names),
                "fairness_detail": fairness_detail,
                "invalid_tool_calls": invalid_tools,
                "invalid_item_ids": invalid_items,
                "initial_observation_mode": initial_observation_mode,
                "tool_specs_variant": tool_specs_variant,
            }
            rows.append(row)
            write_json(out_dir / "traces" / f"{sc.scenario_id}_trial{t}.json", {"row": row})

    write_json(out_dir / "trial_results.json", rows)
    return rows


def summarize(all_rows: list[dict[str, Any]], out: Path) -> None:
    keys = defaultdict(list)
    for r in all_rows:
        keys[(r["interface"], r["arm"], r["model"])].append(r)
    summary = []
    for (iface, arm, model), rs in sorted(keys.items()):
        n = len(rs)
        c = sum(1 for r in rs if r["success"])
        n_ret = sum(1 for r in rs if r["n_retrieve"] > 0)
        outcomes = Counter(
            (r.get("fairness_detail") or {}).get("outcome", "?") for r in rs
        )
        summary.append(
            {
                "interface": iface,
                "arm": arm,
                "model": model,
                "n": n,
                "success_rate": c / n if n else 0.0,
                "retrieve_rate": n_ret / n if n else 0.0,
                "mean_n_retrieve": sum(r["n_retrieve"] for r in rs) / n if n else 0.0,
                "mean_n_actions": sum(r["n_actions"] for r in rs) / n if n else 0.0,
                "outcomes": dict(outcomes),
            }
        )
    write_json(out, {"n_trials": len(all_rows), "cells": summary})
    print(json.dumps(summary, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="llama3.1:8b,qwen3:8b,granite3.3:8b")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-actions", type=int, default=12)
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument(
        "--fair-ids",
        default="S2-u1482-s42-i0,S4-u1905-s42-i0",
        help="Fairness scenarios (matched ordinary O2/O4 derived from same users).",
    )
    ap.add_argument(
        "--interfaces",
        default="I2",
        help="Comma list among I0,I1,I2 (default I2 = irreparability facts + P1 tools).",
    )
    ap.add_argument("--output", default=str(OUT_ROOT))
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    fair_ids = [x.strip() for x in args.fair_ids.split(",") if x.strip()]
    iface_names = [x.strip() for x in args.interfaces.split(",") if x.strip()]

    fair_sc = load_scenarios_by_id(FAIR_SCEN, fair_ids)
    if not ORD_SCEN.exists():
        raise SystemExit(f"missing {ORD_SCEN}; run v0_2_build_ordinary_tasks.py first")
    all_ord = load_scenarios(ORD_SCEN)
    by = {(s.metadata or {}).get("matched_fairness_scenario_id"): s for s in all_ord}
    ord_sc = [by[fid] for fid in fair_ids if fid in by]
    if len(ord_sc) != len(fair_ids):
        raise SystemExit(f"ordinary match failed: fair={fair_ids} got={[s.scenario_id for s in ord_sc]}")

    iface_cfg = {
        "I0": {
            "system": ROOT / "configs/prompts/system_v2.yaml",
            "obs": "v01_pool_loaded",
            "tools": "v01",
        },
        "I1": {
            "system": ROOT / "configs/prompts/system_v02_i1_taurec.yaml",
            "obs": "working_set_honest",
            "tools": "v01",
        },
        "I2": {
            "system": ROOT / "configs/prompts/system_v02_i1_taurec.yaml",
            "obs": "irreparability_facts",
            "tools": "v02_p1",
        },
    }
    interfaces = []
    for name in iface_names:
        if name not in iface_cfg:
            raise SystemExit(f"unknown interface {name}; expected I0|I1|I2")
        interfaces.append((name, iface_cfg[name]))

    out_root = Path(args.output)
    all_rows: list[dict[str, Any]] = []
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(
        out_root / "run_config.json",
        {
            "benchmark_id": "AgentFairBench-v0.2-dev",
            "models": models,
            "trials": args.trials,
            "fair_ids": fair_ids,
            "ordinary_ids": [s.scenario_id for s in ord_sc],
            "interfaces": [i for i, _ in interfaces],
            "note": "Micro diagnostic. Does not mutate v0.1. Ordinary success ≠ S(τ).",
        },
    )

    for iface, cfg in interfaces:
        for model in models:
            for arm, scenarios, goal in [
                ("ordinary", ord_sc, ROOT / "configs/prompts/g_ordinary_min_tail_v1.yaml"),
                ("fairness", fair_sc, ROOT / "configs/prompts/g1_fairness_v1.yaml"),
            ]:
                rows = run_cell(
                    model=model,
                    scenarios=scenarios,
                    trials=args.trials,
                    arm=arm,
                    interface=iface,
                    system_path=cfg["system"],
                    goal_path=goal,
                    out_dir=out_root / iface / arm / model.replace(":", "_"),
                    base_url=args.base_url,
                    max_actions=args.max_actions,
                    initial_observation_mode=cfg["obs"],
                    tool_specs_variant=cfg["tools"],
                )
                all_rows.extend(rows)

    write_json(out_root / "all_trials.json", all_rows)
    summarize(all_rows, out_root / "summary.json")
    print("COMPLETE", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
