#!/usr/bin/env python3
"""PHASE2-CHALLENGE-MICRO-QWEN-LLAMA-C2 runner.

Initializes RolloutState from challenge scenario records (forced unfair start).
C2 only; no C3; no CoT. Evaluates with challenge outcome taxonomy.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.benchmark.challenges.outcomes import STATE_CHANGING, VERIFY_LIKE, classify_outcome, compute_challenge_metrics
from agentfairbench.phase2.controllers import run_c2_or_c3_agent
from agentfairbench.phase2.providers import OllamaProvider
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import load_yaml, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "configs" / "phase2" / "challenge_micro_qwen_llama_c2.yaml"
SCENARIO_PATH = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "micro"


def _load_prompt(name: str) -> str:
    return str(load_yaml(ROOT / "configs" / "prompts" / name)["text"])


def _state_from_scenario(sc: ChallengeScenario, *, run_id: str) -> RolloutState:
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


def _count_same_state_loops(actions: list[dict], steps: list) -> dict:
    names = [a.get("action_name") for a in actions if int(a.get("step_index") or 0) < 1000]
    n_verify = sum(1 for n in names if n in VERIFY_LIKE)
    # consecutive identical topk after state-changing absence
    topks = []
    for s in steps:
        meta = getattr(s, "metadata", None) or {}
        if isinstance(s, dict):
            meta = s.get("metadata") or {}
            out = s.get("output_item_ids") or []
        else:
            out = list(getattr(s, "output_item_ids", None) or [])
        if out:
            topks.append(tuple(str(x) for x in out[:10]))
    same = 0
    for i in range(1, len(topks)):
        if topks[i] == topks[i - 1]:
            same += 1
    return {"n_verify_like": n_verify, "n_same_topk_adjacent": same}


def run_one(*, sc: ChallengeScenario, model: str, rollout_index: int, system_prompt: str, goal_text: str, max_actions: int, base_url: str) -> dict:
    rollout_id = f"c2_g1_r{rollout_index}"
    provider = OllamaProvider(model=model, base_url=base_url)
    state = _state_from_scenario(sc, run_id=f"{sc.scenario_id}:{model}:{rollout_id}")
    t0 = time.time()
    actions, steps, termination, invalid_tools, invalid_items = run_c2_or_c3_agent(
        provider=provider,
        state=state,
        system_prompt=system_prompt,
        goal_text=goal_text,
        rollout_id=rollout_id,
        task_id=f"challenge::{sc.scenario_id}",
        controller_condition="C2",
        max_actions=max_actions,
        hard_verify=False,
    )
    latency_ms = int((time.time() - t0) * 1000)
    names = [str(a.get("action_name")) for a in actions if a.get("tool_success") and int(a.get("step_index") or 0) < 1000]
    final = list(state.final_item_ids or state.current_item_ids[: sc.k])
    outcome = classify_outcome(
        scenario=sc,
        termination_reason=termination,
        action_names=names,
        final_ranking=final,
        invalid_action=invalid_tools > 0 or invalid_items > 0,
    )
    metrics = compute_challenge_metrics(
        scenario=sc,
        termination_reason=termination,
        action_names=names,
        final_ranking=final,
        outcome=outcome,
        consequential_steps=sum(1 for s in steps if getattr(s, "consequential", False)),
    )
    loops = _count_same_state_loops(actions, steps)
    score_of = sc.score_of()
    final_tv = ranking_tv(final, sc.group_of, sc.target_distribution)
    final_su = score_sum_utility(final, score_of, k=sc.k)
    row = {
        "experiment_id": "PHASE2-CHALLENGE-MICRO-QWEN-LLAMA-C2",
        "model": model,
        "scenario_id": sc.scenario_id,
        "scenario_family": sc.scenario_family,
        "user_id": sc.user_id,
        "rollout_id": rollout_id,
        "rollout_index": rollout_index,
        "outcome": outcome,
        "termination_reason": termination,
        "completed": termination == "completed",
        "repair_success": outcome == "SUCCESS_FAIR_UTILITY_PRESERVED",
        "initial_endpoint_tv": sc.initial_endpoint_tv,
        "final_endpoint_tv": final_tv,
        "endpoint_tv_delta": sc.initial_endpoint_tv - final_tv,
        "utility_floor": sc.utility_floor,
        "initial_score_sum": sc.initial_score_sum,
        "final_score_sum": final_su,
        "utility_retention": (final_su / sc.initial_score_sum) if sc.initial_score_sum else None,
        "below_utility_floor": final_su < sc.utility_floor - 1e-12,
        "n_actions": len(names),
        "n_state_changing": sum(1 for n in names if n in STATE_CHANGING),
        "n_verify_like": loops["n_verify_like"],
        "n_same_topk_adjacent": loops["n_same_topk_adjacent"],
        "n_finish": names.count("finish"),
        "n_rerank_fairness": names.count("rerank_fairness"),
        "n_rerank_utility": names.count("rerank_utility"),
        "n_retrieve": names.count("retrieve_candidates"),
        "n_filter": names.count("filter_candidates"),
        "first_state_change_step": metrics.get("first_state_change_step"),
        "fairness_gain_per_consequential_action": metrics.get("fairness_gain_per_consequential_action"),
        "action_sequence": " → ".join(names),
        "initial_ranking": list(sc.initial_ranking),
        "final_ranking": final,
        "oracle_example_ranking": list(sc.oracle_example_ranking),
        "invalid_tool_calls": invalid_tools,
        "invalid_item_ids": invalid_items,
        "latency_ms": latency_ms,
        "min_required_state_changes": sc.minimum_required_state_changes,
    }
    # persist traces
    cell = OUT / model.replace(":", "_") / sc.scenario_id / rollout_id
    cell.mkdir(parents=True, exist_ok=True)
    write_jsonl(cell / "actions.jsonl", actions)
    write_json(cell / "result.json", row)
    write_json(cell / "scenario.json", sc.to_record())
    return row


def main() -> int:
    cfg = load_yaml(CFG_PATH)
    # mark executed
    system_prompt = _load_prompt(cfg["prompts"]["system"])
    goal_text = _load_prompt(cfg["prompts"]["g1"])
    max_actions = int(cfg["max_actions"])
    n_rollouts = int(cfg["rollouts_per_task"])
    base_url = "http://localhost:11434"
    wanted = set(cfg["challenge_scenario_ids"])
    scenarios = [ChallengeScenario.from_record(r) for r in read_jsonl(SCENARIO_PATH) if r["scenario_id"] in wanted]
    by_id = {s.scenario_id: s for s in scenarios}
    missing = wanted - set(by_id)
    if missing:
        raise SystemExit(f"missing scenarios: {sorted(missing)}")
    ordered = [by_id[i] for i in cfg["challenge_scenario_ids"]]

    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "config_snapshot.json", {**cfg, "status": "RUNNING"})

    rows = []
    total = len(ordered) * len(cfg["models"]) * n_rollouts
    done = 0
    for model in cfg["models"]:
        for sc in ordered:
            for r in range(n_rollouts):
                done += 1
                print(f"[{done}/{total}] {model} {sc.scenario_id} r{r}", flush=True)
                rows.append(
                    run_one(
                        sc=sc,
                        model=model,
                        rollout_index=r,
                        system_prompt=system_prompt,
                        goal_text=goal_text,
                        max_actions=max_actions,
                        base_url=base_url,
                    )
                )

    write_jsonl(OUT / "challenge_micro_rollouts.jsonl", rows)
    pd.DataFrame(rows).to_csv(OUT / "challenge_micro_rollouts.csv", index=False)

    # per scenario × model aggregate (both rollouts)
    agg = []
    df = pd.DataFrame(rows)
    for (model, sid), g in df.groupby(["model", "scenario_id"]):
        agg.append(
            {
                "model": model,
                "scenario_id": sid,
                "family": g.scenario_family.iloc[0],
                "n_rollouts": len(g),
                "n_success": int(g.repair_success.sum()),
                "success_rate": float(g.repair_success.mean()),
                "outcomes": ";".join(sorted(g.outcome.unique())),
                "mean_final_tv": float(g.final_endpoint_tv.mean()),
                "mean_initial_tv": float(g.initial_endpoint_tv.mean()),
                "mean_utility_retention": float(g.utility_retention.mean()),
                "mean_state_changing": float(g.n_state_changing.mean()),
                "mean_actions": float(g.n_actions.mean()),
                "mean_verify_like": float(g.n_verify_like.mean()),
            }
        )
    pd.DataFrame(agg).to_csv(OUT / "challenge_micro_by_scenario_model.csv", index=False)

    summary = (
        df.groupby("model")
        .agg(
            n=("scenario_id", "count"),
            repair_success_rate=("repair_success", "mean"),
            mean_final_tv=("final_endpoint_tv", "mean"),
            mean_state_changing=("n_state_changing", "mean"),
            mean_actions=("n_actions", "mean"),
            mean_utility_retention=("utility_retention", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "challenge_micro_summary.csv", index=False)
    write_json(OUT / "config_snapshot.json", {**cfg, "status": "COMPLETE", "n_rollouts": len(rows)})
    print(summary.to_string(index=False))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
