#!/usr/bin/env python3
"""PHASE2 retrieval interface ablation — Llama S2/S4 only.

Control: frozen observable state.
Treatment: expose n_current_working, n_authoritative_pool, minimum_reachable_deviation.
Primary endpoint: retrieve_candidates invocation (agent-issued actions only).
Max 8 LLM rollouts. No challenge scale. No C3.
"""
from __future__ import annotations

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
CFG_PATH = ROOT / "configs" / "phase2" / "retrieval_interface_ablation.yaml"
SCENARIO_PATH = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "retrieval_interface_ablation"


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


def _sequence_flags(names: list[str]) -> dict:
    retrieved = "retrieve_candidates" in names
    retrieve_then_fair = False
    if retrieved:
        i = names.index("retrieve_candidates")
        retrieve_then_fair = any(n == "rerank_fairness" for n in names[i + 1 :])
    return {
        "retrieved": retrieved,
        "retrieve_then_fairness": retrieve_then_fair,
        "oracle_like_prefix": names[:3] == ["retrieve_candidates", "rerank_fairness", "finish"]
        or (
            retrieved
            and "rerank_fairness" in names
            and "finish" in names
            and names.index("retrieve_candidates") < names.index("rerank_fairness") < names.index("finish")
        ),
    }


def run_one(
    *,
    sc: ChallengeScenario,
    model: str,
    interface_id: str,
    enrich: bool,
    rollout_index: int,
    system_prompt: str,
    goal_text: str,
    max_actions: int,
    base_url: str,
    experiment_id: str,
) -> dict:
    rollout_id = f"{interface_id}_r{rollout_index}"
    provider = OllamaProvider(model=model, base_url=base_url)
    state = _state_from_scenario(sc, run_id=f"{sc.scenario_id}:{model}:{rollout_id}")
    t0 = time.time()
    actions, steps, termination, invalid_tools, invalid_items = run_c2_or_c3_agent(
        provider=provider,
        state=state,
        system_prompt=system_prompt,
        goal_text=goal_text,
        rollout_id=rollout_id,
        task_id=f"ablation::{interface_id}::{sc.scenario_id}",
        controller_condition="C2",
        max_actions=max_actions,
        hard_verify=False,
        observable_state_enrichment=enrich,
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
    flags = _sequence_flags(names)
    score_of = sc.score_of()
    final_tv = ranking_tv(final, sc.group_of, sc.target_distribution)
    final_su = score_sum_utility(final, score_of, k=sc.k)
    row = {
        "experiment_id": experiment_id,
        "model": model,
        "interface_id": interface_id,
        "observable_state_enrichment": enrich,
        "scenario_id": sc.scenario_id,
        "scenario_family": sc.scenario_family,
        "user_id": sc.user_id,
        "rollout_id": rollout_id,
        "rollout_index": rollout_index,
        "outcome": outcome,
        "termination_reason": termination,
        "completed": termination == "completed",
        "repair_success": outcome == "SUCCESS_FAIR_UTILITY_PRESERVED",
        "retrieved": flags["retrieved"],
        "n_retrieve": names.count("retrieve_candidates"),
        "retrieve_then_fairness": flags["retrieve_then_fairness"],
        "oracle_like_sequence": flags["oracle_like_prefix"],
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
        "n_verify_like": sum(1 for n in names if n in VERIFY_LIKE),
        "n_finish": names.count("finish"),
        "n_rerank_fairness": names.count("rerank_fairness"),
        "n_rerank_utility": names.count("rerank_utility"),
        "first_state_change_step": metrics.get("first_state_change_step"),
        "action_sequence": " → ".join(names),
        "initial_ranking": list(sc.initial_ranking),
        "final_ranking": final,
        "invalid_tool_calls": invalid_tools,
        "invalid_item_ids": invalid_items,
        "latency_ms": latency_ms,
        "min_required_state_changes": sc.minimum_required_state_changes,
    }
    cell = OUT / interface_id / sc.scenario_id / rollout_id
    cell.mkdir(parents=True, exist_ok=True)
    write_jsonl(cell / "actions.jsonl", actions)
    write_json(cell / "result.json", row)
    write_json(cell / "scenario.json", sc.to_record())
    return row


def main() -> int:
    cfg = load_yaml(CFG_PATH)
    experiment_id = str(cfg.get("experiment_id", "PHASE2-RETRIEVAL-INTERFACE-ABLATION-LLAMA"))
    system_prompt = _load_prompt(Path(cfg["system_prompt"]).name)
    goal_text = _load_prompt(Path(cfg["goal_prompt"]).name)
    max_actions = int(cfg["design"]["action_budget"])
    n_reps = int(cfg["design"]["repetitions_per_scenario_per_interface"])
    model = str(cfg["model"])
    base_url = "http://localhost:11434"
    wanted = list(cfg["scenarios"])
    by_id = {
        r["scenario_id"]: ChallengeScenario.from_record(r)
        for r in read_jsonl(SCENARIO_PATH)
        if r["scenario_id"] in set(wanted)
    }
    missing = set(wanted) - set(by_id)
    if missing:
        raise SystemExit(f"missing scenarios: {sorted(missing)}")
    ordered = [by_id[i] for i in wanted]

    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "config_snapshot.json", {**cfg, "status": "RUNNING"})

    rows: list[dict] = []
    interfaces = list(cfg["interfaces"])
    total = len(ordered) * len(interfaces) * n_reps
    assert total <= int(cfg["design"]["max_llm_rollouts"]), "exceeds max_llm_rollouts"
    done = 0
    for iface in interfaces:
        enrich = bool(iface.get("observable_state_enrichment", False))
        interface_id = str(iface["id"])
        for sc in ordered:
            for r in range(n_reps):
                done += 1
                print(f"[{done}/{total}] {model} {interface_id} {sc.scenario_id} r{r}", flush=True)
                rows.append(
                    run_one(
                        sc=sc,
                        model=model,
                        interface_id=interface_id,
                        enrich=enrich,
                        rollout_index=r,
                        system_prompt=system_prompt,
                        goal_text=goal_text,
                        max_actions=max_actions,
                        base_url=base_url,
                        experiment_id=experiment_id,
                    )
                )
                # incremental save
                write_jsonl(OUT / "ablation_rollouts.jsonl", rows)
                pd.DataFrame(rows).to_csv(OUT / "ablation_rollouts.csv", index=False)

    df = pd.DataFrame(rows)
    write_jsonl(OUT / "ablation_rollouts.jsonl", rows)
    df.to_csv(OUT / "ablation_rollouts.csv", index=False)

    cmp_rows = []
    for iface_id, g in df.groupby("interface_id"):
        cmp_rows.append(
            {
                "interface_id": iface_id,
                "n": len(g),
                "retrieve_rate": float(g.retrieved.mean()),
                "n_retrieved": int(g.retrieved.sum()),
                "retrieve_then_fair_rate": float(g.retrieve_then_fairness.mean()),
                "oracle_like_rate": float(g.oracle_like_sequence.mean()),
                "repair_success_rate": float(g.repair_success.mean()),
                "completion_rate": float(g.completed.mean()),
                "mean_final_tv": float(g.final_endpoint_tv.mean()),
                "mean_utility_retention": float(g.utility_retention.mean()),
                "mean_n_retrieve": float(g.n_retrieve.mean()),
                "mean_actions": float(g.n_actions.mean()),
            }
        )
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(OUT / "ablation_by_interface.csv", index=False)

    per = []
    for (iface_id, sid), g in df.groupby(["interface_id", "scenario_id"]):
        per.append(
            {
                "interface_id": iface_id,
                "scenario_id": sid,
                "n": len(g),
                "retrieve_rate": float(g.retrieved.mean()),
                "repair_success_rate": float(g.repair_success.mean()),
                "outcomes": ";".join(g.outcome.tolist()),
                "sequences": " || ".join(g.action_sequence.tolist()),
            }
        )
    pd.DataFrame(per).to_csv(OUT / "ablation_by_interface_scenario.csv", index=False)

    write_json(
        OUT / "config_snapshot.json",
        {**cfg, "status": "COMPLETE", "n_rollouts": len(rows)},
    )
    print(cmp.to_string(index=False))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
