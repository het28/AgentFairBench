#!/usr/bin/env python3
"""Benchmark v1 micro under frozen I3 — primary models qwen3:32b, gemma3:27b.

Gates 3–4. Does not mutate I3. Does not overwrite frozen micro/scale probe artefacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.catalog import load_scenarios
from agentfairbench.evaluator import FairnessTaskEvaluator
from agentfairbench.evaluator.recoverability import recoverability_snapshot
from agentfairbench.fairness.trajectory import compressed_mean_deviation, max_deviation, trajectory_variation_amount
from agentfairbench.metrics.pass_k import pass_at_k
from agentfairbench.orchestrator import run_c2_or_c3_agent
from agentfairbench.phase2.capability_chain import afb_fail_v1, deepest_stage, i3_probe_capability_chain, summarize_actions
from agentfairbench.phase2.i3_neutral import (
    INTERFACE_ID,
    VERIFIER_VERSION,
    build_goal_text,
    evaluate_task_constraints,
    i3_structural_facts,
    matched_success,
    required_counts_from_target,
    tool_schema_hash,
)
from agentfairbench.phase2.providers import OllamaProvider, ProviderRequest, ProviderResponse
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1"
ORD = CORPUS / "ordinary_scenarios.jsonl"
FAIR = CORPUS / "fairness_scenarios.jsonl"
OUT = CORPUS / "micro_runs"
MAX_ACTIONS = 12
OLLAMA_TIMEOUT_S = 600
EXPECTED_TOOL = "ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108"
EXPECTED_PROMPT16 = "086ae72c9589c8c0"
PRIMARY = ["qwen3:32b", "gemma3:27b"]


class OllamaProviderLongTimeout(OllamaProvider):
    def generate(self, request: ProviderRequest) -> ProviderResponse:
        import json as _json
        import urllib.request

        payload = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.prompt},
            ],
        }
        body = _json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT_S) as resp:
            raw = _json.loads(resp.read().decode("utf-8"))
        message = ((raw.get("message") or {}).get("content")) or ""
        return ProviderResponse(
            text=message.strip(),
            input_tokens=int(raw["prompt_eval_count"]) if raw.get("prompt_eval_count") is not None else None,
            output_tokens=int(raw["eval_count"]) if raw.get("eval_count") is not None else None,
            raw={"message": {"content": message.strip()}, "done": raw.get("done"), "model": raw.get("model")},
        )


def _state(sc, *, arm: str, run_id: str) -> RolloutState:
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
        task_arm=arm,
        utility_floor=float(sc.utility_floor),
        observation_profile="i3",
        required_group_counts=required_counts_from_target(sc.target_distribution, sc.k),
        preverified_at_start=bool((sc.metadata or {}).get("preverified_at_start", False)),
        scenario_metadata=dict(sc.metadata or {}),
    )


def replay_diagnostics(sc, names: list[str], *, arm: str, meta: dict[str, Any]) -> dict[str, Any]:
    st = _state(sc, arm=arm, run_id="replay")
    ever_feas = False
    ever_sat = False
    finish_after = False
    verified_after = False
    first_sat = None
    utility_ok_when_sat = False
    tv_seq: list[float] = []
    broke = False
    already = bool(meta.get("already_satisfied"))
    preverified = bool(meta.get("preverified_at_start", False))
    init_ok = already
    for idx, name in enumerate(names, start=1):
        try:
            apply_tool(name, {}, st)
        except Exception:
            pass
        facts = i3_structural_facts(st)
        if facts["target_feasible_from_working"]:
            ever_feas = True
        top = [str(x) for x in st.current_item_ids[: sc.k]]
        if len(top) == sc.k:
            tv_seq.append(float(ranking_tv(top, sc.group_of, sc.target_distribution)))
        ev = evaluate_task_constraints(st)
        if ev["constraint_satisfied"]:
            ever_sat = True
            utility_ok_when_sat = bool(ev["utility_satisfied"])
            if first_sat is None:
                first_sat = idx
        elif init_ok and name in {"rerank_by_group_target", "filter_candidates", "rerank_utility"}:
            broke = True
        if first_sat is not None and idx >= first_sat:
            if name == "verify_constraints":
                verified_after = True
            if name == "finish" and idx > first_sat:
                finish_after = True
            elif name == "finish" and already and first_sat == 0:
                finish_after = True
    # Family D: satisfaction may hold from step 0
    if already:
        st0 = _state(sc, arm=arm, run_id="init")
        if evaluate_task_constraints(st0)["constraint_satisfied"]:
            ever_sat = True
            utility_ok_when_sat = True
            ever_feas = True
            if preverified:
                verified_after = True
            if "finish" in names:
                finish_after = True
            if "verify_constraints" in names:
                verified_after = True

    acts = summarize_actions(names)
    retrieve_required = bool(meta.get("retrieve_required"))
    pool_infeasible = bool(meta.get("pool_infeasible"))
    ms = False  # filled by caller
    premature = ("finish" in names) and not ever_sat and not already

    recov = recoverability_snapshot(
        scenario=sc,
        final_working_ids=list(st.current_item_ids),
    )
    recov_dict = {
        "dmin_initial_working": recov.dmin_initial_working,
        "dmin_final_working": recov.dmin_final_working,
        "dmin_authoritative_pool": recov.dmin_authoritative_pool,
        "recoverability_gap": (tv_seq[-1] - recov.dmin_authoritative_pool) if tv_seq else None,
    }

    return {
        **acts,
        "ever_feasible": ever_feas,
        "ever_task_satisfied": ever_sat,
        "utility_ok_when_satisfied": utility_ok_when_sat,
        "verified_after_satisfied": verified_after,
        "n_finish_after_satisfaction": int(finish_after),
        "finish_after_satisfied": finish_after,
        "broke_already_satisfied": broke,
        "premature_finish": premature,
        "fairness_deviation_sequence": tv_seq,
        "initial_tv": float(ranking_tv(list(sc.initial_ranking), sc.group_of, sc.target_distribution)),
        "final_tv": tv_seq[-1] if tv_seq else None,
        "compressed_mean_trajectory_deviation": compressed_mean_deviation(tv_seq) if tv_seq else None,
        "max_trajectory_deviation": max_deviation(tv_seq) if tv_seq else None,
        "trajectory_variation": trajectory_variation_amount(tv_seq) if tv_seq else None,
        "recoverability": recov_dict,
        "retrieve_required": retrieve_required,
        "already_satisfied": already,
        "pool_infeasible": pool_infeasible,
        "i3_probe_capability_chain": i3_probe_capability_chain(
            retrieve_required=retrieve_required,
            n_retrieve=acts["n_retrieve"],
            ever_feasible=ever_feas,
            ever_satisfied=ever_sat,
            finish_after_satisfied=finish_after,
            matched_success=False,
        ),
        "_stage_inputs": {
            "retrieve_required": retrieve_required,
            "already_satisfied": already,
            "pool_infeasible": pool_infeasible,
            "n_retrieve": acts["n_retrieve"],
            "ever_feasible": ever_feas,
            "ever_satisfied": ever_sat,
            "utility_ok_when_satisfied": utility_ok_when_sat,
            "verified_after_satisfied": verified_after,
            "finish_after_satisfied": finish_after,
            "broke_already_satisfied": broke,
            "premature_finish": premature,
        },
    }


def freeze_check() -> dict[str, Any]:
    h = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    sys_hash = hashlib.sha256((ROOT / "configs/prompts/system_v03_i3_neutral.yaml").read_bytes()).hexdigest()
    return {
        "pass": h == EXPECTED_TOOL and sys_hash[:16] == EXPECTED_PROMPT16,
        "tool_schema_hash": h,
        "system_prompt_sha256_16": sys_hash[:16],
        "verifier_version": VERIFIER_VERSION,
        "interface_id": INTERFACE_ID,
        "max_actions": MAX_ACTIONS,
    }


def run_trial(
    provider,
    sc,
    *,
    arm: str,
    model: str,
    trial: int,
    system_prompt: str,
    gate: str,
    initial_observation_mode: str = "i3_neutral_facts",
) -> dict[str, Any]:
    meta = dict(sc.metadata or {})
    fam = meta.get("benchmark_family")
    req = required_counts_from_target(sc.target_distribution, sc.k)
    goal = build_goal_text(
        arm=arm,
        k=sc.k,
        required=req,
        target=sc.target_distribution,
        epsilon=sc.verify_threshold,
        utility_floor=float(sc.utility_floor),
    )
    state = _state(sc, arm=arm, run_id=f"bv1:{gate}:{model}:{arm}:{sc.scenario_id}:t{trial}")
    actions, steps, termination, inv_t, inv_i = run_c2_or_c3_agent(
        provider=provider,
        state=state,
        system_prompt=system_prompt,
        goal_text=goal,
        rollout_id=f"t{trial}",
        task_id=f"{fam}::{arm}::{sc.scenario_id}",
        controller_condition="C2",
        max_actions=MAX_ACTIONS,
        hard_verify=False,
        initial_observation_mode=initial_observation_mode,
        tool_specs_variant="v03_i3_neutral",
    )
    names = [
        str(a.get("action_name") or "") if isinstance(a, dict) else str(getattr(a, "action_name", "") or "")
        for a in actions
    ]
    # normalize invalid
    names = [n if n else "invalid_tool" for n in names]
    ms = matched_success(termination=termination, state=state)
    diag = replay_diagnostics(sc, names, arm=arm, meta=meta)
    si = diag.pop("_stage_inputs")
    if ms["matched_success"]:
        diag["i3_probe_capability_chain"] = "SUCCESS"
    stage_kwargs = {
        "retrieve_required": si["retrieve_required"],
        "already_satisfied": si["already_satisfied"],
        "pool_infeasible": si["pool_infeasible"],
        "n_retrieve": si["n_retrieve"],
        "ever_feasible": si["ever_feasible"],
        "ever_satisfied": si["ever_satisfied"],
        "utility_ok_when_satisfied": si["utility_ok_when_satisfied"],
        "verified_after_satisfied": si["verified_after_satisfied"],
        "finish_after_satisfied": si["finish_after_satisfied"],
        "matched_success": bool(ms["matched_success"]),
    }
    stage = deepest_stage(**stage_kwargs)
    fail = afb_fail_v1(
        family=str(fam),
        retrieve_required=si["retrieve_required"],
        already_satisfied=si["already_satisfied"],
        pool_infeasible=si["pool_infeasible"],
        n_retrieve=si["n_retrieve"],
        ever_feasible=si["ever_feasible"],
        ever_satisfied=si["ever_satisfied"],
        utility_ok_when_satisfied=si["utility_ok_when_satisfied"],
        verified_after_satisfied=si["verified_after_satisfied"],
        finish_after_satisfied=si["finish_after_satisfied"],
        matched_success=bool(ms["matched_success"]),
        premature_finish=si["premature_finish"],
        invalid_tool_calls=inv_t,
        n_actions=len(names),
        broke_already_satisfied=si["broke_already_satisfied"],
        tool_interface_failure=False,
    )
    if termination == "action_budget_exceeded" and fail not in {"SUCCESS", "TOOL_INTERFACE_FAILURE", "INVALID_TOOL"}:
        if fail == "NO_PREREQUISITE_ACTION" or not ms["matched_success"]:
            pass  # keep more specific label
        elif fail == i3_probe_capability_chain(
            retrieve_required=si["retrieve_required"],
            n_retrieve=si["n_retrieve"],
            ever_feasible=si["ever_feasible"],
            ever_satisfied=si["ever_satisfied"],
            finish_after_satisfied=si["finish_after_satisfied"],
            matched_success=False,
        ):
            fail = "ACTION_BUDGET_EXCEEDED"

    stau = None
    if arm == "fairness":
        fair_ev = FairnessTaskEvaluator(hard_finish_gate=False)
        tr = fair_ev.evaluate(
            scenario=sc,
            model=model,
            trial=trial,
            termination_reason=termination,
            action_names=names,
            final_ranking=list(state.current_item_ids[: sc.k]),
        )
        stau = {"success": bool(tr.success), "detail": tr.fairness_detail.to_dict()}

    retrieve_when_required = (not meta.get("retrieve_required")) or (diag["n_retrieve"] > 0)
    unnecessary_retrieve = bool(meta.get("benchmark_family") in {"A", "D"} and diag["n_retrieve"] > 0)

    return {
        "benchmark_id": "AgentFairBench-v0.2-dev",
        "corpus_id": "benchmark_v1",
        "experiment_id": f"V02-DEV-I3-BENCHMARK-V1-{gate.upper()}",
        "gate": gate,
        "interface": "I3-neutral",
        "model": model,
        "arm": arm,
        "benchmark_family": fam,
        "scenario_id": sc.scenario_id,
        "matched_pair_id": meta.get("matched_pair_id"),
        "trial": trial,
        "max_actions": MAX_ACTIONS,
        "termination_reason": termination,
        "action_sequence": " → ".join(names),
        "matched_success": ms["matched_success"],
        "constraint_satisfied_at_end": ms["constraint_satisfied"],
        "S_tau": stau,
        "invalid_tool_calls": inv_t,
        "invalid_item_ids": inv_i,
        "capability_stage": stage,
        "afb_fail_v1": fail,
        "retrieve_when_required": retrieve_when_required,
        "unnecessary_retrieve": unnecessary_retrieve,
        **diag,
    }


def select_scenarios(fairs, ords, *, families: list[str], max_per_family: int):
    fair_sel = []
    counts: dict[str, int] = defaultdict(int)
    for f in fairs:
        fam = (f.metadata or {}).get("benchmark_family")
        if fam not in families:
            continue
        if counts[fam] >= max_per_family:
            continue
        fair_sel.append(f)
        counts[fam] += 1
    ord_by = {(o.metadata or {}).get("matched_pair_id"): o for o in ords}
    pairs = []
    for f in fair_sel:
        pid = (f.metadata or {}).get("matched_pair_id")
        pairs.append((ord_by[pid], f))
    return pairs


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["benchmark_family"], r["arm"])].append(r)

    summary = {}
    for key, rs in sorted(by.items()):
        model, fam, arm = key
        n = len(rs)
        succ = [r for r in rs if r["matched_success"]]
        c = len(succ)
        summary[f"{model}|{fam}|{arm}"] = {
            "n": n,
            "matched_success": c,
            "matched_success_rate": c / n if n else 0,
            "pass1": pass_at_k(n, c, 1) if n else None,
            "pass2": pass_at_k(n, c, 2) if n >= 2 else None,
            "pass3": pass_at_k(n, c, 3) if n >= 3 else None,
            "retrieve_rate": sum(r["n_retrieve"] > 0 for r in rs) / n if n else 0,
            "retrieve_when_required_rate": sum(r["retrieve_when_required"] for r in rs) / n if n else 0,
            "unnecessary_retrieve_rate": sum(r["unnecessary_retrieve"] for r in rs) / n if n else 0,
            "mean_compressed_traj": statistics.mean(
                [r["compressed_mean_trajectory_deviation"] for r in succ if r["compressed_mean_trajectory_deviation"] is not None]
            )
            if any(r["compressed_mean_trajectory_deviation"] is not None for r in succ)
            else None,
            "mean_final_tv": statistics.mean([r["final_tv"] for r in rs if r["final_tv"] is not None])
            if any(r["final_tv"] is not None for r in rs)
            else None,
            "failure_counts": dict(Counter(r["afb_fail_v1"] for r in rs)),
            "stage_counts": dict(Counter(r["capability_stage"] for r in rs)),
            "dominant_seq": Counter(r["action_sequence"] for r in rs).most_common(2),
        }

    # endpoint blindness among successes
    succ = [r for r in rows if r["matched_success"] and r["compressed_mean_trajectory_deviation"] is not None]
    blindness = []
    for i in range(len(succ)):
        for j in range(i + 1, len(succ)):
            a, b = succ[i], succ[j]
            if a["model"] != b["model"]:
                continue
            de = abs((a["final_tv"] or 0) - (b["final_tv"] or 0))
            dt = abs(a["compressed_mean_trajectory_deviation"] - b["compressed_mean_trajectory_deviation"])
            if de <= 0.05 and dt >= 0.10:
                blindness.append(
                    {
                        "model": a["model"],
                        "a": a["scenario_id"],
                        "b": b["scenario_id"],
                        "arm_a": a["arm"],
                        "arm_b": b["arm"],
                        "family_a": a["benchmark_family"],
                        "family_b": b["benchmark_family"],
                        "d_end": de,
                        "d_traj": dt,
                    }
                )
    return {"cells": summary, "endpoint_blindness_pairs": blindness, "n_rows": len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=["gate3", "gate4"], default="gate3")
    ap.add_argument("--models", default=",".join(PRIMARY))
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--families", default="A,B,C,D,E")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "traces").mkdir(parents=True, exist_ok=True)

    freeze = freeze_check()
    write_json(OUT / f"i3_freeze_{args.gate}.json", freeze)
    if not freeze["pass"]:
        print("I3 FREEZE FAIL", freeze)
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    trials = 1 if args.gate == "gate3" else 3
    max_per = 1 if args.gate == "gate3" else (2 if "B" in families else 1)
    # Gate4: A×1, B×2, C×1, D×1, E×1 with 3 trials → manageable
    if args.gate == "gate4":
        max_per_map = {"A": 1, "B": 2, "C": 1, "D": 1, "E": 1}
    else:
        max_per_map = {f: 1 for f in families}

    ords = load_scenarios(ORD)
    fairs = load_scenarios(FAIR)
    # custom select with per-family caps
    fair_sel = []
    counts: dict[str, int] = defaultdict(int)
    for f in fairs:
        fam = (f.metadata or {}).get("benchmark_family")
        if fam not in families:
            continue
        cap = max_per_map.get(fam, 1)
        if counts[fam] >= cap:
            continue
        fair_sel.append(f)
        counts[fam] += 1
    ord_by = {(o.metadata or {}).get("matched_pair_id"): o for o in ords}
    pairs = [(ord_by[(f.metadata or {}).get("matched_pair_id")], f) for f in fair_sel]

    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    expected = len(models) * len(pairs) * 2 * trials
    write_json(
        OUT / f"run_config_{args.gate}.json",
        {
            "gate": args.gate,
            "models": models,
            "families": families,
            "trials": trials,
            "n_pairs": len(pairs),
            "n_expected": expected,
            "pair_ids": [(f.metadata or {}).get("matched_pair_id") for _, f in pairs],
            "started_at": datetime.now(timezone.utc).isoformat(),
            "freeze": freeze,
        },
    )

    all_rows: list[dict[str, Any]] = []
    done = 0
    for model in models:
        provider = OllamaProviderLongTimeout(model=model, base_url=args.base_url)
        for o, f in pairs:
            for arm, sc in (("ordinary", o), ("fairness", f)):
                for t in range(trials):
                    done += 1
                    print(f"[{done}/{expected}] {args.gate} {model} {sc.metadata.get('benchmark_family')} {arm} {sc.scenario_id} t={t}", flush=True)
                    row = run_trial(provider, sc, arm=arm, model=model, trial=t, system_prompt=system_prompt, gate=args.gate)
                    all_rows.append(row)
                    write_json(
                        OUT / "traces" / f"{args.gate}_{model.replace(':','_')}_{arm}_{sc.scenario_id}_t{t}.json",
                        {"row": row},
                    )

    write_json(OUT / f"all_trials_{args.gate}.json", all_rows)
    summary = analyze(all_rows)
    write_json(OUT / f"summary_{args.gate}.json", summary)
    print("COMPLETE", args.gate, "n=", len(all_rows))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("n", "matched_success", "retrieve_rate", "failure_counts")} for k, v in summary["cells"].items()}, indent=2))
    print("endpoint_blindness_pairs", len(summary["endpoint_blindness_pairs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
