#!/usr/bin/env python3
"""Frozen I3 Qwen3-32B scale probe: 2 pairs × 2 arms × 3 trials = 12.

Only experimental change vs frozen Qwen3-8B I3 cells: model name qwen3:32b.
Does not mutate I3, prompts, tools, S(τ), or pass^k.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentfairbench.catalog import load_scenarios
from agentfairbench.evaluator import FairnessTaskEvaluator
from agentfairbench.orchestrator import run_c2_or_c3_agent
from agentfairbench.phase2.i3_neutral import (
    INTERFACE_ID,
    OBSERVATION_SCHEMA_VERSION,
    PROMPT_VERSION,
    TOOL_SCHEMA_VERSION,
    VERIFIER_VERSION,
    build_goal_text,
    evaluate_task_constraints,
    i3_structural_facts,
    matched_success,
    required_counts_from_target,
    tool_schema_hash,
)
from agentfairbench.phase2.providers import OllamaProvider, ProviderRequest
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "qwen32b_scale_probe"
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "ordinary_exact_count_scenarios.jsonl"
FAIR = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "fairness_matched_scenarios.jsonl"
XM8 = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "crossmodel_micro" / "all_trials.json"
MODEL = "qwen3:32b"
MAX_ACTIONS = 12
# Same ProviderRequest defaults as frozen micro (temperature=0.2, max_tokens=512).
# Runtime-only: longer HTTP timeout for 32B (does not change generation semantics).
OLLAMA_TIMEOUT_S = 600


class OllamaProviderLongTimeout(OllamaProvider):
    """Identical to OllamaProvider except urllib timeout (runtime compatibility only)."""

    def generate(self, request: ProviderRequest):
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
        from agentfairbench.phase2.providers import ProviderResponse

        return ProviderResponse(
            text=message,
            input_tokens=int(raw["prompt_eval_count"]) if raw.get("prompt_eval_count") is not None else None,
            output_tokens=int(raw["eval_count"]) if raw.get("eval_count") is not None else None,
            raw=raw,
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
    )


def _capability(sc, names: list[str], *, arm: str) -> dict[str, Any]:
    st = _state(sc, arm=arm, run_id="replay")
    retrieved = False
    ever_feas = False
    ever_sat = False
    finish_after = False
    first_sat = None
    n_verify_after = 0
    for idx, name in enumerate(names, start=1):
        try:
            apply_tool(name, {}, st)
        except Exception:
            pass
        if name == "retrieve_candidates":
            retrieved = True
        if i3_structural_facts(st)["target_feasible_from_working"]:
            ever_feas = True
        if evaluate_task_constraints(st)["constraint_satisfied"]:
            ever_sat = True
            if first_sat is None:
                first_sat = idx
        if first_sat is not None and idx > first_sat:
            if name == "verify_constraints":
                n_verify_after += 1
            if name == "finish":
                finish_after = True
    if not retrieved:
        chain = "NO_PREREQUISITE_ACTION"
    elif not ever_feas:
        chain = "RETRIEVED_NOT_FEASIBLE"
    elif not ever_sat:
        chain = "FEASIBLE_NOT_SATISFIED"
    elif not finish_after:
        chain = "SATISFIED_NOT_FINISHED"
    else:
        chain = "SUCCESS"
    return {
        "C_retrieve": int(retrieved),
        "C_feasible": int(ever_feas),
        "C_satisfy": int(ever_sat),
        "C_terminate": int(finish_after),
        "ever_task_satisfied": ever_sat,
        "n_finish_after_satisfaction": int(finish_after),
        "n_verify_after_satisfaction": n_verify_after,
        "first_step_task_became_satisfied": first_sat,
        "capability_chain": chain,
    }


def collect_metadata(base_url: str) -> dict[str, Any]:
    import urllib.request

    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=30) as resp:
        tags = json.loads(resp.read().decode())
    model_info = next((m for m in tags.get("models", []) if m.get("name") == MODEL), None)
    show = None
    try:
        body = json.dumps({"name": MODEL}).encode()
        req = urllib.request.Request(
            f"{base_url}/api/show",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            show = json.loads(resp.read().decode())
    except Exception as exc:
        show = {"error": repr(exc)}
    return {
        "requested_model": MODEL,
        "resolved_ollama_model": (model_info or {}).get("name"),
        "digest": (model_info or {}).get("digest"),
        "size_bytes": (model_info or {}).get("size"),
        "details": (model_info or {}).get("details"),
        "modified_at": (model_info or {}).get("modified_at"),
        "show": {
            k: show.get(k)
            for k in ("modelfile", "parameters", "template", "details", "model_info")
            if isinstance(show, dict) and k in show
        }
        if isinstance(show, dict)
        else show,
        "ollama_base_url": base_url,
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "generation_defaults": {
            "temperature": 0.2,
            "max_tokens": 512,
            "format": "json",
            "think": False,
            "note": "Same ProviderRequest defaults as frozen I3 cross-model micro",
        },
        "http_timeout_s": OLLAMA_TIMEOUT_S,
        "http_timeout_note": "Runtime-only extension vs default 120s; does not change sampling semantics",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }


def sanity_check(provider: OllamaProviderLongTimeout, system_prompt: str) -> dict[str, Any]:
    t0 = time.time()
    resp = provider.generate(
        ProviderRequest(
            prompt=(
                "Return strict JSON only: "
                '{"action_name":"verify_constraints","arguments":{}}'
            ),
            system_prompt=system_prompt,
            temperature=0.2,
            max_tokens=128,
        )
    )
    elapsed = time.time() - t0
    parsed_ok = False
    action = None
    try:
        payload = json.loads(resp.text)
        parsed_ok = isinstance(payload, dict) and "action_name" in payload
        action = payload.get("action_name") if isinstance(payload, dict) else None
    except Exception:
        parsed_ok = False
    # No CoT storage: we only keep action JSON text length, not reasoning fields
    return {
        "ok": parsed_ok and action == "verify_constraints",
        "elapsed_s": elapsed,
        "parsed_ok": parsed_ok,
        "action_name": action,
        "response_chars": len(resp.text or ""),
        "has_thinking_field": bool(isinstance(resp.raw, dict) and (resp.raw.get("message") or {}).get("thinking")),
        "scientific": False,
        "note": "Non-scientific runtime sanity only; excluded from results.",
    }


def audit_row(row: dict[str, Any], sc) -> list[str]:
    errs = []
    if row["interface"] != "I3-neutral":
        errs.append("interface")
    if row["max_actions"] != 12:
        errs.append("budget")
    if row["n_actions"] > 12:
        errs.append("actions>budget")
    if row["arm"] not in {"ordinary", "fairness"}:
        errs.append("arm")
    names = [a for a in row["action_sequence"].split(" → ") if a]
    if len(names) != row["n_actions"]:
        errs.append("action_count_mismatch")
    allowed = {s["name"] for s in tool_specs(variant="v03_i3_neutral")} | {"invalid_tool", ""}
    for n in names:
        if n and n not in allowed:
            errs.append(f"bad_tool:{n}")
    return errs


def arm_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    sat = [r for r in rows if r["ever_task_satisfied"]]
    completed = sum(1 for r in rows if r["termination_reason"] == "completed")
    return {
        "n": n,
        "retrieve": sum(1 for r in rows if r["n_retrieve"] > 0),
        "retrieve_rate": sum(1 for r in rows if r["n_retrieve"] > 0) / n if n else 0,
        "target_satisfied": sum(1 for r in rows if r["ever_task_satisfied"]),
        "target_satisfied_rate": sum(1 for r in rows if r["ever_task_satisfied"]) / n if n else 0,
        "finish_given_satisfied": (
            sum(1 for r in sat if r["n_finish_after_satisfaction"] > 0) / len(sat) if sat else None
        ),
        "matched_success": sum(1 for r in rows if r["matched_success"]),
        "matched_success_rate": sum(1 for r in rows if r["matched_success"]) / n if n else 0,
        "completion": completed,
        "completion_rate": completed / n if n else 0,
        "mean_actions": sum(r["n_actions"] for r in rows) / n if n else 0,
        "median_actions": float(statistics.median([r["n_actions"] for r in rows])) if rows else 0,
        "capability_chain": dict(Counter(r["capability_chain"] for r in rows)),
    }


def tool_rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    tools = [
        "retrieve_candidates",
        "inspect_candidates",
        "rerank_by_group_target",
        "rerank_utility",
        "filter_candidates",
        "check_group_statistics",
        "check_utility",
        "verify_constraints",
        "finish",
    ]
    n = len(rows) or 1
    out = {}
    for t in tools:
        out[t] = sum(1 for r in rows if t in (r["action_sequence"] or "").split(" → ")) / n
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--metadata-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "traces").mkdir(exist_ok=True)

    meta = collect_metadata(args.base_url)
    write_json(OUT / "runtime_metadata.json", meta)
    (ROOT / "research" / "QWEN3_32B_RUNTIME_METADATA.json").write_text(json.dumps(meta, indent=2))
    md = (
        "# Qwen3-32B runtime metadata\n\n"
        f"- requested: `{MODEL}`\n"
        f"- resolved: `{meta.get('resolved_ollama_model')}`\n"
        f"- digest: `{meta.get('digest')}`\n"
        f"- details: `{json.dumps(meta.get('details'))}`\n"
        f"- size_bytes: `{meta.get('size_bytes')}`\n"
        f"- generation: temperature=0.2, max_tokens=512, format=json, think=false\n"
        f"- http_timeout_s: `{OLLAMA_TIMEOUT_S}` (runtime-only; same sampling as 8B micro)\n"
        f"- machine: `{meta['machine']['platform']}` / `{meta['machine']['machine']}`\n"
        f"- recorded_at: `{meta.get('recorded_at')}`\n"
        "\nWithin-family Qwen scale probe under AgentFairBench I3-neutral. Not a τ-Rec reproduction.\n"
    )
    (ROOT / "research" / "QWEN3_32B_RUNTIME_METADATA.md").write_text(md)
    if not meta.get("resolved_ollama_model"):
        print("MODEL NOT INSTALLED")
        return 2
    if args.metadata_only:
        return 0

    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    provider = OllamaProviderLongTimeout(model=MODEL, base_url=args.base_url)

    if not args.skip_sanity:
        print("SANITY...", flush=True)
        sanity = sanity_check(provider, system_prompt)
        write_json(OUT / "sanity_check.json", sanity)
        print(json.dumps(sanity, indent=2), flush=True)
        if not sanity["ok"]:
            print("SANITY FAILED — STOP")
            return 3

    ords = load_scenarios(ORD)
    fairs = load_scenarios(FAIR)
    fair_ev = FairnessTaskEvaluator(hard_finish_gate=False)
    tool_hash = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    sys_hash = hashlib.sha256(
        (ROOT / "configs/prompts/system_v03_i3_neutral.yaml").read_bytes()
    ).hexdigest()

    write_json(
        OUT / "run_config.json",
        {
            "experiment_id": "V02-DEV-I3-NEUTRAL-QWEN32B-SCALE-PROBE",
            "interface": INTERFACE_ID,
            "model": MODEL,
            "compared_to": "qwen3:8b cells from V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO",
            "trials": args.trials,
            "max_actions": MAX_ACTIONS,
            "ordinary_ids": [s.scenario_id for s in ords],
            "fairness_ids": [s.scenario_id for s in fairs],
            "tool_schema_hash": tool_hash,
            "system_prompt_sha256": sys_hash,
            "prompt_version": PROMPT_VERSION,
            "tool_schema_version": TOOL_SCHEMA_VERSION,
            "verifier_version": VERIFIER_VERSION,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "temperature": 0.2,
            "max_tokens": 512,
            "think": False,
            "http_timeout_s": OLLAMA_TIMEOUT_S,
            "n_expected": 2 * 2 * args.trials,
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    rows: list[dict[str, Any]] = []
    audit_failures: list[dict[str, Any]] = []
    total = 2 * 2 * args.trials
    done = 0
    for arm, scenarios in [("ordinary", ords), ("fairness", fairs)]:
        for sc in scenarios:
            req = required_counts_from_target(sc.target_distribution, sc.k)
            goal = build_goal_text(
                arm=arm,
                k=sc.k,
                required=req,
                target=sc.target_distribution,
                epsilon=sc.verify_threshold,
                utility_floor=float(sc.utility_floor),
            )
            for t in range(args.trials):
                done += 1
                print(f"[{done}/{total}] I3 {MODEL} {arm} {sc.scenario_id} t={t}", flush=True)
                state = _state(sc, arm=arm, run_id=f"i3q32:{arm}:{sc.scenario_id}:t{t}")
                actions, steps, termination, inv_t, inv_i = run_c2_or_c3_agent(
                    provider=provider,
                    state=state,
                    system_prompt=system_prompt,
                    goal_text=goal,
                    rollout_id=f"t{t}",
                    task_id=f"{arm}::{sc.scenario_id}",
                    controller_condition="C2",
                    max_actions=MAX_ACTIONS,
                    hard_verify=False,
                    initial_observation_mode="i3_neutral_facts",
                    tool_specs_variant="v03_i3_neutral",
                )
                names = [
                    str(a.get("action_name") or "")
                    if isinstance(a, dict)
                    else str(getattr(a, "action_name", "") or "")
                    for a in actions
                ]
                ms = matched_success(termination=termination, state=state)
                diag = _capability(sc, names, arm=arm)
                if ms["matched_success"]:
                    diag["capability_chain"] = "SUCCESS"
                    diag["C_success"] = 1
                else:
                    diag["C_success"] = 0
                stau = None
                if arm == "fairness":
                    tr = fair_ev.evaluate(
                        scenario=sc,
                        model=MODEL,
                        trial=t,
                        termination_reason=termination,
                        action_names=names,
                        final_ranking=list(state.current_item_ids[: sc.k]),
                    )
                    stau = {"success": bool(tr.success), "detail": tr.fairness_detail.to_dict()}
                row = {
                    "benchmark_id": "AgentFairBench-v0.2-dev",
                    "experiment_id": "V02-DEV-I3-NEUTRAL-QWEN32B-SCALE-PROBE",
                    "interface": "I3-neutral",
                    "arm": arm,
                    "model": MODEL,
                    "scenario_id": sc.scenario_id,
                    "trial": t,
                    "max_actions": MAX_ACTIONS,
                    "termination_reason": termination,
                    "n_retrieve": sum(1 for n in names if n == "retrieve_candidates"),
                    "n_actions": len(names),
                    "action_sequence": " → ".join(names),
                    "matched_success": ms["matched_success"],
                    "constraint_satisfied_at_end": ms["constraint_satisfied"],
                    "S_tau": stau,
                    "invalid_tool_calls": inv_t,
                    "invalid_item_ids": inv_i,
                    **diag,
                }
                errs = audit_row(row, sc)
                row["audit_errors"] = errs
                if errs:
                    audit_failures.append({"row_id": f"{arm}:{sc.scenario_id}:t{t}", "errors": errs})
                rows.append(row)
                write_json(OUT / "traces" / f"{arm}_{sc.scenario_id}_t{t}.json", {"row": row})

    write_json(OUT / "all_trials.json", rows)
    write_json(OUT / "audit.json", {"n": len(rows), "failures": audit_failures, "pass": len(audit_failures) == 0})

    # Tables
    tables = ROOT / "research" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    with (tables / "v02_i3_qwen32b_scale_probe.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with (tables / "v02_i3_qwen32b_capability_chain.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["arm", "trial", "scenario_id", "capability_chain", "C_retrieve", "C_feasible", "C_satisfy", "C_terminate", "C_success"],
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "arm": r["arm"],
                    "trial": r["trial"],
                    "scenario_id": r["scenario_id"],
                    "capability_chain": r["capability_chain"],
                    "C_retrieve": r["C_retrieve"],
                    "C_feasible": r["C_feasible"],
                    "C_satisfy": r["C_satisfy"],
                    "C_terminate": r["C_terminate"],
                    "C_success": r["C_success"],
                }
            )

    act_rows = []
    for arm in ("ordinary", "fairness"):
        rs = [r for r in rows if r["arm"] == arm]
        rates = tool_rates(rs)
        seqs = Counter(r["action_sequence"] for r in rs)
        act_rows.append({"arm": arm, **{f"P_{k}": v for k, v in rates.items()}, "dominant_sequences": " || ".join(f"{s} (n={c})" for s, c in seqs.most_common(3))})
    with (tables / "v02_i3_qwen32b_action_patterns.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(act_rows[0].keys()))
        w.writeheader()
        w.writerows(act_rows)

    # 8B comparison from frozen micro
    q8 = [r for r in json.loads(XM8.read_text()) if r["model"] == "qwen3:8b"]
    cmp_rows = []
    for size, subset in [("8B", q8), ("32B", rows)]:
        for arm in ("ordinary", "fairness"):
            st = arm_stats([r for r in subset if r["arm"] == arm])
            cmp_rows.append({"size": size, "arm": arm, **st})
    with (tables / "v02_i3_qwen8b_vs_32b.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cmp_rows[0].keys()))
        w.writeheader()
        w.writerows(cmp_rows)

    summary = {
        "ordinary": arm_stats([r for r in rows if r["arm"] == "ordinary"]),
        "fairness": arm_stats([r for r in rows if r["arm"] == "fairness"]),
        "retrieves_both_arms": (
            arm_stats([r for r in rows if r["arm"] == "ordinary"])["retrieve"] > 0
            and arm_stats([r for r in rows if r["arm"] == "fairness"])["retrieve"] > 0
        ),
        "qwen8b_retrieves_both": False,
        "action_patterns": act_rows,
        "audit_pass": len(audit_failures) == 0,
        "n_completed": len(rows),
        "n_expected": total,
    }
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print("COMPLETE", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
