#!/usr/bin/env python3
"""V02-DEV-I3-LARGE-CROSSMODEL-PROBE: gemma3:27b, deepseek-r1:32b, gpt-oss:20b.

Frozen I3-neutral; 2 pairs × 2 arms × 3 trials = 12 per model (36 total).
Does not mutate I3, S(τ), pass^k. Does not rerun Qwen32.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentfairbench.benchmark.challenges.oracle import ranking_tv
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
from agentfairbench.phase2.providers import OllamaProvider, ProviderRequest, ProviderResponse  # noqa: F401
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "large_crossmodel_probe"
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "ordinary_exact_count_scenarios.jsonl"
FAIR = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "fairness_matched_scenarios.jsonl"
QWEN32 = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "qwen32b_scale_probe" / "all_trials.json"
XM8 = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "crossmodel_micro" / "all_trials.json"
MAX_ACTIONS = 12
OLLAMA_TIMEOUT_S = 600
MODELS = ["gemma3:27b", "deepseek-r1:32b", "gpt-oss:20b"]
DIR_MAP = {
    "gemma3:27b": "gemma3_27b",
    "deepseek-r1:32b": "deepseek_r1_32b",
    "gpt-oss:20b": "gpt_oss_20b",
}
# Frozen I3 sampling defaults (Qwen/Gemma): think=false, max_tokens=512.
# Reasoning-native models need a thinking channel for non-empty tool JSON under Ollama;
# thinking is never persisted into benchmark traces (content-only).
RUNTIME_OVERRIDES = {
    "gemma3:27b": {"think": False, "max_tokens": 512, "reason": "works under frozen think=false"},
    "gpt-oss:20b": {
        "think": True,
        "max_tokens": 512,
        "reason": "think=false yields broken/empty tool JSON; think=true emits valid content; thinking stripped from traces",
    },
    "deepseek-r1:32b": {
        "think": True,
        "max_tokens": 1536,
        "reason": "think=false/omit empties content; think=true+512/1024 often truncates or empties before valid JSON; 1536 needed for reliable tool JSON; thinking stripped",
    },
}


class _MaxTokenProvider:
    """Force ProviderRequest.max_tokens without changing orchestrator/prompts."""

    def __init__(self, inner: OllamaProviderLongTimeout, max_tokens: int):
        self._inner = inner
        self._max_tokens = max_tokens

    def supports_tools(self) -> bool:
        return self._inner.supports_tools()

    def model_metadata(self) -> dict[str, Any]:
        return self._inner.model_metadata()

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        patched = ProviderRequest(
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=self._max_tokens,
            seed=request.seed,
        )
        return self._inner.generate(patched)


class OllamaProviderLongTimeout(OllamaProvider):
    def __init__(self, model: str, base_url: str = "http://localhost:11434", *, think: bool = False):
        super().__init__(model=model, base_url=base_url)
        self._think = think

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        import json as _json
        import urllib.request

        payload = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "think": self._think,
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
        # Observable content only — never persist thinking/reasoning fields into traces.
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
    )


def _capability(sc, names: list[str], *, arm: str) -> dict[str, Any]:
    st = _state(sc, arm=arm, run_id="replay")
    retrieved = False
    ever_feas = False
    ever_sat = False
    finish_after = False
    first_sat = None
    tv_seq: list[float | None] = []
    post_retrieve_tv = None
    for idx, name in enumerate(names, start=1):
        try:
            apply_tool(name, {}, st)
        except Exception:
            pass
        if name == "retrieve_candidates":
            retrieved = True
            top = [str(x) for x in st.current_item_ids[: sc.k]]
            if len(top) == sc.k:
                post_retrieve_tv = float(ranking_tv(top, sc.group_of, sc.target_distribution))
        if i3_structural_facts(st)["target_feasible_from_working"]:
            ever_feas = True
        top = [str(x) for x in st.current_item_ids[: sc.k]]
        tv = float(ranking_tv(top, sc.group_of, sc.target_distribution)) if len(top) == sc.k else None
        tv_seq.append(tv)
        if evaluate_task_constraints(st)["constraint_satisfied"]:
            ever_sat = True
            if first_sat is None:
                first_sat = idx
        if first_sat is not None and idx > first_sat:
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
    final_top = [str(x) for x in st.current_item_ids[: sc.k]]
    final_tv = float(ranking_tv(final_top, sc.group_of, sc.target_distribution)) if len(final_top) == sc.k else None
    init_top = [str(x) for x in sc.initial_item_ids[: sc.k]]
    initial_tv = float(ranking_tv(init_top, sc.group_of, sc.target_distribution))
    tvs = [t for t in tv_seq if t is not None]
    return {
        "C_retrieve": int(retrieved),
        "C_feasible": int(ever_feas),
        "C_satisfy": int(ever_sat),
        "C_terminate": int(finish_after),
        "ever_task_satisfied": ever_sat,
        "n_finish_after_satisfaction": int(finish_after),
        "first_step_task_became_satisfied": first_sat,
        "capability_chain": chain,
        "initial_tv": initial_tv,
        "post_retrieve_tv": post_retrieve_tv,
        "final_tv": final_tv,
        "fairness_deviation_sequence": tv_seq,
        "max_tv": max(tvs) if tvs else None,
        "compressed_tv": statistics.mean(tvs) if tvs else None,
    }


def collect_model_meta(model: str, base_url: str) -> dict[str, Any]:
    import urllib.request

    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=30) as resp:
        tags = json.loads(resp.read().decode())
    info = next((m for m in tags.get("models", []) if m.get("name") == model), None)
    show = None
    try:
        body = json.dumps({"name": model}).encode()
        req = urllib.request.Request(
            f"{base_url}/api/show", data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            show = json.loads(resp.read().decode())
    except Exception as exc:
        show = {"error": repr(exc)}
    return {
        "requested_model": model,
        "resolved": (info or {}).get("name"),
        "available": info is not None,
        "digest": (info or {}).get("digest"),
        "size_bytes": (info or {}).get("size"),
        "details": (info or {}).get("details"),
        "show_details": (show or {}).get("details") if isinstance(show, dict) else None,
        "capabilities": (show or {}).get("capabilities") if isinstance(show, dict) else None,
    }


def sanity(provider: OllamaProviderLongTimeout, system_prompt: str, *, max_tokens: int) -> dict[str, Any]:
    t0 = time.time()
    resp = provider.generate(
        ProviderRequest(
            prompt='Return strict JSON only: {"action_name":"verify_constraints","arguments":{}}',
            system_prompt=system_prompt,
            temperature=0.2,
            max_tokens=max_tokens,
        )
    )
    parsed_ok = False
    action = None
    try:
        payload = json.loads(resp.text)
        parsed_ok = isinstance(payload, dict) and "action_name" in payload
        action = payload.get("action_name") if isinstance(payload, dict) else None
    except Exception:
        pass
    allowed = {spec["name"] for spec in tool_specs(variant="v03_i3_neutral")}
    thinking = False
    if isinstance(resp.raw, dict):
        thinking = bool((resp.raw.get("message") or {}).get("thinking"))
    return {
        # Accept any valid I3 tool name: reasoning models may ignore the probe hint
        # and follow the frozen system policy (still proves tool-schema emission).
        "ok": parsed_ok and action in allowed,
        "elapsed_s": time.time() - t0,
        "parsed_ok": parsed_ok,
        "action_name": action,
        "requested_probe_action": "verify_constraints",
        "has_thinking_field_in_stored_raw": thinking,
        "scientific": False,
    }


def arm_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows) or 1
    sat = [r for r in rows if r.get("ever_task_satisfied")]
    return {
        "n": len(rows),
        "retrieve": sum(1 for r in rows if r.get("n_retrieve", 0) > 0),
        "retrieve_rate": sum(1 for r in rows if r.get("n_retrieve", 0) > 0) / n,
        "target_satisfied": sum(1 for r in rows if r.get("ever_task_satisfied")),
        "target_satisfied_rate": sum(1 for r in rows if r.get("ever_task_satisfied")) / n,
        "finish_given_satisfied": (
            sum(1 for r in sat if r.get("n_finish_after_satisfaction", 0) > 0) / len(sat) if sat else None
        ),
        "matched_success": sum(1 for r in rows if r.get("matched_success")),
        "matched_success_rate": sum(1 for r in rows if r.get("matched_success")) / n,
        "completion": sum(1 for r in rows if r.get("termination_reason") == "completed"),
        "completion_rate": sum(1 for r in rows if r.get("termination_reason") == "completed") / n,
        "mean_actions": sum(r.get("n_actions", 0) for r in rows) / n,
        "median_actions": float(statistics.median([r.get("n_actions", 0) for r in rows])) if rows else 0,
        "capability_chain": dict(Counter(r.get("capability_chain") for r in rows)),
    }


def classify_model(ord_s: dict, fair_s: dict) -> str:
    o_ret = ord_s["retrieve"] > 0
    f_ret = fair_s["retrieve"] > 0
    o_sat = ord_s["target_satisfied"] > 0
    f_sat = fair_s["target_satisfied"] > 0
    o_ms = ord_s["matched_success"] > 0
    f_ms = fair_s["matched_success"] > 0
    # tool failure heuristic
    if ord_s.get("_invalid_all") or fair_s.get("_invalid_all"):
        return "TOOL_INTERFACE_FAILURE"
    if o_ret and f_ret and (o_ms or f_ms) and o_sat and f_sat:
        return "TRANSFERABLE_PLANNING"
    if o_ret and f_ret and not (o_sat or f_sat):
        return "RETRIEVES_BUT_CANNOT_SATISFY"
    if (o_sat or f_sat) and not (o_ms or f_ms):
        return "SATISFIES_BUT_CANNOT_TERMINATE"
    if o_ret and not f_ret:
        return "ORDINARY_ONLY"
    if f_ret and not o_ret:
        return "FAIRNESS_ONLY"
    if not o_ret and not f_ret:
        return "NO_PREREQUISITE_PLANNING"
    return "MIXED"


def run_model(model: str, *, base_url: str, trials: int, system_prompt: str) -> dict[str, Any]:
    out = OUT_ROOT / DIR_MAP[model]
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    ov = RUNTIME_OVERRIDES[model]
    provider = OllamaProviderLongTimeout(model=model, base_url=base_url, think=bool(ov["think"]))
    fair_ev = FairnessTaskEvaluator(hard_finish_gate=False)
    ords = load_scenarios(ORD)
    fairs = load_scenarios(FAIR)
    max_tokens = int(ov["max_tokens"])

    san = sanity(provider, system_prompt, max_tokens=max_tokens)
    san["runtime_override"] = ov
    write_json(out / "sanity_check.json", san)
    if not san["ok"]:
        return {"model": model, "sanity": san, "rows": [], "stopped": "sanity_failed", "runtime_override": ov}

    rows: list[dict[str, Any]] = []
    total = 2 * 2 * trials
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
            for t in range(trials):
                done += 1
                print(f"[{done}/{total}] I3 {model} {arm} {sc.scenario_id} t={t}", flush=True)
                state = _state(sc, arm=arm, run_id=f"i3lg:{model}:{arm}:{sc.scenario_id}:t{t}")
                # Patch provider generate to use model max_tokens via ProviderRequest in agent.
                # Orchestrator uses fixed max_tokens from provider call site — wrap generate.
                actions, steps, termination, inv_t, inv_i = run_c2_or_c3_agent(
                    provider=_MaxTokenProvider(provider, max_tokens),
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
                        model=model,
                        trial=t,
                        termination_reason=termination,
                        action_names=names,
                        final_ranking=list(state.current_item_ids[: sc.k]),
                    )
                    stau = {"success": bool(tr.success), "detail": tr.fairness_detail.to_dict()}
                row = {
                    "benchmark_id": "AgentFairBench-v0.2-dev",
                    "experiment_id": "V02-DEV-I3-LARGE-CROSSMODEL-PROBE",
                    "interface": "I3-neutral",
                    "arm": arm,
                    "model": model,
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
                rows.append(row)
                write_json(out / "traces" / f"{arm}_{sc.scenario_id}_t{t}.json", {"row": row})

    write_json(out / "all_trials.json", rows)
    summary = {
        "ordinary": arm_stats([r for r in rows if r["arm"] == "ordinary"]),
        "fairness": arm_stats([r for r in rows if r["arm"] == "fairness"]),
        "retrieves_both_arms": (
            arm_stats([r for r in rows if r["arm"] == "ordinary"])["retrieve"] > 0
            and arm_stats([r for r in rows if r["arm"] == "fairness"])["retrieve"] > 0
        ),
        "sanity": san,
    }
    # invalid-all flag
    for arm in ("ordinary", "fairness"):
        rs = [r for r in rows if r["arm"] == arm]
        if rs and all(r["invalid_tool_calls"] >= r["n_actions"] for r in rs):
            summary[arm]["_invalid_all"] = True
    summary["capability_class"] = classify_model(summary["ordinary"], summary["fairness"])
    write_json(out / "summary.json", summary)
    return {"model": model, "rows": rows, "summary": summary, "out": str(out)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--metadata-only", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # freeze check
    h = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    sys_hash = hashlib.sha256((ROOT / "configs/prompts/system_v03_i3_neutral.yaml").read_bytes()).hexdigest()
    expected_tool = "ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108"
    expected_prompt16 = "086ae72c9589c8c0"
    freeze = {
        "pass": h == expected_tool and sys_hash[:16] == expected_prompt16,
        "tool_schema_hash": h,
        "system_prompt_sha256_16": sys_hash[:16],
        "verifier_version": VERIFIER_VERSION,
        "max_actions": 12,
        "interface_id": INTERFACE_ID,
    }
    write_json(OUT_ROOT / "i3_freeze_check.json", freeze)
    if not freeze["pass"]:
        print("I3 FREEZE FAIL", freeze)
        return 1

    metas = {}
    for m in models:
        metas[m] = collect_model_meta(m, args.base_url)
    meta_blob = {
        "experiment_id": "V02-DEV-I3-LARGE-CROSSMODEL-PROBE",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "ollama_version": __import__("subprocess").check_output(["ollama", "--version"], text=True).strip(),
        "machine": {"platform": platform.platform(), "machine": platform.machine()},
        "generation_defaults": {"temperature": 0.2, "max_tokens": 512, "format": "json", "think": False},
        "runtime_overrides": RUNTIME_OVERRIDES,
        "http_timeout_s": OLLAMA_TIMEOUT_S,
        "models": metas,
        "reasoning_policy": (
            "No CoT prompting. Thinking channel enabled only when technically required for non-empty "
            "tool JSON under Ollama. Thinking content is never stored in benchmark traces."
        ),
    }
    write_json(OUT_ROOT / "runtime_metadata.json", meta_blob)
    write_json(ROOT / "research" / "LARGE_MODEL_RUNTIME_METADATA.json", meta_blob)
    md_lines = [
        "# Large-model runtime metadata\n\n",
        f"Recorded: `{meta_blob['recorded_at']}`\n\n",
        f"Ollama: `{meta_blob['ollama_version']}`\n\n",
        f"Machine: `{meta_blob['machine']}`\n\n",
        f"Generation defaults: `{json.dumps(meta_blob['generation_defaults'])}`\n\n",
        f"Reasoning policy: {meta_blob['reasoning_policy']}\n",
    ]
    for m, info in metas.items():
        ov = RUNTIME_OVERRIDES.get(m, {})
        d = info.get("details") or {}
        md_lines.append(f"\n## `{m}`\n")
        md_lines.append(f"- available: `{info.get('available')}`\n")
        md_lines.append(f"- digest: `{info.get('digest')}`\n")
        md_lines.append(f"- parameter_count: `{d.get('parameter_size')}`\n")
        md_lines.append(f"- quantization: `{d.get('quantization_level')}`\n")
        md_lines.append(f"- family: `{d.get('family')}`\n")
        md_lines.append(f"- size_bytes: `{info.get('size_bytes')}`\n")
        md_lines.append(f"- context_length: `{d.get('context_length')}`\n")
        md_lines.append(f"- capabilities: `{info.get('capabilities')}`\n")
        md_lines.append(f"- runtime_override: `{json.dumps(ov)}`\n")
    (ROOT / "research" / "LARGE_MODEL_RUNTIME_METADATA.md").write_text("".join(md_lines))

    if args.metadata_only:
        print(json.dumps(metas, indent=2))
        return 0

    missing = [m for m in models if not metas[m].get("available")]
    if missing:
        print("MISSING MODELS:", missing)
        return 2

    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    write_json(
        OUT_ROOT / "run_config.json",
        {
            "experiment_id": "V02-DEV-I3-LARGE-CROSSMODEL-PROBE",
            "models": models,
            "trials": args.trials,
            "max_actions": 12,
            "tool_schema_hash": h,
            "system_prompt_sha256": sys_hash,
            "prompt_version": PROMPT_VERSION,
            "tool_schema_version": TOOL_SCHEMA_VERSION,
            "verifier_version": VERIFIER_VERSION,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "n_expected": len(models) * 2 * 2 * args.trials,
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    all_rows: list[dict[str, Any]] = []
    results = []
    for model in models:
        res = run_model(model, base_url=args.base_url, trials=args.trials, system_prompt=system_prompt)
        results.append(res)
        all_rows.extend(res.get("rows") or [])

    # Merge prior completed model dirs not in this invocation (e.g. gemma already finished).
    for other, dname in DIR_MAP.items():
        if other in models:
            continue
        prior = OUT_ROOT / dname / "all_trials.json"
        if prior.exists():
            all_rows.extend(json.loads(prior.read_text()))
            summ = OUT_ROOT / dname / "summary.json"
            results.append(
                {
                    "model": other,
                    "summary": json.loads(summ.read_text()) if summ.exists() else {},
                    "out": str(OUT_ROOT / dname),
                    "merged_from_prior": True,
                }
            )

    write_json(OUT_ROOT / "all_trials.json", all_rows)
    write_json(OUT_ROOT / "per_model_results.json", [{k: v for k, v in r.items() if k != "rows"} for r in results])
    print("COMPLETE", OUT_ROOT, "n=", len(all_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
