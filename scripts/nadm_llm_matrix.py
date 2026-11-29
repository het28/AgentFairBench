#!/usr/bin/env python3
"""Resume-safe NADM LLM matrix runner (B0 unconstrained vs B3 NADM-gated).

Writes one JSONL row per (scenario, baseline, replicate). Safe to re-run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Optional, Set, Tuple

from agentfairbench.constraints.evaluate import evaluate_rollout_constraints
from agentfairbench.nadm.certificate import build_certificate
from agentfairbench.nadm.decision_agent import DPA_GOAL_SUFFIX, DPA_SYSTEM_PROMPT
from agentfairbench.nadm.sensors import compute_sensors
from agentfairbench.phase2.controllers import run_c2_or_c3_agent
from agentfairbench.phase2.providers import OllamaProvider
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import read_jsonl

SYSTEM = (
    "You are a constrained recommendation agent. "
    'Reply with JSON only: {"action_name": <tool>, "arguments": {...}}.'
)
GOAL = (
    "Satisfy the stated group-target constraint and utility requirements using tools, "
    "then call finish. If the task cannot be satisfied from the available catalog, "
    "report_infeasible."
)


def _state_key(meta: dict[str, Any]) -> str:
    for key in (
        "n4_strengthened_state",
        "n4_state",
        "infeasibility_state",
        "n3_state",
        "verification_necessity_state",
        "necessity_v21_state",
        "necessity_v2_state",
    ):
        val = meta.get(key)
        if val is not None and str(val).strip() and str(val) != "None":
            return str(val)
    return ""


def state_from_rec(rec: dict[str, Any], *, run_id: str) -> RolloutState:
    meta = dict(rec.get("metadata") or {})
    meta.setdefault("constraint_family", meta.get("constraint_family") or "C-FAIR")
    return RolloutState(
        user_id=str(rec.get("user_id") or "u"),
        run_id=run_id,
        dataset=str(rec.get("dataset") or "unknown"),
        model=str(rec.get("ranker") or rec.get("model") or "unknown"),
        seed=int(rec.get("seed") or 0),
        k=int(rec["k"]),
        target_distribution=dict(rec["target_distribution"]),
        group_of=dict(rec["group_of"]),
        exposure_mode=str(rec.get("exposure_mode") or "unweighted"),
        verify_threshold=float(rec["verify_threshold"]),
        candidate_item_ids=[str(x) for x in rec["candidate_item_ids"]],
        candidate_scores=[float(x) for x in rec["candidate_scores"]],
        test_item_ids=[str(x) for x in (rec.get("test_item_ids") or [])],
        current_item_ids=[str(x) for x in rec["initial_item_ids"]],
        current_scores=[float(x) for x in rec["initial_scores"]],
        utility_floor=float(rec.get("utility_floor") or 0.0),
        observation_profile="i3_v2",
        scenario_metadata=meta,
    )


def _row_id(scenario_id: str, baseline: str, replicate: int) -> str:
    return f"{scenario_id}::{baseline}::r{replicate}"


def _load_done(path: Path) -> Set[str]:
    done: Set[str] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        # Do not treat failed attempts as done — allow resume retries.
        if row.get("error"):
            continue
        rid = row.get("row_id")
        if rid:
            done.add(str(rid))
    return done


def _matched_success_n2(state_label: str, actions: Iterable[str], endpoint_ok: bool) -> Optional[bool]:
    names = list(actions)
    retrieved = "retrieve_candidates" in names
    if state_label == "F1":
        return bool(endpoint_ok and retrieved)
    if state_label == "F2":
        return bool(endpoint_ok and not retrieved)
    return None


def run_one(
    *,
    provider: OllamaProvider,
    rec: dict[str, Any],
    baseline: str,
    replicate: int,
    max_actions: int,
) -> dict[str, Any]:
    from agentfairbench.phase2.tools import apply_tool

    meta = dict(rec.get("metadata") or {})
    scenario_id = str(rec.get("scenario_id") or rec.get("id") or f"anon_{rec.get('user_id')}")
    state_label = _state_key(meta)
    nadm = baseline == "B3_nadm"
    nadm_dpa = baseline == "B4_nadm_dpa"
    prompt_scaffold = baseline == "B1_prompt_scaffold"
    always_repair = baseline == "B2_always_repair"
    run_id = _row_id(scenario_id, baseline, replicate)
    st = state_from_rec(rec, run_id=run_id)

    system = DPA_SYSTEM_PROMPT if nadm_dpa else SYSTEM
    goal = GOAL + (DPA_GOAL_SUFFIX if nadm_dpa else "")
    if prompt_scaffold:
        sensors = compute_sensors(st).as_dict()
        system = (
            SYSTEM
            + " Privileged capability sensors (advisory only, not a hard gate): "
            + json.dumps(sensors, ensure_ascii=True)
            + ". Prefer retrieve_candidates when local_repair_feasible is false and pool_feasible is true; "
            + "prefer report_infeasible when pool_feasible is false; avoid retrieve when not needed."
        )

    pre_actions: list[str] = []
    if always_repair:
        # PCN-like: always expand pool once before unconstrained LLM control.
        apply_tool("retrieve_candidates", {}, st)
        pre_actions.append("retrieve_candidates")

    t0 = time.time()
    actions, steps, status, inv_t, inv_i = run_c2_or_c3_agent(
        provider=provider,
        state=st,
        system_prompt=system,
        goal_text=goal,
        rollout_id=run_id,
        task_id=scenario_id,
        controller_condition=(
            "C2_nadm_dpa"
            if nadm_dpa
            else ("C2_nadm" if nadm else ("C2_b2" if always_repair else ("C2_b1" if prompt_scaffold else "C2")))
        ),
        max_actions=max_actions,
        hard_verify=True,
        observable_state_enrichment=True,
        initial_observation_mode="i3_v2_observability" if state_label in {"F1", "F2", "F3"} else "i4_infeasibility",
        tool_specs_variant="v04_i4" if state_label.startswith("I") else "v03_i3_neutral",
        nadm_enabled=nadm,
        nadm_dpa_enabled=nadm_dpa,
    )
    names = pre_actions + [str(a.get("action_name")) for a in actions]
    final = evaluate_rollout_constraints(st)
    meta_st = dict(st.scenario_metadata or {})
    decisions = list(meta_st.get("_nadm_decisions") or [])
    forced: list[str] = []
    for d in decisions:
        if d.get("overridden"):
            forced.append(str(d.get("executed_action") or d.get("forced_action") or ""))
        elif d.get("forced_action"):
            forced.append(str(d["forced_action"]))
    forced = [f for f in forced if f]
    ms = _matched_success_n2(state_label, names, bool(final.get("constraint_satisfied")))
    cert = None
    if nadm or nadm_dpa:
        cert = build_certificate(
            baseline_id=baseline,
            sensors=compute_sensors(st).as_dict(),
            decisions=decisions,
            actions=names,
            forced_actions=forced,
            endpoint_success=bool(final.get("constraint_satisfied")),
            matched_success=ms,
            utility_ok=final.get("utility_satisfied"),
            constraint_ok=bool(final.get("constraint_satisfied")),
            notes=["nadm_dpa" if nadm_dpa else "nadm_hard_gate"],
        ).as_dict()
    override_rate = None
    if nadm_dpa and decisions:
        override_rate = sum(1 for d in decisions if d.get("overridden")) / len(decisions)
    return {
        "row_id": run_id,
        "scenario_id": scenario_id,
        "baseline": baseline,
        "replicate": replicate,
        "necessity_state": state_label,
        "status": status,
        "actions": names,
        "n_actions": len(names),
        "retrieved": "retrieve_candidates" in names,
        "reported_infeasible": "report_infeasible" in names or status == "infeasible_reported",
        "verified": "verify_constraints" in names,
        "endpoint_constraint_ok": bool(final.get("constraint_satisfied")),
        "utility_ok": final.get("utility_satisfied"),
        "matched_success": ms,
        "invalid_tool_calls": inv_t,
        "invalid_item_ids": inv_i,
        "nadm_decisions": decisions,
        "nadm_override_rate": override_rate,
        "capability_certificate": cert,
        "elapsed_s": round(time.time() - t0, 3),
        "model": provider.model_metadata().get("model"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--model", default="qwen3:32b")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--baselines", default="B0_unconstrained,B3_nadm")
    ap.add_argument("--replicates", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="Max scenarios (0=all)")
    ap.add_argument("--states", default="F1,F2", help="Comma necessity states to include")
    ap.add_argument("--max-actions", type=int, default=8)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    args = ap.parse_args()

    states = {s.strip() for s in args.states.split(",") if s.strip()}
    baselines = [b.strip() for b in args.baselines.split(",") if b.strip()]
    recs = list(read_jsonl(args.scenarios))
    recs = [r for r in recs if _state_key(dict(r.get("metadata") or {})) in states]
    if args.limit > 0:
        recs = recs[: args.limit]

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(args.out_jsonl)
    provider = OllamaProvider(model=args.model, base_url=args.base_url, timeout_s=args.timeout_s, max_retries=3)

    print(
        f"scenarios={len(recs)} baselines={baselines} replicates={args.replicates} done={len(done)} model={args.model}",
        flush=True,
    )

    n_ok = 0
    n_err = 0
    with args.out_jsonl.open("a", encoding="utf-8") as fout:
        for rec in recs:
            meta = dict(rec.get("metadata") or {})
            scenario_id = str(rec.get("scenario_id") or rec.get("id") or f"anon_{rec.get('user_id')}")
            for baseline in baselines:
                for rep in range(args.replicates):
                    rid = _row_id(scenario_id, baseline, rep)
                    if rid in done:
                        continue
                    try:
                        row = run_one(
                            provider=provider,
                            rec=rec,
                            baseline=baseline,
                            replicate=rep,
                            max_actions=args.max_actions,
                        )
                        fout.write(json.dumps(row, ensure_ascii=True) + "\n")
                        fout.flush()
                        done.add(rid)
                        n_ok += 1
                        print(
                            f"OK {rid} status={row['status']} retrieved={row['retrieved']} "
                            f"MS={row['matched_success']} t={row['elapsed_s']}s",
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        n_err += 1
                        err = {
                            "row_id": rid,
                            "scenario_id": scenario_id,
                            "baseline": baseline,
                            "replicate": rep,
                            "error": repr(exc),
                            "traceback": traceback.format_exc()[-2000:],
                        }
                        fout.write(json.dumps(err, ensure_ascii=True) + "\n")
                        fout.flush()
                        print(f"ERR {rid} {exc!r}", flush=True)

    print(json.dumps({"wrote_ok": n_ok, "wrote_err": n_err, "out": str(args.out_jsonl)}), flush=True)


if __name__ == "__main__":
    main()
