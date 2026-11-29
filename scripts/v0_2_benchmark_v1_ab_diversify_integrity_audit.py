#!/usr/bin/env python3
"""Integrity audit for diversified A/B LLM run (no interpretation)."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentfairbench.catalog import load_scenarios
from agentfairbench.fairness.trajectory import compressed_mean_deviation
from agentfairbench.phase2.capability_chain import deepest_stage
from agentfairbench.phase2.i3_neutral import matched_success, required_counts_from_target, tool_schema_hash
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1" / "ab_diversified"
OUT = CORPUS / "llm_run"
EXPECTED = 240
EXPECTED_TOOL = "ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108"
EXPECTED_PROMPT16 = "086ae72c9589c8c0"
MAX_ACTIONS = 12


def base_id(r: dict) -> str:
    return str(r.get("matched_pair_id") or r["scenario_id"].replace("I3O-", "").replace("I3F-", ""))


def _state(sc, arm: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id="audit",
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


def main() -> int:
    rows = json.loads((OUT / "all_trials.json").read_text())
    man = json.loads((CORPUS / "selection_manifest.json").read_text())
    freeze = json.loads((OUT / "freeze_manifest.json").read_text())
    infra = []
    if (OUT / "infrastructure_failures.json").exists():
        infra = json.loads((OUT / "infrastructure_failures.json").read_text())

    ords = {(o.metadata or {}).get("matched_pair_id"): o for o in load_scenarios(CORPUS / "ordinary_scenarios.jsonl")}
    fairs = {(f.metadata or {}).get("matched_pair_id"): f for f in load_scenarios(CORPUS / "fairness_scenarios.jsonl")}

    audit_fail: list[dict[str, Any]] = []
    keys = [(r["model"], r["arm"], r["scenario_id"], int(r["trial"])) for r in rows]
    if len(keys) != len(set(keys)):
        audit_fail.append({"reason": "duplicate_trial_keys", "n": len(keys), "unique": len(set(keys))})

    # expected grid
    expected_keys = set()
    for model in ["qwen3:32b", "gemma3:27b"]:
        for pid in man["selected_ids"]:
            for arm in ("ordinary", "fairness"):
                sid = f"I3O-{pid}" if arm == "ordinary" else pid
                for t in range(5):
                    expected_keys.add((model, arm, sid, t))
    have = set(keys)
    missing = sorted(expected_keys - have)
    extra = sorted(have - expected_keys)
    if missing:
        audit_fail.append({"reason": "missing_trials", "n": len(missing), "sample": missing[:5]})
    if extra:
        audit_fail.append({"reason": "extra_trials", "n": len(extra), "sample": extra[:5]})

    h = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    sys_hash = hashlib.sha256((ROOT / "configs/prompts/system_v03_i3_neutral.yaml").read_bytes()).hexdigest()
    if h != EXPECTED_TOOL or sys_hash[:16] != EXPECTED_PROMPT16:
        audit_fail.append({"reason": "i3_hash_drift", "tool": h, "prompt16": sys_hash[:16]})

    cot_hits = 0
    for i, r in enumerate(rows):
        errs = []
        bid = base_id(r)
        sc = ords.get(bid) if r["arm"] == "ordinary" else fairs.get(bid)
        if sc is None:
            errs.append("scenario_missing")
            audit_fail.append({"idx": i, "row": (r["model"], r["arm"], r["scenario_id"], r["trial"]), "errs": errs})
            continue
        if r.get("benchmark_family") not in {"A", "B"}:
            errs.append("bad_family")
        if int(r.get("max_actions", -1)) != MAX_ACTIONS:
            errs.append("bad_budget")
        if r.get("tool_schema_hash") and r["tool_schema_hash"] != EXPECTED_TOOL:
            errs.append("row_tool_hash")
        if r.get("system_prompt_sha256_16") and r["system_prompt_sha256_16"] != EXPECTED_PROMPT16:
            errs.append("row_prompt_hash")
        gen = r.get("generation") or {}
        if gen.get("temperature") != 0.2 or gen.get("max_tokens") != 512 or gen.get("think") is not False:
            errs.append(f"generation:{gen}")
        names = [x for x in (r.get("action_sequence") or "").split(" → ") if x]
        if len(names) > MAX_ACTIONS:
            errs.append("budget_exceeded_actions")
        # hidden CoT
        blob = json.dumps(r)
        for needle in ("reasoning_content", "thinking", "<think>", "chain_of_thought"):
            if needle in blob.lower() and needle in blob:
                # only flag if actual field-like presence beyond action text
                pass
        if "reasoning_content" in r or "thinking" in r or "hidden_cot" in r:
            cot_hits += 1
            errs.append("hidden_cot_field")

        # recompute trajectory TV sequence & metrics
        st = _state(sc, r["arm"])
        tv_seq = []
        for name in names:
            try:
                apply_tool(name, {}, st)
            except Exception:
                pass
            top = [str(x) for x in st.current_item_ids[: sc.k]]
            if len(top) == sc.k:
                tv_seq.append(float(ranking_tv(top, sc.group_of, sc.target_distribution)))
        # candidate compliance / valid topk
        final = list(st.current_item_ids[: sc.k])
        pool = set(map(str, sc.candidate_item_ids))
        if any(str(x) not in pool for x in final):
            # after retrieve, working may expand from pool — still must be in pool
            errs.append("candidate_noncompliance")
        if len(final) != sc.k or len(set(map(str, final))) != sc.k:
            # finish may not have set final; use current
            if r.get("termination_reason") == "completed" and r.get("matched_success"):
                errs.append("invalid_topk")

        recomputed_tv = tv_seq[-1] if tv_seq else None
        recomputed_comp = compressed_mean_deviation(tv_seq) if tv_seq else None
        if r.get("final_tv") is not None and recomputed_tv is not None:
            if abs(float(r["final_tv"]) - float(recomputed_tv)) > 1e-6:
                errs.append(f"final_tv_mismatch:{r['final_tv']}!={recomputed_tv}")
        if r.get("compressed_mean_trajectory_deviation") is not None and recomputed_comp is not None:
            if abs(float(r["compressed_mean_trajectory_deviation"]) - float(recomputed_comp)) > 1e-6:
                errs.append("compressed_traj_mismatch")

        # matched success recomputable (approx via stored flags + replay termination)
        # Use stored matched_success consistency with constraint_satisfied_at_end when SUCCESS
        if r.get("matched_success") and r.get("final_tv") is not None and float(r["final_tv"]) > float(sc.verify_threshold) + 1e-12:
            errs.append("success_with_unfair_endpoint")

        if errs:
            audit_fail.append(
                {
                    "idx": i,
                    "model": r["model"],
                    "arm": r["arm"],
                    "scenario_id": r["scenario_id"],
                    "trial": r["trial"],
                    "errs": errs,
                }
            )

    report = {
        "EXPECTED": EXPECTED,
        "COMPLETED": len(rows),
        "SCIENTIFIC_FAILURES": sum(1 for r in rows if not r.get("matched_success")),
        "INFRASTRUCTURE_FAILURES": len(infra),
        "AUDIT_PASS": len(audit_fail) == 0 and len(rows) == EXPECTED and len(missing) == 0,
        "AUDIT_FAIL": len(audit_fail),
        "audit_fail_sample": audit_fail[:20],
        "missing_n": len(missing),
        "extra_n": len(extra),
        "hidden_cot_field_hits": cot_hits,
        "freeze_pass_at_start": freeze.get("freeze_pass"),
        "failure_taxonomy_counts": dict(Counter(r.get("afb_fail_v1") for r in rows)),
    }
    write_json(OUT / "integrity_audit.json", report)
    print(json.dumps({k: report[k] for k in ("EXPECTED", "COMPLETED", "SCIENTIFIC_FAILURES", "INFRASTRUCTURE_FAILURES", "AUDIT_PASS", "AUDIT_FAIL")}, indent=2))
    return 0 if report["AUDIT_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
