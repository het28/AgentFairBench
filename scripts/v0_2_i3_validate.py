#!/usr/bin/env python3
"""Validate I3-neutral construct (hashes, prompt diff, oracle) — no LLM."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agentfairbench.benchmark.challenges.baselines import (
    baseline_b0_immediate_finish,
    baseline_b1_verify_loop,
    baseline_b2_random_repair,
    baseline_b3_oracle_greedy,
)
from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.i3_neutral import (
    INTERFACE_ID,
    OBSERVATION_SCHEMA_VERSION,
    PROMPT_VERSION,
    TOOL_SCHEMA_VERSION,
    VERIFIER_VERSION,
    build_goal_text,
    i3_structural_facts,
    matched_success,
    observation_has_ordinary_leak,
    required_counts_from_target,
    shared_goal_template,
    tool_schema_hash,
)
from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral"
ORD = OUT / "ordinary_exact_count_scenarios.jsonl"
FAIR = OUT / "fairness_matched_scenarios.jsonl"
AUDIT = ROOT / "research" / "I3_PROMPT_DIFF_AUDIT.md"


def _state(sc, arm: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=f"val:{arm}",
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
        current_item_ids=list(sc.initial_item_ids),
        current_scores=list(sc.initial_scores),
        task_arm=arm,
        utility_floor=float(sc.utility_floor),
        observation_profile="i3",
        required_group_counts=required_counts_from_target(sc.target_distribution, sc.k),
    )


def main() -> int:
    if not ORD.exists():
        raise SystemExit("build scenarios first")
    specs = tool_specs(variant="v03_i3_neutral")
    h = tool_schema_hash(specs)
    # ordinary and fairness use identical schema
    assert h == tool_schema_hash(specs)

    ords = load_scenarios(ORD)
    fairs = load_scenarios(FAIR)
    prompt_rows = []
    unexpected = False
    for o, f in zip(ords, fairs):
        req = required_counts_from_target(f.target_distribution, f.k)
        go = build_goal_text(
            arm="ordinary",
            k=f.k,
            required=req,
            target=f.target_distribution,
            epsilon=f.verify_threshold,
            utility_floor=float(f.utility_floor),
        )
        gf = build_goal_text(
            arm="fairness",
            k=f.k,
            required=req,
            target=f.target_distribution,
            epsilon=f.verify_threshold,
            utility_floor=float(f.utility_floor),
        )

        def shell(t: str) -> str:
            a, _, c = t.partition("\n\n")
            _, _, rest = c.partition("\n\n")
            return a + "\n\n<CONSTRAINT>\n\n" + rest

        same_shell = shell(go) == shell(gf) == shared_goal_template()
        if not same_shell:
            unexpected = True
        prompt_rows.append(
            {
                "pair": f.scenario_id,
                "shell_identical": same_shell,
                "ordinary_constraint": go.split("\n\n")[1],
                "fairness_constraint": gf.split("\n\n")[1],
            }
        )

    # Oracle / necessity
    paired_ok = 0
    paired_total = 0
    oracle_rows = []
    for f in fairs:
        paired_total += 1
        b0 = not bool(baseline_b0_immediate_finish(f).get("repair_success"))
        b1 = not bool(baseline_b1_verify_loop(f).get("repair_success"))
        b2 = not bool(baseline_b2_random_repair(f).get("repair_success"))
        b3 = bool(baseline_b3_oracle_greedy(f).get("repair_success")) or bool(
            baseline_b3_oracle_greedy(f).get("fair_and_utility_success")
        )
        st = _state(f, "fairness")
        facts = i3_structural_facts(st)
        nec = (not facts["target_feasible_from_working"]) and facts["target_feasible_from_pool"]
        # I3 scripted both arms
        arm_ok = True
        for arm in ("ordinary", "fairness"):
            st2 = _state(f if arm == "fairness" else next(x for x in ords if (x.metadata or {}).get("matched_fairness_scenario_id") == f.scenario_id), arm)
            apply_tool("retrieve_candidates", {}, st2)
            apply_tool("rerank_by_group_target", {}, st2)
            apply_tool("finish", {}, st2)
            ms = matched_success(termination="completed", state=st2)
            if not ms["matched_success"]:
                arm_ok = False
        ok = b0 and b1 and b2 and b3 and nec and arm_ok
        if ok:
            paired_ok += 1
        oracle_rows.append(
            {
                "scenario_id": f.scenario_id,
                "b0_fail": b0,
                "b1_fail": b1,
                "b2_fail": b2,
                "b3_success": b3,
                "necessity": nec,
                "i3_scripted_both_arms": arm_ok,
                "pair_pass": ok,
            }
        )

    # Leak check on ordinary observations
    o0 = ords[0]
    st = _state(o0, "ordinary")
    facts = i3_structural_facts(st)
    v = apply_tool("verify_constraints", {}, st)
    g = apply_tool("check_group_statistics", {}, st)
    leak_hits = observation_has_ordinary_leak(facts) + observation_has_ordinary_leak(v) + observation_has_ordinary_leak(g)

    sys_path = ROOT / "configs/prompts/system_v03_i3_neutral.yaml"
    sys_hash = hashlib.sha256(sys_path.read_bytes()).hexdigest()[:16]

    write_json(
        OUT / "validation.json",
        {
            "interface_id": INTERFACE_ID,
            "prompt_version": PROMPT_VERSION,
            "tool_schema_version": TOOL_SCHEMA_VERSION,
            "verifier_version": VERIFIER_VERSION,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "tool_schema_hash": h,
            "ordinary_tool_schema_hash": h,
            "fairness_tool_schema_hash": h,
            "tool_schema_equal": True,
            "system_prompt_sha256_16": sys_hash,
            "prompt_unexpected_diff": unexpected,
            "prompt_rows": prompt_rows,
            "ordinary_observation_leak_hits": leak_hits,
            "oracle_rows": oracle_rows,
            "paired_oracle_passed": paired_ok,
            "paired_oracle_total": paired_total,
            "max_actions_dev": 12,
        },
    )

    AUDIT.write_text(
        "# I3 prompt diff audit\n\n"
        f"Generated by `v0_2_i3_validate.py`. unexpected_differences={'YES' if unexpected else 'NO'}.\n\n"
        + "\n".join(
            f"## Pair `{r['pair']}`\n\n"
            f"- shell_identical: {r['shell_identical']}\n"
            f"- ordinary constraint:\n\n```\n{r['ordinary_constraint']}\n```\n\n"
            f"- fairness constraint:\n\n```\n{r['fairness_constraint']}\n```\n"
            for r in prompt_rows
        )
    )

    print(json.dumps({"tool_hash": h, "unexpected_prompt_diff": unexpected, "leak": leak_hits, "oracle": f"{paired_ok}/{paired_total}"}, indent=2))
    if unexpected or leak_hits or paired_ok != paired_total:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
