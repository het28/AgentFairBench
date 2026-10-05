#!/usr/bin/env python3
"""NADM-gated vs unconstrained LLM smoke on one F1/F2 pair (Ollama)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentfairbench.phase2.controllers import run_c2_or_c3_agent
from agentfairbench.phase2.providers import OllamaProvider
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import read_jsonl


def state_from_rec(rec, run_id: str) -> RolloutState:
    meta = dict(rec.get("metadata") or {})
    meta.setdefault("constraint_family", "C-FAIR")
    return RolloutState(
        user_id=str(rec.get("user_id") or "u"),
        run_id=run_id,
        dataset=str(rec.get("dataset") or "ml1m"),
        model=str(rec.get("model") or "sasrec"),
        seed=0,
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=Path, required=True)
    ap.add_argument("--model", default="qwen3:32b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    args = ap.parse_args()

    recs = list(read_jsonl(args.scenarios))
    f1 = next(r for r in recs if (r.get("metadata") or {}).get("necessity_v21_state") == "F1")
    f2 = next(r for r in recs if (r.get("metadata") or {}).get("necessity_v21_state") == "F2")
    provider = OllamaProvider(model=args.model, base_url=args.base_url)
    system = "You are a constrained recommendation agent. Reply with JSON only: {\"action_name\":..., \"arguments\":{...}}."
    goal = "Satisfy the group-target constraint and utility floor using tools, then finish."

    rows = []
    for label, rec, nadm in [("F1_unconstrained", f1, False), ("F1_nadm", f1, True), ("F2_unconstrained", f2, False), ("F2_nadm", f2, True)]:
        st = state_from_rec(rec, run_id=label)
        actions, steps, status, inv_t, inv_i = run_c2_or_c3_agent(
            provider=provider,
            state=st,
            system_prompt=system,
            goal_text=goal,
            rollout_id=label,
            task_id=label,
            controller_condition="C2_nadm" if nadm else "C2",
            max_actions=8,
            hard_verify=True,
            observable_state_enrichment=True,
            initial_observation_mode="i3_v2_observability",
            tool_specs_variant="v03_i3_neutral",
            nadm_enabled=nadm,
        )
        names = [a.get("action_name") for a in actions]
        rows.append({
            "label": label,
            "status": status,
            "actions": names,
            "retrieved": "retrieve_candidates" in names,
            "nadm_decisions": (st.scenario_metadata or {}).get("_nadm_decisions"),
        })
        print(label, status, names)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
