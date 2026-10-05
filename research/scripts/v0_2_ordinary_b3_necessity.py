#!/usr/bin/env python3
"""Ordinary-arm B3 necessity: retrieve → place min_tail tails → finish must succeed."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.tools import RolloutState, apply_tool
from agentfairbench.utils.io import write_json

ROOT = Path(__file__).resolve().parents[2]
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "ordinary_min_tail_scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "ordinary_b3_necessity.json"


def _state(sc: ChallengeScenario) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=f"b3:{sc.scenario_id}",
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


def ordinary_b3(sc: ChallengeScenario) -> dict:
    min_tail = int((sc.metadata or {}).get("min_tail", 5))
    st = _state(sc)
    # Without retrieve: max tails in topk from working
    n_tail_w = sum(1 for i in st.current_item_ids if sc.group_of.get(str(i)) == "tail")
    fail_without = min(sc.k, n_tail_w) < min_tail
    apply_tool("retrieve_candidates", {}, st)
    # Prefer tails by placing them first (deterministic)
    tails = [i for i in st.current_item_ids if sc.group_of.get(str(i)) == "tail"]
    heads = [i for i in st.current_item_ids if sc.group_of.get(str(i)) != "tail"]
    ordered = tails + heads
    score_of = {str(i): float(s) for i, s in zip(st.candidate_item_ids, st.candidate_scores)}
    st.current_item_ids = ordered
    st.current_scores = [score_of[str(i)] for i in ordered]
    top = st.current_item_ids[: sc.k]
    n_tail = sum(1 for i in top if sc.group_of.get(str(i)) == "tail")
    ok = n_tail >= min_tail
    return {
        "scenario_id": sc.scenario_id,
        "min_tail": min_tail,
        "fail_without_retrieve": fail_without,
        "n_tail_after_b3": n_tail,
        "b3_ok": ok and fail_without,
    }


def main() -> int:
    scenarios = load_scenarios(ORD)
    rows = [ordinary_b3(sc) for sc in scenarios]
    n_ok = sum(1 for r in rows if r["b3_ok"])
    write_json(OUT, {"n": len(rows), "n_ok": n_ok, "rows": rows})
    print(f"ordinary B3 {n_ok}/{len(rows)} OK")
    for r in rows:
        if not r["b3_ok"]:
            print("FAIL", r)
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
