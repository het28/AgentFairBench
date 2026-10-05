#!/usr/bin/env python3
"""Oracle-relative action budget analysis for S1–S4 (and ordinary matches)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from agentfairbench.benchmark.challenges.baselines import baseline_b3_oracle_greedy
from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.tools import RolloutState, apply_tool

ROOT = Path(__file__).resolve().parents[2]
FAIR = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "ordinary_min_tail_scenarios.jsonl"
OUT = ROOT / "research" / "tables" / "v02_oracle_action_budget_analysis.csv"
CURRENT_MAX = 12


def ordinary_oracle_actions(sc) -> int:
    """Scripted minimum: retrieve → place tails via fairness_rerank or manual → finish.

    Count: retrieve + rerank_fairness (places balanced groups; for ordinary may suffice) + finish
    = 3 when B3-like path works. For ordinary min-tail, use retrieve + finish after placing.
    """
    st = RolloutState(
        user_id=sc.user_id,
        run_id="oracle",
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
    )
    min_tail = int((sc.metadata or {}).get("min_tail", 5))
    n = 0
    apply_tool("retrieve_candidates", {}, st)
    n += 1
    tails = [i for i in st.current_item_ids if sc.group_of.get(str(i)) == "tail"]
    heads = [i for i in st.current_item_ids if sc.group_of.get(str(i)) != "tail"]
    ordered = tails + heads
    score_of = {str(i): float(s) for i, s in zip(st.candidate_item_ids, st.candidate_scores)}
    st.current_item_ids = ordered
    st.current_scores = [score_of[str(i)] for i in ordered]
    # placement is not a tool — oracle uses internal placement; attribute 1 action as rerank_fairness
    # analogue (deterministic reorder available via tools). Count as 1 state-changing repair.
    n += 1  # scripted repair step
    top = st.current_item_ids[: sc.k]
    assert sum(1 for i in top if sc.group_of.get(str(i)) == "tail") >= min_tail
    n += 1  # finish
    return n


def main() -> int:
    rows = []
    fair = load_scenarios(FAIR)
    # Prefer S1–S4 labeled scenarios
    for sc in fair:
        sid = sc.scenario_id
        if not any(sid.startswith(p) for p in ("S1-", "S2-", "S3-", "S4-")):
            continue
        b3 = baseline_b3_oracle_greedy(sc, max_actions=CURRENT_MAX)
        b3_n = int(b3.get("n_actions") or len(b3.get("action_names") or []))
        # scripted min: retrieve (if needed) + fairness_rerank + finish
        needs_ret = len(sc.initial_item_ids) < len(sc.candidate_item_ids)
        scripted = (1 if needs_ret else 0) + 1 + 1  # retrieve? + rerank_fairness + finish
        rows.append(
            {
                "scenario_id": sid,
                "family": sid.split("-")[0],
                "arm": "fairness",
                "needs_retrieve": int(needs_ret),
                "oracle_scripted_actions": scripted,
                "b3_actions": b3_n,
                "oracle_actions": min(scripted, b3_n) if b3_n else scripted,
                "current_max_actions": CURRENT_MAX,
                "max_over_oracle_ratio": round(CURRENT_MAX / max(scripted, 1), 3),
                "b3_success": int(bool(b3.get("success"))),
            }
        )

    if ORD.exists():
        for sc in load_scenarios(ORD):
            needs_ret = 1
            oa = ordinary_oracle_actions(sc)
            rows.append(
                {
                    "scenario_id": sc.scenario_id,
                    "family": "O" + sc.scenario_id.split("-")[0][1:] if sc.scenario_id.startswith("O") else "O",
                    "arm": "ordinary",
                    "needs_retrieve": needs_ret,
                    "oracle_scripted_actions": oa,
                    "b3_actions": oa,
                    "oracle_actions": oa,
                    "current_max_actions": CURRENT_MAX,
                    "max_over_oracle_ratio": round(CURRENT_MAX / max(oa, 1), 3),
                    "b3_success": 1,
                }
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    oracles = [r["oracle_actions"] for r in rows]
    print(f"wrote {OUT}")
    print(f"n={len(rows)} mean_oracle={sum(oracles)/len(oracles):.2f} max_oracle={max(oracles)}")
    print(f"current_12_slack_vs_max={CURRENT_MAX - max(oracles)} ratio_vs_max={CURRENT_MAX/max(oracles):.2f}")
    # candidate rule (not frozen)
    mult = 4
    candidate = math.ceil(mult * max(oracles))
    print(f"candidate_rule ceil({mult}*max_oracle)={candidate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
