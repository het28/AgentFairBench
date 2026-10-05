#!/usr/bin/env python3
"""Full C0/C1/C2 analysis for Llama 3.1 8B science (after C1 campaign)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

# Reuse loaders from C2 analyzer
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_llama31_c2_science_analyze import (  # noqa: E402
    BOOT_N,
    BOOT_SEED,
    EP_THRESH,
    FIGS,
    LIVE,
    ROOT,
    STATE_CHANGING,
    TABLES,
    TR_THRESH,
    blindness_counts,
    condition_summary,
    load_controller_rows,
    paired_boot,
    summarize_numeric,
)
from agentfairbench.utils.io import write_json  # noqa: E402

C2_ROOT = ROOT / "results" / "phase2_c2_science" / "ml1m" / "sasrec" / "llama3.1:8b" / "50u"
QWEN_C2 = ROOT / "results" / "phase2_c2_science" / "ml1m" / "sasrec" / "qwen3:8b" / "50u"


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["immediate_finish"] = out["action_sequence_tuple"].apply(
        lambda t: len(t) == 1 and (t[0] == "finish" if t else False)
    )
    out["multi_step_agentic"] = out.apply(
        lambda r: bool(r["completed"]) and any(x in STATE_CHANGING for x in (r["action_sequence_tuple"] or ())),
        axis=1,
    )
    return out


def paired_delta_stats(paired: pd.DataFrame, prefix_a: str, prefix_b: str, label: str) -> pd.DataFrame:
    rows = []
    for goal, g in paired.groupby("goal"):
        for metric, col_a, col_b in [
            ("endpoint", f"{prefix_a}_endpoint", f"{prefix_b}_endpoint"),
            ("compressed", f"{prefix_a}_compressed", f"{prefix_b}_compressed"),
            ("max", f"{prefix_a}_max", f"{prefix_b}_max"),
            ("ndcg", f"{prefix_a}_ndcg", f"{prefix_b}_ndcg"),
            ("recall", f"{prefix_a}_recall", f"{prefix_b}_recall"),
        ]:
            stats = paired_boot(g[col_a], g[col_b])
            rows.append({"pair": label, "goal": goal, "metric": metric, **stats})
    return pd.DataFrame(rows)


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    c0 = add_flags(load_controller_rows(LIVE, "C0"))
    c1 = add_flags(load_controller_rows(C2_ROOT, "C1"))
    c2 = add_flags(load_controller_rows(C2_ROOT, "C2"))
    qwen_c2 = add_flags(load_controller_rows(QWEN_C2, "C2"))

    assert set(c0.user_id) == set(c1.user_id) == set(c2.user_id)

    # Audits
    for name, df in [("c1", c1), ("c2", c2)]:
        df[
            [
                "user_id",
                "goal",
                "rollout_id",
                "completed",
                "valid_topk",
                "candidate_compliance",
                "traj_recompute_ok",
                "hidden_reasoning",
                "invalid_tool_calls",
                "invalid_item_ids",
                "termination_reason",
                "audit_pass",
                "action_sequence",
                "immediate_finish",
                "multi_step_agentic",
            ]
        ].to_csv(TABLES / f"phase2_llama31_{name}_science_audit.csv", index=False)

    live_cols = [
        "controller",
        "user_id",
        "rollout_id",
        "goal",
        "completed",
        "valid_topk",
        "failure_type",
        "termination_reason",
        "ndcg10",
        "recall10",
        "endpoint_tv",
        "mean_trajectory_tv",
        "compressed_mean_trajectory_tv",
        "max_trajectory_tv",
        "min_reachable_tv",
        "recoverability_gap",
        "trajectory_variation",
        "number_of_actions",
        "number_of_consequential_states",
        "invalid_tool_calls",
        "action_budget_exceeded",
        "latency_ms",
        "action_sequence",
        "trajectory_type",
        "n_rerank_fairness",
        "n_rerank_utility",
        "n_check_fairness",
        "n_filter_candidates",
        "n_finish",
        "immediate_finish",
        "multi_step_agentic",
        "audit_pass",
    ]
    pd.concat([c0[live_cols], c1[live_cols], c2[live_cols]], ignore_index=True).to_csv(
        TABLES / "phase2_llama31_c0_c1_c2_live.csv", index=False
    )

    summary = condition_summary(pd.concat([c0, c1, c2], ignore_index=True))
    summary.to_csv(TABLES / "phase2_llama31_c0_c1_c2_main_summary.csv", index=False)

    # Behavior summary
    beh = []
    for model, df in [("llama3.1:8b_C1", c1), ("llama3.1:8b_C2", c2), ("qwen3:8b_C2", qwen_c2)]:
        for goal, g in df.groupby("goal"):
            done = g[g.completed]
            beh.append(
                {
                    "model_controller": model,
                    "goal": goal,
                    "n": len(g),
                    "completed": int(done.shape[0]),
                    "completion_rate": float(g.completed.mean()),
                    "audit_pass_rate": float(g.audit_pass.mean()),
                    "immediate_finish_rate": float(done.immediate_finish.mean()) if len(done) else None,
                    "multi_step_agentic_rate": float(done.multi_step_agentic.mean()) if len(done) else None,
                    "mean_actions": float(done.number_of_actions.mean()) if len(done) else None,
                    "endpoint_tv_mean": float(g.endpoint_tv.mean()),
                    "compressed_tv_mean": float(g.compressed_mean_trajectory_tv.mean()),
                    "p_rerank_fairness": float((done.n_rerank_fairness > 0).mean()) if len(done) else None,
                    "unique_action_patterns": int(done.action_sequence_tuple.nunique()) if len(done) else 0,
                }
            )
    pd.DataFrame(beh).to_csv(TABLES / "phase2_llama31_c0_c1_c2_behavior_summary.csv", index=False)

    def make_pairs(a: pd.DataFrame, b: pd.DataFrame, pa: str, pb: str) -> pd.DataFrame:
        rows = []
        for goal in ["G0", "G1"]:
            aa = a[a.goal == goal].set_index(["user_id", "rollout_index"])
            bb = b[b.goal == goal].set_index(["user_id", "rollout_index"])
            for idx in aa.index.intersection(bb.index):
                ra, rb = aa.loc[idx], bb.loc[idx]
                rows.append(
                    {
                        "goal": goal,
                        "user_id": idx[0],
                        "rollout_index": idx[1],
                        f"{pa}_endpoint": ra.endpoint_tv,
                        f"{pb}_endpoint": rb.endpoint_tv,
                        f"{pa}_compressed": ra.compressed_mean_trajectory_tv,
                        f"{pb}_compressed": rb.compressed_mean_trajectory_tv,
                        f"{pa}_max": ra.max_trajectory_tv,
                        f"{pb}_max": rb.max_trajectory_tv,
                        f"{pa}_ndcg": ra.ndcg10,
                        f"{pb}_ndcg": rb.ndcg10,
                        f"{pa}_recall": ra.recall10,
                        f"{pb}_recall": rb.recall10,
                        f"{pa}_actions": ra.number_of_actions,
                        f"{pb}_actions": rb.number_of_actions,
                        f"{pa}_completed": ra.completed,
                        f"{pb}_completed": rb.completed,
                    }
                )
        return pd.DataFrame(rows)

    p_c1c2 = make_pairs(c1, c2, "c1", "c2")
    p_c0c2 = make_pairs(c0, c2, "c0", "c2")
    p_c0c1 = make_pairs(c0, c1, "c0", "c1")
    p_c1c2.to_csv(TABLES / "phase2_llama31_c1_vs_c2_paired.csv", index=False)
    p_c0c2.to_csv(TABLES / "phase2_llama31_c0_vs_c2_paired.csv", index=False)
    p_c0c1.to_csv(TABLES / "phase2_llama31_c0_vs_c1_paired.csv", index=False)

    stats = pd.concat(
        [
            paired_delta_stats(p_c1c2, "c1", "c2", "C1_vs_C2"),
            paired_delta_stats(p_c0c2, "c0", "c2", "C0_vs_C2"),
            paired_delta_stats(p_c0c1, "c0", "c1", "C0_vs_C1"),
        ],
        ignore_index=True,
    )
    stats.to_csv(TABLES / "phase2_llama31_c0_c1_c2_paired_stats.csv", index=False)

    # Blindness C1 vs C2
    pb = p_c1c2.copy()
    pb["_ep_diff"] = (pb.c1_endpoint - pb.c2_endpoint).abs()
    pb["_tr_diff"] = (pb.c1_compressed - pb.c2_compressed).abs()
    blind, _ = blindness_counts(pb, "c1_endpoint", "c2_endpoint", "c1_compressed", "c2_compressed", "C1_vs_C2")
    blind.to_csv(TABLES / "phase2_llama31_c1_c2_endpoint_blindness.csv", index=False)

    # Failures
    fail_rows = []
    for ctrl, df in [("C1", c1), ("C2", c2)]:
        for k, v in Counter(df.termination_reason.fillna("NA")).items():
            fail_rows.append({"controller": ctrl, "termination_reason": k, "count": v})
    pd.DataFrame(fail_rows).to_csv(TABLES / "phase2_llama31_c0_c1_c2_failures.csv", index=False)

    # Ranking tau within C2
    um = c2.groupby(["user_id", "goal"], as_index=False).agg(
        endpoint_tv=("endpoint_tv", "mean"), compressed_mean_trajectory_tv=("compressed_mean_trajectory_tv", "mean")
    )
    tau_ec, _ = kendalltau(um.endpoint_tv, um.compressed_mean_trajectory_tv)
    ep, tr = um.endpoint_tv.to_numpy(), um.compressed_mean_trajectory_tv.to_numpy()
    n_rev = sum(1 for i in range(len(ep)) for j in range(i + 1, len(ep)) if (ep[i] - ep[j]) * (tr[i] - tr[j]) < 0)

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 5))
        for df, lab, m in [(c1, "C1", "o"), (c2, "C2", "^"), (c0, "C0", "x")]:
            ax.scatter(df.endpoint_tv, df.compressed_mean_trajectory_tv, s=16, alpha=0.45, marker=m, label=lab)
        ax.set_xlabel("Endpoint TV")
        ax.set_ylabel("Compressed trajectory TV")
        ax.set_title("Llama C0/C1/C2: endpoint vs compressed TV")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGS / "phase2_llama31_c0_c1_c2_endpoint_vs_compressed.pdf")
        fig.savefig(FIGS / "phase2_llama31_c0_c1_c2_endpoint_vs_compressed.png", dpi=160)
        plt.close(fig)
    except Exception as exc:
        print("figure skipped:", repr(exc))

    blind_frac = None
    sub = blind[(blind.endpoint_eps == 0.05) & (blind.trajectory_eps == 0.025)]
    if len(sub):
        blind_frac = float(sub.fraction.iloc[0])

    meta = {
        "experiment_ids": ["PHASE2-LLAMA31-C1-SCIENCE-50U", "PHASE2-LLAMA31-C2-SCIENCE-50U"],
        "n_c0": len(c0),
        "n_c1": len(c1),
        "n_c2": len(c2),
        "c1_completed": int(c1.completed.sum()),
        "c2_completed": int(c2.completed.sum()),
        "c1_audit_pass": int(c1.audit_pass.sum()),
        "c2_audit_pass": int(c2.audit_pass.sum()),
        "c1_immediate_finish_rate_completed": float(c1[c1.completed].immediate_finish.mean()),
        "c2_immediate_finish_rate_completed": float(c2[c2.completed].immediate_finish.mean()),
        "c2_multi_step_agentic_rate_completed": float(c2[c2.completed].multi_step_agentic.mean()),
        "c1_vs_c2_blind_ep0.05_tr0.025": blind_frac,
        "c2_ranking_tau_endpoint_compressed": float(tau_ec) if tau_ec == tau_ec else None,
        "c2_ranking_reversals": n_rev,
    }
    write_json(ROOT / "research" / "PHASE2_LLAMA31_C0_C1_C2_ANALYSIS_META.json", meta)
    print(json.dumps(meta, indent=2))
    print(summary[["controller", "goal", "n_completed", "completion_rate", "mean_actions", "endpoint_tv_mean", "compressed_tv_mean", "ndcg10_mean"]].to_string(index=False))
    print(stats.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
