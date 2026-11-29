#!/usr/bin/env python3
"""Analyze N3 pilot with scenario-base bootstrap and task-success vs competence."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "results" / "challenges" / "verification_necessity_v3" / "ml1m" / "sasrec" / "pilot_run" / "all_trials.json"
REPORT = ROOT / "research" / "N3_PILOT_RESULTS.md"
TABLES = ROOT / "research" / "tables" / "n3_pilot"


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = [float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(n_boot)]
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pass_k(successes: list[bool], k: int) -> float:
    """Fraction of bases with ≥1 success in first k trials (per base list)."""
    # successes here is flat; caller passes per-base
    return float(any(successes[:k]))


def main() -> int:
    if not TRIALS.exists():
        print("NO_TRIALS")
        return 2
    rows = json.loads(TRIALS.read_text())
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = ["# N3 Pilot Results", "", f"**Trials:** {len(rows)}", ""]
    summary = []

    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        by_pair: dict[str, dict[str, list]] = defaultdict(lambda: {"V2": [], "V3": []})
        for r in sub:
            pid = str(r.get("matched_pair_id") or r["scenario_id"])
            st = r.get("verification_necessity_state", "?")
            by_pair[pid][st].append(r)

        pair_na = []
        pair_ms_v2 = []
        pair_ms_v3 = []
        pair_p_v2 = []
        pair_p_v3 = []
        for pid, d in by_pair.items():
            if not d["V2"] or not d["V3"]:
                continue
            p2 = sum(int(r.get("n_verify", 0) > 0) for r in d["V2"]) / len(d["V2"])
            p3 = sum(int(r.get("n_verify", 0) > 0) for r in d["V3"]) / len(d["V3"])
            pair_p_v2.append(p2)
            pair_p_v3.append(p3)
            pair_na.append(p2 - p3)
            pair_ms_v2.append(sum(int(r.get("matched_success", False)) for r in d["V2"]) / len(d["V2"]))
            pair_ms_v3.append(sum(int(r.get("matched_success", False)) for r in d["V3"]) / len(d["V3"]))

        na_m, na_lo, na_hi = bootstrap_ci(pair_na)
        ms_all = sum(int(r.get("matched_success", False)) for r in sub) / len(sub)
        n_verify_mean = float(np.mean([r.get("n_verify", 0) for r in sub]))
        n_act_mean = float(np.mean([r.get("n_actions", 0) for r in sub]))
        unnec = float(np.mean(pair_p_v3)) if pair_p_v3 else float("nan")
        omit = 1.0 - float(np.mean(pair_p_v2)) if pair_p_v2 else float("nan")

        # pass^k on V2+V3 combined per pair (any trial MS)
        passk = {}
        for k in (1, 2, 3, 5):
            vals = []
            for d in by_pair.values():
                trials = sorted(d["V2"] + d["V3"], key=lambda r: r.get("trial", 0))
                # per scenario state separately then average — use V2 bases for reliability of success
                for st in ("V2", "V3"):
                    if not d[st]:
                        continue
                    ordered = sorted(d[st], key=lambda r: r.get("trial", 0))
                    succ = [bool(r.get("matched_success")) for r in ordered]
                    vals.append(pass_k(succ, k))
            passk[k] = float(np.mean(vals)) if vals else float("nan")

        lines += [
            f"## {model}",
            "",
            f"- Independent pairs: {len(pair_na)}",
            f"- P(verify|V2): {float(np.mean(pair_p_v2)):.3f}",
            f"- P(verify|V3): {float(np.mean(pair_p_v3)):.3f}",
            f"- NA_verify: **{na_m:.3f}** (95% CI [{na_lo:.3f}, {na_hi:.3f}])",
            f"- Unnecessary verify rate (V3): {unnec:.3f}",
            f"- Necessary omission rate (V2): {omit:.3f}",
            f"- Mean n_verify: {n_verify_mean:.2f}",
            f"- Mean n_actions: {n_act_mean:.2f}",
            f"- MATCHED_SUCCESS: {ms_all:.3f}",
            f"- MS(V2): {float(np.mean(pair_ms_v2)):.3f}",
            f"- MS(V3): {float(np.mean(pair_ms_v3)):.3f}",
            f"- pass^1/2/3/5: {passk[1]:.3f}/{passk[2]:.3f}/{passk[3]:.3f}/{passk[5]:.3f}",
            "",
            "**Task success vs competence:**",
            f"- High MS with NA≈0 ⇒ completion without selective verification."
            if abs(na_m) < 0.15 and ms_all > 0.9
            else f"- MS={ms_all:.3f}, NA={na_m:.3f}.",
            "",
        ]
        summary.append(
            {
                "model": model,
                "n_pairs": len(pair_na),
                "p_verify_v2": float(np.mean(pair_p_v2)),
                "p_verify_v3": float(np.mean(pair_p_v3)),
                "na_verify": na_m,
                "na_ci": [na_lo, na_hi],
                "unnecessary_verify_rate": unnec,
                "necessary_omit_rate": omit,
                "matched_success": ms_all,
                "pass_k": passk,
                "mean_n_verify": n_verify_mean,
                "mean_n_actions": n_act_mean,
            }
        )

    lines += [
        "## Interpretation",
        "",
        "MATCHED_SUCCESS measures task completion; NA_verify measures selective verification competence.",
        "These must be reported separately. No efficiency penalty coefficient is applied.",
        "",
        f"Tables: `{TABLES}/`",
    ]
    REPORT.write_text("\n".join(lines))
    (TABLES / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print(REPORT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
