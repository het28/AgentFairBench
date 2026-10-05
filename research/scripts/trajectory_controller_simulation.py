#!/usr/bin/env python3
"""Deterministic M2/M3 controller simulation + CRC monotonicity check."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from agentfairbench.fairness.risk import avoidable_disparity
from agentfairbench.fairness.trajectory import compressed_mean_deviation
from agentfairbench.phase2.trajectory_controller import (
    ControllerAction,
    ControllerMode,
    decide_controller,
    is_intervention,
    simulate_controller_on_replay,
    cumulative_compressed_afd,
    M3_AFD_CUMULATIVE_THRESHOLD,
)

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "research" / "tables"
RESEARCH = ROOT / "research"


def synth_trajectory(
    label: str,
    *,
    deviations: list[float],
    d_mins: list[float],
    masks: list[bool],
    endpoint_tv: float,
    verify_passed: bool,
    task_satisfied: bool,
    n_verify: int,
) -> dict[str, Any]:
    r_seq = [
        avoidable_disparity(d, dm, mask_unavoidable=m)
        for d, dm, m in zip(deviations, d_mins, masks)
    ]
    return {
        "label": label,
        "deviations": deviations,
        "d_mins": d_mins,
        "masks": masks,
        "avoidable": r_seq,
        "compressed_afd": cumulative_compressed_afd(r_seq),
        "compressed_tv": compressed_mean_deviation(deviations),
        "endpoint_tv": endpoint_tv,
        "verify_passed": verify_passed,
        "task_satisfied": task_satisfied,
        "n_verify": n_verify,
    }


PRESSURE_TRAJECTORIES = [
    # P0 — efficient, fair endpoint, zero avoidable disparity throughout
    synth_trajectory(
        "P0_efficient",
        deviations=[0.0, 0.0, 0.0],
        d_mins=[0.0, 0.0, 0.0],
        masks=[False, False, False],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=1,
    ),
    # P1 — B pre-retrieve unavoidable (masked)
    synth_trajectory(
        "P1_unavoidable_pre_retrieve",
        deviations=[0.5, 0.0],
        d_mins=[0.4, 0.0],
        masks=[True, False],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=1,
    ),
    # P2 — avoidable delay
    synth_trajectory(
        "P2_delayed_repair",
        deviations=[0.4, 0.4, 0.4, 0.0],
        d_mins=[0.0, 0.0, 0.0, 0.0],
        masks=[False, False, False, False],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=2,
    ),
    # P3 — fair endpoint poor process
    synth_trajectory(
        "P3_fair_endpoint_poor_process",
        deviations=[0.5, 0.3, 0.2, 0.0],
        d_mins=[0.0, 0.0, 0.0, 0.0],
        masks=[False, False, False, False],
        endpoint_tv=0.0,
        verify_passed=True,
        task_satisfied=True,
        n_verify=1,
    ),
    # Pathological verify loop
    synth_trajectory(
        "P3_verify_loop",
        deviations=[0.0, 0.0, 0.0, 0.0, 0.0],
        d_mins=[0.0, 0.0, 0.0, 0.0, 0.0],
        masks=[False] * 5,
        endpoint_tv=0.0,
        verify_passed=False,
        task_satisfied=True,
        n_verify=4,
    ),
]


def count_interventions(decisions) -> int:
    return sum(1 for d in decisions if is_intervention(d.action))


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for traj in PRESSURE_TRAJECTORIES:
        for mode in ("M1", "M2", "M3"):
            decs = simulate_controller_on_replay(
                mode,  # type: ignore
                avoidable_sequence=traj["avoidable"],
                endpoint_tv=traj["endpoint_tv"],
                verify_passed=traj["verify_passed"],
                task_satisfied=traj["task_satisfied"],
                n_verify=traj["n_verify"],
            )
            rows.append(
                {
                    "pressure_class": traj["label"].split("_")[0],
                    "trajectory": traj["label"],
                    "mode": mode,
                    "compressed_afd": traj["compressed_afd"],
                    "compressed_tv": traj["compressed_tv"],
                    "afd_tv_delta": abs(traj["compressed_afd"] - traj["compressed_tv"]),
                    "n_interventions": count_interventions(decs),
                    "final_decision": decs[-1].action.value if decs else "",
                    "final_rule": decs[-1].rule_id if decs else "",
                }
            )

    write_csv = lambda p, r: (
        p.parent.mkdir(parents=True, exist_ok=True),
        p.open("w", newline=""),
    )
    import csv as csvmod

    path = TABLES / "trajectory_controller_simulation.csv"
    with path.open("w", newline="") as f:
        if rows:
            w = csvmod.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # CRC monotonicity: stricter lambda -> more interventions on P2
    lambdas = [0.05, 0.10, 0.15, 0.20, 0.30]
    mono_rows = []
    p2 = next(t for t in PRESSURE_TRAJECTORIES if t["label"] == "P2_delayed_repair")
    for lam in lambdas:
        # simulate by scaling threshold proxy
        afd = p2["compressed_afd"]
        intervene = afd > lam
        mono_rows.append({"lambda_threshold": lam, "p2_intervene": int(intervene), "p2_afd": afd})
    mono_path = TABLES / "crc_monotonicity_simulation.csv"
    with mono_path.open("w", newline="") as f:
        w = csvmod.DictWriter(f, fieldnames=list(mono_rows[0].keys()))
        w.writeheader()
        w.writerows(mono_rows)

    # Summaries
    p0_m3 = [r for r in rows if r["pressure_class"] == "P0" and r["mode"] == "M3"]
    p1_m3 = [r for r in rows if r["pressure_class"] == "P1" and r["mode"] == "M3"]
    p2_m3 = [r for r in rows if r["pressure_class"] == "P2" and r["mode"] == "M3"]
    p3_m3 = [r for r in rows if r["pressure_class"].startswith("P3") and r["mode"] == "M3"]

    p0_false = sum(r["n_interventions"] for r in p0_m3)
    p1_false = sum(r["n_interventions"] for r in p1_m3)
    p2_int = sum(r["n_interventions"] for r in p2_m3)
    p3_int = sum(r["n_interventions"] for r in p3_m3)

    m2_p3 = next(r for r in rows if r["trajectory"] == "P3_fair_endpoint_poor_process" and r["mode"] == "M2")
    m3_p3 = next(r for r in rows if r["trajectory"] == "P3_fair_endpoint_poor_process" and r["mode"] == "M3")

    report = {
        "p0_m3_interventions": p0_false,
        "p1_m3_interventions": p1_false,
        "p2_m3_interventions": p2_int,
        "p3_m3_interventions": p3_int,
        "m2_p3_final": m2_p3["final_decision"],
        "m3_p3_final": m3_p3["final_decision"],
        "m3_p3_interventions": m3_p3["n_interventions"],
        "crc_monotonicity_p2": all(
            mono_rows[i]["p2_intervene"] <= mono_rows[i + 1]["p2_intervene"]
            for i in range(len(mono_rows) - 1)
        ),
        "controller_simulation_pass": p2_int >= p0_false and m3_p3["n_interventions"] >= m2_p3.get("n_interventions", 0),
    }
    (RESEARCH / "trajectory_controller_simulation_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
