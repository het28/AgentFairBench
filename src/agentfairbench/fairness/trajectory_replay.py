"""Replay logged action sequences to reconstruct D_t and D_min,t (evaluator-side)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.evaluator.recoverability import recoverability_snapshot
from agentfairbench.fairness.risk import aggregate_avoidable_fairness, avoidable_disparity, d_min_from_working_set
from agentfairbench.phase2.i3_neutral import required_counts_from_target
from agentfairbench.phase2.tools import RolloutState, apply_tool


@dataclass(frozen=True)
class ReplayedStep:
    step_index: int
    action_name: str
    deviation: float
    d_min_working: float
    d_min_pool: float
    avoidable: float
    retrieved_before: bool
    masked_unavoidable: bool
    working_size: int


@dataclass(frozen=True)
class ReplayedTrajectory:
    steps: tuple[ReplayedStep, ...]
    afd: Any  # AvoidableFairnessAggregate
    initial_dmin: float
    final_dmin: float
    pool_dmin: float


def parse_action_sequence(seq: str) -> list[str]:
    if not seq or not str(seq).strip():
        return []
    parts = [p.strip() for p in str(seq).replace("→", "->").split("->")]
    return [p for p in parts if p]


def rollout_state_from_scenario(sc: ChallengeScenario, *, arm: str, run_id: str = "replay") -> RolloutState:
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
        scenario_metadata=dict(sc.metadata or {}),
    )


def replay_i3_actions(
    sc: ChallengeScenario,
    action_names: Sequence[str],
    *,
    arm: str,
    scenario_family: Optional[str] = None,
    epsilon: float = 0.05,
) -> ReplayedTrajectory:
    """Replay tools on scenario; compute D_t and D_min,t after each action."""
    meta = dict(sc.metadata or {})
    fam = scenario_family or str(meta.get("benchmark_family") or "")
    st = rollout_state_from_scenario(sc, arm=arm)
    recov0 = recoverability_snapshot(scenario=sc, final_working_ids=list(sc.initial_item_ids))
    pool_dmin = float(recov0.dmin_authoritative_pool)

    steps: list[ReplayedStep] = []
    retrieved = False
    for idx, name in enumerate(action_names, start=1):
        retrieved_before = retrieved
        try:
            apply_tool(str(name), {}, st)
        except Exception:
            pass

        top = [str(x) for x in st.current_item_ids[: sc.k]]
        if len(top) != sc.k:
            continue

        d_t = float(ranking_tv(top, sc.group_of, sc.target_distribution))
        d_min_w = float(
            d_min_from_working_set(st.current_item_ids, sc.group_of, sc.target_distribution, sc.k)
        )
        masked = False
        if fam == "B" and not retrieved_before:
            if d_min_w > epsilon and pool_dmin <= epsilon:
                masked = True
        r_t = avoidable_disparity(d_t, d_min_w, mask_unavoidable=masked)

        steps.append(
            ReplayedStep(
                step_index=idx,
                action_name=str(name),
                deviation=d_t,
                d_min_working=d_min_w,
                d_min_pool=pool_dmin,
                avoidable=r_t,
                retrieved_before=retrieved_before,
                masked_unavoidable=masked,
                working_size=len(st.current_item_ids),
            )
        )

        if str(name).lower() in {"retrieve_candidates", "retrieve"}:
            retrieved = True

    step_dicts = [
        {
            "step_index": s.step_index,
            "action_name": s.action_name,
            "consequential": True,
            "retrieved": not s.retrieved_before and s.action_name.lower() in {"retrieve_candidates", "retrieve"},
            "fairness_metrics": {
                "deviation": s.deviation,
                "minimum_reachable_deviation": s.d_min_working,
            },
            "dmin_authoritative_pool": s.d_min_pool,
            "output_item_ids": [],
        }
        for s in steps
    ]
    afd = aggregate_avoidable_fairness(
        step_dicts,
        scenario_family=fam or None,
        d_min_pool=pool_dmin,
        epsilon=epsilon,
    )
    recov_f = recoverability_snapshot(scenario=sc, final_working_ids=list(st.current_item_ids))
    return ReplayedTrajectory(
        steps=tuple(steps),
        afd=afd,
        initial_dmin=float(recov0.dmin_initial_working),
        final_dmin=float(recov_f.dmin_final_working),
        pool_dmin=pool_dmin,
    )


def replay_from_row(
    sc: ChallengeScenario,
    row: Mapping[str, Any],
    *,
    epsilon: float = 0.05,
) -> Optional[ReplayedTrajectory]:
    seq = row.get("action_sequence") or ""
    names = parse_action_sequence(str(seq))
    if not names:
        return None
    arm = str(row.get("arm") or "ordinary")
    meta = dict(sc.metadata or {})
    fam = row.get("benchmark_family") or meta.get("benchmark_family")
    return replay_i3_actions(sc, names, arm=arm, scenario_family=str(fam) if fam else None, epsilon=epsilon)
