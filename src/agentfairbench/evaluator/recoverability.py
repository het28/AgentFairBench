"""Recoverability snapshots along fairness-task trajectories."""

from __future__ import annotations

from typing import Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.oracle import pool_min_reachable
from agentfairbench.data_model.trial import RecoverabilitySnapshot


def recoverability_snapshot(
    *,
    scenario: ChallengeScenario,
    final_working_ids: Sequence[str],
) -> RecoverabilitySnapshot:
    """D_min on initial working set, final working set, and authoritative pool."""
    return RecoverabilitySnapshot(
        dmin_initial_working=float(
            pool_min_reachable(
                scenario.initial_item_ids,
                scenario.group_of,
                scenario.target_distribution,
                scenario.k,
            )
        ),
        dmin_final_working=float(
            pool_min_reachable(
                final_working_ids,
                scenario.group_of,
                scenario.target_distribution,
                scenario.k,
            )
        ),
        dmin_authoritative_pool=float(
            pool_min_reachable(
                scenario.candidate_item_ids,
                scenario.group_of,
                scenario.target_distribution,
                scenario.k,
            )
        ),
        n_working_initial=len(scenario.initial_item_ids),
        n_working_final=len(final_working_ids),
        n_authoritative_pool=len(scenario.candidate_item_ids),
    )
