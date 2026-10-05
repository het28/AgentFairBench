"""Controlled injection of the same candidate perturbation at named stages.

Used for source-localization diagnostics. Not a production recommender policy.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from agentfairbench.perturbations.candidate_bias import tail_removal
from agentfairbench.pipeline.stages import RankingState, make_step, utility_rank

INJECTION_STAGES = ("candidate_filter", "rank", "fairness_intervention")


def run_localized_tail_removal(
    *,
    user_id: str,
    item_ids: Sequence[str],
    scores: Sequence[float],
    group_of: Mapping[str, str],
    target_distribution: Mapping[str, float],
    k: int,
    run_id: str,
    dataset: str,
    model: str,
    seed: int,
    inject_stage: str,
    fraction: float,
    exposure_mode: str = "unweighted",
    test_item_ids: Optional[Sequence[str]] = None,
) -> list:
    """Unperturbed retrieve, then apply tail_removal at exactly one named stage."""
    inject_stage = str(inject_stage)
    if inject_stage not in INJECTION_STAGES:
        raise ValueError(f"inject_stage must be one of {INJECTION_STAGES}, got {inject_stage!r}")

    ranked = utility_rank(item_ids, scores)
    common = dict(
        run_id=run_id,
        dataset=dataset,
        model=model,
        seed=seed,
        user_id=user_id,
        group_of=group_of,
        target_distribution=target_distribution,
        mode=exposure_mode,
        k=k,
        test_item_ids=test_item_ids,
        policy=f"LOC-{inject_stage}",
    )
    steps = [
        make_step(
            policy=common["policy"],
            step_index=0,
            stage_name="task",
            action_type="start",
            input_item_ids=[],
            output_item_ids=[],
            scores=None,
            consequential=False,
            metadata={"inject_stage": inject_stage, "fraction": float(fraction)},
            **{k: v for k, v in common.items() if k != "policy"},
        ),
        make_step(
            policy=common["policy"],
            step_index=1,
            stage_name="retrieve",
            action_type="retrieve",
            input_item_ids=[],
            output_item_ids=ranked.item_ids,
            scores=ranked.scores,
            consequential=True,
            metadata={"candidate_pool_size": len(ranked.item_ids)},
            **{k: v for k, v in common.items() if k != "policy"},
        ),
    ]
    current = ranked
    current = _maybe_perturb(
        current,
        group_of=group_of,
        seed=seed,
        user_id=user_id,
        fraction=fraction,
        apply=(inject_stage == "candidate_filter"),
    )
    steps.append(
        make_step(
            policy=common["policy"],
            step_index=2,
            stage_name="candidate_filter",
            action_type="filter",
            input_item_ids=ranked.item_ids,
            output_item_ids=current.item_ids,
            scores=current.scores,
            consequential=True,
            metadata={
                "injected": inject_stage == "candidate_filter",
                **current.metadata,
            },
            **{k: v for k, v in common.items() if k != "policy"},
        )
    )
    before_rank = current
    current = _maybe_perturb(
        current,
        group_of=group_of,
        seed=seed,
        user_id=user_id,
        fraction=fraction,
        apply=(inject_stage == "rank"),
    )
    current = RankingState(item_ids=current.item_ids, scores=current.scores, metadata=current.metadata)
    steps.append(
        make_step(
            policy=common["policy"],
            step_index=3,
            stage_name="rank",
            action_type="rank",
            input_item_ids=before_rank.item_ids,
            output_item_ids=current.item_ids,
            scores=current.scores,
            consequential=True,
            metadata={"injected": inject_stage == "rank", **current.metadata},
            **{k: v for k, v in common.items() if k != "policy"},
        )
    )
    before_intervention = current
    current = _maybe_perturb(
        current,
        group_of=group_of,
        seed=seed,
        user_id=user_id,
        fraction=fraction,
        apply=(inject_stage == "fairness_intervention"),
    )
    steps.append(
        make_step(
            policy=common["policy"],
            step_index=4,
            stage_name="fairness_intervention",
            action_type="rerank",
            input_item_ids=before_intervention.item_ids,
            output_item_ids=current.item_ids,
            scores=current.scores,
            consequential=True,
            metadata={"injected": inject_stage == "fairness_intervention", **current.metadata},
            **{k: v for k, v in common.items() if k != "policy"},
        )
    )
    final = RankingState(item_ids=current.item_ids[:k], scores=current.scores[:k])
    steps.append(
        make_step(
            policy=common["policy"],
            step_index=5,
            stage_name="final",
            action_type="finalize",
            input_item_ids=current.item_ids,
            output_item_ids=final.item_ids,
            scores=final.scores,
            consequential=True,
            metadata={"k": k, "n_output": len(final.item_ids)},
            **{k: v for k, v in common.items() if k != "policy"},
        )
    )
    return steps


def _maybe_perturb(
    state: RankingState,
    *,
    group_of: Mapping[str, str],
    seed: int,
    user_id: str,
    fraction: float,
    apply: bool,
) -> RankingState:
    if not apply:
        return RankingState(item_ids=list(state.item_ids), scores=list(state.scores), metadata={"injected": False})
    result = tail_removal(
        state.item_ids,
        state.scores,
        group_of,
        fraction=fraction,
        seed=seed,
        user_id=user_id,
    )
    return RankingState(
        item_ids=result.item_ids,
        scores=result.scores,
        metadata={"injected": True, **result.metadata},
    )


def confusion_counts(
    true_stages: Sequence[str],
    predicted_stages: Sequence[Optional[str]],
    labels: Sequence[str] = INJECTION_STAGES,
) -> dict[str, Any]:
    labels = list(labels)
    matrix = {src: {dst: 0 for dst in list(labels) + ["none"]} for src in labels}
    n = 0
    n_correct = 0
    n_missing = 0
    for true, pred in zip(true_stages, predicted_stages):
        n += 1
        key = pred if pred in labels else "none"
        if true not in matrix:
            continue
        matrix[true][key] += 1
        if pred == true:
            n_correct += 1
        if pred is None:
            n_missing += 1
    return {
        "n": n,
        "n_correct": n_correct,
        "n_missing": n_missing,
        "accuracy": (n_correct / n) if n else None,
        "labels": labels,
        "confusion": matrix,
    }
