from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from agentfairbench.pipeline.stages import (
    RankingState,
    candidate_balance,
    fairness_rerank,
    make_step,
    utility_rank,
    verify_deviation,
)
from agentfairbench.trajectories.schema import TrajectoryStep

PolicyFn = Callable[..., list[TrajectoryStep]]

# Experimental pipeline conditions. These are not architecture claims.
POLICY_NAMES = ("P0", "P1", "P2", "P3")


def run_policy(
    policy: str,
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
    exposure_mode: str = "unweighted",
    verify_threshold: float = 0.05,
    test_item_ids: Optional[Sequence[str]] = None,
) -> list[TrajectoryStep]:
    policy = policy.upper()
    if policy not in POLICY_NAMES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICY_NAMES}")
    kwargs = dict(
        user_id=user_id,
        item_ids=item_ids,
        scores=scores,
        group_of=group_of,
        target_distribution=target_distribution,
        k=k,
        run_id=run_id,
        dataset=dataset,
        model=model,
        seed=seed,
        exposure_mode=exposure_mode,
        verify_threshold=verify_threshold,
        test_item_ids=test_item_ids,
    )
    return {
        "P0": policy_p0,
        "P1": policy_p1,
        "P2": policy_p2,
        "P3": policy_p3,
    }[policy](**kwargs)


def _common_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": kwargs["run_id"],
        "dataset": kwargs["dataset"],
        "model": kwargs["model"],
        "seed": kwargs["seed"],
        "user_id": kwargs["user_id"],
        "group_of": kwargs["group_of"],
        "target_distribution": kwargs["target_distribution"],
        "mode": kwargs["exposure_mode"],
        "k": kwargs["k"],
        "test_item_ids": kwargs.get("test_item_ids"),
    }


def _task_and_retrieve(policy: str, kwargs: dict[str, Any]) -> tuple[list[TrajectoryStep], RankingState]:
    ranked = utility_rank(kwargs["item_ids"], kwargs["scores"])
    common = _common_kwargs(kwargs)
    steps = [
        make_step(
            policy=policy,
            step_index=0,
            stage_name="task",
            action_type="start",
            input_item_ids=[],
            output_item_ids=[],
            scores=None,
            consequential=False,
            metadata={"k": kwargs["k"], "m": len(ranked.item_ids)},
            **common,
        ),
        make_step(
            policy=policy,
            step_index=1,
            stage_name="retrieve",
            action_type="retrieve",
            input_item_ids=[],
            output_item_ids=ranked.item_ids,
            scores=ranked.scores,
            consequential=True,
            metadata={"candidate_pool_size": len(ranked.item_ids)},
            **common,
        ),
    ]
    return steps, ranked


def _final_step(
    policy: str,
    kwargs: dict[str, Any],
    step_index: int,
    state: RankingState,
    input_ids: Sequence[str],
) -> TrajectoryStep:
    k = int(kwargs["k"])
    final = RankingState(item_ids=state.item_ids[:k], scores=state.scores[:k])
    return make_step(
        policy=policy,
        step_index=step_index,
        stage_name="final",
        action_type="finalize",
        input_item_ids=list(input_ids),
        output_item_ids=final.item_ids,
        scores=final.scores,
        consequential=True,
        metadata={"k": k, "n_output": len(final.item_ids)},
        **_common_kwargs(kwargs),
    )


def policy_p0(**kwargs: Any) -> list[TrajectoryStep]:
    """P0: retrieve top-M → utility ranking → final top-K."""
    steps, ranked = _task_and_retrieve("P0", kwargs)
    rank_step = make_step(
        policy="P0",
        step_index=2,
        stage_name="rank",
        action_type="rank",
        input_item_ids=ranked.item_ids,
        output_item_ids=ranked.item_ids,
        scores=ranked.scores,
        consequential=False,
        metadata={"note": "utility order already produced at retrieve"},
        **_common_kwargs(kwargs),
    )
    steps.append(rank_step)
    steps.append(_final_step("P0", kwargs, 3, ranked, ranked.item_ids))
    return steps


def policy_p1(**kwargs: Any) -> list[TrajectoryStep]:
    """P1: retrieve → utility ranking → fairness reranking → final top-K."""
    steps, ranked = _task_and_retrieve("P1", kwargs)
    steps.append(
        make_step(
            policy="P1",
            step_index=2,
            stage_name="rank",
            action_type="rank",
            input_item_ids=ranked.item_ids,
            output_item_ids=ranked.item_ids,
            scores=ranked.scores,
            consequential=False,
            **_common_kwargs(kwargs),
        )
    )
    reranked = fairness_rerank(
        ranked.item_ids,
        ranked.scores,
        kwargs["group_of"],
        kwargs["target_distribution"],
        kwargs["k"],
    )
    steps.append(
        make_step(
            policy="P1",
            step_index=3,
            stage_name="fairness_rerank",
            action_type="rerank",
            input_item_ids=ranked.item_ids,
            output_item_ids=reranked.item_ids,
            scores=reranked.scores,
            consequential=True,
            metadata=reranked.metadata,
            **_common_kwargs(kwargs),
        )
    )
    steps.append(_final_step("P1", kwargs, 4, reranked, reranked.item_ids))
    return steps


def policy_p2(**kwargs: Any) -> list[TrajectoryStep]:
    """P2: retrieve → candidate intervention → utility ranking → final top-K."""
    steps, ranked = _task_and_retrieve("P2", kwargs)
    balanced = candidate_balance(
        ranked.item_ids,
        ranked.scores,
        kwargs["group_of"],
        kwargs["target_distribution"],
        kwargs["k"],
    )
    steps.append(
        make_step(
            policy="P2",
            step_index=2,
            stage_name="candidate_balance",
            action_type="filter",
            input_item_ids=ranked.item_ids,
            output_item_ids=balanced.item_ids,
            scores=balanced.scores,
            consequential=True,
            metadata=balanced.metadata,
            **_common_kwargs(kwargs),
        )
    )
    reranked = utility_rank(balanced.item_ids, balanced.scores)
    steps.append(
        make_step(
            policy="P2",
            step_index=3,
            stage_name="rank",
            action_type="rank",
            input_item_ids=balanced.item_ids,
            output_item_ids=reranked.item_ids,
            scores=reranked.scores,
            consequential=False,
            **_common_kwargs(kwargs),
        )
    )
    steps.append(_final_step("P2", kwargs, 4, reranked, reranked.item_ids))
    return steps


def policy_p3(**kwargs: Any) -> list[TrajectoryStep]:
    """P3: retrieve → utility ranking → verify → repair if violated → final top-K."""
    steps, ranked = _task_and_retrieve("P3", kwargs)
    k = int(kwargs["k"])
    utility_top = RankingState(item_ids=ranked.item_ids[:k], scores=ranked.scores[:k])
    steps.append(
        make_step(
            policy="P3",
            step_index=2,
            stage_name="rank",
            action_type="rank",
            input_item_ids=ranked.item_ids,
            output_item_ids=ranked.item_ids,
            scores=ranked.scores,
            consequential=False,
            **_common_kwargs(kwargs),
        )
    )
    report = verify_deviation(
        utility_top.item_ids,
        kwargs["group_of"],
        kwargs["target_distribution"],
        kwargs["verify_threshold"],
        mode=kwargs["exposure_mode"],
    )
    steps.append(
        make_step(
            policy="P3",
            step_index=3,
            stage_name="verify",
            action_type="verify",
            input_item_ids=utility_top.item_ids,
            output_item_ids=utility_top.item_ids,
            scores=utility_top.scores,
            consequential=False,
            metadata=report,
            **_common_kwargs(kwargs),
        )
    )
    current = utility_top
    next_index = 4
    if report["violated"]:
        repaired = fairness_rerank(
            ranked.item_ids,
            ranked.scores,
            kwargs["group_of"],
            kwargs["target_distribution"],
            k,
        )
        steps.append(
            make_step(
                policy="P3",
                step_index=next_index,
                stage_name="repair",
                action_type="repair",
                input_item_ids=ranked.item_ids,
                output_item_ids=repaired.item_ids,
                scores=repaired.scores,
                consequential=True,
                metadata=repaired.metadata,
                **_common_kwargs(kwargs),
            )
        )
        current = repaired
        next_index += 1
    steps.append(_final_step("P3", kwargs, next_index, current, current.item_ids))
    return steps
