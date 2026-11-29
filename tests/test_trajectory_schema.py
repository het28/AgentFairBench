from __future__ import annotations

from pathlib import Path

from agentfairbench.trajectories.logger import (
    deserialize_steps,
    read_trajectory_jsonl,
    serialize_steps,
    write_trajectory_jsonl,
)
from agentfairbench.trajectories.schema import TrajectoryStep, trajectory_id_for


def _step(**kwargs) -> TrajectoryStep:
    base = dict(
        run_id="runA",
        dataset="ml-1m",
        model="BPR",
        seed=42,
        user_id="17",
        trajectory_id=trajectory_id_for("runA", "17"),
        step_index=1,
        stage_name="retrieve",
        action_type="retrieve",
        input_item_ids=[],
        output_item_ids=["10", "20", "30"],
        scores=[0.9, 0.8, 0.7],
        metadata={"candidate_pool_size": 3},
        fairness_metrics={"deviation": 0.1},
        utility_metrics={},
        consequential=True,
        policy="P0",
    )
    base.update(kwargs)
    return TrajectoryStep(**base)


def test_roundtrip_dict():
    step = _step()
    restored = TrajectoryStep.from_dict(step.to_dict())
    assert restored == step


def test_jsonl_roundtrip(tmp_path: Path):
    steps = [_step(step_index=0, stage_name="task", action_type="start", output_item_ids=[], scores=None, consequential=False), _step()]
    path = tmp_path / "trajectories.jsonl"
    write_trajectory_jsonl(path, steps)
    loaded = read_trajectory_jsonl(path)
    assert deserialize_steps(serialize_steps(steps)) == steps
    assert loaded == steps
    assert loaded[1].output_item_ids == ["10", "20", "30"]
    assert loaded[0].consequential is False
