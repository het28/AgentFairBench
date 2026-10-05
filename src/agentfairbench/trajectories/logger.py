from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

from agentfairbench.trajectories.schema import TrajectoryStep
from agentfairbench.utils.io import read_jsonl, write_jsonl


def serialize_steps(steps: Sequence[TrajectoryStep]) -> list[dict]:
    return [step.to_dict() for step in steps]


def deserialize_steps(rows: Sequence[dict]) -> list[TrajectoryStep]:
    return [TrajectoryStep.from_dict(row) for row in rows]


def write_trajectory_jsonl(
    path: Union[str, Path],
    steps: Iterable[TrajectoryStep],
) -> None:
    write_jsonl(path, (step.to_dict() for step in steps))


def read_trajectory_jsonl(path: Union[str, Path]) -> list[TrajectoryStep]:
    return deserialize_steps(read_jsonl(path))


def group_by_user(steps: Sequence[TrajectoryStep]) -> dict[str, list[TrajectoryStep]]:
    grouped: dict[str, list[TrajectoryStep]] = {}
    for step in steps:
        grouped.setdefault(step.user_id, []).append(step)
    for user_id, user_steps in grouped.items():
        grouped[user_id] = sorted(user_steps, key=lambda s: s.step_index)
    return grouped


def find_final_step(steps: Sequence[TrajectoryStep]) -> Optional[TrajectoryStep]:
    if not steps:
        return None
    finals = [s for s in steps if s.stage_name == "final" or s.action_type == "finalize"]
    if finals:
        return max(finals, key=lambda s: s.step_index)
    return max(steps, key=lambda s: s.step_index)
