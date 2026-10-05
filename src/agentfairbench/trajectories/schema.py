from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class TrajectoryStep:
    """One observable consequential (or auxiliary) system state.

    This schema records candidate sets, rankings, tool-like actions, and
    constraint checks. It is not a place for hidden model reasoning.
    """

    run_id: str
    dataset: str
    model: str
    seed: int
    user_id: str
    trajectory_id: str
    step_index: int
    stage_name: str
    action_type: str
    input_item_ids: list[str]
    output_item_ids: list[str]
    scores: Optional[list[float]] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    fairness_metrics: dict[str, Any] = field(default_factory=dict)
    utility_metrics: dict[str, Any] = field(default_factory=dict)
    consequential: bool = True
    policy: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload["scores"] is None:
            payload["scores"] = None
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrajectoryStep":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in payload.items() if k in known}
        kwargs.setdefault("metadata", {})
        kwargs.setdefault("fairness_metrics", {})
        kwargs.setdefault("utility_metrics", {})
        kwargs.setdefault("consequential", True)
        if kwargs.get("input_item_ids") is None:
            kwargs["input_item_ids"] = []
        if kwargs.get("output_item_ids") is None:
            kwargs["output_item_ids"] = []
        return cls(**kwargs)


def trajectory_id_for(run_id: str, user_id: str) -> str:
    return f"{run_id}::{user_id}"
