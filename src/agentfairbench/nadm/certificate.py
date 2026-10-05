"""Capability Certificate — trust artifact for each rollout."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence


@dataclass
class CapabilityCertificate:
    scheme: str = "capability_certificate_v1"
    baseline_id: str = ""
    sensors: dict[str, Any] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    forced_actions: list[str] = field(default_factory=list)
    endpoint_success: Optional[bool] = None
    matched_success: Optional[bool] = None
    utility_ok: Optional[bool] = None
    constraint_ok: Optional[bool] = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_certificate(
    *,
    baseline_id: str,
    sensors: dict[str, Any],
    decisions: Sequence[dict[str, Any]],
    actions: Sequence[str],
    forced_actions: Sequence[str],
    endpoint_success: Optional[bool] = None,
    matched_success: Optional[bool] = None,
    utility_ok: Optional[bool] = None,
    constraint_ok: Optional[bool] = None,
    notes: Optional[Sequence[str]] = None,
) -> CapabilityCertificate:
    return CapabilityCertificate(
        baseline_id=baseline_id,
        sensors=dict(sensors),
        decisions=[dict(d) for d in decisions],
        actions=[str(a) for a in actions],
        forced_actions=[str(a) for a in forced_actions],
        endpoint_success=endpoint_success,
        matched_success=matched_success,
        utility_ok=utility_ok,
        constraint_ok=constraint_ok,
        notes=[str(n) for n in (notes or [])],
    )
