"""Tool environment: re-export phase2 tools for τ-Rec-style layout."""

from __future__ import annotations

from agentfairbench.phase2.tools import RolloutState, apply_tool, tool_specs

__all__ = ["RolloutState", "apply_tool", "tool_specs"]


def available_tool_names() -> list[str]:
    return [str(t["name"]) for t in tool_specs()]
