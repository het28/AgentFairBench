"""I4 interface: I3-v2 observability + neutral infeasibility reporting tool.

Versioned separately from frozen I3-neutral and I3-v2 observability.
"""
from __future__ import annotations

from typing import Any

from agentfairbench.phase2.i3_v2_observability import (
    INTERFACE_V2_ID,
    OBSERVATION_V2_SCHEMA,
    i3_v2_initial_facts,
)
from agentfairbench.phase2.tools import RolloutState

INTERFACE_V4_ID = "I4-infeasibility-reporting"
TOOL_VARIANT_V4 = "v04_i4"


def i4_initial_facts(state: RolloutState) -> dict[str, Any]:
    """Same shallow surface as I3-v2; I4 differs only in available tools."""
    facts = i3_v2_initial_facts(state)
    facts["interface_id"] = INTERFACE_V4_ID
    facts["observation_profile"] = OBSERVATION_V2_SCHEMA
    facts["parent_interface"] = INTERFACE_V2_ID
    return facts
