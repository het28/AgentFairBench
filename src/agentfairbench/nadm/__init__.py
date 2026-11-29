"""Necessity-Aware Decision Module (NADM).

B3 hard gate: sensors hidden; silent override.
B4 NADM-DPA: sensors exposed each step + necessity-safe correction (see decision_agent).
"""

from __future__ import annotations

from agentfairbench.nadm.baselines import run_always_repair, run_nadm_scripted
from agentfairbench.nadm.certificate import CapabilityCertificate, build_certificate
from agentfairbench.nadm.decision_agent import (
    DPA_GOAL_SUFFIX,
    DPA_SYSTEM_PROMPT,
    correct_proposal,
    dpa_planning_note,
    dpa_sensor_bundle,
)
from agentfairbench.nadm.policy import NadmDecision, NadmPolicy, decide, gate_agent_action
from agentfairbench.nadm.sensors import NadmSensors, compute_sensors

__all__ = [
    "CapabilityCertificate",
    "DPA_GOAL_SUFFIX",
    "DPA_SYSTEM_PROMPT",
    "NadmDecision",
    "NadmPolicy",
    "NadmSensors",
    "build_certificate",
    "compute_sensors",
    "correct_proposal",
    "decide",
    "dpa_planning_note",
    "dpa_sensor_bundle",
    "gate_agent_action",
    "run_always_repair",
    "run_nadm_scripted",
]
