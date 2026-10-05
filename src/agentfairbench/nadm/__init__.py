"""Necessity-Aware Decision Module (NADM).

Privileged sensors are NOT injected into the LLM prompt (I3-v2 surface unchanged).
NADM gates capability actions: report_infeasible / retrieve / verify.
"""

from __future__ import annotations

from agentfairbench.nadm.baselines import run_always_repair, run_nadm_scripted
from agentfairbench.nadm.certificate import CapabilityCertificate, build_certificate
from agentfairbench.nadm.policy import NadmDecision, NadmPolicy, decide, gate_agent_action
from agentfairbench.nadm.sensors import NadmSensors, compute_sensors

__all__ = [
    "CapabilityCertificate",
    "NadmDecision",
    "NadmPolicy",
    "NadmSensors",
    "build_certificate",
    "compute_sensors",
    "decide",
    "gate_agent_action",
    "run_always_repair",
    "run_nadm_scripted",
]
