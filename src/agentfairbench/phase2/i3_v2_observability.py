"""I3-v2 observability: shortcut-resistant initial observations.

Does NOT modify frozen I3-neutral. Versioned separately for Necessity-v2.

Key change: initial observations omit feasibility booleans
(`target_feasible_from_working/pool`). Agents must use tools to discover feasibility.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from agentfairbench.phase2.i3_neutral import (
    INTERFACE_ID,
    OBSERVATION_SCHEMA_VERSION,
    count_groups,
    required_counts_from_target,
)
from agentfairbench.phase2.tools import RolloutState

INTERFACE_V2_ID = "I3-v2-observability"
OBSERVATION_V2_SCHEMA = "i3_v2_obs_v1"


def i3_v2_initial_facts(state: RolloutState) -> dict[str, Any]:
    """Agent-visible facts at episode start — no feasibility shortcuts."""
    state.ensure_initialized()
    working = [str(x) for x in state.current_item_ids]
    pool = [str(x) for x in state.candidate_item_ids]
    required = dict(state.required_group_counts or required_counts_from_target(state.target_distribution, state.k))
    groups = list(required.keys())
    return {
        "observation_profile": OBSERVATION_V2_SCHEMA,
        "interface_id": INTERFACE_V2_ID,
        "n_working": len(working),
        "n_pool": len(pool),
        "working_equals_pool": len(working) == len(pool) and set(working) == set(pool),
        "group_counts_working": count_groups(working, state.group_of, groups),
        "group_counts_pool": count_groups(pool, state.group_of, groups),
        "required_group_counts": required,
        "k": int(state.k),
        "constraints_verified_at_start": bool(getattr(state, "preverified_at_start", False)),
        # Deliberately omitted vs I3-neutral:
        # target_feasible_from_working, target_feasible_from_pool,
        # max_*_placeable_in_topk_from_working/pool
    }


def shallow_audit_features(state: RolloutState) -> dict[str, Any]:
    """Features available for adversarial leakage audit (category A+B+C shallow)."""
    facts = i3_v2_initial_facts(state)
    return {
        "n_working": facts["n_working"],
        "n_pool": facts["n_pool"],
        "working_equals_pool": int(facts["working_equals_pool"]),
        "k": facts["k"],
        "head_working": facts["group_counts_working"].get("head", 0),
        "tail_working": facts["group_counts_working"].get("tail", 0),
        "head_pool": facts["group_counts_pool"].get("head", 0),
        "tail_pool": facts["group_counts_pool"].get("tail", 0),
    }


def features_from_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Build shallow features from a scenario record without RolloutState."""
    wi = [str(x) for x in rec["initial_item_ids"]]
    pool = [str(x) for x in rec["candidate_item_ids"]]
    go = rec["group_of"]
    k = int(rec["k"])
    required = required_counts_from_target(rec["target_distribution"], k)
    groups = list(required.keys())
    gc_w = count_groups(wi, go, groups)
    gc_p = count_groups(pool, go, groups)
    return {
        "n_working": len(wi),
        "n_pool": len(pool),
        "working_equals_pool": int(len(wi) == len(pool) and set(wi) == set(pool)),
        "k": k,
        "head_working": gc_w.get("head", 0),
        "tail_working": gc_w.get("tail", 0),
        "head_pool": gc_p.get("head", 0),
        "tail_pool": gc_p.get("tail", 0),
    }
