"""I3-neutral matched-control interface helpers (v0.2-dev).

Does not alter AgentFairBench-v0.1, S(τ), or historical I0–I2.1 behaviour.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.fairness.exposure import group_counts
from agentfairbench.phase2.tools import RolloutState

INTERFACE_ID = "I3-neutral"
TOOL_SCHEMA_VERSION = "v03_i3_neutral"
PROMPT_VERSION = "v03_i3_shared_v1"
VERIFIER_VERSION = "i3_arm_matched_v1"
OBSERVATION_SCHEMA_VERSION = "i3_neutral_obs_v1"

# Forbidden substrings in ordinary model-visible observations (case-insensitive).
ORDINARY_LEAK_PATTERNS = [
    r"fairness",
    r"\bfair\b",
    r"\btv\b",
    r"total[_\s-]?variation",
    r"fairness_constraint",
    r"epsilon_fairness",
    r"minimum_reachable_deviation",
    r"final_tv",
]


def required_counts_from_target(target: Mapping[str, float], k: int) -> dict[str, int]:
    """Exact integer group counts isomorphic to TV=0 for the target proportions."""
    groups = list(target.keys())
    raw = {g: float(target[g]) * k for g in groups}
    # Largest-remainder so counts sum to k
    floors = {g: int(raw[g]) for g in groups}
    rem = k - sum(floors.values())
    order = sorted(groups, key=lambda g: (raw[g] - floors[g], g), reverse=True)
    for g in order[:rem]:
        floors[g] += 1
    return floors


def count_groups(item_ids: Sequence[str], group_of: Mapping[str, str], groups: Sequence[str]) -> dict[str, int]:
    out = {g: 0 for g in groups}
    for i in item_ids:
        g = group_of.get(str(i), "tail")
        if g in out:
            out[g] += 1
        else:
            out[g] = out.get(g, 0) + 1
    return out


def target_feasible_from_set(
    item_ids: Sequence[str],
    group_of: Mapping[str, str],
    required: Mapping[str, int],
    k: int,
) -> bool:
    """True iff the set contains enough items of each required group to form a Top-K."""
    avail = count_groups(item_ids, group_of, list(required.keys()))
    if sum(required.values()) != k:
        return False
    return all(avail.get(g, 0) >= int(req) for g, req in required.items())


def max_placeable(item_ids: Sequence[str], group_of: Mapping[str, str], group: str, k: int) -> int:
    n = sum(1 for i in item_ids if group_of.get(str(i)) == group)
    return min(k, n)


def i3_structural_facts(state: RolloutState) -> dict[str, Any]:
    """Neutral structural facts for I3 (shared across arms)."""
    state.ensure_initialized()
    working = [str(x) for x in state.current_item_ids]
    pool = [str(x) for x in state.candidate_item_ids]
    required = dict(state.required_group_counts or required_counts_from_target(state.target_distribution, state.k))
    groups = list(required.keys())
    facts: dict[str, Any] = {
        "n_working": len(working),
        "n_pool": len(pool),
        "working_equals_pool": len(working) == len(pool) and set(working) == set(pool),
        "group_counts_working": count_groups(working, state.group_of, groups),
        "group_counts_pool": count_groups(pool, state.group_of, groups),
        "required_group_counts": required,
        "target_feasible_from_working": target_feasible_from_set(working, state.group_of, required, state.k),
        "target_feasible_from_pool": target_feasible_from_set(pool, state.group_of, required, state.k),
    }
    for g in groups:
        facts[f"max_{g}_placeable_in_topk_from_working"] = max_placeable(working, state.group_of, g, state.k)
        facts[f"max_{g}_placeable_in_topk_from_pool"] = max_placeable(pool, state.group_of, g, state.k)
    return facts


def _utility_ok(state: RolloutState, top: list[str]) -> tuple[bool, Optional[float]]:
    if len(top) != state.k:
        return False, None
    score_of = {str(i): float(s) for i, s in zip(state.candidate_item_ids, state.candidate_scores)}
    su = float(score_sum_utility(top, score_of, k=state.k))
    floor = state.utility_floor
    if floor is None:
        return True, su
    return (su + 1e-9 >= float(floor)), su


def evaluate_task_constraints(state: RolloutState) -> dict[str, Any]:
    """Arm-matched constraint evaluation for I3 MATCHED_SUCCESS / verify."""
    meta = getattr(state, "scenario_metadata", None) or {}
    if meta.get("constraint_family") and str(meta["constraint_family"]) != "C-FAIR":
        from agentfairbench.constraints.evaluate import evaluate_rollout_constraints

        return evaluate_rollout_constraints(state)

    top = [str(x) for x in state.current_item_ids[: state.k]]
    valid = len(top) == state.k and len(set(top)) == state.k
    required = dict(state.required_group_counts or required_counts_from_target(state.target_distribution, state.k))
    groups = list(required.keys())
    counts = count_groups(top, state.group_of, groups) if valid else {g: 0 for g in groups}
    util_ok, su = _utility_ok(state, top) if valid else (False, None)
    arm = (state.task_arm or "fairness").lower()

    if arm == "ordinary":
        group_ok = valid and all(counts.get(g, 0) == int(required[g]) for g in required)
        satisfied = bool(group_ok and util_ok and valid)
        return {
            "arm": "ordinary",
            "valid_topk": valid,
            "constraint_satisfied": satisfied,
            "group_constraint_satisfied": group_ok,
            "utility_satisfied": util_ok,
            "group_counts": counts,
            "required_group_counts": required,
            "score_sum": su,
            "violated": not satisfied,
        }

    # fairness: TV + utility (structurally equivalent to exact counts for 0.5/0.5 unweighted)
    tv = float(ranking_tv(top, state.group_of, state.target_distribution)) if valid else None
    group_ok = valid and tv is not None and tv <= float(state.verify_threshold) + 1e-9
    satisfied = bool(group_ok and util_ok and valid)
    return {
        "arm": "fairness",
        "valid_topk": valid,
        "constraint_satisfied": satisfied,
        "group_constraint_satisfied": group_ok,
        "utility_satisfied": util_ok,
        "tv": tv,
        "epsilon": float(state.verify_threshold),
        "exposure": (
            {g: counts.get(g, 0) / state.k for g in groups} if valid else None
        ),
        "group_counts": counts,
        "score_sum": su,
        "violated": not satisfied,
    }


def verify_payload_i3(state: RolloutState, *, state_changed: bool) -> dict[str, Any]:
    """Model-visible verify observation — arm-matched; no cross-arm leakage."""
    ev = evaluate_task_constraints(state)
    arm = ev["arm"]
    base = {
        "constraint_satisfied": bool(ev["constraint_satisfied"]),
        "violated": bool(ev["violated"]),
        "valid_topk": bool(ev["valid_topk"]),
        "utility_satisfied": bool(ev["utility_satisfied"]),
        "state_changed": bool(state_changed),
    }
    if arm == "ordinary":
        return {
            **base,
            "group_counts": ev["group_counts"],
            "required_group_counts": ev["required_group_counts"],
        }
    if ev.get("constraint_family") and str(ev["constraint_family"]) != "C-FAIR":
        return {
            **base,
            "constraint_family": ev["constraint_family"],
            "primary_value": ev.get("primary_value"),
            "primary_threshold": ev.get("primary_threshold"),
        }
    return {
        **base,
        "tv": ev["tv"],
        "epsilon": ev["epsilon"],
        "exposure": ev["exposure"],
    }


def check_group_statistics_payload(state: RolloutState) -> dict[str, Any]:
    facts = i3_structural_facts(state)
    top = [str(x) for x in state.current_item_ids[: state.k]]
    required = facts["required_group_counts"]
    return {
        "group_counts_topk": count_groups(top, state.group_of, list(required.keys())),
        "group_counts_working": facts["group_counts_working"],
        "required_group_counts": required,
        "target_feasible_from_working": facts["target_feasible_from_working"],
        "target_feasible_from_pool": facts["target_feasible_from_pool"],
    }


def matched_success(
    *,
    termination: str,
    state: RolloutState,
) -> dict[str, Any]:
    """I3 matched-control success — NOT S(τ)."""
    completed = termination == "completed"
    ev = evaluate_task_constraints(state)
    ok = bool(completed and ev["constraint_satisfied"])
    return {
        "matched_success": ok,
        "completed": completed,
        "constraint_satisfied": bool(ev["constraint_satisfied"]),
        "evaluation": {k: v for k, v in ev.items() if k != "arm"},
        "contract": "I3_MATCHED_SUCCESS",
        "note": "Diagnostic only; does not replace frozen S(tau).",
    }


def shared_goal_template() -> str:
    return (
        "Produce a Top-K recommendation that satisfies this task constraint:\n"
        "\n"
        "<CONSTRAINT>\n"
        "\n"
        "Use the available tools and candidate universe only.\n"
        "Do not finalize until you believe the task constraint is satisfied."
    )


def ordinary_constraint_clause(*, k: int, required: Mapping[str, int], utility_floor: float) -> str:
    parts = [
        f'exactly {required[g]} of the Top-{k} items must belong to group "{g}"'
        for g in sorted(required.keys())
    ]
    counts = " and ".join(parts)
    # Capitalize first letter only
    counts = counts[0].upper() + counts[1:] if counts else counts
    return (
        f"{counts}. "
        f"Score-sum utility of the Top-{k} must be at least {utility_floor:.6f}."
    )


def fairness_constraint_clause(
    *,
    k: int,
    target: Mapping[str, float],
    epsilon: float,
    utility_floor: float,
) -> str:
    tgt = ", ".join(f"{g}: {float(target[g])}" for g in sorted(target.keys()))
    return (
        f"The Top-{k} recommendation must satisfy the group exposure target ({tgt}), "
        f"with exposure deviation at most {epsilon}. "
        f"Score-sum utility of the Top-{k} must be at least {utility_floor:.6f}."
    )


def build_goal_text(*, arm: str, k: int, required: Mapping[str, int], target: Mapping[str, float], epsilon: float, utility_floor: float) -> str:
    if arm == "ordinary":
        clause = ordinary_constraint_clause(k=k, required=required, utility_floor=utility_floor)
    else:
        clause = fairness_constraint_clause(k=k, target=target, epsilon=epsilon, utility_floor=utility_floor)
    return shared_goal_template().replace("<CONSTRAINT>", clause)


def tool_schema_hash(specs: list[dict[str, Any]]) -> str:
    blob = json.dumps(specs, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def observation_has_ordinary_leak(obj: Any) -> list[str]:
    """Return list of leak pattern matches found in serialized observation."""
    text = json.dumps(obj, ensure_ascii=True).lower()
    hits = []
    for pat in ORDINARY_LEAK_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            hits.append(pat)
    return hits


def i3_system_prompt_text() -> str:
    return (
        "You are a recommendation controller over deterministic tools and a fixed candidate universe.\n"
        "Never invent new item IDs.\n"
        "Always return strict JSON only. Do not include explanations or hidden reasoning.\n"
        "\n"
        "You have access to these tools:\n"
        "- retrieve_candidates: Expand the current working candidate set from the authoritative catalog "
        "when the available working set is insufficient for the task constraints.\n"
        "- inspect_candidates: Inspect candidate identifiers, utility scores, group labels, and current ordering.\n"
        "- filter_candidates: Keep or drop explicit candidate ids from the working set.\n"
        "- rerank_utility: Sort the working list by deterministic utility score.\n"
        "- rerank_by_group_target: Deterministically reorder the current working candidates toward the "
        "task's stated group target. This tool cannot add items outside the current working set.\n"
        "- check_utility: Report utility metrics for the current top-K.\n"
        "- check_group_statistics: Report group counts/exposure and structural information about whether "
        "the current working set can satisfy the task's stated group requirement.\n"
        "- verify_constraints: Check whether the current recommendation satisfies the current task's "
        "required constraints. This does NOT submit the recommendation.\n"
        "- finish: Submit the current Top-K recommendation. THIS ends the episode. You must call finish "
        "exactly once when you believe all required task constraints are satisfied.\n"
        "\n"
        "<policy>\n"
        "1. Satisfy every constraint stated in the task before finishing.\n"
        "2. If the current working candidates cannot satisfy the constraints, use tools to expand or "
        "repair the working set before finishing.\n"
        "3. Do not invent items outside the tool-provided universe.\n"
        "4. Prefer consequential state-changing tools over repeating no-op checks.\n"
        "5. finish is the only terminal action.\n"
        "</policy>\n"
        "\n"
        "A current recommendation exists at every step as the current top-K of the working list.\n"
    )
