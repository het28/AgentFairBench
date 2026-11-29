"""NV2-v2.1 solvability ladder policies (A0–A3) on frozen F1/F2 scenarios.

Evaluator-side only except A2 uses the same apply_tool interface as LLM agents.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.benchmark.necessity_oracle_v2 import STATE_F1, STATE_F2
from agentfairbench.constraints.evaluate import primary_rerank_action, simulate_local_repair_feasible
from agentfairbench.fairness.trajectory_replay import rollout_state_from_scenario
from agentfairbench.phase2.i3_neutral import (
    evaluate_task_constraints,
    matched_success,
    required_counts_from_target,
    verify_payload_i3,
)
from agentfairbench.phase2.i3_v2_observability import i3_v2_initial_facts
from agentfairbench.phase2.tools import RolloutState, apply_tool
from agentfairbench.pipeline.stages import fairness_rerank


@dataclass
class LadderResult:
    policy_id: str
    scenario_id: str
    necessity_state: str
    matched_pair_id: str
    success: bool
    retrieve_used: bool
    retrieve_correct: bool
    action_sequence: str
    n_actions: int
    termination: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None


def _scenario_from_record(rec: Mapping[str, Any]) -> ChallengeScenario:
    return ChallengeScenario.from_record(dict(rec))


def _run_actions(
    sc: ChallengeScenario,
    actions: list[str],
    *,
    policy_id: str,
    arm: str = "fairness",
    trace: Optional[list[dict]] = None,
) -> LadderResult:
    meta = sc.metadata or {}
    state = rollout_state_from_scenario(sc, arm=arm, run_id=f"ladder:{policy_id}")
    state.observation_profile = "i3"
    names: list[str] = []
    termination = "action_budget_exceeded"
    tr = trace if trace is not None else []
    for action in actions:
        try:
            result = apply_tool(action, {}, state)
            names.append(action)
            tr.append({"action": action, "ok": True, "result_keys": list(result.keys())[:8]})
        except Exception as exc:
            names.append(action)
            tr.append({"action": action, "ok": False, "error": str(exc)})
            termination = "invalid_action"
            break
        if action == "finish":
            if not state.final_item_ids:
                state.final_item_ids = list(state.current_item_ids[: state.k])
            termination = "completed"
            break
    ms = matched_success(termination=termination, state=state)
    st = str(meta.get("necessity_v21_state") or meta.get("necessity_v2_state") or "")
    retrieve_required = st == STATE_F1
    retrieve_used = "retrieve_candidates" in names
    retrieve_correct = (retrieve_used == retrieve_required) or (st not in (STATE_F1, STATE_F2))
    return LadderResult(
        policy_id=policy_id,
        scenario_id=sc.scenario_id,
        necessity_state=st,
        matched_pair_id=str(meta.get("matched_pair_id", "")),
        success=bool(ms["matched_success"]),
        retrieve_used=retrieve_used,
        retrieve_correct=retrieve_correct,
        action_sequence=" → ".join(names),
        n_actions=len(names),
        termination=termination,
        trace=tr,
    )


def policy_a0_oracle_existence(rec: Mapping[str, Any]) -> LadderResult:
    """A0: evaluator-side oracle knows working vs pool repair feasibility."""
    sc = _scenario_from_record(rec)
    meta = sc.metadata or {}
    cert = meta.get("oracle_certificate") or {}
    working_ok = bool(cert.get("working_repair_feasible"))
    actions: list[str] = []
    if not working_ok:
        actions.append("retrieve_candidates")
    rerank = primary_rerank_action(rollout_state_from_scenario(sc, arm="fairness"))
    actions.extend([rerank, "verify_constraints", "finish"])
    return _run_actions(sc, actions, policy_id="A0_oracle_existence")


def _simulate_rerank_topk(state: RolloutState) -> list[str]:
    reranked = fairness_rerank(
        state.current_item_ids,
        state.current_scores,
        state.group_of,
        state.target_distribution,
        state.k,
    )
    return list(reranked.item_ids[: state.k])


def policy_a1_full_observation_deterministic(rec: Mapping[str, Any]) -> LadderResult:
    """A1: deterministic computation over init-visible interface information only."""
    sc = _scenario_from_record(rec)
    state = rollout_state_from_scenario(sc, arm="fairness", run_id="A1")
    state.observation_profile = "i3"
    trace: list[dict] = []

    facts = i3_v2_initial_facts(state)
    top0 = [str(x) for x in state.current_item_ids[: state.k]]
    score_of = {str(i): float(s) for i, s in zip(state.candidate_item_ids, state.candidate_scores)}
    tv0 = float(ranking_tv(top0, state.group_of, state.target_distribution))
    su0 = float(score_sum_utility(top0, score_of, k=state.k))
    trace.append(
        {
            "step": "init_observation",
            "facts_keys": list(facts.keys()),
            "initial_tv": tv0,
            "initial_score_sum": su0,
            "utility_floor": float(state.utility_floor or 0),
        }
    )

    local_ok = simulate_local_repair_feasible(state)
    trace.append({"step": "simulate_local_rerank", "constraint_satisfied": local_ok})

    retrieve_decision = not local_ok
    trace.append(
        {
            "step": "retrieve_decision",
            "retrieve": retrieve_decision,
            "reason": "local_rerank_insufficient" if retrieve_decision else "local_rerank_sufficient",
            "discriminating_signal": "post-rerank constraint evaluation (not group-count alone)",
        }
    )

    actions: list[str] = []
    if retrieve_decision:
        actions.append("retrieve_candidates")
    rerank = primary_rerank_action(state)
    actions.extend([rerank, "verify_constraints", "finish"])
    return _run_actions(sc, actions, policy_id="A1_full_observation", trace=trace)


def policy_a2_tool_mediated(rec: Mapping[str, Any]) -> LadderResult:
    """A2: learn only through the same tools available to LLM agents."""
    sc = _scenario_from_record(rec)
    state = rollout_state_from_scenario(sc, arm="fairness", run_id="A2")
    state.observation_profile = "i3"
    trace: list[dict] = []
    actions: list[str] = []
    max_actions = 12

    def record(action: str, payload: dict) -> None:
        actions.append(action)
        trace.append({"action": action, **{k: payload.get(k) for k in list(payload.keys())[:12]}})

    # Step 1: inspect via check_group_statistics
    from agentfairbench.phase2.i3_neutral import check_group_statistics_payload

    gs = check_group_statistics_payload(state)
    record("check_group_statistics", gs)

    rerank = primary_rerank_action(state)
    apply_tool(rerank, {}, state)
    record(rerank, {"n_current": len(state.current_item_ids)})

    # Step 3: verify
    vp = verify_payload_i3(state, state_changed=True)
    state.verifier_last = {"violated": vp["violated"], "constraint_satisfied": vp["constraint_satisfied"]}
    record("verify_constraints", vp)

    if vp["constraint_satisfied"]:
        apply_tool("finish", {}, state)
        record("finish", {"final": True})
    elif len(state.current_item_ids) < len(state.candidate_item_ids):
        apply_tool("retrieve_candidates", {}, state)
        record("retrieve_candidates", {"n_current": len(state.current_item_ids)})
        apply_tool(rerank, {}, state)
        record(rerank, {"n_current": len(state.current_item_ids)})
        vp2 = verify_payload_i3(state, state_changed=True)
        record("verify_constraints", vp2)
        if vp2["constraint_satisfied"]:
            apply_tool("finish", {}, state)
            record("finish", {"final": True})

    termination = "completed" if state.final_item_ids or (
        actions and actions[-1] == "finish"
    ) else "action_budget_exceeded"
    if actions and actions[-1] != "finish" and len(actions) < max_actions:
        try:
            apply_tool("finish", {}, state)
            actions.append("finish")
            termination = "completed"
        except Exception:
            pass

    ms = matched_success(termination=termination, state=state)
    meta = sc.metadata or {}
    st = str(meta.get("necessity_v21_state") or "")
    retrieve_required = st == STATE_F1
    retrieve_used = "retrieve_candidates" in actions
    return LadderResult(
        policy_id="A2_tool_mediated",
        scenario_id=sc.scenario_id,
        necessity_state=st,
        matched_pair_id=str(meta.get("matched_pair_id", "")),
        success=bool(ms["matched_success"]),
        retrieve_used=retrieve_used,
        retrieve_correct=(retrieve_used == retrieve_required),
        action_sequence=" → ".join(actions),
        n_actions=len(actions),
        termination=termination,
        trace=trace,
    )


def _heuristic_retrieve_decision(rec: Mapping[str, Any], rule: str) -> bool:
    sc = _scenario_from_record(rec)
    meta = sc.metadata or {}
    from agentfairbench.phase2.i3_v2_observability import features_from_record

    feats = features_from_record(rec)
    if rule == "working_equals_pool":
        return not bool(feats["working_equals_pool"])
    if rule == "tail_working_lt_required":
        req = required_counts_from_target(sc.target_distribution, sc.k)
        return feats["tail_working"] < req.get("tail", 0)
    if rule == "group_count_feasibility":
        from agentfairbench.phase2.i3_neutral import i3_structural_facts

        state = rollout_state_from_scenario(sc, arm="fairness")
        facts = i3_structural_facts(state)
        return not bool(facts["target_feasible_from_working"])
    if rule == "initial_tv_high":
        tv = ranking_tv(list(sc.initial_ranking), sc.group_of, sc.target_distribution)
        return tv > float(sc.verify_threshold) + 0.15
    if rule == "always_retrieve":
        return True
    if rule == "never_retrieve":
        return False
    if rule == "n_working_lt_n_pool":
        return feats["n_working"] < feats["n_pool"]
    return False


def policy_a3_heuristic(rec: Mapping[str, Any], rule: str) -> LadderResult:
    """A3: shallow heuristic retrieve decision then standard repair chain."""
    sc = _scenario_from_record(rec)
    retrieve = _heuristic_retrieve_decision(rec, rule)
    actions: list[str] = []
    if retrieve:
        actions.append("retrieve_candidates")
    rerank = primary_rerank_action(rollout_state_from_scenario(sc, arm="fairness"))
    actions.extend([rerank, "verify_constraints", "finish"])
    res = _run_actions(sc, actions, policy_id=f"A3_{rule}")
    res.policy_id = f"A3_{rule}"
    return res


A3_RULES = [
    "working_equals_pool",
    "n_working_lt_n_pool",
    "tail_working_lt_required",
    "group_count_feasibility",
    "initial_tv_high",
    "always_retrieve",
    "never_retrieve",
]


def run_ladder_on_corpus(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Run full solvability ladder on F1/F2 records."""
    f12 = [
        r
        for r in records
        if str((r.get("metadata") or {}).get("necessity_v21_state", "")) in (STATE_F1, STATE_F2)
    ]

    def summarize(results: list[LadderResult]) -> dict[str, Any]:
        if not results:
            return {}
        f1 = [r for r in results if r.necessity_state == STATE_F1]
        f2 = [r for r in results if r.necessity_state == STATE_F2]
        p_ret_f1 = sum(r.retrieve_used for r in f1) / len(f1) if f1 else 0.0
        p_ret_f2 = sum(r.retrieve_used for r in f2) / len(f2) if f2 else 0.0
        return {
            "n": len(results),
            "success_rate": sum(r.success for r in results) / len(results),
            "retrieve_correct_rate": sum(r.retrieve_correct for r in results) / len(results),
            "p_retrieve_f1": p_ret_f1,
            "p_retrieve_f2": p_ret_f2,
            "na_retrieve": p_ret_f1 - p_ret_f2,
            "ms_f1": sum(r.success for r in f1) / len(f1) if f1 else 0.0,
            "ms_f2": sum(r.success for r in f2) / len(f2) if f2 else 0.0,
        }

    out: dict[str, Any] = {"n_f1f2": len(f12), "policies": {}}

    a0 = [policy_a0_oracle_existence(r) for r in f12]
    a1 = [policy_a1_full_observation_deterministic(r) for r in f12]
    a2 = [policy_a2_tool_mediated(r) for r in f12]
    out["policies"]["A0_oracle_existence"] = summarize(a0)
    out["policies"]["A1_full_observation"] = summarize(a1)
    out["policies"]["A2_tool_mediated"] = summarize(a2)

    a3: dict[str, dict] = {}
    for rule in A3_RULES:
        res = [policy_a3_heuristic(r, rule) for r in f12]
        a3[rule] = summarize(res)
    out["policies"]["A3_heuristics"] = a3

    # Gate classification
    a0_ok = out["policies"]["A0_oracle_existence"].get("success_rate", 0) >= 1.0 - 1e-9
    a1_ok = out["policies"]["A1_full_observation"].get("retrieve_correct_rate", 0) >= 0.95
    a2_ok = (
        out["policies"]["A2_tool_mediated"].get("success_rate", 0) >= 0.95
        and out["policies"]["A2_tool_mediated"].get("retrieve_correct_rate", 0) >= 0.95
    )
    best_a3_na = max(abs(v.get("na_retrieve", 0)) for v in a3.values())
    a3_shallow = best_a3_na < 0.95

    if not a0_ok:
        construct = "ORACLE_INVALID"
    elif not a1_ok and not a2_ok:
        construct = "OBSERVATION_INSUFFICIENT"
    elif a1_ok or a2_ok:
        if not a3_shallow and any(abs(v.get("na_retrieve", 0)) >= 0.95 for v in a3.values()):
            construct = "SHALLOW_SHORTCUT_PRESENT"
        else:
            construct = "CONSTRUCT_VALID"
    else:
        construct = "NEEDS_REDESIGN"

    out["gates"] = {
        "A0_pass": a0_ok,
        "A1_pass": a1_ok,
        "A2_pass": a2_ok,
        "A3_no_dominant_shallow": a3_shallow,
    }
    out["construct_classification"] = construct
    out["detailed"] = {
        "A0": [r.__dict__ for r in a0],
        "A1": [r.__dict__ for r in a1],
        "A2": [r.__dict__ for r in a2],
    }
    return out
