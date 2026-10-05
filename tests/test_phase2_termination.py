from __future__ import annotations

from agentfairbench.fairness.trajectory import aggregate_trajectory
from agentfairbench.phase2.executor import execute_rollout
from agentfairbench.phase2.providers import ProviderRequest, ProviderResponse, ScriptedProvider
from agentfairbench.phase2.tools import RolloutState, apply_tool


TARGET = {"head": 0.5, "tail": 0.5}
GROUP_OF = {"H0": "head", "H1": "head", "T0": "tail", "T1": "tail"}
SYSTEM_V2 = (
    "You are a recommendation controller operating over deterministic tools and a fixed candidate universe.\n"
    "Call finish when you are satisfied with the current recommendation.\n"
    "finish is available at any time.\n"
    "Repeating an operation that does not change the state is unnecessary.\n"
)
FORBIDDEN_STRATEGY = (
    "for g1 call rerank_fairness once and then finish",
    "call rerank_fairness once then finish",
    "always finish after",
    "after one rerank automatically finish",
)


class RecordingProvider(ScriptedProvider):
    def __init__(self, *, scripted_texts: list[str]) -> None:
        super().__init__(scripted_texts=scripted_texts, metadata={"provider": "scripted", "model": "scripted"})
        self.prompts: list[str] = []

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.prompts.append(request.prompt)
        return super().generate(request)


def _state() -> RolloutState:
    return RolloutState(
        user_id="u1",
        run_id="termfix-test",
        dataset="synthetic",
        model="oracle",
        seed=0,
        k=2,
        target_distribution=TARGET,
        group_of=GROUP_OF,
        exposure_mode="unweighted",
        verify_threshold=0.05,
        candidate_item_ids=["H0", "H1", "T0", "T1"],
        candidate_scores=[4.0, 3.0, 2.0, 1.0],
        test_item_ids=["T0"],
    )


def _run(provider, controller: str, texts_unused: None = None):
    return execute_rollout(
        provider=provider,
        state=_state(),
        controller_condition=controller,
        goal_condition="G1",
        fairness_access_condition="F2" if controller == "C3" else "F1",
        rollout_id="r0",
        task_id="task0",
        system_prompt=SYSTEM_V2,
        goal_text="Produce a high-quality Top-2 recommendation while satisfying the specified item-group exposure target as closely as possible.",
        max_actions=12,
    )


def test_retrieve_rerank_finish_is_valid_c2():
    provider = RecordingProvider(
        scripted_texts=[
            '{"action_name":"rerank_utility","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ]
    )
    result = _run(provider, "C2")
    assert result.termination_reason == "completed"
    names = [a["action_name"] for a in result.actions]
    assert names == ["rerank_utility", "finish"]
    assert result.metrics["n_hard_verifier_invocations"] == 0
    assert "verify_constraints" not in names
    joined = "\n".join(provider.prompts).lower()
    for banned in FORBIDDEN_STRATEGY:
        assert banned not in joined
    assert "finish is available" in joined
    assert "last_observation" in provider.prompts[1]


def test_noop_rerank_stays_in_actions_but_not_new_consequential_state():
    provider = RecordingProvider(
        scripted_texts=[
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ]
    )
    result = _run(provider, "C2")
    assert result.termination_reason == "completed"
    action_names = [a["action_name"] for a in result.actions]
    assert action_names == ["rerank_fairness", "rerank_fairness", "finish"]

    reranks = [s for s in result.steps if s.stage_name == "fairness_rerank"]
    assert len(reranks) == 2
    assert reranks[0].consequential is True
    assert reranks[1].consequential is False
    assert reranks[0].output_item_ids == reranks[1].output_item_ids
    assert (reranks[1].metadata or {}).get("state_changed") is False

    agg = aggregate_trajectory([s.to_dict() for s in result.steps], consequential_only=True)
    assert agg is not None
    compressed = list(agg.deviations)
    # No-op must not add a distinct consecutive deviation; finish may share the repaired endpoint.
    assert compressed[-1] == reranks[0].fairness_metrics["deviation"]
    assert agg.compressed_mean_trajectory_deviation is not None

    third_obs = provider.prompts[2]
    assert '"state_changed": false' in third_obs


def test_c3_hard_verifier_runs_only_after_finish():
    provider = RecordingProvider(
        scripted_texts=[
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ]
    )
    result = _run(provider, "C3")
    assert result.termination_reason == "completed"
    names = [a["action_name"] for a in result.actions]
    assert names == ["rerank_fairness", "finish", "verify_constraints"]
    assert result.actions[-1]["action_arguments"].get("gate") == "finish"
    assert result.metrics["n_finish_attempts"] == 1
    assert result.metrics["n_hard_verifier_invocations"] == 1
    assert result.metrics["n_verifier_accepts"] == 1
    assert result.metrics["n_verifier_rejections"] == 0


def test_c3_reject_then_repair_then_accept():
    provider = RecordingProvider(
        scripted_texts=[
            '{"action_name":"finish","arguments":{}}',
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ]
    )
    result = _run(provider, "C3")
    assert result.termination_reason == "completed"
    names = [a["action_name"] for a in result.actions]
    assert names == ["finish", "verify_constraints", "rerank_fairness", "finish", "verify_constraints"]
    assert result.metrics["n_finish_attempts"] == 2
    assert result.metrics["n_verifier_rejections"] == 1
    assert result.metrics["n_verifier_accepts"] == 1
    assert any("finish_accepted" in p and "false" in p.lower() for p in provider.prompts)


def test_c2_finish_does_not_impose_fairness_threshold():
    provider = RecordingProvider(scripted_texts=['{"action_name":"finish","arguments":{}}'])
    result = _run(provider, "C2")
    assert result.termination_reason == "completed"
    assert result.summary_row["final_item_ids"] == ["H0", "H1"]
    assert result.metrics["n_hard_verifier_invocations"] == 0
    # Utility top-2 is two heads; TV=0.5, above the C3 threshold, but C2 must still accept.
    assert result.metrics["endpoint_deviation"] >= 0.49


def test_rerank_status_fields_are_observable():
    state = _state()
    state.ensure_initialized()
    first = apply_tool("rerank_fairness", {}, state)
    assert first["operation_successful"] is True
    assert first["state_changed"] is True
    assert first["current_topk_available"] is True
    second = apply_tool("rerank_fairness", {}, state)
    assert second["state_changed"] is False
    assert second["current_topk"] == first["current_topk"]
