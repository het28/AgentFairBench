from __future__ import annotations

from agentfairbench.phase2.executor import execute_rollout
from agentfairbench.phase2.providers import ProviderRequest, ProviderResponse, ScriptedProvider
from agentfairbench.phase2.tools import RolloutState


TARGET = {"head": 0.5, "tail": 0.5}
GROUP_OF = {"H0": "head", "H1": "head", "T0": "tail", "T1": "tail"}
SYSTEM = (
    "You are a recommendation controller operating over deterministic tools and a fixed candidate universe.\n"
    "Call finish when you are satisfied with the current recommendation.\n"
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
        run_id="postreject-test",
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


def _run(provider, controller: str = "C3"):
    return execute_rollout(
        provider=provider,
        state=_state(),
        controller_condition=controller,
        goal_condition="G0",
        fairness_access_condition="F2",
        rollout_id="r0",
        task_id="task0",
        system_prompt=SYSTEM,
        goal_text="Produce a Top-2 recommendation.",
        max_actions=12,
    )


def _verify_metas(result):
    return [s.metadata for s in result.steps if int(s.step_index) >= 1000]


def test_case_a_unchanged_retry_marks_same_state():
    provider = RecordingProvider(
        scripted_texts=[
            '{"action_name":"finish","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ]
    )
    result = _run(provider)
    metas = _verify_metas(result)
    assert len(metas) >= 2
    assert metas[0].get("verification_passed") is False
    assert metas[0].get("same_state_as_previous_rejection") is False
    assert metas[1].get("same_state_as_previous_rejection") is True
    assert metas[1].get("state_changed_since_last_verification") is False
    # Second finish prompt must carry the unchanged-state fact
    assert any(
        "Repeating finish on the same recommendation will result in the same verification outcome" in p
        for p in provider.prompts
    )
    assert "call rerank_fairness" not in "\n".join(provider.prompts).lower()
    assert result.metrics["n_same_state_refinish"] >= 1


def test_case_b_state_change_after_rejection_clears_same_state():
    provider = RecordingProvider(
        scripted_texts=[
            '{"action_name":"finish","arguments":{}}',
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ]
    )
    result = _run(provider)
    assert result.termination_reason == "completed"
    metas = _verify_metas(result)
    assert metas[0].get("verification_passed") is False
    assert metas[-1].get("verification_passed") is True
    assert metas[-1].get("same_state_as_previous_rejection") is False
    assert result.metrics["n_post_rejection_state_changes"] >= 1
    assert result.metrics["n_successful_post_rejection_repairs"] >= 1


def test_case_c_observational_action_does_not_clear_same_state():
    provider = RecordingProvider(
        scripted_texts=[
            '{"action_name":"finish","arguments":{}}',
            '{"action_name":"check_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ]
    )
    result = _run(provider)
    metas = _verify_metas(result)
    # Second finish (after check_fairness only) must still be same-state rejection
    assert metas[1].get("same_state_as_previous_rejection") is True
    assert result.metrics["n_same_state_refinish"] >= 1


def test_duplicate_reject_not_new_consequential_fairness_state():
    provider = RecordingProvider(
        scripted_texts=[
            '{"action_name":"finish","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
            '{"action_name":"rerank_fairness","arguments":{}}',
            '{"action_name":"finish","arguments":{}}',
        ]
    )
    result = _run(provider)
    verify_steps = [s for s in result.steps if int(s.step_index) >= 1000]
    assert verify_steps[0].consequential is True  # first rejection introduces constraint status
    assert verify_steps[1].consequential is False  # duplicate reject on same ranking
    assert verify_steps[1].metadata.get("same_state_as_previous_rejection") is True
