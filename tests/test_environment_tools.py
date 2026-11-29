"""Environment wrapper tests."""

from agentfairbench.environment import available_tool_names, tool_specs


def test_retrieve_candidates_registered():
    names = available_tool_names()
    assert "retrieve_candidates" in names
    assert "rerank_fairness" in names
    assert "finish" in names
    assert len(tool_specs()) >= 8
