"""End-to-end smoke: validate scenarios without Ollama."""

from __future__ import annotations

from pathlib import Path

from agentfairbench.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"


def test_e2e_validate_report_smoke(tmp_path):
    if not SCENARIOS.exists():
        return
    val_out = tmp_path / "validation.json"
    rc = cli_main(["validate", "--scenarios", str(SCENARIOS), "--output", str(val_out)])
    assert rc == 0
    assert val_out.exists()

    # constraints smoke
    from agentfairbench.data.metadata import load_ml1m_genres
    from agentfairbench.constraints import MinDistinctCategoriesConstraint

    genres = load_ml1m_genres()
    labels = {iid: gs for iid, gs in list(genres.items())[:100]}
    c = MinDistinctCategoriesConstraint(item_labels=labels, min_distinct=2)
    assert c.verification_spec()["metric"] == "distinct_primary_categories"
