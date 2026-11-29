"""CLI smoke tests (no LLM)."""

from __future__ import annotations

from pathlib import Path

from agentfairbench.cli import main

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"


def test_validate_cli(tmp_path):
    if not SCENARIOS.exists():
        return
    out = tmp_path / "validation.json"
    rc = main(["validate", "--scenarios", str(SCENARIOS), "--output", str(out)])
    assert rc == 0
    assert out.exists()
