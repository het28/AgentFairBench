"""Catalog accessors over challenge / RecBole candidate dumps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Union

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.benchmark.challenges.validate import validate_scenario


def load_scenarios(path: Union[Path, str]) -> list[ChallengeScenario]:
    p = Path(path)
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return [ChallengeScenario.from_record(r) for r in rows]


def load_scenarios_by_id(path: Union[Path, str], scenario_ids: Iterable[str]) -> list[ChallengeScenario]:
    wanted = set(scenario_ids)
    scenarios = [s for s in load_scenarios(path) if s.scenario_id in wanted]
    missing = wanted - {s.scenario_id for s in scenarios}
    if missing:
        raise SystemExit(f"missing scenarios: {sorted(missing)}")
    # preserve requested order
    by = {s.scenario_id: s for s in scenarios}
    return [by[i] for i in scenario_ids]


def validate_all(scenarios: List[ChallengeScenario]) -> list[dict]:
    return [validate_scenario(s) for s in scenarios]
