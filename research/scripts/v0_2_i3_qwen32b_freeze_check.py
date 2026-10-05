#!/usr/bin/env python3
"""Pre-run I3 freeze check for Qwen3-32B scale probe. Exit 1 on mismatch."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.i3_neutral import (
    INTERFACE_ID,
    OBSERVATION_SCHEMA_VERSION,
    PROMPT_VERSION,
    TOOL_SCHEMA_VERSION,
    VERIFIER_VERSION,
    tool_schema_hash,
)
from agentfairbench.phase2.tools import tool_specs
from agentfairbench.utils.io import load_yaml

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "validation.json"
XM = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "crossmodel_micro" / "run_config.json"
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "ordinary_exact_count_scenarios.jsonl"
FAIR = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "fairness_matched_scenarios.jsonl"
SYS = ROOT / "configs/prompts/system_v03_i3_neutral.yaml"
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "qwen32b_scale_probe"


def main() -> int:
    errors: list[str] = []
    val = json.loads(VAL.read_text())
    xm = json.loads(XM.read_text())

    h = tool_schema_hash(tool_specs(variant="v03_i3_neutral"))
    if h != val["tool_schema_hash"]:
        errors.append(f"tool hash mismatch: {h} vs {val['tool_schema_hash']}")
    if xm["max_actions"] != 12 or val.get("max_actions_dev") != 12:
        errors.append("budget != 12")
    if xm["interface"] != "I3-neutral" or val["interface_id"] != INTERFACE_ID:
        errors.append("interface id mismatch")
    if xm["ordinary_ids"] != [s.scenario_id for s in load_scenarios(ORD)]:
        errors.append("ordinary scenario id mismatch")
    if xm["fairness_ids"] != [s.scenario_id for s in load_scenarios(FAIR)]:
        errors.append("fairness scenario id mismatch")

    # Pair identity
    ords = load_scenarios(ORD)
    fairs = {s.scenario_id: s for s in load_scenarios(FAIR)}
    for o in ords:
        fid = (o.metadata or {})["matched_fairness_scenario_id"]
        f = fairs[fid]
        if o.candidate_item_ids != f.candidate_item_ids or o.initial_item_ids != f.initial_item_ids:
            errors.append(f"pool/working mismatch for {fid}")
        if o.group_of != f.group_of or o.k != f.k or o.utility_floor != f.utility_floor:
            errors.append(f"group/k/utility mismatch for {fid}")

    sys_hash = hashlib.sha256(SYS.read_bytes()).hexdigest()
    expected_sys16 = val.get("system_prompt_sha256_16")
    if expected_sys16 and sys_hash[:16] != expected_sys16:
        errors.append(f"system prompt hash mismatch: {sys_hash[:16]} vs {expected_sys16}")

    report = {
        "pass": len(errors) == 0,
        "errors": errors,
        "tool_schema_hash": h,
        "system_prompt_sha256": sys_hash,
        "system_prompt_sha256_16": sys_hash[:16],
        "prompt_version": PROMPT_VERSION,
        "tool_schema_version": TOOL_SCHEMA_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "interface_id": INTERFACE_ID,
        "max_actions": 12,
        "ordinary_ids": xm["ordinary_ids"],
        "fairness_ids": xm["fairness_ids"],
        "frozen_crossmodel_experiment": "V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "i3_freeze_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
