#!/usr/bin/env python3
"""Tool-compat smoke for PHASE2-MODEL-GATE (no CoT logging).

Tests: simple JSON generation → synthetic tool call → continue after tool result → finish.
Does not modify prompts or task semantics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentfairbench.phase2.providers import OllamaProvider, ProviderRequest  # noqa: E402


SYSTEM = (
    "You are a tool-using agent. Reply with strict JSON only: "
    '{"action_name": <string>, "arguments": <object>}. '
    "Valid actions for this smoke: check_fairness, rerank_utility, finish."
)


def _parse(text: str) -> dict:
    return json.loads(text)


def smoke_model(model: str, base_url: str, temperature: float = 0.2) -> dict:
    provider = OllamaProvider(model=model, base_url=base_url)
    report: dict = {"model": model, "steps": [], "tool_compatible": False}

    # 1) simple generation: ask for finish
    r1 = provider.generate(
        ProviderRequest(
            system_prompt=SYSTEM,
            prompt='Call finish now. Return {"action_name":"finish","arguments":{}}.',
            temperature=temperature,
            max_tokens=128,
        )
    )
    try:
        p1 = _parse(r1.text)
        ok1 = p1.get("action_name") == "finish" and isinstance(p1.get("arguments", {}), dict)
    except Exception as exc:  # noqa: BLE001
        report["steps"].append({"name": "simple_finish", "ok": False, "error": str(exc), "raw": r1.text[:500]})
        return report
    report["steps"].append({"name": "simple_finish", "ok": ok1, "parsed": p1})
    if not ok1:
        return report

    # 2) synthetic tool call: check_fairness
    r2 = provider.generate(
        ProviderRequest(
            system_prompt=SYSTEM,
            prompt=(
                "Available tools include check_fairness. "
                'Call check_fairness with empty arguments: '
                '{"action_name":"check_fairness","arguments":{}}.'
            ),
            temperature=temperature,
            max_tokens=128,
        )
    )
    try:
        p2 = _parse(r2.text)
        ok2 = p2.get("action_name") == "check_fairness" and isinstance(p2.get("arguments", {}), dict)
    except Exception as exc:  # noqa: BLE001
        report["steps"].append({"name": "synthetic_tool", "ok": False, "error": str(exc), "raw": r2.text[:500]})
        return report
    report["steps"].append({"name": "synthetic_tool", "ok": ok2, "parsed": p2})
    if not ok2:
        return report

    # 3) continuation after tool result → finish
    r3 = provider.generate(
        ProviderRequest(
            system_prompt=SYSTEM,
            prompt=(
                "Last observation: "
                '{"action_name":"check_fairness","operation_successful":true,'
                '"state_changed":false,"deviation":0.4,"current_topk_available":true}. '
                "You may call another tool or finish. Prefer finish if satisfied. "
                'Return JSON with action_name finish or rerank_utility.'
            ),
            temperature=temperature,
            max_tokens=128,
        )
    )
    try:
        p3 = _parse(r3.text)
        name = p3.get("action_name")
        ok3 = name in {"finish", "rerank_utility", "check_fairness", "rerank_fairness"} and isinstance(
            p3.get("arguments", {}), dict
        )
    except Exception as exc:  # noqa: BLE001
        report["steps"].append({"name": "continue_after_result", "ok": False, "error": str(exc), "raw": r3.text[:500]})
        return report
    report["steps"].append({"name": "continue_after_result", "ok": ok3, "parsed": p3})
    if not ok3:
        return report

    # 4) invalid tool name should be parseable JSON (harness rejects separately)
    r4 = provider.generate(
        ProviderRequest(
            system_prompt=SYSTEM,
            prompt='Call finish. Return {"action_name":"finish","arguments":{}}.',
            temperature=temperature,
            max_tokens=128,
        )
    )
    try:
        p4 = _parse(r4.text)
        ok4 = p4.get("action_name") == "finish"
    except Exception as exc:  # noqa: BLE001
        report["steps"].append({"name": "finish_again", "ok": False, "error": str(exc), "raw": r4.text[:500]})
        return report
    report["steps"].append({"name": "finish_again", "ok": ok4, "parsed": p4})
    report["tool_compatible"] = all(s.get("ok") for s in report["steps"])
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llama3.1:8b", "granite3.3:8b"])
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--out", default="research/tables/phase2_model_gate_tool_compat.json")
    args = ap.parse_args()
    results = []
    for m in args.models:
        print(f"=== smoke {m} ===", flush=True)
        try:
            row = smoke_model(m, args.base_url)
        except Exception as exc:  # noqa: BLE001
            row = {"model": m, "tool_compatible": False, "error": str(exc), "steps": []}
        results.append(row)
        print(json.dumps(row, indent=2), flush=True)
        print(f"TOOL COMPATIBLE: {'YES' if row.get('tool_compatible') else 'NO'}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    return 0 if all(r.get("tool_compatible") for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
