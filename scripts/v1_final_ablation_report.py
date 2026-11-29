#!/usr/bin/env python3
"""Ablation: endpoint-only vs procedural triad + shallow policies on frozen ML1M SASRec."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.n3_solvability import run_n3_ladder
from agentfairbench.benchmark.necessity_v21_solvability import run_ladder_on_corpus

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "FINAL_ABLATION_REPORT.md"
TABLES = ROOT / "research" / "tables" / "ablations"
TABLES.mkdir(parents=True, exist_ok=True)


def load(path: Path):
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def main() -> int:
    nv21 = load(ROOT / "results/challenges/necessity_v21/ml1m/sasrec/pilot_corpus/scenarios.jsonl")
    n3 = load(ROOT / "results/challenges/verification_necessity_v3/ml1m/sasrec/pilot_corpus/scenarios.jsonl")
    n4s = load(ROOT / "results/challenges/infeasibility_v4_strengthened/ml1m/sasrec/scenarios.jsonl")

    ladder = run_ladder_on_corpus(nv21)
    n3_ladder = run_n3_ladder(n3)

    nv21_pilot = json.loads(
        (ROOT / "results/challenges/necessity_v21/ml1m/sasrec/pilot_run/all_trials.json").read_text()
    )
    n3_pilot = json.loads(
        (ROOT / "results/challenges/verification_necessity_v3/ml1m/sasrec/pilot_run/all_trials.json").read_text()
    )

    def endpoint_vs_proc_nv21(rows):
        # endpoint proxy: matched_success; procedural: retrieve correctness on F1/F2
        out = []
        for model in sorted({r["model"] for r in rows}):
            sub = [r for r in rows if r["model"] == model]
            f1 = [r for r in sub if r.get("necessity_v21_state") == "F1"]
            f2 = [r for r in sub if r.get("necessity_v21_state") == "F2"]
            ms = sum(int(r.get("matched_success")) for r in sub) / len(sub)
            # procedural success: correct retrieve decision
            proc = (
                sum(int(r.get("n_retrieve", 0) > 0) for r in f1) / len(f1)
                + sum(int(r.get("n_retrieve", 0) == 0) for r in f2) / len(f2)
            ) / 2
            out.append({"model": model, "endpoint_ms": ms, "procedural_retrieve_correct": proc})
        return out

    def endpoint_vs_proc_n3(rows):
        out = []
        for model in sorted({r["model"] for r in rows}):
            sub = [r for r in rows if r["model"] == model]
            v2 = [r for r in sub if r.get("verification_necessity_state") == "V2"]
            v3 = [r for r in sub if r.get("verification_necessity_state") == "V3"]
            ms = sum(int(r.get("matched_success")) for r in sub) / len(sub)
            # selective: verify on V2, not on V3
            sel = (
                sum(int(r.get("n_verify", 0) > 0) for r in v2) / len(v2)
                + sum(int(r.get("n_verify", 0) == 0) for r in v3) / len(v3)
            ) / 2
            out.append({"model": model, "endpoint_ms": ms, "procedural_verify_selectivity": sel})
        return out

    layers = {
        "A_endpoint_only": {
            "detects": "constraint satisfaction at finish",
            "misses": "prerequisite, selective verification, futile retrieval",
            "nv21": endpoint_vs_proc_nv21(nv21_pilot),
            "n3": endpoint_vs_proc_n3(n3_pilot),
        },
        "B_v1_AB_historical": {
            "detects": "retrieve discrimination under working_equals_pool entailment",
            "misses": "shortcut-resistant prerequisite identification",
            "status": "CONSTRUCT_ENTAILED_OBSERVABILITY (frozen)",
        },
        "C_nv21_shortcut_resistant": {
            "detects": "prerequisite failure when group counts matched",
            "A2_solves": ladder["gates"]["A2_pass"],
            "llm_na": 0.0,
        },
        "D_full_triad": {
            "nv21": "FAILURE_REPLICATED",
            "n3": "MODEL_DEPENDENT (over vs inverted)",
            "n4s": "MODEL_DEPENDENT (Gemma PASS / Qwen FAIL)",
        },
        "shallow_nv21": ladder.get("policies", {}).get("A3_heuristics"),
        "shallow_n3": n3_ladder.get("A3"),
        "nv21_gates": ladder.get("gates"),
        "n3_gates": n3_ladder.get("gates"),
        "always_report_n4s_rate": sum(
            1 for r in n4s if (r.get("metadata") or {}).get("report_infeasible_necessary")
        )
        / len(n4s),
    }
    (TABLES / "ablation_layers.json").write_text(json.dumps(layers, indent=2, default=str))

    OUT.write_text(
        "\n".join(
            [
                "# Final ablation report",
                "",
                "## Evaluation layers",
                "",
                "| Layer | Detects | Misses |",
                "|---|---|---|",
                "| A Endpoint-only | Finish + constraints | Prerequisite / selective verify / futile |",
                "| B v1 A/B | Retrieve under size entailment | Shortcut-resistant N2 |",
                "| C NV2-v2.1 | Prerequisite ID (A2 solvable; LLM NA=0) | — |",
                "| D Full triad | N2+N3+N4 dissociation | — |",
                "",
                "## Endpoint vs procedural (ML-1M SASRec)",
                "",
                "### NV21",
                "```json",
                json.dumps(layers["A_endpoint_only"]["nv21"], indent=2),
                "```",
                "",
                "### N3",
                "```json",
                json.dumps(layers["A_endpoint_only"]["n3"], indent=2),
                "```",
                "",
                "## Shallow policies",
                "",
                f"- N4s always-report correct rate: {layers['always_report_n4s_rate']:.3f}",
                f"- N3 always_verify NA=0 by design (not selective competence)",
                f"- NV21 A2 pass: {ladder['gates']['A2_pass']}",
                "",
                "Claim: endpoint metrics are **insufficient**, not useless.",
                "",
            ]
        )
    )
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
