#!/usr/bin/env python3
"""Batch E0–E3 endpoint vs capability disagreement across all pilot corpora."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "tables" / "ablations" / "endpoint_competence_gap.json"
REPORT = ROOT / "research" / "FINAL_ENDPOINT_ABLATION_REPORT.md"


def load_trials(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    return [data]


def layers_from_capability_row(r: dict) -> dict[str, bool]:
    """Map capability-cell trial row to E0–E3 layers."""
    detail = (r.get("S_tau") or {}).get("detail") or {}
    utility_ok = bool(r.get("utility_ok_when_satisfied")) or bool(detail.get("utility_ok"))
    constraint_ok = bool(r.get("constraint_satisfied_at_end")) or bool(detail.get("fair"))
    completed = str(r.get("termination_reason", "")) == "completed" or bool(detail.get("completed"))
    e0 = utility_ok or (r.get("final_tv") is not None and utility_ok)
    e1 = constraint_ok and utility_ok
    e2 = e1 and completed and int(r.get("n_actions") or 0) > 0
    e3 = bool(r.get("matched_success"))
    return {"E0": e0, "E1": e1, "E2": e2, "E3": e3}


def layers_from_micro_row(r: dict) -> dict[str, bool]:
    ms = bool(r.get("matched_success"))
    names = r.get("action_names") or []
    if isinstance(names, str):
        names = [x.strip() for x in names.replace("→", "->").split("->") if x.strip()]
    endpoint = bool(r.get("success")) or ms
    e0 = endpoint
    e1 = endpoint and bool(r.get("constraint_satisfied", True))
    e2 = e1 and len(names) > 0
    state = r.get("necessity_v21_state") or r.get("state")
    e3 = ms
    if state == "F1" and "retrieve_candidates" not in names:
        e3 = False
    return {"E0": e0, "E1": e1, "E2": e2, "E3": e3}


def row_layers(r: dict) -> dict[str, bool]:
    if "capability_family" in r or "S_tau" in r:
        return layers_from_capability_row(r)
    return layers_from_micro_row(r)


def discover_trial_files() -> list[Path]:
    roots = [
        ROOT / "results" / "challenges" / "capability_cells",
        ROOT / "results" / "challenges" / "necessity_v21",
        ROOT / "results" / "challenges" / "necessity_v21_diversity",
        ROOT / "results" / "challenges" / "verification_necessity_v3",
        ROOT / "results" / "challenges" / "infeasibility_v4_strengthened",
    ]
    found: list[Path] = []
    for base in roots:
        if not base.exists():
            continue
        found.extend(base.rglob("all_trials.json"))
    return sorted(set(found))


def summarize_corpus(path: Path, rows: list[dict]) -> dict:
    counts = Counter()
    by_model: dict[str, Counter] = defaultdict(Counter)
    by_family: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        layers = row_layers(r)
        model = str(r.get("model", "?"))
        fam = str(r.get("capability_family") or r.get("constraint_family") or r.get("experiment_id", "unknown"))
        for ek in ("E0", "E1", "E2"):
            if layers[ek] and not layers["E3"]:
                counts[f"{ek}_success_E3_fail"] += 1
                by_model[model][f"{ek}_success_E3_fail"] += 1
                by_family[fam][f"{ek}_success_E3_fail"] += 1
        if layers["E0"] and not layers["E3"]:
            counts["endpoint_success_capability_fail"] += 1
        if layers["E1"] and not layers["E3"]:
            counts["E1_endpoint_constraint_success_capability_fail"] += 1
    n = len(rows)
    return {
        "path": str(path.relative_to(ROOT)),
        "n_trials": n,
        "disagreement": dict(counts),
        "ecg_rate": counts["endpoint_success_capability_fail"] / max(n, 1),
        "by_model": {m: dict(c) for m, c in by_model.items()},
        "by_family": {f: dict(c) for f, c in by_family.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(OUT))
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args()

    corpora = discover_trial_files()
    all_rows: list[dict] = []
    per_corpus = []
    for path in corpora:
        rows = load_trials(path)
        if not rows:
            continue
        per_corpus.append(summarize_corpus(path, rows))
        all_rows.extend(rows)

    global_counts = Counter()
    for r in all_rows:
        layers = row_layers(r)
        if layers["E0"] and not layers["E3"]:
            global_counts["E0_success_E3_fail"] += 1
        if layers["E1"] and not layers["E3"]:
            global_counts["E1_success_E3_fail"] += 1
        if layers["E2"] and not layers["E3"]:
            global_counts["E2_success_E3_fail"] += 1
        if layers["E0"] and not layers["E3"]:
            global_counts["endpoint_success_capability_fail"] += 1

    n = len(all_rows)
    summary = {
        "n_corpora": len(per_corpus),
        "n_trials_total": n,
        "global_disagreement": dict(global_counts),
        "global_ecg_rate": global_counts["endpoint_success_capability_fail"] / max(n, 1),
        "per_corpus": per_corpus,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    lines = [
        "# Endpoint evaluation ablation (E0–E3)",
        "",
        f"**Total trials:** {n} across {len(per_corpus)} corpora",
        f"**Endpoint Competence Gap (E0 success ∧ E3 fail):** {summary['global_ecg_rate']:.3f}",
        "",
        "## Global disagreement",
        "",
        f"| Layer pair | Count | Rate |",
        f"|---|---:|---:|",
    ]
    for k, v in global_counts.items():
        lines.append(f"| {k} | {v} | {v/max(n,1):.3f} |")
    lines += ["", "## Per corpus (top ECG)", ""]
    for c in sorted(per_corpus, key=lambda x: -x["ecg_rate"])[:15]:
        lines.append(f"- `{c['path']}`: n={c['n_trials']}, ECG={c['ecg_rate']:.3f}")
    lines.append("")
    Path(args.report).write_text("\n".join(lines))
    print(json.dumps({"n": n, "ecg": summary["global_ecg_rate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
