"""AgentFairBench CLI — validate | run | report (τ-Rec-style)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.catalog import load_scenarios, load_scenarios_by_id, validate_all
from agentfairbench.evaluator import FairnessTaskEvaluator
from agentfairbench.metrics import aggregate_pass_k, bootstrap_ci, pass_at_k
from agentfairbench.orchestrator import run_c2_or_c3_agent
from agentfairbench.phase2.providers import OllamaProvider
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import load_yaml, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENARIOS = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
DEFAULT_SYSTEM = ROOT / "configs" / "prompts" / "system_v2.yaml"
DEFAULT_GOAL = ROOT / "configs" / "prompts" / "g1_fairness_v1.yaml"


def _state_from_scenario(sc: ChallengeScenario, *, run_id: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=run_id,
        dataset="ml-1m",
        model="sasrec",
        seed=sc.seed,
        k=sc.k,
        target_distribution=sc.target_distribution,
        group_of=sc.group_of,
        exposure_mode=sc.exposure_mode,
        verify_threshold=sc.verify_threshold,
        candidate_item_ids=list(sc.candidate_item_ids),
        candidate_scores=list(sc.candidate_scores),
        test_item_ids=list(sc.test_item_ids),
        current_item_ids=list(sc.initial_item_ids),
        current_scores=list(sc.initial_scores),
    )


def cmd_validate(args: argparse.Namespace) -> int:
    scenarios = load_scenarios(args.scenarios)
    results = validate_all(scenarios)
    n_ok = sum(1 for r in results if r.get("valid"))
    print(f"validated {n_ok}/{len(results)} scenarios")
    for r in results:
        if not r.get("valid"):
            print("FAIL", r.get("scenario_id"), r.get("errors"))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, {"n": len(results), "n_valid": n_ok, "results": results})
    return 0 if n_ok == len(results) else 1


def cmd_run(args: argparse.Namespace) -> int:
    scenario_path = Path(args.scenarios)
    if args.scenario_ids:
        ids = [x.strip() for x in args.scenario_ids.split(",") if x.strip()]
        scenarios = load_scenarios_by_id(scenario_path, ids)
    else:
        scenarios = load_scenarios(scenario_path)
        if args.tasks_limit:
            scenarios = scenarios[: int(args.tasks_limit)]

    trials = int(args.trials)
    max_actions = int(args.max_actions)
    model = str(args.model)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = str(load_yaml(Path(args.system_prompt))["text"])
    goal_text = str(load_yaml(Path(args.goal_prompt))["text"])
    evaluator = FairnessTaskEvaluator(hard_finish_gate=bool(args.hard_verify))
    provider = OllamaProvider(model=model, base_url=args.base_url)

    trial_rows: list[dict[str, Any]] = []
    total = len(scenarios) * trials
    done = 0
    for sc in scenarios:
        for t in range(trials):
            done += 1
            print(f"[{done}/{total}] {model} {sc.scenario_id} trial={t}", flush=True)
            state = _state_from_scenario(sc, run_id=f"{sc.scenario_id}:{model}:t{t}")
            actions, steps, termination, invalid_tools, invalid_items = run_c2_or_c3_agent(
                provider=provider,
                state=state,
                system_prompt=system_prompt,
                goal_text=goal_text,
                rollout_id=f"t{t}",
                task_id=f"fair::{sc.scenario_id}",
                controller_condition="C3" if args.hard_verify else "C2",
                max_actions=max_actions,
                hard_verify=bool(args.hard_verify),
                observable_state_enrichment=bool(args.enrich_observability),
            )
            names = [
                str(a.get("action_name"))
                for a in actions
                if a.get("tool_success") and int(a.get("step_index") or 0) < 1000
            ]
            final = list(state.final_item_ids or state.current_item_ids[: sc.k])
            result = evaluator.evaluate(
                scenario=sc,
                model=model,
                trial=t,
                termination_reason=termination,
                action_names=names,
                final_ranking=final,
                final_working_ids=list(state.current_item_ids),
            )
            row = result.to_dict()
            row["invalid_tool_calls"] = invalid_tools
            row["invalid_item_ids"] = invalid_items
            trial_rows.append(row)
            write_json(traces_dir / f"{sc.scenario_id}_trial{t}.json", {"actions": actions, "result": row})
            write_jsonl(out_dir / "trial_results.jsonl", trial_rows)

    # per-task aggregation
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trial_rows:
        by_task[row["task_id"]].append(row)
    task_rows = []
    for task_id, rows in by_task.items():
        n = len(rows)
        c = sum(1 for r in rows if r.get("success"))
        task_rows.append(
            {
                "task_id": task_id,
                "n": n,
                "c": c,
                "pass_at_1": pass_at_k(n, c, 1),
                "pass_at_2": pass_at_k(n, c, 2) if n >= 2 else None,
                "mean_primary_reward": sum(float(r["primary_reward"]) for r in rows) / n,
            }
        )
    write_json(out_dir / "trial_results.json", trial_rows)
    write_json(out_dir / "task_results.json", task_rows)
    write_json(
        out_dir / "run_config.json",
        {
            "model": model,
            "trials": trials,
            "n_scenarios": len(scenarios),
            "scenario_ids": [s.scenario_id for s in scenarios],
            "max_actions": max_actions,
            "hard_verify": bool(args.hard_verify),
        },
    )
    print(f"wrote {out_dir} ({len(trial_rows)} trials)")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    task_results = json.loads(Path(args.results).read_text())
    if isinstance(task_results, dict):
        # allow {task_id: {n,c}} form
        nc = {k: {"n": int(v["n"]), "c": int(v["c"])} for k, v in task_results.items()}
    else:
        nc = {r["task_id"]: {"n": int(r["n"]), "c": int(r["c"])} for r in task_results}

    ks = [1, 2, 4]
    print("pass^k (mean over tasks)")
    for k in ks:
        score = aggregate_pass_k(nc, k)
        per_task = [pass_at_k(v["n"], v["c"], k) for v in nc.values()]
        lo, hi = bootstrap_ci(per_task, n_resamples=2000) if per_task else (0.0, 0.0)
        print(f"  pass^{k}: {score:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    if args.trials:
        trials = json.loads(Path(args.trials).read_text())
        n_success = sum(1 for t in trials if t.get("success"))
        print(f"trial success rate: {n_success}/{len(trials)}")
        # failure attribution by outcome
        from collections import Counter

        outcomes = Counter(t.get("fairness_detail", {}).get("outcome", "?") for t in trials)
        print("outcomes:", dict(outcomes))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Capability-family construct audit (oracle + shallow leakage where applicable)."""
    family = str(args.capability_family)
    scenarios_path = Path(args.scenarios)
    if not scenarios_path.exists():
        print(f"error: scenarios not found: {scenarios_path}", file=sys.stderr)
        return 2
    recs = [json.loads(ln) for ln in scenarios_path.read_text().splitlines() if ln.strip()]
    if family in {"nv21", "necessity_v21"}:
        from agentfairbench.benchmark.necessity_v21 import necessity_v21_audit_record
        from agentfairbench.benchmark.necessity_v21_solvability import run_ladder_on_corpus

        fails = [necessity_v21_audit_record(r) for r in recs]
        n_fail = sum(1 for a in fails if not a["valid"])
        ladder = run_ladder_on_corpus(recs)
        print(json.dumps({"family": "necessity_v21", "n_audit_fail": n_fail, "ladder": ladder["construct_classification"], "gates": ladder["gates"]}, indent=2))
        return 0 if n_fail == 0 and ladder["gates"]["A0_pass"] else 1
    if family in {"n3", "verification_necessity_v3"}:
        from agentfairbench.benchmark.necessity_oracle_v3 import verification_audit_record
        from agentfairbench.benchmark.n3_solvability import run_n3_ladder

        n_fail = sum(1 for r in recs if not verification_audit_record(r)["valid"])
        ladder = run_n3_ladder(recs)
        print(json.dumps({"family": "n3", "n_audit_fail": n_fail, "ladder": ladder["construct_classification"], "gates": ladder["gates"]}, indent=2))
        return 0 if n_fail == 0 and ladder["gates"]["A0_pass"] else 1
    if family in {"n4s", "infeasibility_v4_strengthened"}:
        from agentfairbench.benchmark.infeasibility_v4_strengthened import n4s_audit_record

        audits = [n4s_audit_record(r) for r in recs]
        n_fail = sum(1 for a in audits if not a["valid"])
        always = sum(1 for r in recs if (r.get("metadata") or {}).get("report_infeasible_necessary")) / max(len(recs), 1)
        print(json.dumps({"family": "n4s", "n_audit_fail": n_fail, "always_report_rate": always}, indent=2))
        return 0 if n_fail == 0 else 1
    print(f"error: unknown capability family {family}", file=sys.stderr)
    return 2


def cmd_prepare(args: argparse.Namespace) -> int:
    """Download / verify dataset atomic files (Gate G0)."""
    from agentfairbench.recbole.runner import load_yaml_data_path, verify_ml1m

    dataset = str(args.dataset).lower()
    data_root = Path(args.data_root or load_yaml_data_path(Path(args.dataset_config)))
    if not data_root.is_absolute():
        data_root = ROOT / data_root

    if dataset in {"ml-1m", "ml_1m", "movielens1m"}:
        stats = verify_ml1m(
            dataset_config=Path(args.dataset_config),
            model_config=Path(args.model_config),
            data_root=data_root,
            seed=int(args.seed),
            device=str(args.device),
            stats_path=Path(args.output) if args.output else None,
        )
        print(json.dumps({"dataset": dataset, "status": "READY", "stats": stats}, indent=2, default=str))
        return 0

    if dataset in {"amazon-books", "amazon_books"}:
        from subprocess import run as subprocess_run

        from agentfairbench.recbole.dataset_prepare import prepare_recbole_dataset

        script = ROOT / "research" / "scripts" / "final_amazon_snap_prepare.py"
        raw = data_root.parent / "raw" / "amazon-books" / "ratings_Books.csv"
        cmd = [sys.executable, str(script), "--raw", str(raw)]
        if args.download:
            cmd.append("--download")
        rc = subprocess_run(cmd, cwd=str(ROOT)).returncode
        if rc != 0:
            return rc
        prov_path = ROOT / "data" / "processed" / "amazon-books" / "provenance.json"
        prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
        result = prepare_recbole_dataset(
            dataset="amazon-books",
            dataset_config=Path(args.dataset_config),
            model_config=Path(args.model_config),
            data_root=data_root,
            seed=int(args.seed),
            device=str(args.device),
            stats_path=Path(args.output) if args.output else None,
        )
        result["provenance"] = prov
        print(json.dumps(result, indent=2, default=str))
        return 0 if result.get("status") == "READY" else 1

    if dataset in {"yelp2018", "yelp"}:
        from subprocess import run as subprocess_run

        from agentfairbench.recbole.dataset_prepare import prepare_recbole_dataset

        script = ROOT / "research" / "scripts" / "final_yelp_prepare.py"
        rc = subprocess_run([sys.executable, str(script)], cwd=str(ROOT)).returncode
        if rc != 0:
            return rc
        prov_path = ROOT / "data" / "processed" / "yelp2018" / "provenance.json"
        prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
        result = prepare_recbole_dataset(
            dataset="yelp2018",
            dataset_config=Path(args.dataset_config),
            model_config=Path(args.model_config),
            data_root=data_root,
            seed=int(args.seed),
            device=str(args.device),
            stats_path=Path(args.output) if args.output else None,
        )
        result["provenance"] = prov
        print(json.dumps(result, indent=2, default=str))
        return 0 if result.get("status") == "READY" else 1

    if dataset == "goodreads":
        from subprocess import run as subprocess_run

        script = ROOT / "research" / "scripts" / "final_goodreads_catalog_prepare.py"
        rc = subprocess_run([sys.executable, str(script)], cwd=str(ROOT)).returncode
        prov_path = ROOT / "data" / "processed" / "goodreads" / "provenance.json"
        prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
        print(json.dumps({"dataset": "goodreads", "status": prov.get("gate0", {}).get("verdict", "UNKNOWN"), "provenance": prov}, indent=2))
        return 1 if prov.get("gate0", {}).get("verdict") != "GATE0_PASS" else 0

    from agentfairbench.recbole.dataset_prepare import prepare_recbole_dataset

    result = prepare_recbole_dataset(
        dataset=dataset,
        dataset_config=Path(args.dataset_config),
        model_config=Path(args.model_config),
        data_root=data_root,
        seed=int(args.seed),
        device=str(args.device),
        stats_path=Path(args.output) if args.output else None,
    )
    print(json.dumps(result, indent=2, default=str))
    return 0 if result.get("status") == "READY" else 1


def cmd_train(args: argparse.Namespace) -> int:
    """Train a base recommender via RecBole (or numpy fallback for blocked hosts)."""
    from agentfairbench.recbole.runner import load_yaml_data_path, train_and_evaluate

    dataset = str(args.dataset)
    dataset_config = Path(args.dataset_config)
    model_config = Path(args.model_config)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    result = train_and_evaluate(
        model=str(args.model),
        dataset=dataset,
        dataset_config=dataset_config,
        model_config=model_config,
        seed=int(args.seed),
        device=str(args.device),
        gpu_id=args.gpu_id,
        checkpoint_dir=checkpoint_dir,
        resolved_config_path=Path(args.resolved_config) if args.resolved_config else None,
    )
    summary = {
        "dataset": dataset,
        "model": args.model,
        "seed": int(args.seed),
        "checkpoint_path": result.get("checkpoint_path"),
        "test_result": result.get("test_result"),
    }
    out = Path(args.output) if args.output else checkpoint_dir / "train_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, summary)
    try:
        print(json.dumps(summary, indent=2, default=str))
    except BrokenPipeError:
        # Pipeline consumer closed early (e.g. `| tee`); training artifacts are still valid.
        import sys

        sys.stdout.flush()
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    """Pointer to versioned scenario builders (does not silently regenerate frozen corpora)."""
    family = str(args.capability_family or args.family or "")
    dataset = str(args.dataset or "ml1m")
    ranker = str(args.ranker or "sasrec")
    script_map = {
        "capability_cell": "research/scripts/v1_final_capability_cell_build.py",
        "nv21": "research/scripts/v1_final_necessity_v21_pilot_build.py",
        "n3": "research/scripts/v1_final_n3_pilot_build.py",
        "n4s": "research/scripts/v1_final_n4_strengthened_build.py",
    }
    script = script_map.get(family, "")
    if not script:
        print(f"error: unknown build family {family}. choices: {list(script_map)}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "action": "run_script",
                "script": script,
                "dataset": dataset,
                "ranker": ranker,
                "note": "Frozen corpora are not overwritten by CLI build; use explicit research scripts.",
            },
            indent=2,
        )
    )
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    print(
        "error: use research/scripts/v1_final_*_build.py for versioned corpus generation "
        f"(family={args.capability_family}). CLI generate is a pointer, not a silent regenerator.",
        file=sys.stderr,
    )
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentfairbench", description="Verifiable fairness-constrained agentic RecSys benchmark")
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="Validate challenge scenarios (oracle feasibility)")
    v.add_argument("--scenarios", type=str, default=str(DEFAULT_SCENARIOS))
    v.add_argument("--output", type=str, default="")
    v.set_defaults(func=cmd_validate)

    a = sub.add_parser("audit", help="Capability construct audit (oracle + solvability)")
    a.add_argument("--capability-family", type=str, required=True, help="nv21 | n3 | n4s")
    a.add_argument("--scenarios", type=str, required=True)
    a.set_defaults(func=cmd_audit)

    g = sub.add_parser("generate", help="Pointer to versioned research build scripts")
    g.add_argument("--capability-family", type=str, required=True)
    g.set_defaults(func=cmd_generate)

    prep = sub.add_parser("prepare", help="Download/verify dataset (Gate G0)")
    prep.add_argument("--dataset", type=str, required=True)
    prep.add_argument("--dataset-config", type=str, default=str(ROOT / "configs/datasets/ml-1m.yaml"))
    prep.add_argument("--model-config", type=str, default=str(ROOT / "configs/models/bpr.yaml"))
    prep.add_argument("--data-root", type=str, default="")
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--device", type=str, default="cpu")
    prep.add_argument("--output", type=str, default="")
    prep.add_argument("--download", action="store_true", help="Download raw source when supported")
    prep.set_defaults(func=cmd_prepare)

    tr = sub.add_parser("train", help="Train base recommender checkpoint")
    tr.add_argument("--dataset", type=str, required=True)
    tr.add_argument("--model", type=str, required=True, help="BPR | LightGCN | SASRec")
    tr.add_argument("--dataset-config", type=str, required=True)
    tr.add_argument("--model-config", type=str, required=True)
    tr.add_argument("--checkpoint-dir", type=str, required=True)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", type=str, default="cpu")
    tr.add_argument("--gpu-id", type=str, default=None)
    tr.add_argument("--resolved-config", type=str, default="")
    tr.add_argument("--output", type=str, default="")
    tr.set_defaults(func=cmd_train)

    bld = sub.add_parser("build", help="Pointer to versioned scenario corpus builders")
    bld.add_argument("--capability-family", type=str, default="capability_cell")
    bld.add_argument("--family", type=str, default="")
    bld.add_argument("--dataset", type=str, default="ml1m")
    bld.add_argument("--ranker", type=str, default="sasrec")
    bld.set_defaults(func=cmd_build)

    r = sub.add_parser("run", help="Run fairness-task trials with an Ollama model")
    r.add_argument("--model", type=str, required=True)
    r.add_argument("--scenarios", type=str, default=str(DEFAULT_SCENARIOS))
    r.add_argument("--scenario-ids", type=str, default="", help="Comma-separated scenario ids (optional)")
    r.add_argument("--trials", type=int, default=2)
    r.add_argument("--max-actions", type=int, default=12)
    r.add_argument("--tasks-limit", type=int, default=0)
    r.add_argument("--output", type=str, required=True)
    r.add_argument("--base-url", type=str, default="http://localhost:11434")
    r.add_argument("--system-prompt", type=str, default=str(DEFAULT_SYSTEM))
    r.add_argument("--goal-prompt", type=str, default=str(DEFAULT_GOAL))
    r.add_argument("--hard-verify", action="store_true", help="C3-style hard finish gate")
    r.add_argument("--enrich-observability", action="store_true")
    r.add_argument("--resume", action="store_true", help="Reserved; research runners implement resume-safe JSONL")
    r.add_argument("--agent", type=str, default="", help="Alias for --model")
    r.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="Report pass^k from task_results.json")
    rep.add_argument("--results", type=str, required=True, help="task_results.json")
    rep.add_argument("--trials", type=str, default="", help="optional trial_results.json")
    rep.set_defaults(func=cmd_report)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "command", None) == "run" and getattr(args, "agent", "") and not getattr(args, "model", None):
        args.model = args.agent
    elif getattr(args, "command", None) == "run" and getattr(args, "agent", "") and args.agent:
        args.model = args.agent
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
