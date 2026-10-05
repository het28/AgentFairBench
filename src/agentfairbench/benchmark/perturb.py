"""Run controlled candidate perturbations on frozen RecBole candidate dumps.

Does not retrain models. Does not write into Baseline Matrix v1 directories.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from agentfairbench.utils.compat import patch_numpy_recbole_aliases, patch_torch_load_for_recbole

patch_numpy_recbole_aliases()
patch_torch_load_for_recbole()

from agentfairbench.benchmark.aggregates import SEED_LEVEL_COLUMNS, write_experiment_aggregates
from agentfairbench.benchmark.run import (
    _base_manifest,
    _hashable_exp,
    _read_groups,
    _run_policy_on_candidates,
    config_hash,
    dataset_slug,
    load_experiment,
    model_slug,
    resolve_path,
    run_id_for,
)
from agentfairbench.benchmark.summarize import aggregate_user_rows
from agentfairbench.fairness.diagnostics import (
    deviation_changes,
    group_fraction,
    predicted_source_stage,
    recoverability_gap,
)
from agentfairbench.fairness.exposure import GROUP_HEAD, GROUP_TAIL
from agentfairbench.fairness.trajectory import aggregate_trajectory
from agentfairbench.perturbations.candidate_bias import apply_perturbation
from agentfairbench.pipeline.localization import INJECTION_STAGES, confusion_counts, run_localized_tail_removal
from agentfairbench.pipeline.policies import POLICY_NAMES
from agentfairbench.utils.io import (
    collect_environment,
    dump_yaml,
    git_commit,
    load_yaml,
    read_jsonl,
    refuse_or_overwrite,
    repo_root,
    utc_now_iso,
    write_json,
    write_jsonl,
    write_manifest,
)

logger = logging.getLogger("agentfairbench")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled perturbation experiments on frozen candidates.")
    parser.add_argument("--config", required=True, help="Perturbation experiment YAML.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--levels", nargs="*", type=float, default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--max-users", type=int, default=None, help="Optional cap for plumbing checks only.")
    return parser.parse_args(argv)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_pert_config(path: Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    if "experiment_id" not in cfg:
        raise ValueError("perturbation config must contain experiment_id")
    cfg.setdefault("policies", list(POLICY_NAMES))
    cfg.setdefault("topk", 10)
    cfg.setdefault("candidate_pool_size", 100)
    cfg.setdefault("exposure", {"mode": "unweighted"})
    cfg.setdefault("fairness", {"verify_threshold": 0.05})
    cfg.setdefault("target_distribution", {"head": 0.5, "tail": 0.5})
    cfg.setdefault("results_dir", "results/perturbations")
    cfg.setdefault("write_full_trajectories", False)
    return cfg


def source_recbole_dir(root: Path, cfg: dict[str, Any], model: str, seed: int) -> Path:
    dataset = dataset_slug(cfg["dataset"])
    return root / "results" / dataset / model_slug(model) / f"seed_{seed}" / "recbole"


def perturb_candidates(
    candidates: list[dict[str, Any]],
    group_of: dict[str, str],
    *,
    kind: str,
    level: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    log = []
    for row in candidates:
        result = apply_perturbation(
            row["candidate_item_ids"],
            row["scores"],
            group_of,
            kind=kind,
            level=level,
            seed=seed,
            user_id=str(row["user_id"]),
        )
        new_row = dict(row)
        new_row["candidate_item_ids"] = result.item_ids
        new_row["scores"] = result.scores
        new_row["rank"] = list(range(1, len(result.item_ids) + 1))
        new_row["n_candidates"] = len(result.item_ids)
        new_row["perturbation"] = result.metadata
        rows.append(new_row)
        log.append(
            {
                "user_id": row["user_id"],
                "removed_item_ids": result.removed_item_ids,
                "n_original": len(result.original_item_ids),
                "n_kept": len(result.item_ids),
                "metadata": result.metadata,
            }
        )
    if len(rows) != len(candidates):
        raise RuntimeError("perturbation changed the user sample size")
    return rows, log


def enrich_rows(
    user_rows: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    group_of: dict[str, str],
) -> list[dict[str, Any]]:
    by_user = {str(row["user_id"]): row for row in candidates}
    out = []
    for row in user_rows:
        item = dict(row)
        cand = by_user[str(row["user_id"])]
        cand_ids = cand.get("candidate_item_ids") or []
        item["candidate_head_fraction"] = group_fraction(cand_ids, group_of, GROUP_HEAD)
        item["candidate_tail_fraction"] = group_fraction(cand_ids, group_of, GROUP_TAIL)
        final_ids = item.get("final_item_ids") or []
        item["final_head_fraction"] = group_fraction(final_ids, group_of, GROUP_HEAD)
        item["final_tail_fraction"] = group_fraction(final_ids, group_of, GROUP_TAIL)
        item["recoverability_gap"] = recoverability_gap(
            item.get("final_deviation"),
            item.get("minimum_reachable_deviation"),
        )
        names = item.get("stage_names") or []
        devs = item.get("stage_deviations") or []
        item["deviation_changes"] = deviation_changes(devs) if devs else None
        item["predicted_source_stage"] = predicted_source_stage(names, devs) if names and devs else None
        pert = cand.get("perturbation") or {}
        item["requested_head_fraction"] = pert.get("requested_head_proportion")
        item["actual_head_fraction"] = pert.get("achieved_head_proportion")
        out.append(item)
    return out


def mean_or_none(values: list[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def run_policy_bundle(
    *,
    exp: dict[str, Any],
    policy: str,
    working: list[dict[str, Any]],
    group_of: dict[str, str],
    policy_dir: Path,
    dataset_name: str,
    model_name: str,
    seed: int,
    env: dict[str, Any],
    overwrite: bool,
    extra_manifest: dict[str, Any],
) -> dict[str, Any]:
    digest = config_hash({"experiment": _hashable_exp(exp), "model": model_name, "policy": policy, "seed": seed, **extra_manifest})
    if policy_dir.exists() and any(policy_dir.iterdir()) and not overwrite:
        logger.info("Skipping existing policy run %s", policy_dir)
        from agentfairbench.utils.io import read_json

        return read_json(policy_dir / "metrics.json")
    refuse_or_overwrite(policy_dir, overwrite, kind=f"policy {policy}")
    policy_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id_for(dataset_name, model_name, seed, policy, digest)
    dump_yaml(policy_dir / "config.yaml", {**exp, "model": model_name, "policy": policy, "config_hash": digest, **extra_manifest})
    manifest = _base_manifest(
        run_id=run_id,
        exp=exp,
        dataset_name=dataset_name,
        model_name=model_name,
        seed=seed,
        env=env,
        status="running",
        extra={"kind": "policy", "policy": policy, "n_users_input": len(working), **extra_manifest},
    )
    write_manifest(policy_dir / "manifest.json", manifest)
    user_rows, steps = _run_policy_on_candidates(
        policy=policy,
        candidates=working,
        group_of=group_of,
        exp=exp,
        run_id=run_id,
        dataset_name=dataset_name,
        model_name=model_name,
        seed=seed,
    )
    user_rows = enrich_rows(user_rows, working, group_of)
    _write_outputs(policy_dir, user_rows, steps, exp, extra_manifest)
    metrics = _metrics_from_rows(user_rows, working, extra_manifest)
    write_json(policy_dir / "metrics.json", metrics)
    manifest["status"] = "completed"
    manifest["n_users"] = metrics["n_users"]
    write_manifest(policy_dir / "manifest.json", manifest)
    logger.info(
        "%s/%s/seed=%s/level=%s: endpoint=%s dmin=%s gap=%s ndcg=%s failed=%s",
        model_name,
        policy,
        seed,
        extra_manifest.get("perturbation_level"),
        metrics.get("endpoint_deviation"),
        metrics.get("minimum_reachable_deviation"),
        metrics.get("recoverability_gap"),
        metrics.get("ndcg_at_10"),
        metrics.get("n_failed_users"),
    )
    return metrics


def _write_outputs(policy_dir: Path, user_rows: list[dict[str, Any]], steps: list, exp: dict[str, Any], extra: dict[str, Any]) -> None:
    import pandas as pd

    pd.DataFrame(user_rows).to_csv(policy_dir / "summary.csv", index=False)
    write_jsonl(
        policy_dir / "stages.jsonl",
        [
            {
                "user_id": row["user_id"],
                "failed": row.get("failed"),
                "stage_names": row.get("stage_names"),
                "stage_deviations": row.get("stage_deviations"),
                "deviation_changes": row.get("deviation_changes"),
                "predicted_source_stage": row.get("predicted_source_stage"),
            }
            for row in user_rows
        ],
    )
    if exp.get("write_full_trajectories"):
        from agentfairbench.trajectories.logger import write_trajectory_jsonl

        write_trajectory_jsonl(policy_dir / "trajectories.jsonl", steps)


def _metrics_from_rows(user_rows: list[dict[str, Any]], working: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
    metrics = aggregate_user_rows(user_rows)
    metrics.update(extra)
    metrics["n_users_input"] = len(working)
    metrics["n_valid_trajectories"] = sum(1 for row in user_rows if not row.get("failed"))
    metrics["recoverability_gap"] = mean_or_none([row.get("recoverability_gap") for row in user_rows])
    metrics["candidate_head_fraction"] = mean_or_none([row.get("candidate_head_fraction") for row in user_rows])
    metrics["candidate_tail_fraction"] = mean_or_none([row.get("candidate_tail_fraction") for row in user_rows])
    metrics["final_head_fraction"] = mean_or_none([row.get("final_head_fraction") for row in user_rows])
    metrics["final_tail_fraction"] = mean_or_none([row.get("final_tail_fraction") for row in user_rows])
    metrics["requested_head_fraction"] = mean_or_none([row.get("requested_head_fraction") for row in user_rows])
    metrics["actual_head_fraction"] = mean_or_none([row.get("actual_head_fraction") for row in user_rows])
    if metrics["n_users"] != len(working):
        raise RuntimeError(f"returned {metrics['n_users']} users but input had {len(working)}")
    return metrics


def seed_level_row(metrics: dict[str, Any], *, exp_id: str, dataset: str, model: str, policy: str, seed: int, path: Path) -> dict[str, Any]:
    return {
        "experiment_id": exp_id,
        "dataset": dataset,
        "model": model,
        "policy": policy,
        "perturbation": metrics.get("perturbation_kind") or metrics.get("perturbation"),
        "perturbation_level": metrics.get("perturbation_level"),
        "seed": seed,
        "n_users": metrics.get("n_users"),
        "n_failed_users": metrics.get("n_failed_users"),
        "ndcg10": metrics.get("ndcg_at_10"),
        "recall10": metrics.get("recall_at_10"),
        "endpoint_tv": metrics.get("endpoint_deviation"),
        "mean_trajectory_tv": metrics.get("mean_trajectory_deviation"),
        "compressed_mean_trajectory_tv": metrics.get("compressed_mean_trajectory_deviation"),
        "max_trajectory_tv": metrics.get("max_trajectory_deviation"),
        "trajectory_variation": metrics.get("trajectory_variation"),
        "recovery": metrics.get("recovery"),
        "min_reachable_tv": metrics.get("minimum_reachable_deviation"),
        "recoverability_gap": metrics.get("recoverability_gap"),
        "candidate_head_fraction": metrics.get("candidate_head_fraction"),
        "candidate_tail_fraction": metrics.get("candidate_tail_fraction"),
        "final_head_fraction": metrics.get("final_head_fraction"),
        "final_tail_fraction": metrics.get("final_tail_fraction"),
        "requested_head_fraction": metrics.get("requested_head_fraction"),
        "actual_head_fraction": metrics.get("actual_head_fraction"),
        "status": "completed",
        "path": str(path),
    }


def run_tail_or_skew(cfg: dict[str, Any], args: argparse.Namespace, root: Path, env: dict[str, Any]) -> None:
    exp_id = cfg["experiment_id"]
    dataset_name = cfg["dataset"]
    models = cfg["models"]
    if args.models:
        wanted = {m.lower() for m in args.models}
        models = [m for m in models if str(m).lower() in wanted]
    seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
    pert = cfg["perturbation"]
    kind = pert["kind"]
    levels = args.levels if args.levels is not None else list(pert["levels"])
    results_root = resolve_path(cfg["results_dir"], root)
    overwrite = bool(args.overwrite or cfg.get("overwrite", False))
    seed_rows = []
    exp = {
        "dataset": dataset_name,
        "policies": cfg["policies"],
        "topk": cfg["topk"],
        "candidate_pool_size": cfg["candidate_pool_size"],
        "exposure": cfg["exposure"],
        "fairness": cfg["fairness"],
        "target_distribution": cfg["target_distribution"],
        "write_full_trajectories": cfg.get("write_full_trajectories", False),
        "device": "cpu",
        "experiment_id": exp_id,
    }
    for model_name in models:
        for seed in seeds:
            recbole_dir = source_recbole_dir(root, cfg, model_name, int(seed))
            candidates_path = recbole_dir / "candidates.jsonl"
            groups_path = recbole_dir / "item_groups.json"
            if not candidates_path.exists():
                raise FileNotFoundError(f"frozen candidates missing: {candidates_path}")
            group_of = _read_groups(groups_path)["group_of"]
            candidates = read_jsonl(candidates_path)
            if args.max_users is not None:
                candidates = candidates[: int(args.max_users)]
            logger.info("Loaded %s frozen candidates from %s", len(candidates), candidates_path)
            for level in levels:
                working, log = perturb_candidates(
                    candidates,
                    group_of,
                    kind=kind,
                    level=float(level),
                    seed=int(seed),
                )
                level_dir = results_root / exp_id / model_slug(model_name) / f"seed_{seed}" / _level_slug(kind, float(level))
                level_dir.mkdir(parents=True, exist_ok=True)
                write_jsonl(level_dir / "candidates_perturbed.jsonl", working)
                write_json(level_dir / "perturbation_log.json", log)
                extra = {
                    "experiment_id": exp_id,
                    "perturbation_kind": kind,
                    "perturbation_level": float(level),
                    "source_candidates": str(candidates_path),
                    "git_commit": git_commit(),
                    "timestamp": utc_now_iso(),
                }
                for policy in exp["policies"]:
                    policy = str(policy).upper()
                    metrics = run_policy_bundle(
                        exp=exp,
                        policy=policy,
                        working=working,
                        group_of=group_of,
                        policy_dir=level_dir / policy.lower(),
                        dataset_name=dataset_name,
                        model_name=model_name,
                        seed=int(seed),
                        env=env,
                        overwrite=overwrite,
                        extra_manifest=extra,
                    )
                    seed_rows.append(
                        seed_level_row(
                            metrics,
                            exp_id=exp_id,
                            dataset=dataset_name,
                            model=model_name,
                            policy=policy,
                            seed=int(seed),
                            path=level_dir / policy.lower(),
                        )
                    )
    import pandas as pd

    frame = pd.DataFrame(seed_rows, columns=SEED_LEVEL_COLUMNS)
    write_experiment_aggregates(frame, results_root / exp_id / "aggregates")
    logger.info("Wrote aggregates for %s (%s rows)", exp_id, len(frame))


def _level_slug(kind: str, level: float) -> str:
    prefix = "tail" if "tail" in kind else "skew"
    text = f"{level:.2f}".rstrip("0").rstrip(".")
    return f"{prefix}_{text}"


def run_localization(cfg: dict[str, Any], args: argparse.Namespace, root: Path, env: dict[str, Any]) -> None:
    exp_id = cfg["experiment_id"]
    dataset_name = cfg["dataset"]
    model_name = cfg["models"][0]
    seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
    fraction = float(cfg["perturbation"]["level"])
    stages = cfg.get("injection_stages") or list(INJECTION_STAGES)
    results_root = resolve_path(cfg["results_dir"], root)
    overwrite = bool(args.overwrite or cfg.get("overwrite", False))
    k = int(cfg["topk"])
    target = cfg["target_distribution"]
    mode = cfg.get("exposure", {}).get("mode", "unweighted")
    true_all: list[str] = []
    pred_all: list[Optional[str]] = []
    seed_rows = []
    for seed in seeds:
        recbole_dir = source_recbole_dir(root, cfg, model_name, int(seed))
        candidates = read_jsonl(recbole_dir / "candidates.jsonl")
        if args.max_users is not None:
            candidates = candidates[: int(args.max_users)]
        group_of = _read_groups(recbole_dir / "item_groups.json")["group_of"]
        for inject_stage in stages:
            run_dir = (
                results_root
                / exp_id
                / model_slug(model_name)
                / f"seed_{seed}"
                / f"inject_{inject_stage}"
            )
            extra = {
                "experiment_id": exp_id,
                "perturbation_kind": "tail_removal",
                "perturbation_level": fraction,
                "true_injection_stage": inject_stage,
                "source_candidates": str(recbole_dir / "candidates.jsonl"),
            }
            if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
                from agentfairbench.utils.io import read_json

                metrics = read_json(run_dir / "metrics.json")
            else:
                refuse_or_overwrite(run_dir, overwrite, kind="localization")
                run_dir.mkdir(parents=True, exist_ok=True)
                dump_yaml(run_dir / "config.yaml", {**cfg, **extra, "seed": int(seed)})
                user_rows = []
                steps_out = []
                run_id = f"{exp_id}_{model_slug(model_name)}_s{seed}_{inject_stage}"
                manifest = _base_manifest(
                    run_id=run_id,
                    exp={**cfg, "device": "cpu", "seed": int(seed)},
                    dataset_name=dataset_name,
                    model_name=model_name,
                    seed=int(seed),
                    env=env,
                    status="running",
                    extra={"kind": "localization", "policy": f"LOC-{inject_stage}", **extra},
                )
                write_manifest(run_dir / "manifest.json", manifest)
                for row in candidates:
                    user_id = str(row["user_id"])
                    failed = False
                    error = None
                    try:
                        steps = run_localized_tail_removal(
                            user_id=user_id,
                            item_ids=row["candidate_item_ids"],
                            scores=row["scores"],
                            group_of=group_of,
                            target_distribution=target,
                            k=k,
                            run_id=run_id,
                            dataset=dataset_name,
                            model=model_name,
                            seed=int(seed),
                            inject_stage=inject_stage,
                            fraction=fraction,
                            exposure_mode=mode,
                            test_item_ids=row.get("test_item_ids") or [],
                        )
                    except Exception as exc:
                        failed = True
                        error = repr(exc)
                        logger.exception("User %s failed localization %s", user_id, inject_stage)
                        steps = []
                    steps_out.extend(steps)
                    agg = aggregate_trajectory([s.to_dict() for s in steps], consequential_only=True)
                    retrieve = next((s for s in steps if s.stage_name == "retrieve"), None)
                    final = next((s for s in reversed(steps) if s.stage_name == "final"), None)
                    names = list(agg.stage_names) if agg else []
                    devs = list(agg.deviations) if agg else []
                    user_rows.append(
                        {
                            "user_id": user_id,
                            "failed": failed,
                            "error": error,
                            "true_injection_stage": inject_stage,
                            "predicted_source_stage": predicted_source_stage(names, devs) if names and devs else None,
                            "n_candidates": len(row.get("candidate_item_ids") or []),
                            "n_final_items": len(final.output_item_ids) if final else 0,
                            "recall_at_k": None if final is None else (final.utility_metrics or {}).get("recall_at_k"),
                            "ndcg_at_k": None if final is None else (final.utility_metrics or {}).get("ndcg_at_k"),
                            "final_deviation": None if agg is None else agg.final_deviation,
                            "mean_trajectory_deviation": None if agg is None else agg.mean_trajectory_deviation,
                            "max_trajectory_deviation": None if agg is None else agg.max_trajectory_deviation,
                            "recovery": None if agg is None else agg.recovery,
                            "minimum_reachable_deviation": None
                            if retrieve is None
                            else (retrieve.fairness_metrics or {}).get("minimum_reachable_deviation"),
                            "stage_deviations": None if agg is None else list(agg.deviations),
                            "stage_names": None if agg is None else list(agg.stage_names),
                            "stage_deltas": None if agg is None else list(agg.stage_deltas),
                            "deviation_changes": deviation_changes(devs) if devs else None,
                        }
                    )
                    if not failed:
                        true_all.append(inject_stage)
                        pred_all.append(user_rows[-1]["predicted_source_stage"])
                import pandas as pd

                pd.DataFrame(user_rows).to_csv(run_dir / "summary.csv", index=False)
                write_jsonl(
                    run_dir / "stages.jsonl",
                    [
                        {
                            "user_id": row["user_id"],
                            "true_injection_stage": row["true_injection_stage"],
                            "predicted_source_stage": row["predicted_source_stage"],
                            "stage_names": row["stage_names"],
                            "stage_deviations": row["stage_deviations"],
                            "deviation_changes": row["deviation_changes"],
                        }
                        for row in user_rows
                    ],
                )
                metrics = aggregate_user_rows(user_rows)
                metrics.update(extra)
                n_match = sum(1 for row in user_rows if row.get("predicted_source_stage") == inject_stage)
                n_ok = sum(1 for row in user_rows if not row.get("failed"))
                metrics["localization_accuracy"] = (n_match / n_ok) if n_ok else None
                metrics["n_users_input"] = len(candidates)
                write_json(run_dir / "metrics.json", metrics)
                manifest["status"] = "completed"
                manifest["n_users"] = metrics["n_users"]
                write_manifest(run_dir / "manifest.json", manifest)
            seed_rows.append(
                seed_level_row(
                    {**metrics, "policy": f"LOC-{inject_stage}"},
                    exp_id=exp_id,
                    dataset=dataset_name,
                    model=model_name,
                    policy=f"LOC-{inject_stage}",
                    seed=int(seed),
                    path=run_dir,
                )
            )
            logger.info(
                "LOC %s seed=%s accuracy=%s",
                inject_stage,
                seed,
                metrics.get("localization_accuracy"),
            )
    confusion = confusion_counts(true_all, pred_all, labels=list(stages))
    write_json(results_root / exp_id / "confusion.json", confusion)
    import pandas as pd

    write_experiment_aggregates(pd.DataFrame(seed_rows, columns=SEED_LEVEL_COLUMNS), results_root / exp_id / "aggregates")
    logger.info("Localization accuracy=%s n=%s", confusion.get("accuracy"), confusion.get("n"))


def main(argv: Optional[list[str]] = None) -> int:
    configure_logging()
    args = parse_args(argv)
    root = repo_root()
    cfg_path = resolve_path(args.config, root)
    cfg = load_pert_config(cfg_path)
    env = collect_environment()
    if cfg.get("mode") == "localization":
        run_localization(cfg, args, root, env)
    else:
        run_tail_or_skew(cfg, args, root, env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
