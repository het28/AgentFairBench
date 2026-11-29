from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from agentfairbench.utils.compat import patch_numpy_recbole_aliases, patch_torch_load_for_recbole

patch_numpy_recbole_aliases()
patch_torch_load_for_recbole()

from agentfairbench.benchmark.summarize import aggregate_user_rows, write_summary
from agentfairbench.fairness.exposure import assign_popularity_groups, validate_target_distribution
from agentfairbench.fairness.trajectory import aggregate_trajectory
from agentfairbench.pipeline.policies import POLICY_NAMES, run_policy
from agentfairbench.perturbations.candidate_bias import apply_perturbation
from agentfairbench.recbole.predictions import (
    catalog_item_tokens,
    export_topk_candidates,
    test_user_internal_ids,
    train_item_counts,
)
from agentfairbench.recbole.runner import train_and_evaluate, verify_ml1m
from agentfairbench.trajectories.logger import write_trajectory_jsonl
from agentfairbench.utils.io import (
    collect_environment,
    config_hash,
    dump_yaml,
    git_commit,
    load_yaml,
    read_jsonl,
    refuse_or_overwrite,
    repo_root,
    select_user_sample,
    utc_now_iso,
    write_json,
    write_jsonl,
    write_manifest,
)
from agentfairbench.utils.seed import seed_everything

logger = logging.getLogger("agentfairbench")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AgentFairBench deterministic trajectory experiments."
    )
    parser.add_argument("--config", required=True, help="Path to experiment YAML.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing run directories with the same dataset/model/seed/policy.",
    )
    parser.add_argument(
        "--verify-dataset-only",
        action="store_true",
        help="Load MovieLens-1M through RecBole and exit without training.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of model names from the experiment config.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Run a single seed, overriding the experiment seed list.",
    )
    return parser.parse_args(argv)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_path(path: str | Path, root: Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def load_experiment(path: Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    if "dataset" not in cfg or "models" not in cfg:
        raise ValueError("experiment config must contain 'dataset' and 'models'")
    cfg.setdefault("policies", list(POLICY_NAMES))
    cfg.setdefault("candidate_pool_size", 100)
    cfg.setdefault("topk", 10)
    cfg.setdefault("device", "cpu")
    cfg.setdefault("results_dir", "results")
    if "n_users" not in cfg:
        cfg["n_users"] = 32
    cfg.setdefault("exposure", {"mode": "unweighted"})
    cfg.setdefault("fairness", {"verify_threshold": 0.05})
    cfg.setdefault("item_groups", {"method": "popularity_quantile", "head_fraction": 0.2})
    cfg.setdefault("target_distribution", {"head": 0.5, "tail": 0.5})
    validate_target_distribution(cfg["target_distribution"])
    return cfg


def experiment_seeds(cfg: dict[str, Any], override: Optional[int] = None) -> list[int]:
    if override is not None:
        return [int(override)]
    if cfg.get("seeds"):
        return [int(s) for s in cfg["seeds"]]
    return [int(cfg.get("seed", 42))]


def dataset_slug(name: str) -> str:
    return str(name).lower().replace("_", "").replace("-", "")


def model_slug(name: str) -> str:
    return str(name).lower()


def run_id_for(dataset: str, model: str, seed: int, policy: str, digest: str) -> str:
    return f"{dataset_slug(dataset)}_{model_slug(model)}_s{seed}_{policy.lower()}_{digest[:8]}"


def main(argv: Optional[list[str]] = None) -> int:
    configure_logging()
    args = parse_args(argv)
    root = repo_root()
    exp_path = resolve_path(args.config, root)
    exp = load_experiment(exp_path)
    overwrite = bool(args.overwrite or exp.get("overwrite", False))
    env = collect_environment()
    logger.info(
        "Environment: python=%s torch=%s recbole=%s cuda_available=%s cuda=%s gpu=%s",
        env["python_version"],
        env["pytorch_version"],
        env["recbole_version"],
        env["cuda_available"],
        env["cuda_version"],
        env["gpu_name"],
    )
    if exp["device"] == "cuda" and not env["cuda_available"]:
        logger.warning(
            "device=cuda was requested but CUDA is unavailable. RecBole will run on CPU."
        )

    dataset_cfg = exp["dataset"]
    dataset_name = dataset_cfg["name"] if isinstance(dataset_cfg, dict) else str(dataset_cfg)
    dataset_config = resolve_path(
        dataset_cfg["config"] if isinstance(dataset_cfg, dict) else "configs/datasets/ml-1m.yaml",
        root,
    )
    results_root = resolve_path(exp["results_dir"], root)
    results_root.mkdir(parents=True, exist_ok=True)

    models = exp["models"]
    if args.models:
        wanted = {m.lower() for m in args.models}
        models = [m for m in models if m["name"].lower() in wanted]
        if not models:
            raise ValueError(f"no models matched --models {args.models}")

    if args.verify_dataset_only:
        model_config = resolve_path(models[0]["config"], root)
        stats_path = results_root / "dataset_stats" / f"{dataset_slug(dataset_name)}.json"
        data_root = Path(load_yaml(dataset_config).get("data_path", "data/recbole"))
        if not data_root.is_absolute():
            data_root = root / data_root
        stats = verify_ml1m(
            dataset_config=dataset_config,
            model_config=model_config,
            data_root=data_root,
            seed=experiment_seeds(exp, args.seed)[0],
            device=str(exp["device"]),
            gpu_id=exp.get("gpu_id"),
            stats_path=stats_path,
        )
        logger.info("Dataset verification written to %s", stats_path)
        write_json(stats_path.with_name(stats_path.stem + "_env.json"), env)
        logger.info("users=%s items=%s interactions=%s", stats["n_users"], stats["n_items"], stats["n_interactions"])
        return 0

    all_policy_dirs: list[Path] = []
    for seed in experiment_seeds(exp, args.seed):
        seeded_exp = dict(exp)
        seeded_exp["seed"] = int(seed)
        seed_everything(int(seed))
        logger.info("Starting seed %s", seed)
        for model_entry in models:
            policy_dirs = run_model_experiment(
                exp=seeded_exp,
                model_entry=model_entry,
                dataset_name=dataset_name,
                dataset_config=dataset_config,
                results_root=results_root,
                root=root,
                env=env,
                overwrite=overwrite,
            )
            all_policy_dirs.extend(policy_dirs)

    if all_policy_dirs:
        summary_dir = results_root / dataset_slug(dataset_name)
        payload = write_summary(summary_dir, summary_dir)
        logger.info(
            "Wrote comparison of %s policy runs to %s",
            payload["n_runs"],
            summary_dir / "comparison.csv",
        )
    return 0


def run_model_experiment(
    *,
    exp: dict[str, Any],
    model_entry: dict[str, Any],
    dataset_name: str,
    dataset_config: Path,
    results_root: Path,
    root: Path,
    env: dict[str, Any],
    overwrite: bool,
) -> list[Path]:
    model_name = model_entry["name"]
    model_config = resolve_path(model_entry["config"], root)
    seed = int(exp["seed"])
    model_dir = results_root / dataset_slug(dataset_name) / model_slug(model_name) / f"seed_{seed}"
    recbole_dir = model_dir / "recbole"
    recbole_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = recbole_dir / "candidates.jsonl"
    groups_path = recbole_dir / "item_groups.json"
    recbole_metrics_path = recbole_dir / "recbole_metrics.json"

    recbole_extra = {
        "epochs": int(exp.get("epochs", model_entry.get("epochs", 1))),
        "metrics": ["Recall", "NDCG"],
        "topk": [int(exp["topk"])],
        "valid_metric": f"NDCG@{int(exp['topk'])}",
        "eval_batch_size": int(exp.get("eval_batch_size", 4096)),
        "train_batch_size": int(exp.get("train_batch_size", 2048)),
    }
    if "embedding_size" in exp:
        recbole_extra["embedding_size"] = int(exp["embedding_size"])
    recbole_extra.update(exp.get("recbole_overrides") or {})
    recbole_extra.update(model_entry.get("recbole_overrides") or {})

    need_train = overwrite or not candidates_path.exists() or not groups_path.exists()
    if need_train:
        if candidates_path.exists() and not overwrite:
            raise FileExistsError(
                f"recbole artefacts already exist: {recbole_dir}. Pass --overwrite to replace them."
            )
        if overwrite and recbole_dir.exists() and any(recbole_dir.iterdir()):
            logger.warning("Overwriting existing recbole artefacts at %s", recbole_dir)
        logger.info("Training RecBole model %s on %s (seed=%s)", model_name, dataset_name, seed)
        bundle = train_and_evaluate(
            model=model_name,
            dataset=dataset_name,
            dataset_config=dataset_config,
            model_config=model_config,
            seed=seed,
            device=str(exp["device"]),
            gpu_id=exp.get("gpu_id"),
            checkpoint_dir=recbole_dir / "checkpoints",
            extra=recbole_extra,
            resolved_config_path=recbole_dir / "recbole_config.yaml",
        )
        write_json(
            recbole_metrics_path,
            {
                "best_valid_score": bundle["best_valid_score"],
                "best_valid_result": bundle["best_valid_result"],
                "test_result": bundle["test_result"],
                "checkpoint_path": bundle["checkpoint_path"],
                "device": bundle["device"],
            },
        )
        internal_uids = test_user_internal_ids(bundle["test_data"], bundle["dataset"])
        token_by_internal = {}
        uid_field = bundle["dataset"].uid_field
        from agentfairbench.recbole.predictions import _id2token_list

        tokens = _id2token_list(bundle["dataset"], uid_field, internal_uids)
        for internal, token in zip(internal_uids, tokens):
            token_by_internal[int(internal)] = str(token)
        sampled_tokens = select_user_sample(
            list(token_by_internal.values()),
            int(exp["n_users"]) if exp.get("n_users") is not None else None,
            seed=seed,
        )
        sampled_internal = [
            internal
            for internal, token in token_by_internal.items()
            if token in set(sampled_tokens)
        ]
        sampled_internal = sorted(sampled_internal, key=lambda u: token_by_internal[u])
        logger.info("Exporting top-%s candidates for %s users", exp["candidate_pool_size"], len(sampled_internal))
        export_topk_candidates(
            model=bundle["model"],
            dataset=bundle["dataset"],
            test_data=bundle["test_data"],
            k=int(exp["candidate_pool_size"]),
            device=bundle["config"]["device"],
            user_internal_ids=sampled_internal,
            output_path=str(candidates_path),
        )
        counts = train_item_counts(bundle["train_data"], bundle["dataset"])
        catalog = catalog_item_tokens(bundle["dataset"])
        group_of = assign_popularity_groups(
            catalog,
            counts,
            head_fraction=float(exp["item_groups"]["head_fraction"]),
        )
        n_head = sum(1 for g in group_of.values() if g == "head")
        write_json(
            groups_path,
            {
                "method": exp["item_groups"].get("method", "popularity_quantile"),
                "head_fraction": exp["item_groups"]["head_fraction"],
                "n_items": len(group_of),
                "n_head": n_head,
                "n_tail": len(group_of) - n_head,
                "n_head_rule": "n_head = round(n_items * head_fraction)",
                "train_counts": counts,
                "group_of": group_of,
            },
        )
        write_manifest(
            recbole_dir / "manifest.json",
            _base_manifest(
                run_id=f"{dataset_slug(dataset_name)}_{model_slug(model_name)}_s{seed}_recbole",
                exp=exp,
                dataset_name=dataset_name,
                model_name=model_name,
                seed=seed,
                env=env,
                status="completed",
                extra={
                    "kind": "recbole",
                    "checkpoint_path": bundle["checkpoint_path"],
                    "n_exported_users": len(sampled_internal),
                    "candidate_pool_size": int(exp["candidate_pool_size"]),
                },
            ),
        )
    else:
        logger.info("Reusing existing RecBole artefacts at %s", recbole_dir)

    groups_payload = _read_groups(groups_path)
    group_of = groups_payload["group_of"]
    candidates = read_jsonl(candidates_path)
    base_metrics = _read_json_if_exists(recbole_metrics_path)

    perturbation_cfg = exp.get("perturbation")
    working = list(candidates)
    perturbation_log = []
    if perturbation_cfg:
        kind = perturbation_cfg["kind"]
        level = float(perturbation_cfg["level"])
        original_path = recbole_dir / "candidates_original.jsonl"
        if not original_path.exists():
            write_jsonl(original_path, candidates)
        perturbed_rows = []
        for row in working:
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
            perturbed_rows.append(new_row)
            perturbation_log.append(
                {
                    "user_id": row["user_id"],
                    "removed_item_ids": result.removed_item_ids,
                    "added_item_ids": result.added_item_ids,
                    "n_original": len(result.original_item_ids),
                    "n_kept": len(result.item_ids),
                    "metadata": result.metadata,
                }
            )
        if len(perturbed_rows) != len(candidates):
            raise RuntimeError("perturbation changed the user sample size")
        working = perturbed_rows
        write_jsonl(recbole_dir / "candidates_perturbed.jsonl", working)
        write_json(recbole_dir / "perturbation_log.json", perturbation_log)

    policy_dirs: list[Path] = []
    for policy in exp["policies"]:
        policy = str(policy).upper()
        policy_dir = model_dir / policy.lower()
        policy_dirs.append(policy_dir)
        digest = config_hash(
            {
                "experiment": _hashable_exp(exp),
                "model": model_name,
                "policy": policy,
                "seed": seed,
            }
        )
        if policy_dir.exists() and any(policy_dir.iterdir()) and not overwrite:
            logger.info("Skipping existing policy run %s (pass --overwrite to replace)", policy_dir)
            continue
        refuse_or_overwrite(policy_dir, overwrite, kind=f"policy {policy}")
        policy_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_id_for(dataset_name, model_name, seed, policy, digest)
        dump_yaml(policy_dir / "config.yaml", {**exp, "model": model_name, "policy": policy, "config_hash": digest})
        manifest = _base_manifest(
            run_id=run_id,
            exp=exp,
            dataset_name=dataset_name,
            model_name=model_name,
            seed=seed,
            env=env,
            status="running",
            extra={"kind": "policy", "policy": policy, "n_users_input": len(working)},
        )
        write_manifest(policy_dir / "manifest.json", manifest)
        try:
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
            write_trajectory_jsonl(policy_dir / "trajectories.jsonl", steps)
            import pandas as pd

            frame = pd.DataFrame(user_rows)
            frame.to_csv(policy_dir / "summary.csv", index=False)
            metrics = aggregate_user_rows(user_rows)
            metrics["k"] = int(exp["topk"])
            metrics["candidate_pool_size"] = int(exp["candidate_pool_size"])
            metrics["exposure_mode"] = exp.get("exposure", {}).get("mode", "unweighted")
            metrics["target_distribution"] = exp["target_distribution"]
            metrics["base_recbole_test_metrics"] = (base_metrics or {}).get("test_result")
            metrics["n_users_input"] = len(working)
            if metrics["n_users"] != len(working):
                raise RuntimeError(
                    f"policy {policy} returned {metrics['n_users']} users but input had {len(working)}"
                )
            write_json(policy_dir / "metrics.json", metrics)
            manifest["status"] = "completed"
            manifest["n_users"] = metrics["n_users"]
            write_manifest(policy_dir / "manifest.json", manifest)
            logger.info(
                "%s/%s/%s: endpoint_deviation=%s mean_traj=%s ndcg@10=%s failed=%s",
                model_name,
                policy,
                seed,
                metrics.get("endpoint_deviation"),
                metrics.get("mean_trajectory_deviation"),
                metrics.get("ndcg_at_10"),
                metrics.get("n_failed_users"),
            )
        except Exception:
            manifest["status"] = "failed"
            write_manifest(policy_dir / "manifest.json", manifest)
            logger.exception("Policy run failed: %s", policy_dir)
            raise
    return policy_dirs


def _run_policy_on_candidates(
    *,
    policy: str,
    candidates: list[dict[str, Any]],
    group_of: dict[str, str],
    exp: dict[str, Any],
    run_id: str,
    dataset_name: str,
    model_name: str,
    seed: int,
) -> tuple[list[dict[str, Any]], list]:
    k = int(exp["topk"])
    mode = str(exp.get("exposure", {}).get("mode", "unweighted"))
    threshold = float(exp.get("fairness", {}).get("verify_threshold", 0.05))
    target = exp["target_distribution"]
    stage_weights = exp.get("fairness", {}).get("stage_weights")
    all_steps = []
    user_rows = []
    for row in candidates:
        user_id = str(row["user_id"])
        failed = False
        error = None
        try:
            steps = run_policy(
                policy,
                user_id=user_id,
                item_ids=row["candidate_item_ids"],
                scores=row["scores"],
                group_of=group_of,
                target_distribution=target,
                k=k,
                run_id=run_id,
                dataset=dataset_name,
                model=model_name,
                seed=seed,
                exposure_mode=mode,
                verify_threshold=threshold,
                test_item_ids=row.get("test_item_ids") or [],
            )
        except Exception as exc:
            failed = True
            error = repr(exc)
            logger.exception("User %s failed under %s", user_id, policy)
            steps = []
        all_steps.extend(steps)
        retrieve = next((s for s in steps if s.stage_name == "retrieve"), None)
        final = next((s for s in reversed(steps) if s.stage_name == "final"), None)
        agg = aggregate_trajectory(
            [s.to_dict() for s in steps],
            consequential_only=True,
            stage_weights=stage_weights,
        )
        test_ids = row.get("test_item_ids") or []
        user_rows.append(
            {
                "user_id": user_id,
                "failed": failed,
                "error": error,
                "n_candidates": len(row.get("candidate_item_ids") or []),
                "n_test_items": len(test_ids),
                "n_final_items": len(final.output_item_ids) if final else 0,
                "final_item_ids": list(final.output_item_ids) if final else [],
                "recall_at_k": None if final is None else (final.utility_metrics or {}).get("recall_at_k"),
                "ndcg_at_k": None if final is None else (final.utility_metrics or {}).get("ndcg_at_k"),
                "final_deviation": None if agg is None else agg.final_deviation,
                "mean_trajectory_deviation": None if agg is None else agg.mean_trajectory_deviation,
                "compressed_mean_trajectory_deviation": None if agg is None else agg.compressed_mean_trajectory_deviation,
                "max_trajectory_deviation": None if agg is None else agg.max_trajectory_deviation,
                "recovery": None if agg is None else agg.recovery,
                "trajectory_variation": None if agg is None else agg.trajectory_variation,
                "minimum_reachable_deviation": None
                if retrieve is None
                else (retrieve.fairness_metrics or {}).get("minimum_reachable_deviation"),
                "stage_deviations": None if agg is None else list(agg.deviations),
                "stage_names": None if agg is None else list(agg.stage_names),
                "stage_deltas": None if agg is None else list(agg.stage_deltas),
            }
        )
    return user_rows, all_steps


def _base_manifest(
    *,
    run_id: str,
    exp: dict[str, Any],
    dataset_name: str,
    model_name: str,
    seed: int,
    env: dict[str, Any],
    status: str,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    payload = {
        "run_id": run_id,
        "timestamp": utc_now_iso(),
        "git_commit": git_commit(),
        "dataset": dataset_name,
        "model": model_name,
        "seed": seed,
        "recbole_version": env.get("recbole_version"),
        "pytorch_version": env.get("pytorch_version"),
        "cuda_version": env.get("cuda_version"),
        "cuda_available": env.get("cuda_available"),
        "gpu_name": env.get("gpu_name"),
        "config_hash": config_hash(_hashable_exp(exp) | {"model": model_name, "seed": seed}),
        "status": status,
        "device_requested": exp.get("device"),
        "python_version": env.get("python_version"),
    }
    if extra:
        payload.update(extra)
    return payload


def _hashable_exp(exp: dict[str, Any]) -> dict[str, Any]:
    skip = {"overwrite", "results_dir"}
    return {k: v for k, v in exp.items() if k not in skip}


def _read_groups(path: Path) -> dict[str, Any]:
    from agentfairbench.utils.io import read_json

    return read_json(path)


def _read_json_if_exists(path: Path) -> Optional[dict[str, Any]]:
    from agentfairbench.utils.io import read_json

    if not path.exists():
        return None
    return read_json(path)


if __name__ == "__main__":
    sys.exit(main())
