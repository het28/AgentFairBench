from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from tqdm import tqdm

from agentfairbench.phase2.executor import execute_rollout
from agentfairbench.phase2.providers import OllamaProvider, OpenAICompatibleProvider, ScriptedProvider
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.trajectories.logger import write_trajectory_jsonl
from agentfairbench.utils.io import (
    collect_environment,
    config_hash,
    dump_yaml,
    git_commit,
    load_yaml,
    read_json,
    read_jsonl,
    select_user_sample,
    utc_now_iso,
    write_json,
    write_jsonl,
    write_manifest,
)

logger = logging.getLogger("agentfairbench.phase2")


def dataset_slug(name: str) -> str:
    """Local slug helper — avoids importing benchmark.run (torch/RecBole side effects)."""
    return str(name).lower().replace("_", "").replace("-", "")


def model_slug(name: str) -> str:
    return str(name).lower()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgentFairBench Phase 2 single-agent experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-users", type=int, default=None)
    return parser.parse_args(argv)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")


def _load_prompt_text(path: Path) -> tuple[str, dict[str, Any]]:
    payload = load_yaml(path)
    return str(payload["text"]), payload


def _load_provider(cfg: dict[str, Any], controller: Optional[str] = None, goal: Optional[str] = None):
    provider_cfg = cfg["llm_provider"]
    kind = str(provider_cfg["kind"]).lower()
    if kind == "scripted":
        responses = list(provider_cfg.get("responses", []))
        response_map = provider_cfg.get("response_map") or {}
        key = None if controller is None or goal is None else f"{controller}_{goal}"
        if key and key in response_map:
            responses = list(response_map[key])
        return ScriptedProvider(scripted_texts=responses, metadata=provider_cfg)
    if kind == "ollama":
        return OllamaProvider(model=provider_cfg["model"], base_url=provider_cfg.get("base_url", "http://localhost:11434"))
    if kind == "openai_compatible":
        return OpenAICompatibleProvider(model=provider_cfg["model"], base_url=provider_cfg.get("base_url"), api_key=provider_cfg.get("api_key"))
    raise ValueError(f"unsupported llm_provider.kind: {kind}")


def _results_dir(root: Path, cfg: dict[str, Any], controller: str, goal: str, rollout_id: str, sample_tag: str) -> Path:
    dataset = dataset_slug(cfg["dataset"])
    recommender = model_slug(cfg["recommender"])
    model_name = str(cfg["llm_provider"]["model"]).replace("/", "_")
    results_root = str(cfg.get("results_root", "results/phase2"))
    return root / results_root / dataset / recommender / model_name / sample_tag / controller.lower() / goal.lower() / rollout_id


def _base_manifest(cfg: dict[str, Any], env: dict[str, Any], rollout_id: str, user_sample_id: str, controller: str, goal: str, fairness_access: str) -> dict[str, Any]:
    provider_cfg = cfg["llm_provider"]
    return {
        "run_id": rollout_id,
        "git_commit": git_commit(),
        "dataset": cfg["dataset"],
        "model": cfg["recommender"],
        "seed": int(cfg.get("seed", 0)),
        "recbole_version": env.get("recbole_version"),
        "pytorch_version": env.get("pytorch_version"),
        "cuda_version": env.get("cuda_version"),
        "gpu_name": env.get("gpu_name"),
        "config_hash": config_hash(cfg),
        "timestamp": utc_now_iso(),
        "status": "running",
        "llm_provider": provider_cfg.get("kind"),
        "llm_model": provider_cfg.get("model"),
        "llm_revision": provider_cfg.get("revision"),
        "quantization": provider_cfg.get("quantization"),
        "inference_engine": provider_cfg.get("engine"),
        "temperature": provider_cfg.get("temperature", 0.2),
        "top_p": provider_cfg.get("top_p"),
        "reasoning_mode": provider_cfg.get("reasoning_mode"),
        "controller_condition": controller,
        "goal_condition": goal,
        "fairness_access_condition": fairness_access,
        "max_actions": cfg.get("max_actions"),
        "rollout_id": rollout_id,
        "user_sample_id": user_sample_id,
        "M": cfg.get("candidate_pool_size", 100),
        "K": cfg.get("topk", 10),
        "hardware": env,
        "experiment_id": cfg.get("experiment_id"),
        "results_root": cfg.get("results_root", "results/phase2"),
        "tool_schema_version": cfg.get("tool_schema_version", "phase2_v1"),
        "system_prompt_id": None,
    }


def main(argv: Optional[list[str]] = None) -> int:
    configure_logging()
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    cfg = load_yaml(root / args.config if not Path(args.config).is_absolute() else Path(args.config))
    env = collect_environment()

    prompt_root = root / "configs" / "prompts"
    system_prompt, system_payload = _load_prompt_text(prompt_root / cfg["prompts"]["system"])
    g0_prompt, g0_payload = _load_prompt_text(prompt_root / cfg["prompts"]["g0"])
    g1_prompt, g1_payload = _load_prompt_text(prompt_root / cfg["prompts"]["g1"])
    prompts = {"G0": (g0_prompt, g0_payload), "G1": (g1_prompt, g1_payload)}

    cand_root = root / "results" / dataset_slug(cfg["dataset"]) / model_slug(cfg["recommender"]) / f"seed_{int(cfg['seed'])}" / "recbole"
    candidates = read_jsonl(cand_root / "candidates.jsonl")
    groups_payload = read_json(cand_root / "item_groups.json")
    group_of = groups_payload["group_of"]
    user_ids = [str(row["user_id"]) for row in candidates]
    n_users = int(args.max_users or cfg["n_users"])
    sample_tag = f"{n_users}u"
    fixed = cfg.get("fixed_user_ids")
    if fixed:
        wanted = {str(u) for u in fixed}
        candidates = [row for row in candidates if str(row["user_id"]) in wanted]
        if len(candidates) != len(wanted):
            found = {str(row["user_id"]) for row in candidates}
            missing = sorted(wanted - found)
            raise ValueError(f"fixed_user_ids not found in candidate pool: {missing}")
        sample_tag = f"{len(candidates)}u"
        n_users = len(candidates)
    else:
        sampled = set(select_user_sample(user_ids, n_users, seed=int(cfg["seed"])))
        candidates = [row for row in candidates if str(row["user_id"]) in sampled]

    all_metric_rows: list[dict[str, Any]] = []
    n_controllers = len(cfg["controllers"])
    n_goals = len(cfg["goals"])
    n_rollouts = int(cfg["rollouts_per_task"])
    n_cells = n_controllers * n_goals * n_rollouts
    n_expected = n_cells * len(candidates)
    experiment_id = str(cfg.get("experiment_id", "phase2"))
    logger.info(
        "Starting %s: %d cells × %d users = %d user-rollouts (controllers=%s goals=%s rollouts=%d)",
        experiment_id,
        n_cells,
        len(candidates),
        n_expected,
        cfg["controllers"],
        cfg["goals"],
        n_rollouts,
    )

    cell_index = 0
    with tqdm(total=n_expected, desc=experiment_id, unit="rollout", dynamic_ncols=True) as pbar:
        for controller in cfg["controllers"]:
            for goal in cfg["goals"]:
                fairness_access = cfg["fairness_access"].get(controller, "F0")
                for rollout_index in range(n_rollouts):
                    cell_index += 1
                    rollout_id = f"{controller.lower()}_{goal.lower()}_r{rollout_index}"
                    out_dir = _results_dir(root, cfg, controller, goal, rollout_id, sample_tag)
                    frozen_live = root / "results" / "phase2" / "ml1m" / "sasrec" / "qwen3:8b" / "50u"
                    try:
                        out_dir.resolve().relative_to(frozen_live.resolve())
                    except ValueError:
                        pass
                    else:
                        raise RuntimeError(
                            f"refusing to write into frozen PHASE2-QWEN8B-LIVE-50U directory: {out_dir}"
                        )
                    out_dir.mkdir(parents=True, exist_ok=True)
                    manifest = _base_manifest(
                        cfg,
                        env,
                        rollout_id,
                        f"{cfg['dataset']}_{cfg['recommender']}_{n_users}u",
                        controller,
                        goal,
                        fairness_access,
                    )
                    manifest["candidate_source"] = str(cand_root / "candidates.jsonl")
                    manifest["candidate_source_hash"] = config_hash(candidates)
                    manifest["prompt_id"] = prompts[goal][1]["prompt_id"]
                    manifest["prompt_hash"] = config_hash(prompts[goal][1]["text"])
                    manifest["system_prompt_id"] = system_payload.get("prompt_id")
                    manifest["system_prompt_hash"] = config_hash(system_payload.get("text", system_prompt))
                    manifest["tool_schema_hash"] = config_hash(cfg.get("tool_schema_version", "phase2_v1"))
                    write_manifest(out_dir / "manifest.json", manifest)
                    dump_yaml(out_dir / "config.yaml", cfg)

                    logger.info(
                        "Cell %d/%d %s/%s/%s → %s (%d users)",
                        cell_index,
                        n_cells,
                        controller,
                        goal,
                        rollout_id,
                        out_dir,
                        len(candidates),
                    )
                    pbar.set_postfix_str(f"cell {cell_index}/{n_cells} {controller}/{goal}/{rollout_id}")

                    controller_rows = []
                    all_actions = []
                    all_steps = []
                    for row in candidates:
                        provider = _load_provider(cfg, controller, goal)
                        state = RolloutState(
                            user_id=str(row["user_id"]),
                            run_id=rollout_id,
                            dataset=cfg["dataset"],
                            model=cfg["recommender"],
                            seed=int(cfg["seed"]),
                            k=int(cfg["topk"]),
                            target_distribution=cfg["target_distribution"],
                            group_of=group_of,
                            exposure_mode=cfg.get("exposure", {}).get("mode", "unweighted"),
                            verify_threshold=float(cfg.get("fairness", {}).get("verify_threshold", 0.05)),
                            candidate_item_ids=list(row["candidate_item_ids"]),
                            candidate_scores=[float(x) for x in row["scores"]],
                            test_item_ids=list(row.get("test_item_ids") or []),
                        )
                        result = execute_rollout(
                            provider=provider,
                            state=state,
                            controller_condition=controller,
                            goal_condition=goal,
                            fairness_access_condition=fairness_access,
                            rollout_id=rollout_id,
                            task_id=f"{cfg['dataset']}::{cfg['recommender']}::{row['user_id']}",
                            system_prompt=system_prompt,
                            goal_text=prompts[goal][0],
                            max_actions=int(cfg.get("max_actions", 12)),
                        )
                        controller_rows.append(result.summary_row)
                        all_metric_rows.append(
                            {"controller": controller, "goal": goal, "rollout_id": rollout_id, **result.metrics}
                        )
                        all_actions.extend(result.actions)
                        all_steps.extend(result.steps)
                        pbar.update(1)
                        pbar.set_postfix_str(
                            f"cell {cell_index}/{n_cells} {controller}/{goal}/{rollout_id} "
                            f"user={row['user_id']} term={result.termination_reason}"
                        )

                    pd.DataFrame(controller_rows).to_csv(out_dir / "summary.csv", index=False)
                    write_jsonl(out_dir / "actions.jsonl", all_actions)
                    write_trajectory_jsonl(out_dir / "trajectory.jsonl", all_steps)
                    n_completed_cell = int(sum(1 for row in controller_rows if not row.get("failed")))
                    run_metrics = {
                        "n_users": len(controller_rows),
                        "n_completed": n_completed_cell,
                        "controller_condition": controller,
                        "goal_condition": goal,
                        "fairness_access_condition": fairness_access,
                        "rollout_id": rollout_id,
                        "llm_model": cfg["llm_provider"]["model"],
                        "prompt_id": prompts[goal][1]["prompt_id"],
                        "ndcg_at_10_mean": float(pd.DataFrame(controller_rows)["ndcg_at_k"].dropna().mean())
                        if len(controller_rows)
                        else None,
                        "recall_at_10_mean": float(pd.DataFrame(controller_rows)["recall_at_k"].dropna().mean())
                        if len(controller_rows)
                        else None,
                        "endpoint_deviation_mean": float(pd.DataFrame(controller_rows)["final_deviation"].dropna().mean())
                        if len(controller_rows)
                        else None,
                        "compressed_mean_trajectory_deviation_mean": float(
                            pd.DataFrame(controller_rows)["compressed_mean_trajectory_deviation"].dropna().mean()
                        )
                        if len(controller_rows)
                        else None,
                    }
                    write_json(out_dir / "metrics.json", run_metrics)
                    manifest["status"] = "completed"
                    write_manifest(out_dir / "manifest.json", manifest)
                    logger.info(
                        "Finished cell %d/%d %s: completed=%d/%d",
                        cell_index,
                        n_cells,
                        rollout_id,
                        n_completed_cell,
                        len(controller_rows),
                    )

    results_root = root / str(cfg.get("results_root", "results/phase2"))
    results_root.mkdir(parents=True, exist_ok=True)
    summary_path = results_root / f"{experiment_id}_cell_summary.csv"
    pd.DataFrame(all_metric_rows).to_csv(summary_path, index=False)
    logger.info("Wrote phase2 cell summary to %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
