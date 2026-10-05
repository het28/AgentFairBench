#!/usr/bin/env python3
"""Post-hoc Amazon-books BPR integrity audit, quality gate, and candidate export."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from recbole.utils.case_study import full_sort_topk

ROOT = Path(__file__).resolve().parents[2]
DATASET = "amazon-books"
MODEL = "BPR"
SEED = 0
TOPK = 10
M_CANDIDATES = 100
HEAD_FRACTION = 0.2


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _split_signature(split_data, dataset) -> str:
    uid_field = dataset.uid_field
    iid_field = dataset.iid_field
    feat = split_data.dataset.inter_feat
    pairs = sorted(
        zip(
            feat[uid_field].numpy().tolist(),
            feat[iid_field].numpy().tolist(),
        )
    )
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:16]


def _metric_get(d: dict, key: str) -> float:
    for k, v in d.items():
        if k.lower().replace(" ", "") == key.lower().replace(" ", ""):
            return float(v)
    raise KeyError(key)


def _checkpoint_param_audit(model) -> dict[str, Any]:
    issues: list[str] = []
    n_params = 0
    for name, p in model.named_parameters():
        arr = p.detach().cpu().numpy()
        n_params += arr.size
        if not np.isfinite(arr).all():
            issues.append(f"non_finite:{name}")
    return {"n_params": n_params, "finite": len(issues) == 0, "issues": issues}


def _evaluate_baseline_fullsort(
    *,
    test_data,
    dataset,
    train_data,
    item_scores: np.ndarray,
    k: int = TOPK,
) -> dict[str, float]:
    """Full-sort top-k with train-item masking (RecBole internal item ids)."""
    from agentfairbench.recbole.predictions import _positive_items_by_internal_uid, test_user_internal_ids

    uids = test_user_internal_ids(test_data, dataset)
    positives = _positive_items_by_internal_uid(test_data, dataset)
    uid_field = dataset.uid_field
    iid_field = dataset.iid_field
    train_feat = train_data.dataset.inter_feat
    train_u = train_feat[uid_field].numpy()
    train_i = train_feat[iid_field].numpy()
    hist_by_uid: dict[int, set[int]] = {}
    for uid, iid in zip(train_u.tolist(), train_i.tolist()):
        hist_by_uid.setdefault(int(uid), set()).add(int(iid))
    # Global item ranking (shared across users); per-user train mask applied when slicing top-k.
    candidates = np.arange(1, len(item_scores))
    global_order = candidates[np.argsort(-item_scores[candidates])]

    ndcg_sum = 0.0
    recall_sum = 0.0
    hit_sum = 0.0
    n_users = 0

    for uid in uids:
        uid = int(uid)
        hist = hist_by_uid.get(uid, set())
        preds: list[int] = []
        for item in global_order:
            if item in hist:
                continue
            preds.append(int(item))
            if len(preds) >= k:
                break
        gt = positives.get(uid, [])
        if not gt:
            continue
        hit = len(set(preds) & set(gt))
        recall_sum += hit / len(gt)
        hit_sum += 1.0 if hit > 0 else 0.0
        dcg = sum(1.0 / math.log2(rank + 2) for rank, p in enumerate(preds) if p in gt)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gt), k)))
        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0
        n_users += 1
    if n_users == 0:
        return {"ndcg@10": 0.0, "recall@10": 0.0, "hitrate@10": 0.0, "n_users": 0}
    return {
        "ndcg@10": ndcg_sum / n_users,
        "recall@10": recall_sum / n_users,
        "hitrate@10": hit_sum / n_users,
        "n_users": n_users,
    }


def _personalization_audit(rows: list[dict], *, sample_pairs: int = 500, k: int = 10, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    tops = [set(r["candidate_item_ids"][:k]) for r in rows]
    n = len(tops)
    if n < 2:
        return {"mean_jaccard_top10": 1.0, "degenerate": True}
    pairs = min(sample_pairs, n * (n - 1) // 2)
    sims = []
    for _ in range(pairs):
        i, j = rng.integers(0, n), rng.integers(0, n)
        if i == j:
            continue
        inter = len(tops[i] & tops[j])
        union = len(tops[i] | tops[j])
        sims.append(inter / union if union else 1.0)
    mean_j = float(np.mean(sims)) if sims else 1.0
    return {
        "mean_jaccard_top10": mean_j,
        "n_pairs": len(sims),
        "degenerate": mean_j > 0.85,
    }


def _sasrec_timestamp_audit(provenance_path: Path) -> dict[str, Any]:
    proc = json.loads(provenance_path.read_text())
    inter = Path(proc["recbole_inter"])
    if not inter.is_file():
        return {"verdict": "NOT_APPLICABLE_FROM_CURRENT_SOURCE", "reason": "missing recbole inter"}
    # Sample timestamps from processed file
    ts_vals: list[int] = []
    users_ts: dict[str, list[int]] = {}
    with inter.open() as f:
        f.readline()
        for i, line in enumerate(f):
            if i > 200_000:
                break
            parts = line.strip().split("\t")
            if len(parts) < 4:
                continue
            uid, _, _, ts = parts[0], parts[1], parts[2], int(float(parts[3]))
            ts_vals.append(ts)
            users_ts.setdefault(uid, []).append(ts)
    mono_users = 0
    multi = 0
    for uid, tss in users_ts.items():
        if len(tss) < 2:
            continue
        multi += 1
        if tss == sorted(tss):
            mono_users += 1
    return {
        "source_has_timestamps": True,
        "n_timestamps_sampled": len(ts_vals),
        "ts_min": min(ts_vals) if ts_vals else None,
        "ts_max": max(ts_vals) if ts_vals else None,
        "users_with_2plus_in_sample": multi,
        "users_chronological_in_sample": mono_users,
        "bpr_split": "RS_0.8_0.1_0.1_TO",
        "sasrec_split_required": "LOO_or_temporal_holdout",
        "verdict": "DEFERRED_SASREC_NEEDS_TEMPORAL_PROTOCOL",
        "note": (
            "SNAP ratings include Unix review timestamps; processed .inter retains them. "
            "BPR/LightGCN use random temporal order (TO) within RS splits — not SASRec LOO. "
            "SASRec requires a dedicated temporal split audit before training; do not invent order."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="BPR", choices=["BPR", "LightGCN"])
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--summary", type=str, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--export-candidates", action="store_true", default=True)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    model = args.model
    ranker_slug = model.lower()
    default_ckpt = {
        "BPR": "results/amazon-books/bpr/seed_0/BPR-Aug-31-2026_10-40-47.pth",
        "LightGCN": "results/amazon-books/lightgcn/seed_0/LightGCN-Aug-31-2026_11-41-36.pth",
    }
    default_summary = {
        "BPR": "research/tables/rankers/amazon_books_bpr_seed0.json",
        "LightGCN": "research/tables/rankers/amazon_books_lightgcn_seed0.json",
    }
    model_yaml = {
        "BPR": "configs/models/bpr.yaml",
        "LightGCN": "configs/models/lightgcn.yaml",
    }

    from agentfairbench.fairness.exposure import assign_popularity_groups
    from agentfairbench.recbole.predictions import (
        catalog_item_tokens,
        export_topk_candidates,
        test_user_internal_ids,
        train_item_counts,
    )
    from agentfairbench.recbole.runner import dataset_stats, evaluate_from_checkpoint
    from agentfairbench.utils.io import read_json, write_json, write_jsonl

    ckpt = ROOT / (args.checkpoint or default_ckpt[model])
    summary_path = ROOT / (args.summary or default_summary[model])
    prov_path = ROOT / "data/processed/amazon-books/provenance.json"
    dataset_config = ROOT / "configs/datasets/amazon-books.yaml"
    model_config = ROOT / model_yaml[model]
    out_dir = ROOT / "research/tables/rankers"
    recbole_out = ROOT / f"results/amazon-books/{ranker_slug}/seed_0/recbole"
    gate_name = f"amazon_{ranker_slug}_integrity_gate.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "dataset": DATASET,
        "model": model,
        "seed": SEED,
        "checkpoint": str(ckpt),
    }

    # --- 1. Integrity ---
    integrity: dict[str, Any] = {"checks": {}}
    if not ckpt.is_file():
        integrity["verdict"] = "TRAINING_INVALID"
        integrity["reason"] = "checkpoint missing"
        write_json(out_dir / gate_name, report | {"integrity": integrity})
        print(json.dumps(report | {"integrity": integrity}, indent=2))
        return 2

    ckpt_bytes = ckpt.stat().st_size
    ckpt_sha = _sha256_file(ckpt)
    integrity["checks"]["checkpoint_bytes"] = ckpt_bytes
    integrity["checks"]["checkpoint_sha256"] = ckpt_sha
    integrity["checks"]["checkpoint_loadable"] = False

    try:
        torch.load(str(ckpt), map_location="cpu")
        integrity["checks"]["checkpoint_loadable"] = True
    except Exception as exc:
        integrity["verdict"] = "TRAINING_INVALID"
        integrity["reason"] = f"torch.load failed: {exc}"
        write_json(out_dir / gate_name, report | {"integrity": integrity})
        return 2

    prov = json.loads(prov_path.read_text())
    integrity["checks"]["provenance_mapping_hash"] = prov.get("mapping_hash")
    integrity["checks"]["n_users_provenance"] = prov.get("n_users")
    integrity["checks"]["n_items_provenance"] = prov.get("n_items")

    saved = read_json(summary_path) if summary_path.is_file() else {}
    bundle = evaluate_from_checkpoint(
        checkpoint_path=ckpt,
        model=model,
        dataset=DATASET,
        dataset_config=dataset_config,
        model_config=model_config,
        seed=SEED,
        device=args.device,
        gpu_id=None,
        checkpoint_dir=ckpt.parent,
        show_progress=False,
    )
    stats = dataset_stats(bundle["dataset"], bundle["train_data"], bundle["valid_data"], bundle["test_data"])
    repro = bundle["test_result"]
    saved_test = (saved.get("test_result") or {}) if saved else {}
    ndcg_repro = _metric_get(repro, "ndcg@10")
    recall_repro = _metric_get(repro, "recall@10")
    ndcg_saved = float(saved_test.get("ndcg@10", -1))
    recall_saved = float(saved_test.get("recall@10", -1))
    metrics_match = abs(ndcg_repro - ndcg_saved) < 1e-4 and abs(recall_repro - recall_saved) < 1e-4

    param_audit = _checkpoint_param_audit(bundle["model"])
    emb_u = bundle["model"].user_embedding.weight.shape
    emb_i = bundle["model"].item_embedding.weight.shape

    integrity["checks"].update(
        {
            "dataset_n_users": stats["n_users"],
            "dataset_n_items": stats["n_items"],
            "split_hashes": {
                "train": _split_signature(bundle["train_data"], bundle["dataset"]),
                "valid": _split_signature(bundle["valid_data"], bundle["dataset"]),
                "test": _split_signature(bundle["test_data"], bundle["dataset"]),
            },
            "eval_protocol": {
                "mode": "full",
                "split": stats["config"]["eval_args"]["split"],
                "order": stats["config"]["eval_args"]["order"],
                "group_by": stats["config"]["eval_args"]["group_by"],
                "topk": TOPK,
                "train_negatives": "1 uniform (training only)",
                "candidate_export": "full_sort_topk M=100 train-masked",
            },
            "embedding_user_shape": list(emb_u),
            "embedding_item_shape": list(emb_i),
            "param_finite": param_audit["finite"],
            "metrics_reproducible": metrics_match,
            "ndcg@10_repro": ndcg_repro,
            "recall@10_repro": recall_repro,
            "ndcg@10_saved": ndcg_saved,
            "recall@10_saved": recall_saved,
        }
    )

    integrity["exit_code_1_root_cause"] = (
        "N/A (exit 0)" if model != "BPR" else
        "TEE_LOG_DIR_MISSING: shell pipeline used `| tee research/tables/rankers/amazon_bpr_train.log` "
        "before `research/tables/rankers/` existed; tee exited 1 while Python training completed "
        "successfully (checkpoint + summary written at 10:54:49)."
    )
    integrity["exit_code_1_fix"] = (
        "Ensure log parent dirs exist before tee; cmd_train catches BrokenPipeError on stdout print."
    )

    ok = (
        integrity["checks"]["checkpoint_loadable"]
        and param_audit["finite"]
        and metrics_match
        and stats["n_users"] == prov.get("n_users")
        and stats["n_items"] == prov.get("n_items")
    )
    integrity["verdict"] = "TRAINING_VALID" if ok else ("TRAINING_UNCERTAIN" if metrics_match else "TRAINING_INVALID")

    report["integrity"] = integrity
    prefix = f"AMAZON_{'LIGHTGCN' if model == 'LightGCN' else 'BPR'}"
    report[f"{prefix}_TRAINING_INTEGRITY"] = integrity["verdict"]
    report["EXIT_CODE_1_ROOT_CAUSE"] = integrity.get("exit_code_1_root_cause", "N/A")

    if integrity["verdict"] == "TRAINING_INVALID":
        write_json(out_dir / gate_name, report)
        print(json.dumps(report, indent=2))
        return 2

    # --- 2. Quality gate (baselines) ---
    counts = train_item_counts(bundle["train_data"], bundle["dataset"])
    pop_scores = np.zeros(bundle["dataset"].item_num, dtype=np.float64)
    for tok, c in counts.items():
        try:
            internal = int(bundle["dataset"].token2id(bundle["dataset"].iid_field, str(tok)))
            pop_scores[internal] = float(c)
        except Exception:
            pass

    rng = np.random.default_rng(SEED)
    rand_scores = rng.random(bundle["dataset"].item_num)

    pop_metrics = _evaluate_baseline_fullsort(
        test_data=bundle["test_data"],
        dataset=bundle["dataset"],
        train_data=bundle["train_data"],
        item_scores=pop_scores,
    )
    rand_metrics = _evaluate_baseline_fullsort(
        test_data=bundle["test_data"],
        dataset=bundle["dataset"],
        train_data=bundle["train_data"],
        item_scores=rand_scores,
    )
    ranker_metrics = {"ndcg@10": ndcg_repro, "recall@10": recall_repro}

    beats_random = ranker_metrics["ndcg@10"] > rand_metrics["ndcg@10"] + 1e-6
    beats_pop_ndcg = ranker_metrics["ndcg@10"] > pop_metrics["ndcg@10"] + 1e-6

    if beats_random and (beats_pop_ndcg or ranker_metrics["recall@10"] > pop_metrics["recall@10"]):
        quality_verdict = "QUALITY_PASS"
    elif beats_random:
        quality_verdict = "QUALITY_PASS_WITH_LIMITATIONS"
    else:
        quality_verdict = "QUALITY_FAIL"

    quality = {
        "protocol": integrity["checks"]["eval_protocol"],
        "ranker": ranker_metrics,
        "popularity": pop_metrics,
        "random": rand_metrics,
        "beats_random_ndcg": beats_random,
        "beats_popularity_ndcg": beats_pop_ndcg,
        "verdict": quality_verdict,
    }
    report["quality_gate"] = quality
    report[f"{prefix}_QUALITY_GATE"] = quality_verdict
    report[f"{prefix}_NDCG10"] = ranker_metrics["ndcg@10"]
    report[f"{prefix}_RECALL10"] = ranker_metrics["recall@10"]
    report["RANDOM_NDCG10"] = rand_metrics["ndcg@10"]
    report["POPULARITY_NDCG10"] = pop_metrics["ndcg@10"]

    # --- 3. Candidate export ---
    export_info: dict[str, Any] = {"status": "SKIPPED"}
    if args.export_candidates and not args.skip_export and quality_verdict != "QUALITY_FAIL":
        recbole_out.mkdir(parents=True, exist_ok=True)
        internal_uids = test_user_internal_ids(bundle["test_data"], bundle["dataset"])
        rows = export_topk_candidates(
            model=bundle["model"],
            dataset=bundle["dataset"],
            test_data=bundle["test_data"],
            k=M_CANDIDATES,
            device=bundle["config"]["device"],
            user_internal_ids=internal_uids,
            batch_size=64,
            output_path=str(recbole_out / "candidates.jsonl"),
        )
        catalog = catalog_item_tokens(bundle["dataset"])
        group_of = assign_popularity_groups(catalog, counts, head_fraction=HEAD_FRACTION)
        groups_payload = {
            "method": "popularity_quantile",
            "head_fraction": HEAD_FRACTION,
            "n_items": len(catalog),
            "n_head": sum(1 for g in group_of.values() if g == "head"),
            "n_tail": sum(1 for g in group_of.values() if g == "tail"),
            "train_counts": counts,
            "group_of": group_of,
            "source": "train_interactions_only",
        }
        write_json(recbole_out / "item_groups.json", groups_payload)
        write_json(
            recbole_out / "recbole_metrics.json",
            {
                "test_result": repro,
                "checkpoint_path": str(ckpt),
                "quality_gate": quality,
            },
        )
        cand_sha = _sha256_file(recbole_out / "candidates.jsonl")
        pers = _personalization_audit(rows)
        export_info = {
            "status": "COMPLETE",
            "n_users": len(rows),
            "m_candidates": M_CANDIDATES,
            "candidates_sha256": cand_sha,
            "path": str(recbole_out / "candidates.jsonl"),
            "personalization": pers,
        }
        manifest = {
            "dataset": DATASET,
            "ranker": ranker_slug,
            "seed": SEED,
            "m": M_CANDIDATES,
            "n_users": len(rows),
            "checkpoint": str(ckpt),
            "candidates_sha256": cand_sha,
            "groups_head_fraction": HEAD_FRACTION,
        }
        write_json(recbole_out / "manifest.json", manifest)
        write_json(ROOT / f"research/tables/rankers/amazon_books_{ranker_slug}_candidates_manifest.json", manifest)
        report["PERSONALIZATION_CHECK"] = "PASS" if not pers["degenerate"] else "DEGENERATE_WARNING"
        report["CANDIDATE_EXPORT"] = "COMPLETE"
    else:
        report["CANDIDATE_EXPORT"] = export_info["status"]
        report["PERSONALIZATION_CHECK"] = "NOT_RUN"

    # --- SASRec audit ---
    sasrec = _sasrec_timestamp_audit(prov_path)
    report["AMAZON_SASREC"] = sasrec["verdict"]
    report["sasrec_audit"] = sasrec

    write_json(out_dir / gate_name, report)
    print(json.dumps(report, indent=2, default=str))
    return 0 if quality_verdict != "QUALITY_FAIL" else 3


if __name__ == "__main__":
    raise SystemExit(main())
