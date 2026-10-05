#!/usr/bin/env python3
"""Yelp2018 BPR integrity audit, quality gate, and candidate export."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATASET = "yelp2018"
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


def _metric_get(d: dict, key: str) -> float:
    for k, v in d.items():
        if k.lower().replace(" ", "") == key.lower().replace(" ", ""):
            return float(v)
    raise KeyError(key)


def _evaluate_baseline_fullsort(*, test_data, dataset, train_data, item_scores, k=TOPK):
    from agentfairbench.recbole.predictions import _positive_items_by_internal_uid, test_user_internal_ids

    uids = test_user_internal_ids(test_data, dataset)
    positives = _positive_items_by_internal_uid(test_data, dataset)
    uid_field, iid_field = dataset.uid_field, dataset.iid_field
    train_feat = train_data.dataset.inter_feat
    train_u, train_i = train_feat[uid_field].numpy(), train_feat[iid_field].numpy()
    hist_by_uid: dict[int, set[int]] = {}
    for uid, iid in zip(train_u.tolist(), train_i.tolist()):
        hist_by_uid.setdefault(int(uid), set()).add(int(iid))
    candidates = np.arange(1, len(item_scores))
    global_order = candidates[np.argsort(-item_scores[candidates])]
    ndcg_sum = recall_sum = 0.0
    n_users = 0
    for uid in uids:
        uid = int(uid)
        hist = hist_by_uid.get(uid, set())
        preds: list[int] = []
        for item in global_order:
            if int(item) not in hist:
                preds.append(int(item))
            if len(preds) >= k:
                break
        pos = positives.get(uid, set())
        if isinstance(pos, list):
            pos = set(pos)
        if not pos:
            continue
        hits = len(set(preds) & pos)
        recall_sum += hits / len(pos)
        dcg = sum(1.0 / np.log2(r + 2) for r, p in enumerate(preds) if p in pos)
        idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(pos), k)))
        ndcg_sum += dcg / idcg if idcg > 0 else 0.0
        n_users += 1
    return {"ndcg@10": ndcg_sum / max(n_users, 1), "recall@10": recall_sum / max(n_users, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="results/yelp2018/bpr/seed_0/BPR-Sep-01-2026_18-56-39.pth")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    from agentfairbench.fairness.exposure import assign_popularity_groups
    from agentfairbench.recbole.predictions import (
        catalog_item_tokens,
        export_topk_candidates,
        test_user_internal_ids,
        train_item_counts,
    )
    from agentfairbench.recbole.runner import evaluate_from_checkpoint
    from agentfairbench.utils.io import read_json, write_json

    ckpt = ROOT / args.checkpoint
    summary_path = ROOT / "results/yelp2018/bpr/seed_0/train_summary.json"
    prov_path = ROOT / "data/processed/yelp2018/provenance.json"
    out_dir = ROOT / "research/tables/rankers"
    recbole_out = ROOT / "results/yelp2018/bpr/seed_0/recbole"
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"dataset": DATASET, "model": MODEL, "seed": SEED, "checkpoint": str(ckpt)}
    if not ckpt.is_file():
        report["integrity"] = {"verdict": "TRAINING_INVALID", "reason": "checkpoint missing"}
        write_json(out_dir / "yelp_bpr_integrity_gate.json", report)
        print(json.dumps(report, indent=2))
        return 2

    torch.load(str(ckpt), map_location="cpu")
    bundle = evaluate_from_checkpoint(
        checkpoint_path=ckpt,
        model=MODEL,
        dataset=DATASET,
        dataset_config=ROOT / "configs/datasets/yelp2018.yaml",
        model_config=ROOT / "configs/models/bpr.yaml",
        seed=SEED,
        device=args.device,
        gpu_id=None,
        checkpoint_dir=ckpt.parent,
        show_progress=False,
    )
    saved = read_json(summary_path) if summary_path.is_file() else {}
    repro = bundle["test_result"]
    ndcg = _metric_get(repro, "ndcg@10")
    recall = _metric_get(repro, "recall@10")
    saved_test = saved.get("test_result") or {}
    metrics_match = abs(ndcg - float(saved_test.get("ndcg@10", -1))) < 1e-3

    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
    report["integrity"] = {
        "verdict": "TRAINING_VALID" if metrics_match else "TRAINING_UNCERTAIN",
        "checkpoint_sha256": _sha256_file(ckpt),
        "ndcg@10": ndcg,
        "recall@10": recall,
        "metrics_reproducible": metrics_match,
    }

    counts = train_item_counts(bundle["train_data"], bundle["dataset"])
    pop_scores = np.zeros(bundle["dataset"].item_num, dtype=np.float64)
    for tok, c in counts.items():
        try:
            internal = int(bundle["dataset"].token2id(bundle["dataset"].iid_field, str(tok)))
            pop_scores[internal] = float(c)
        except Exception:
            pass
    rng = np.random.default_rng(SEED)
    rand_scores = rng.random(len(pop_scores))
    pop_metrics = _evaluate_baseline_fullsort(
        test_data=bundle["test_data"], dataset=bundle["dataset"], train_data=bundle["train_data"], item_scores=pop_scores
    )
    rand_metrics = _evaluate_baseline_fullsort(
        test_data=bundle["test_data"], dataset=bundle["dataset"], train_data=bundle["train_data"], item_scores=rand_scores
    )
    ranker_metrics = {"ndcg@10": ndcg, "recall@10": recall}
    beats_random = ranker_metrics["ndcg@10"] > rand_metrics["ndcg@10"] + 1e-6
    beats_pop = ranker_metrics["ndcg@10"] > pop_metrics["ndcg@10"] + 1e-6
    quality_verdict = "QUALITY_PASS" if beats_random and beats_pop else ("QUALITY_PASS_WITH_LIMITATIONS" if beats_random else "QUALITY_FAIL")
    report["quality_gate"] = {
        "ranker": ranker_metrics,
        "popularity": pop_metrics,
        "random": rand_metrics,
        "verdict": quality_verdict,
    }

    if not args.skip_export and quality_verdict != "QUALITY_FAIL":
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
        write_json(
            recbole_out / "item_groups.json",
            {
                "method": "popularity_quantile",
                "head_fraction": HEAD_FRACTION,
                "group_of": group_of,
                "source": "train_interactions_only",
            },
        )
        write_json(
            recbole_out / "recbole_metrics.json",
            {"test_result": repro, "checkpoint_path": str(ckpt), "quality_gate": report["quality_gate"]},
        )
        report["candidate_export"] = {"status": "COMPLETE", "n_users": len(rows), "path": str(recbole_out / "candidates.jsonl")}

    write_json(out_dir / "yelp_bpr_integrity_gate.json", report)
    write_json(out_dir / "yelp_books_bpr_seed0.json", {"dataset": DATASET, "model": MODEL, "seed": SEED, **ranker_metrics, "quality_verdict": quality_verdict})
    print(json.dumps(report, indent=2))
    return 0 if quality_verdict != "QUALITY_FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
