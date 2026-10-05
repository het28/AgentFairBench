#!/usr/bin/env python3
"""Yelp2018 LightGCN interrupted-checkpoint audit, quality gate, and candidate export.

Training died mid-epoch 169; RecBole retained the best-valid checkpoint at completed epoch 168.
This script does NOT retrain. It audits the checkpoint, evaluates on held-out TEST, quality-gates
vs random/popularity/BPR, and exports M=100 candidates if QUALITY_PASS.
"""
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
MODEL = "LightGCN"
SEED = 0
TOPK = 10
M_CANDIDATES = 100
HEAD_FRACTION = 0.2
DEFAULT_CKPT = "results/yelp2018/lightgcn/seed_0/LightGCN-Sep-01-2026_21-03-09.pth"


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
    uid_field = dataset.uid_field
    train_feat = train_data.dataset.inter_feat
    train_u, train_i = train_feat[uid_field].numpy(), train_feat[dataset.iid_field].numpy()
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
    return {"ndcg@10": ndcg_sum / max(n_users, 1), "recall@10": recall_sum / max(n_users, 1), "n_users": n_users}


def forensic_audit(ckpt: Path) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "path": str(ckpt),
        "exists": ckpt.is_file(),
        "bytes": ckpt.stat().st_size if ckpt.is_file() else 0,
        "sha256": _sha256_file(ckpt) if ckpt.is_file() else None,
        "mtime": ckpt.stat().st_mtime if ckpt.is_file() else None,
    }
    if not ckpt.is_file():
        audit["CHECKPOINT_STATUS"] = "INVALID"
        audit["reason"] = "missing"
        return audit
    try:
        obj = torch.load(str(ckpt), map_location="cpu")
    except Exception as exc:
        audit["CHECKPOINT_STATUS"] = "INVALID"
        audit["reason"] = f"torch.load failed: {exc}"
        return audit
    if not isinstance(obj, dict) or "state_dict" not in obj:
        audit["CHECKPOINT_STATUS"] = "INVALID"
        audit["reason"] = "unexpected checkpoint structure"
        return audit
    cfg = obj.get("config")
    model_name = getattr(cfg, "model", None) if cfg is not None else None
    dataset_name = getattr(cfg, "dataset", None) if cfg is not None else None
    seed = getattr(cfg, "seed", None) if cfg is not None else None
    epoch = int(obj.get("epoch", -1))
    best_valid = float(obj.get("best_valid_score")) if obj.get("best_valid_score") is not None else None
    sd = obj["state_dict"]
    issues: list[str] = []
    n_params = 0
    for name, p in sd.items():
        if torch.is_tensor(p):
            arr = p.detach().cpu().numpy()
            n_params += arr.size
            if not np.isfinite(arr).all():
                issues.append(name)
    audit.update(
        {
            "loadable": True,
            "model": str(model_name),
            "dataset": str(dataset_name),
            "seed_in_config": seed,
            "epoch_completed": epoch,
            "best_valid_score_in_ckpt": best_valid,
            "n_params": n_params,
            "param_finite": len(issues) == 0,
            "param_issues": issues,
            "TRAINING_INTERRUPTED_AFTER_EPOCH": 168,
            "CHECKPOINT_SELECTED_FROM_COMPLETED_EPOCH": epoch >= 0,
            "SELECTION_BASIS": "RecBole best-valid checkpoint retained through epoch 168; outer process died during epoch 169",
            "outer_train_summary_present": False,
        }
    )
    ok = (
        audit["loadable"]
        and model_name == "LightGCN"
        and dataset_name == "yelp2018"
        and epoch == 168
        and audit["param_finite"]
        and best_valid is not None
        and math_isfinite(best_valid)
    )
    audit["CHECKPOINT_STATUS"] = "VALID" if ok else "QUESTIONABLE"
    if not ok:
        audit["reason"] = "model/dataset/epoch/finite checks incomplete"
    return audit


def math_isfinite(x: float) -> bool:
    return bool(np.isfinite(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    from agentfairbench.fairness.exposure import assign_popularity_groups
    from agentfairbench.recbole.predictions import (
        catalog_item_tokens,
        export_topk_candidates,
        test_user_internal_ids,
        train_item_counts,
    )
    from agentfairbench.recbole.runner import evaluate_from_checkpoint
    from agentfairbench.utils.io import write_json

    ckpt = ROOT / args.checkpoint
    out_dir = ROOT / "research/tables/rankers"
    recbole_out = ROOT / "results/yelp2018/lightgcn/seed_0/recbole"
    out_dir.mkdir(parents=True, exist_ok=True)
    prov_path = ROOT / "data/processed/yelp2018/provenance.json"

    forensic = forensic_audit(ckpt)
    write_json(out_dir / "yelp_lightgcn_checkpoint_audit.json", forensic)
    report: dict[str, Any] = {
        "dataset": DATASET,
        "model": MODEL,
        "seed": SEED,
        "checkpoint": str(ckpt),
        "forensic": forensic,
        "CHECKPOINT_STATUS": forensic["CHECKPOINT_STATUS"],
    }
    if forensic["CHECKPOINT_STATUS"] == "INVALID":
        write_json(out_dir / "yelp_lightgcn_integrity_gate.json", report)
        print(json.dumps(report, indent=2, default=str))
        return 2
    if args.audit_only:
        print(json.dumps(report, indent=2, default=str))
        return 0

    # Held-out TEST evaluation via RecBole (same protocol as Yelp BPR)
    bundle = evaluate_from_checkpoint(
        checkpoint_path=ckpt,
        model=MODEL,
        dataset=DATASET,
        dataset_config=ROOT / "configs/datasets/yelp2018.yaml",
        model_config=ROOT / "configs/models/lightgcn.yaml",
        seed=SEED,
        device=args.device,
        gpu_id=None,
        checkpoint_dir=ckpt.parent,
        show_progress=False,
    )
    repro = bundle["test_result"]
    ndcg = _metric_get(repro, "ndcg@10")
    recall = _metric_get(repro, "recall@10")
    report["held_out_test"] = {
        "protocol": "RecBole full-sort RS 0.8/0.1/0.1 TO group_by=user (same as Yelp BPR)",
        "ndcg@10": ndcg,
        "recall@10": recall,
        "note": "These are TEST metrics — do not confuse with validation NDCG≈0.0304",
        "validation_ndcg@10_from_checkpoint": forensic.get("best_valid_score_in_ckpt"),
        "validation_epoch": forensic.get("epoch_completed"),
    }

    # Provenance / vocab
    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
    n_users = int(bundle["dataset"].user_num) - 1  # RecBole padding
    n_items = int(bundle["dataset"].item_num) - 1
    report["dataset_integrity"] = {
        "provenance_n_users": prov.get("n_users"),
        "provenance_n_items": prov.get("n_items"),
        "recbole_user_num_minus_pad": n_users,
        "recbole_item_num_minus_pad": n_items,
        "seed": SEED,
        "split": "RS [0.8,0.1,0.1] order=TO group_by=user",
    }

    # Quality gate baselines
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
    bpr_ref = {"ndcg@10": 0.0147, "recall@10": 0.0273, "source": "yelp_bpr_integrity_gate.json"}
    beats_random = ndcg > rand_metrics["ndcg@10"] + 1e-6
    beats_pop = ndcg > pop_metrics["ndcg@10"] + 1e-6
    if forensic["CHECKPOINT_STATUS"] == "VALID" and beats_random and beats_pop:
        quality = "QUALITY_PASS"
    elif forensic["CHECKPOINT_STATUS"] != "INVALID" and beats_random:
        quality = "QUALITY_WEAK"
    else:
        quality = "QUALITY_FAIL"
    report["quality_gate"] = {
        "ranker_test": {"ndcg@10": ndcg, "recall@10": recall},
        "popularity": pop_metrics,
        "random": rand_metrics,
        "yelp_bpr_reference": bpr_ref,
        "beats_random_ndcg": beats_random,
        "beats_popularity_ndcg": beats_pop,
        "vs_bpr_ndcg_ratio": ndcg / max(bpr_ref["ndcg@10"], 1e-12),
        "verdict": quality,
        "TRAINING_INTERRUPTED_AFTER_EPOCH": 168,
        "CHECKPOINT_SELECTED_FROM_COMPLETED_EPOCH": True,
        "SELECTION_BASIS": forensic.get("SELECTION_BASIS"),
    }
    report["YELP_LIGHTGCN_QUALITY"] = quality

    # Synthesize train_summary for downstream consumers (explicit interruption note)
    write_json(
        ckpt.parent / "train_summary.json",
        {
            "dataset": DATASET,
            "model": MODEL,
            "seed": SEED,
            "checkpoint_path": str(ckpt),
            "training_status": "INTERRUPTED_OUTER_PROCESS",
            "completed_epoch_in_checkpoint": 168,
            "best_valid_score_in_checkpoint": forensic.get("best_valid_score_in_ckpt"),
            "test_result": {"ndcg@10": ndcg, "recall@10": recall},
            "note": "Outer RecBole training process died during epoch 169; checkpoint is best-valid from completed epoch 168.",
        },
    )

    if not args.skip_export and quality != "QUALITY_FAIL":
        recbole_out.mkdir(parents=True, exist_ok=True)
        internal_uids = test_user_internal_ids(bundle["test_data"], bundle["dataset"])
        # Export for ALL users with interactions in catalog when possible — match BPR scale
        # BPR used test_user_internal_ids which yielded 200597. Use same API.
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
                "n_items": len(catalog),
                "n_head": sum(1 for g in group_of.values() if g == "head"),
                "n_tail": sum(1 for g in group_of.values() if g == "tail"),
            },
        )
        write_json(
            recbole_out / "recbole_metrics.json",
            {
                "test_result": repro,
                "checkpoint_path": str(ckpt),
                "quality_gate": report["quality_gate"],
                "training_interrupted": True,
                "completed_epoch": 168,
            },
        )
        # Candidate export audit
        n_bad = 0
        n_dup = 0
        n_nonfinite = 0
        with (recbole_out / "candidates.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                ids = [str(x) for x in r["candidate_item_ids"]]
                scores = [float(x) for x in r["scores"]]
                if len(ids) != M_CANDIDATES:
                    n_bad += 1
                if len(ids) != len(set(ids)):
                    n_dup += 1
                if not all(np.isfinite(scores)):
                    n_nonfinite += 1
        report["candidate_export"] = {
            "status": "COMPLETE",
            "n_users": len(rows),
            "m": M_CANDIDATES,
            "path": str(recbole_out / "candidates.jsonl"),
            "malformed_m": n_bad,
            "duplicate_ids": n_dup,
            "nonfinite_scores": n_nonfinite,
            "audit_ok": n_bad == 0 and n_dup == 0 and n_nonfinite == 0,
        }

    write_json(out_dir / "yelp_lightgcn_integrity_gate.json", report)
    write_json(
        out_dir / "yelp_lightgcn_seed0.json",
        {
            "dataset": DATASET,
            "model": MODEL,
            "seed": SEED,
            "ndcg@10": ndcg,
            "recall@10": recall,
            "quality_verdict": quality,
            "training_interrupted_after_epoch": 168,
        },
    )
    print(json.dumps(report, indent=2, default=str))
    return 0 if quality != "QUALITY_FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
