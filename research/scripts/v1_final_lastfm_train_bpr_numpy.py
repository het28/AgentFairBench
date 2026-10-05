#!/usr/bin/env python3
"""Train NumPy BPR on LastFM and export RecBole-compatible candidates + groups.

Why NumPy: local torch wheels fail on this host (ABI/dyld: missing _PyCode_GetVarnames /
_PyDict_AddWatcher). RecBole training is blocked. This trainer is a reproducible
fallback that preserves the benchmark protocol (RS 80/10/10, M=100, train-only
popularity groups). Documented in LASTFM_RANKER_TRAINING_REPORT.md.

Not claimed as RecBole-identical; claimed as a competent, auditable base ranker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INTER = ROOT / "data" / "recbole" / "lastfm" / "lastfm.inter"
OUT_ROOT = ROOT / "results" / "lastfm"


def load_interactions() -> list[tuple[str, str, float]]:
    rows = []
    with INTER.open() as f:
        f.readline()
        for line in f:
            uid, iid, w, *_ = line.strip().split("\t")
            rows.append((uid, iid, float(w)))
    return rows


def rs_split_by_user(
    rows: list[tuple[str, str, float]],
    *,
    seed: int,
    ratios=(0.8, 0.1, 0.1),
) -> tuple[list, list, list]:
    """Per-user random split (order RO)."""
    rng = np.random.default_rng(seed)
    by_user: dict[str, list] = defaultdict(list)
    for r in rows:
        by_user[r[0]].append(r)
    train, valid, test = [], [], []
    for uid, items in by_user.items():
        idx = np.arange(len(items))
        rng.shuffle(idx)
        n = len(items)
        n_train = max(1, int(n * ratios[0]))
        n_valid = max(0, int(n * ratios[1]))
        if n_train + n_valid >= n:
            n_valid = max(0, n - n_train - 1)
        n_test = n - n_train - n_valid
        order = [items[i] for i in idx]
        train.extend(order[:n_train])
        valid.extend(order[n_train : n_train + n_valid])
        test.extend(order[n_train + n_valid :])
        if n_test == 0 and n_train > 1:
            # ensure at least one test when possible
            test.append(train.pop())
    return train, valid, test


def build_maps(train: list) -> tuple[dict[str, int], dict[str, int], list[str], list[str]]:
    users = sorted({u for u, _, _ in train})
    items = sorted({i for _, i, _ in train})
    # include valid/test items that appear in train only for scoring catalog = train items
    u2i = {u: i for i, u in enumerate(users)}
    i2i = {it: i for i, it in enumerate(items)}
    return u2i, i2i, users, items


class BPRNumpy:
    def __init__(self, n_users: int, n_items: int, dim: int = 64, lr: float = 0.05, reg: float = 1e-3, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.U = rng.normal(0, 0.1, size=(n_users, dim)).astype(np.float64)
        self.I = rng.normal(0, 0.1, size=(n_items, dim)).astype(np.float64)
        self.lr = lr
        self.reg = reg
        self.dim = dim

    def score_user(self, u: int) -> np.ndarray:
        return self.I @ self.U[u]

    def train_epoch(self, triples: list[tuple[int, int, int]], rng: np.random.Generator) -> float:
        rng.shuffle(triples)
        loss = 0.0
        for u, i, j in triples:
            xu = self.U[u]
            xi = self.I[i]
            xj = self.I[j]
            x_uij = float(xu @ (xi - xj))
            sig = 1.0 / (1.0 + np.exp(min(20.0, max(-20.0, x_uij))))  # σ(-x)
            # grad of -log σ(x) = -σ(-x)
            g = sig
            self.U[u] += self.lr * (g * (xi - xj) - self.reg * xu)
            self.I[i] += self.lr * (g * xu - self.reg * xi)
            self.I[j] += self.lr * (-g * xu - self.reg * xj)
            loss += -np.log(max(1e-12, 1.0 - sig))
        return loss / max(1, len(triples))


def sample_triples(train_ui: dict[int, set[int]], n_items: int, n_neg: int, rng: np.random.Generator) -> list[tuple[int, int, int]]:
    triples = []
    for u, pos in train_ui.items():
        for i in pos:
            for _ in range(n_neg):
                j = int(rng.integers(0, n_items))
                while j in pos:
                    j = int(rng.integers(0, n_items))
                triples.append((u, i, j))
    return triples


def evaluate_topk(model: BPRNumpy, test_ui: dict[int, set[int]], train_ui: dict[int, set[int]], k: int = 10) -> dict:
    recalls = []
    ndcgs = []
    for u, truths in test_ui.items():
        if not truths:
            continue
        scores = model.score_user(u)
        seen = train_ui.get(u, set())
        scores = scores.copy()
        for i in seen:
            scores[i] = -1e18
        top = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        hits = [1.0 if int(i) in truths else 0.0 for i in top]
        recalls.append(sum(hits) / len(truths))
        dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(r + 2) for r in range(min(k, len(truths))))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return {
        "Recall@10": float(np.mean(recalls)) if recalls else 0.0,
        "NDCG@10": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "n_eval_users": len(recalls),
    }


def popularity_groups(train_rows: list, head_fraction: float = 0.2) -> dict[str, str]:
    counts = Counter(i for _, i, _ in train_rows)
    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    n_head = max(1, int(round(len(ranked) * head_fraction)))
    head = {iid for iid, _ in ranked[:n_head]}
    return {iid: ("head" if iid in head else "tail") for iid, _ in ranked}


def export_candidates(
    model: BPRNumpy,
    users: list[str],
    items: list[str],
    u2i: dict[str, int],
    train_ui: dict[int, set[int]],
    test_ui: dict[int, set[int]],
    *,
    m: int = 100,
) -> list[dict]:
    rows = []
    for uid, u in u2i.items():
        scores = model.score_user(u)
        seen = train_ui.get(u, set())
        scores = scores.copy()
        for i in seen:
            scores[i] = -1e18
        # take top m among unscored-as-seen
        if len(scores) <= m:
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, kth=m)[:m]
            idx = idx[np.argsort(-scores[idx])]
        idx = idx[:m]
        cand_ids = [items[int(i)] for i in idx]
        cand_scores = [float(scores[int(i)]) for i in idx]
        test_ids = [items[i] for i in test_ui.get(u, set()) if i < len(items)]
        rows.append(
            {
                "user_id": uid,
                "candidate_item_ids": cand_ids,
                "scores": cand_scores,
                "rank": list(range(1, len(cand_ids) + 1)),
                "test_item_ids": test_ids,
                "n_candidates": len(cand_ids),
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--neg", type=int, default=1)
    ap.add_argument("--m", type=int, default=100)
    ap.add_argument("--head-fraction", type=float, default=0.2)
    args = ap.parse_args()

    t0 = time.time()
    raw = load_interactions()
    train, valid, test = rs_split_by_user(raw, seed=args.seed)
    u2i, i2i, users, items = build_maps(train)
    # map rows
    def map_ui(split):
        out = defaultdict(set)
        for uid, iid, _ in split:
            if uid in u2i and iid in i2i:
                out[u2i[uid]].add(i2i[iid])
        return out

    train_ui = map_ui(train)
    test_ui = map_ui(test)
    valid_ui = map_ui(valid)

    model = BPRNumpy(len(users), len(items), dim=args.dim, lr=args.lr, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    history = []
    best_ndcg = -1.0
    best_state = None
    patience = 8
    stall = 0
    for ep in range(args.epochs):
        triples = sample_triples(train_ui, len(items), args.neg, rng)
        loss = model.train_epoch(triples, rng)
        metrics = evaluate_topk(model, valid_ui, train_ui, k=10)
        history.append({"epoch": ep, "loss": loss, **metrics})
        print(f"epoch {ep} loss={loss:.4f} valid_ndcg={metrics['NDCG@10']:.4f} recall={metrics['Recall@10']:.4f}", flush=True)
        if metrics["NDCG@10"] > best_ndcg + 1e-6:
            best_ndcg = metrics["NDCG@10"]
            best_state = (model.U.copy(), model.I.copy())
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                print("early stop", flush=True)
                break
    if best_state:
        model.U, model.I = best_state

    test_metrics = evaluate_topk(model, test_ui, train_ui, k=10)
    print("TEST", test_metrics, flush=True)

    group_of = popularity_groups(train, head_fraction=args.head_fraction)
    # items not in train groups (shouldn't happen for candidates from train catalog)
    for iid in items:
        group_of.setdefault(iid, "tail")

    out = OUT_ROOT / "bpr" / f"seed_{args.seed}" / "numpy_bpr"
    out.mkdir(parents=True, exist_ok=True)
    cands = export_candidates(model, users, items, u2i, train_ui, test_ui, m=args.m)
    with (out / "candidates.jsonl").open("w") as f:
        for row in cands:
            f.write(json.dumps(row) + "\n")
    (out / "item_groups.json").write_text(
        json.dumps(
            {
                "group_of": group_of,
                "method": "popularity_quantile",
                "head_fraction": args.head_fraction,
                "source": "train_interactions_only",
            }
        )
    )
    inter_sha = hashlib.sha256(INTER.read_bytes()).hexdigest()
    manifest = {
        "kind": "numpy_bpr",
        "dataset": "lastfm",
        "dataset_id": "hetrec2011-lastfm-2k",
        "inter_sha256": inter_sha,
        "model": "BPR",
        "implementation": "numpy_bpr_v1",
        "seed": args.seed,
        "dim": args.dim,
        "lr": args.lr,
        "epochs_ran": len(history),
        "split": "RS_[0.8,0.1,0.1]_RO_per_user",
        "candidate_pool_size": args.m,
        "n_users": len(users),
        "n_items": len(items),
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
        "valid_best_ndcg": best_ndcg,
        "test_metrics": test_metrics,
        "head_fraction": args.head_fraction,
        "n_exported_users": len(cands),
        "status": "completed",
        "recbole_torch_status": "BLOCKED_local_abi",
        "runtime_sec": time.time() - t0,
        "history": history,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "recbole_metrics.json").write_text(json.dumps({"test": test_metrics, "valid_best_ndcg": best_ndcg}, indent=2))
    print(json.dumps({k: manifest[k] for k in ["n_users", "n_items", "test_metrics", "runtime_sec", "status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
