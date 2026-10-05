#!/usr/bin/env python3
"""Train NumPy LightGCN-style embeddings on LastFM (BPR loss on convolved embeddings).

Same torch-block rationale as v1_final_lastfm_train_bpr_numpy.py.
Simplified LightGCN: L layers of normalized bipartite propagation + BPR on final reps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# reuse helpers
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1_final_lastfm_train_bpr_numpy import (  # noqa: E402
    build_maps,
    evaluate_topk,
    export_candidates,
    load_interactions,
    popularity_groups,
    rs_split_by_user,
    sample_triples,
)

ROOT = Path(__file__).resolve().parents[2]
INTER = ROOT / "data" / "recbole" / "lastfm" / "lastfm.inter"
OUT_ROOT = ROOT / "results" / "lastfm"


def build_norm_adj(train_ui: dict[int, set[int]], n_users: int, n_items: int):
    """Return sparse COO lists for normalized bipartite adjacency."""
    deg_u = np.zeros(n_users)
    deg_i = np.zeros(n_items)
    edges = []
    for u, items in train_ui.items():
        for i in items:
            edges.append((u, i))
            deg_u[u] += 1
            deg_i[i] += 1
    # A_norm[u,i] = 1/sqrt(du*di)
    rows_u, cols_i, vals = [], [], []
    for u, i in edges:
        w = 1.0 / np.sqrt(max(deg_u[u], 1) * max(deg_i[i], 1))
        rows_u.append(u)
        cols_i.append(i)
        vals.append(w)
    return np.asarray(rows_u), np.asarray(cols_i), np.asarray(vals), deg_u, deg_i


class LightGCNNumpy:
    def __init__(self, n_users, n_items, dim=64, n_layers=3, lr=0.01, reg=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        self.E_u = rng.normal(0, 0.1, size=(n_users, dim)).astype(np.float64)
        self.E_i = rng.normal(0, 0.1, size=(n_items, dim)).astype(np.float64)
        self.n_layers = n_layers
        self.lr = lr
        self.reg = reg
        self.n_users = n_users
        self.n_items = n_items
        self.U = self.E_u.copy()
        self.I = self.E_i.copy()

    def propagate(self, rows_u, cols_i, vals):
        Eu, Ei = self.E_u, self.E_i
        all_u = [Eu]
        all_i = [Ei]
        for _ in range(self.n_layers):
            # items <- users
            new_i = np.zeros_like(Ei)
            np.add.at(new_i, cols_i, Eu[rows_u] * vals[:, None])
            # users <- items
            new_u = np.zeros_like(Eu)
            np.add.at(new_u, rows_u, Ei[cols_i] * vals[:, None])
            Eu, Ei = new_u, new_i
            all_u.append(Eu)
            all_i.append(Ei)
        self.U = np.mean(all_u, axis=0)
        self.I = np.mean(all_i, axis=0)

    def score_user(self, u: int) -> np.ndarray:
        return self.I @ self.U[u]

    def train_epoch(self, triples, rows_u, cols_i, vals, rng):
        self.propagate(rows_u, cols_i, vals)
        rng.shuffle(triples)
        loss = 0.0
        # Update base embeddings with BPR using final representations' gradients approximated
        # via chain through mean — use final U/I for scores but update E_u/E_i (LightGCN practice).
        for u, i, j in triples:
            xu = self.U[u]
            xi = self.I[i]
            xj = self.I[j]
            x_uij = float(xu @ (xi - xj))
            sig = 1.0 / (1.0 + np.exp(min(20.0, max(-20.0, x_uij))))
            g = sig
            # update ego embeddings
            self.E_u[u] += self.lr * (g * (xi - xj) - self.reg * self.E_u[u])
            self.E_i[i] += self.lr * (g * xu - self.reg * self.E_i[i])
            self.E_i[j] += self.lr * (-g * xu - self.reg * self.E_i[j])
            loss += -np.log(max(1e-12, 1.0 - sig))
        self.propagate(rows_u, cols_i, vals)
        return loss / max(1, len(triples))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--neg", type=int, default=1)
    ap.add_argument("--m", type=int, default=100)
    ap.add_argument("--head-fraction", type=float, default=0.2)
    args = ap.parse_args()

    t0 = time.time()
    raw = load_interactions()
    train, valid, test = rs_split_by_user(raw, seed=args.seed)
    u2i, i2i, users, items = build_maps(train)

    def map_ui(split):
        out = defaultdict(set)
        for uid, iid, _ in split:
            if uid in u2i and iid in i2i:
                out[u2i[uid]].add(i2i[iid])
        return out

    train_ui = map_ui(train)
    test_ui = map_ui(test)
    valid_ui = map_ui(valid)
    rows_u, cols_i, vals, _, _ = build_norm_adj(train_ui, len(users), len(items))

    model = LightGCNNumpy(len(users), len(items), dim=args.dim, n_layers=args.layers, lr=args.lr, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    history = []
    best_ndcg = -1.0
    best_state = None
    stall = 0
    for ep in range(args.epochs):
        triples = sample_triples(train_ui, len(items), args.neg, rng)
        # subsample triples for speed (LightGCN epoch is heavier)
        if len(triples) > 200000:
            pick = rng.choice(len(triples), size=200000, replace=False)
            triples = [triples[i] for i in pick]
        loss = model.train_epoch(triples, rows_u, cols_i, vals, rng)
        metrics = evaluate_topk(model, valid_ui, train_ui, k=10)
        history.append({"epoch": ep, "loss": loss, **metrics})
        print(f"epoch {ep} loss={loss:.4f} valid_ndcg={metrics['NDCG@10']:.4f}", flush=True)
        if metrics["NDCG@10"] > best_ndcg + 1e-6:
            best_ndcg = metrics["NDCG@10"]
            best_state = (model.E_u.copy(), model.E_i.copy(), model.U.copy(), model.I.copy())
            stall = 0
        else:
            stall += 1
            if stall >= 6:
                print("early stop", flush=True)
                break
    if best_state:
        model.E_u, model.E_i, model.U, model.I = best_state

    test_metrics = evaluate_topk(model, test_ui, train_ui, k=10)
    print("TEST", test_metrics, flush=True)
    group_of = popularity_groups(train, head_fraction=args.head_fraction)
    for iid in items:
        group_of.setdefault(iid, "tail")

    out = OUT_ROOT / "lightgcn" / f"seed_{args.seed}" / "numpy_lightgcn"
    out.mkdir(parents=True, exist_ok=True)
    cands = export_candidates(model, users, items, u2i, train_ui, test_ui, m=args.m)
    with (out / "candidates.jsonl").open("w") as f:
        for row in cands:
            f.write(json.dumps(row) + "\n")
    (out / "item_groups.json").write_text(
        json.dumps({"group_of": group_of, "method": "popularity_quantile", "head_fraction": args.head_fraction, "source": "train_interactions_only"})
    )
    manifest = {
        "kind": "numpy_lightgcn",
        "dataset": "lastfm",
        "model": "LightGCN",
        "implementation": "numpy_lightgcn_v1",
        "seed": args.seed,
        "dim": args.dim,
        "n_layers": args.layers,
        "split": "RS_[0.8,0.1,0.1]_RO_per_user",
        "candidate_pool_size": args.m,
        "n_users": len(users),
        "n_items": len(items),
        "test_metrics": test_metrics,
        "valid_best_ndcg": best_ndcg,
        "n_exported_users": len(cands),
        "status": "completed",
        "recbole_torch_status": "BLOCKED_local_abi",
        "inter_sha256": hashlib.sha256(INTER.read_bytes()).hexdigest(),
        "runtime_sec": time.time() - t0,
        "history": history,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"test_metrics": test_metrics, "runtime_sec": manifest["runtime_sec"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
