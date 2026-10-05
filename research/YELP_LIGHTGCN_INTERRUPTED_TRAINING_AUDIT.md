# Yelp LightGCN Interrupted Training Audit

**Date:** 2026-09-03  
**Status:** CHECKPOINT RECOVERY (outer training process interrupted)

---

## Incident

Yelp2018 LightGCN training on CPU was interrupted during **epoch 169** (process no longer running as of 2026-09-03 ~02:05). No `train_summary.json` was written by the outer CLI process.

This is an **infrastructure interruption**, not automatically a failed scientific experiment.

---

## Checkpoint forensic findings

| Field | Value |
|---|---|
| Path | `results/yelp2018/lightgcn/seed_0/LightGCN-Sep-01-2026_21-03-09.pth` |
| Size | 161,396,890 bytes (~154 MB) |
| SHA256 | `5bfdac2732bac589b8b0066e77967e52c1151b7a82adcd20b06012a3d6967fed` |
| Loadable | **YES** (`torch.load` succeeds) |
| Model | **LightGCN** |
| Dataset | **yelp2018** |
| Completed epoch in ckpt | **168** |
| `best_valid_score` | **0.0304** (NDCG@10 on validation) |
| Parameters | 10,086,688; **all finite** (no NaN/Inf) |
| Outer train summary | Absent at interruption; synthesized after held-out eval |

### Selection basis (explicit)

```
TRAINING_INTERRUPTED_AFTER_EPOCH = 168
CHECKPOINT_SELECTED_FROM_COMPLETED_EPOCH = true
SELECTION_BASIS = RecBole best-valid checkpoint retained through completed epoch 168;
                  outer process died during epoch 169
```

**Do not pretend the original training process completed normally.**

---

## Protocol alignment with Yelp BPR

| Aspect | Expected | Checkpoint / config |
|---|---|---|
| Split | RS 0.8/0.1/0.1 | Same (`configs/models/lightgcn.yaml`) |
| Order | TO | Same |
| Group | user | Same |
| Seed | 0 | Training CLI `--seed 0` |
| Eval mode | full | Same |
| Embedding | 32 | Same as smoke LightGCN config |

---

## Classification

```
CHECKPOINT_STATUS = VALID
```

Rationale: loads; architecture/dataset match; completed epoch 168; finite parameters; best-valid score consistent with training log (valid NDCG@10 ≈ 0.0304 at epoch 168).

Restart from epoch 0 is **not** indicated.

---

## Held-out TEST evaluation (Phase 2–3) — completed

| Metric | Value | Notes |
|---|---:|---|
| **TEST NDCG@10** | **0.0252** | Not validation |
| **TEST Recall@10** | **0.0461** | Not validation |
| Validation NDCG@10 (ckpt) | 0.0304 | Epoch 168 best-valid |
| Popularity NDCG@10 | 0.0039 | Beaten |
| Random NDCG@10 | ≈8e-5 | Beaten |
| Yelp BPR NDCG@10 | 0.0147 | LightGCN ≈1.71× |

```
YELP_LIGHTGCN_QUALITY = QUALITY_PASS
```

Candidate export: **200,597** users × M=100; audit_ok (no malformed/dup/nonfinite).

---

## Artifacts

- Machine-readable: `research/tables/rankers/yelp_lightgcn_checkpoint_audit.json`
- Integrity/quality gate (after Phase 2–4): `research/tables/rankers/yelp_lightgcn_integrity_gate.json`
- Training log (interrupted): `research/tables/rankers/yelp_lightgcn_train.log`

---

## Next steps

1. Held-out **TEST** evaluation (not validation 0.0304)
2. Quality gate vs random / popularity / Yelp BPR
3. Candidate export if `QUALITY_PASS`
4. Construct gates + capability pilots
