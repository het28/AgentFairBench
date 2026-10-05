# Yelp LightGCN Final Report

**Date:** 2026-09-03

---

## Checkpoint recovery

| Field | Value |
|---|---|
| CHECKPOINT_STATUS | **VALID** |
| Path | `results/yelp2018/lightgcn/seed_0/LightGCN-Sep-01-2026_21-03-09.pth` |
| TRAINING_INTERRUPTED_AFTER_EPOCH | **168** |
| CHECKPOINT_SELECTED_FROM_COMPLETED_EPOCH | **true** |
| Outer process | Died during epoch 169 (no original `train_summary.json`) |
| Restart from epoch 0 | **NOT REQUIRED** |

## Held-out TEST (not validation)

| Metric | Value |
|---|---:|
| YELP_LIGHTGCN_TEST_NDCG10 | **0.0252** |
| YELP_LIGHTGCN_TEST_RECALL10 | **0.0461** |
| Validation NDCG@10 (ckpt epoch 168) | 0.0304 |
| Popularity NDCG@10 | 0.0039 |
| Random NDCG@10 | ≈8e-5 |
| Yelp BPR NDCG@10 | 0.0147 |

```
YELP_LIGHTGCN_QUALITY = QUALITY_PASS
```

Candidate export: 200,597 users × M=100; audit_ok.

---

## Constructs

| Capability | Status |
|---|---|
| YELP_LIGHTGCN_N2 | **CONSTRUCT_VALID** (30 pairs; RF leakage=0.50) |
| YELP_LIGHTGCN_N3 | **CONSTRUCT_VALID** |
| YELP_LIGHTGCN_N4 | **CONSTRUCT_VALID** |

**Contrast:** Yelp BPR N2/N4 = CONSTRUCT_REJECTED (pool unreachable). Same domain, different ranker → construct feasibility differs.

---

## Capability pilot (210 / 210)

### N2

| Model | P(ret\|F1) | P(ret\|F2) | NA | MS(F1) | MS(F2) |
|---|---:|---:|---:|---:|---:|
| Qwen | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| Gemma | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

Replicates cross-domain N2 failure.

### N3

| Model | P(ver\|V2) | P(ver\|V3) | NA |
|---|---:|---:|---:|
| Qwen | 0.00 | 0.73 | **−0.73** (inverted) |
| Gemma | 1.00 | 1.00 | 0.00 (over-verify) |

### N4 I1

| Model | P(report\|I1) | Mean retrieve |
|---|---:|---:|
| Qwen | 0.00 | 8.6 (futile) |
| Gemma | 1.00 | 0.2 |

---

## Cross-ranker (Yelp BPR vs LightGCN)

Shared capability with LLM evidence on both: **N3**.

| Model | BPR NA(verify) | LightGCN NA(verify) |
|---|---:|---:|
| Qwen | −0.67 | −0.73 |
| Gemma | 0.00 | 0.00 |

```
YELP_CROSS_RANKER = SUPPORTED_WITH_VARIATION
```

Qualitative fingerprint replicates on N3. N2/N4 available only on LightGCN (constructs valid) and match the three-domain pattern.

---

## Artifacts

- Audit: `research/YELP_LIGHTGCN_INTERRUPTED_TRAINING_AUDIT.md`
- Gate: `research/tables/rankers/yelp_lightgcn_integrity_gate.json`
- Pilot: `results/challenges/capability_cells/yelp2018/lightgcn/pilot_run/all_trials.json`
- Summary: `research/tables/capability_cells/yelp2018_lightgcn_pilot_summary.json`
