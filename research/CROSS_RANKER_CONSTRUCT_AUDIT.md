# Cross-ranker construct audit

**Date:** 2026-08-27
**Dataset:** MovieLens-1M
**Reference ranker:** SASRec (frozen diversify evidence — not rerun)

## Compatibility summary

| Ranker | Split | M | Users | item_groups hash | Same groups as BPR | Protocol compatible |
|---|---|---:|---:|---|---|---|
| bpr | RS (ratio split 0.8/0.1/0.1) | 100 | 6040 | `6475f5218dab59f4` | yes | YES |
| lightgcn | RS (ratio split 0.8/0.1/0.1) | 100 | 6040 | `6475f5218dab59f4` | yes | YES |
| sasrec | LS (leave-one-out) | 100 | 6040 | `fc66075cf84785a0` | no | YES |

## Key compatibility notes

- **User ID space:** All three rankers export candidates for the same 6040 users.
- **Candidate pool size:** M=100 for all rankers (benchmark protocol).
- **Split difference:** BPR/LightGCN use RS split; SASRec uses LS split. This affects training data and item popularity groups, NOT the exported user universe.
- **item_groups:** BPR and LightGCN share identical popularity groups (RS training). SASRec groups differ (LS training) — each ranker uses its own `item_groups.json`.
- **Do not treat checkpoint load as compatibility** — protocol audit requires matching M, user export, dataset version, and ranker-specific groups.

## Gate CR-R1 (deterministic construct)

- **bpr:** PASS — n_A=6 n_B=6 match=True baselines=True
- **lightgcn:** PASS — n_A=6 n_B=6 match=True baselines=True

## Tables

- `research/tables/cross_ranker/compatibility_audit.csv`
- `research/tables/cross_ranker/cr_r1_gate.csv`
