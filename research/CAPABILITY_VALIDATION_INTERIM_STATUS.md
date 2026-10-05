# Interim capability validation status

**Updated:** 2026-08-29  
**N3 pilot:** RUNNING (~50+/740 at last check)  
**N4s pilot:** QUEUED (auto-chain after N3)

## Completed this phase

| Item | Status |
|---|---|
| Full pytest | PASS |
| Freeze doc | `FINAL_CAPABILITY_VALIDATION_FREEZE.md` |
| N3 solvability A0–A2 | CONSTRUCT_VALID |
| N3 pilot corpus | 40 V2/V3 pairs; 37 holdout |
| N3 preregistration | `N3_PILOT_PREREGISTRATION.md` |
| N4s I1/I2/I3 | CONSTRUCT_VALID (60 scenarios) |
| Adversarial leakage | `FINAL_ADVERSARIAL_CAPABILITY_LEAKAGE_AUDIT.md` |
| CLI `audit` | nv21 / n3 / n4s |
| Figure source CSVs | `research/tables/figures/` |
| Claim matrix | `RECSYS2027_CLAIM_TO_EVIDENCE_MATRIX.md` |

## Auto-chain

When N3 pilot process exits → analyze → N4s pilot (12×3 states × 3 trials × 2 models = 216) → analyze.

## Do not interrupt

NV2-v2.1 pilot artifacts remain frozen.
