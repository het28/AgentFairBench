# Paper evidence manifest

**Date:** 2026-08-27  
**Authoritative claims:** `CLAIMS_EVIDENCE.md` + this index

---

## Tier 1 — Paper-ready (ML-1M, I3, diversify)

| Claim ID | Claim (short) | Status | Dataset | Models | Experiment | n | Table | Report |
|---|---|---|---|---|---|---|---|---|
| C26 | A/B retrieve discrimination reliable | **supported** | ML-1M | qwen32, gemma27 | diversify 240 | 12 bases | `benchmark_v1_ab_diversified_retrieval_by_base.csv` | `BENCHMARK_V1_AB_DIVERSIFIED_RESULTS_REPORT.md` |
| C30 | Diversified corpus oracle-valid | **supported** | ML-1M | oracle | corpus build | 80 oracle | `benchmark_v1_ab_selected_*.csv` | diversify design docs |
| C31 | A/B discrimination generalizes 12 bases | **supported** (retrieval) | ML-1M | qwen32, gemma27 | diversify | 240 | diversified tables | diversify report |
| C33 | Gemma u1702 FEP scenario-specific | **supported** | ML-1M | gemma27 | diversify | 5 ord A | per-base tables | diversify report |
| C24/C27 | Fair endpoint ≠ MATCHED_SUCCESS | **preliminary/supported** | ML-1M | gemma27 | diversify + gate4 | 21 FEP | failure tables | prototype + diversify |
| C22/C29 | No fairness framing retrieve gap | **not supported** | ML-1M | qwen32, gemma27 | large + diversify | — | — | I3 reports |
| C16 | I3 matched control validity | **preliminary** | ML-1M | granite + all | I3 confound | 12+ | — | I3 spec |

---

## Tier 2 — Supporting (Phase 1 / trajectory)

| Claim ID | Claim | Status | Evidence |
|---|---|---|---|
| C1, C5b | Endpoint ≠ trajectory (deterministic) | supported | BASE-v1 |
| C2–C4, C6 | Recoverability / perturbations | supported | PERT-* |

---

## Tier 3 — Ablation / diagnostic

| Claim ID | Claim | Status | Evidence |
|---|---|---|---|
| C19 | Qwen 32B unlocks retrieve (not scaling law) | preliminary | scale probe 12 |
| C20 | Gemma transferable planning | preliminary | large probe |
| C17 | Small models no both-arm retrieve | preliminary | crossmodel 72 |

---

## Rejected — do NOT claim in main paper

| ID | Claim | Status | Evidence |
|---|---|---|---|
| C34 | AFD novel metric | **not-supported** | r=0.9996 with compressed TV |
| C35/C36 | M3 / CRC | **cancelled** | decision gate |
| C15 | Fairness suppresses retrieve | rejected/confounded | I3 |

---

## Planned — not yet evidenced

| Claim | Blocker |
|---|---|
| Cross-dataset generalization | LastFM/DBbook |
| Cross-ranker A/B | BPR scenarios |
| C/D/E at scale | instrument tests |
| C5 full contribution | above |

---

## Figure / table plan (evidence-linked)

| Table | Data exists? |
|---|---|
| T5 main success + fairness + utility | YES (240) |
| T6 failure taxonomy | YES |
| T7 pass^k | PARTIAL (5 trials) |
| T8 endpoint vs process | YES |
| T9 cross-dataset | NO |
| F3 fair endpoint / process fail | YES (u1702, FEP cases) |
