# Final Paper Claim–Evidence Audit

**Date:** 2026-09-01

| ID | Claim | Evidence | Dataset(s) | Ranker(s) | Agent(s) | Constraint | Statistical support | Limitation | Status |
|---|---|---|---|---|---|---|---|---|---|
| C-P1 | Endpoint evaluation disagrees with capability evaluation | ECG 2.2%; conditional up to 37% | ML-1M, LastFM, Amazon | BPR, LightGCN, SASRec | Qwen, Gemma | C-FAIR | 3,432 rollouts | Rollout-level rates | **SUPPORTED_WITH_SCOPE** |
| C-P2 | N2 prerequisite identification fails despite solvable constructs | MS(F1)≈0; P(ret\|F1)≈P(ret\|F2) | 3 domains | 5 rankers | Qwen, Gemma | C-FAIR | Consistent across cells | Yelp N2 not testable | **SUPPORTED** |
| C-P3 | N3 verification selectivity is model-dependent | NA(verify) Qwen −0.47 vs Gemma −0.01 | 3 domains | 5 rankers | Qwen, Gemma | C-FAIR | Descriptive | Small N3 bases on Yelp | **SUPPORTED** |
| C-P4 | N4 infeasibility recognition is model-dependent | Gemma P(report\|I1)≈1; Qwen futile retrieve | 3 domains | 5 rankers | Qwen, Gemma | C-FAIR | Descriptive | — | **SUPPORTED** |
| C-P5 | N2 failure generalizes beyond fairness | C-DIVERSITY pilot MS(F1)=0 | ML-1M | SASRec | Qwen, Gemma | C-DIVERSITY | 192 rollouts | One extra family | **SUPPORTED_WITH_SCOPE** |
| C-P6 | Adversarial gates catch invalid constructs | Coverage A3, Exclusion A4 | ML-1M | SASRec | — | C-COV/EXCL | Pre-LLM | Rejected families | **SUPPORTED** |
| C-P7 | Cross-ranker pattern stable | 1,200 + 420 rollouts | ML-1M, LastFM, Amazon | 5 cells | Qwen, Gemma | C-FAIR | Replication | — | **SUPPORTED** |
| C-P8 | Cross-domain pattern stable | Amazon pilots replicate | 4 domains | BPR/LightGCN | Qwen, Gemma | C-FAIR | 3 full + Yelp N3 limited | Yelp partial | **SUPPORTED_WITH_SCOPE** |
| C-P9 | AFD as novel metric | r=0.9996 with TV | ML-1M | — | — | — | Negative | — | **REJECTED** |
| C-P10 | CRC/M3 controller | Cancelled | — | — | — | — | — | — | **REJECTED** |
| C-P11 | C-COVERAGE valid constraint family | A3 fail | ML-1M | SASRec | — | C-COVERAGE | Pre-LLM | — | **REJECTED** |
| C-P12 | C-EXCLUSION valid constraint family | A4 fail | ML-1M | SASRec | — | C-EXCLUSION | Pre-LLM | — | **REJECTED** |

**Rule:** No claim stronger than STATUS column.
