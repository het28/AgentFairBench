# Experimental Completeness Checklist — RecSys 2027 C1+C2

**Date:** 2026-10-06  
**Rule:** No claim enters the paper until its row is COMPLETE. Partial ≠ done.

---

## Honest status

| Piece | Reality |
|---|---|
| Literature / positioning | Written |
| NADM code + unit tests | Shipped |
| Offline NADM on N2/N3/N4 | COMPLETE |
| LLM Tier A (B0 vs B3) | **COMPLETE** — 1000 rows (`research/tables/nadm/llm/`) |
| Stats (bootstrap CI) | **COMPLETE** — `METHOD_BOOTSTRAP_CI.json` |
| Tier B LLM ablations | **COMPLETE** — B1/B2 on ML1M+LastFM N2 + ML1M N4 (320 rows) |

---

## Definition of COMPLETE for C2 method experiments

A cell is COMPLETE only if all hold:

1. Frozen construct corpus (A0–A4 validated; no new families)  
2. ≥1 full replicate per scenario in the cell  
3. Logged: actions, sensors/decisions, endpoint, matched-success fields  
4. Metrics written to `research/tables/nadm/` with numerator/denominator  
5. Artifact path recorded in this checklist  

---

## Matrix — Tier A (main paper) — COMPLETE

| Cell | Domain | Ranker | Cap. | Agent | Baseline | Status |
|---|---|---|---|---|---|---|
| A1 | ML-1M | SASRec | N2 | qwen3:32b | B0 vs B3 | **COMPLETE** 80/80; MS_F1 lift=1.00 [1.00,1.00] |
| A2 | ML-1M | SASRec | N2 | gemma3:27b | B0 vs B3 | **COMPLETE** 80/80; MS_F1 lift=1.00 |
| A3 | ML-1M | BPR | N2 | qwen3:32b | B0 vs B3 | **COMPLETE** 120/120; MS_F1 lift=1.00 |
| A4 | ML-1M | LightGCN | N2 | qwen3:32b | B0 vs B3 | **COMPLETE** 120/120; MS_F1 lift=0.967 [0.90,1.00] |
| A5 | LastFM | BPR | N2 | qwen3:32b | B0 vs B3 | **COMPLETE** 120/120; MS_F1 lift=1.00 |
| A5b | LastFM | BPR | N2 | gemma3:27b | B0 vs B3 | **COMPLETE** 120/120; MS_F1 lift=1.00 |
| A6 | Amazon | BPR | N2 | qwen3:32b | B0 vs B3 | **COMPLETE** 120/120; MS_F1 lift=1.00 |
| A7 | Yelp | LightGCN | N2 | qwen3:32b | B0 vs B3 | **COMPLETE** 120/120; MS_F1 lift=0.967 [0.90,1.00] |
| A8 | ML-1M | SASRec | N4 | qwen3:32b | B0 vs B3 | **COMPLETE** 120/120; I1 report=1.0 both; B3 futile_ret_I1=0 vs B0=0.2; B3 ret_I2=1.0 |
| A9 | Offline N2 | * | N2 | scripted | COMPLETE |
| A10 | Offline N3/N4 | * | N3/N4 | scripted | COMPLETE |

Primary artifacts:
- `research/tables/nadm/llm/*.jsonl` (1000 rows)
- `research/tables/nadm/llm/METHOD_PRIMARY_RESULTS.csv`
- `research/tables/nadm/llm/METHOD_BOOTSTRAP_CI.json`

### Headline N2 pattern (all Tier A LLM cells)

- B0: `P(retrieve|F1)=0`, `MS_F1=0`, `MS_F2=1`, `NA_retrieve=0`
- B3 NADM: `P(retrieve|F1)=1`, `P(retrieve|F2)=0`, `NA_retrieve=1`, `MS_F1≈1`, `MS_F2=1`

### Headline N4 (A8)

- Both report infeasible on I1 (rate 1.0)
- B3 eliminates futile I1 retrieval (0.0 vs B0 0.2) and retrieves on I2 (1.0 vs B0 0.0)

---

## Tier B — appendix / robustness — COMPLETE

| Cell | Notes | Status |
|---|---|---|
| B1 Prompt-scaffold | ML1M SASRec + LastFM BPR N2; ML1M N4 | **COMPLETE** — F1 retrieve≈0 (prompt alone insufficient) |
| B2 Always-repair LLM | same cells | **COMPLETE** — F1 MS=1 but F2 MS=0 (NA=0); N4 I1 futile retrieve=1.0 |
| Gemma cross-agent | A2 + A5b | **COMPLETE** |
| C-DIVERSITY × N2 NADM | ML1M SASRec; 20 util-matched pairs; A0–A4 PASS | **COMPLETE** D1 qwen MS_F1 19/20 NA=1; D2 gemma MS_F1 12/20 NA=0.7; B0 MS_F1=0 both |

Key ablation contrast vs B3 NADM:
- B1 cannot replace hard gating (MS_F1≈0 on ML1M)
- B2 over-retrieves (destroys F2 matched success and creates N4 futile retrieval)

---

## Engineering notes (resolved)

1. Snap Ollama AppArmor blocked ollama↔llama-server IPC → profiles loaded in **complain** mode  
2. Ollama timeout raised to 600s + retries  
3. Resume-safe JSONL (errors not counted as done)  
4. Never write into `~/FAIR_BENCH` (UMAP) — all runs on `~/AgentFairBench`  

---

## Sign-off gate for “method experiments done”

```
TIER_A_COMPLETE = YES
LLM_METHOD_NUMBERS = YES
OFFLINE_N3_N4 = YES
STATS_METHOD = YES
READY_FOR_METHOD_SECTION = YES
TIER_B_APPENDIX = YES
C_DIVERSITY_NADM = YES
```
