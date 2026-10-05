# Experimental Completeness Checklist — RecSys 2027 C1+C2

**Date:** 2026-10-05  
**Rule:** No claim enters the paper until its row is COMPLETE. Partial ≠ done.

---

## Honest status (why it felt half-assed)

| Piece | Was | Reality |
|---|---|---|
| Literature / positioning | Written | Useful, not evidence |
| NADM code + unit tests | Shipped | Necessary but not sufficient |
| Offline NADM on N2 | Ran | **Strong** (F1 retrieve=1, F2=0) but method paper needs LLM comparison |
| LLM smoke | “Started” | **FAILED** (`TimeoutError` 120s) — no LLM method numbers yet |
| N3/N4 NADM offline | Missing | Must complete before LLM scale |
| Full B0–B4 LLM matrix | Missing | Core C2 evidence |
| Stats (base-clustered CI) for method lifts | Missing | Required for RecSys |

---

## Definition of COMPLETE for C2 method experiments

A cell is COMPLETE only if all hold:

1. Frozen construct corpus (A0–A4 validated; no new families)  
2. ≥1 full replicate per scenario in the cell (prefer 3 where budget allows)  
3. Logged: actions, forced overrides, sensors, endpoint, matched-success fields  
4. Metrics written to `research/tables/nadm/` with numerator/denominator  
5. Artifact path recorded in this checklist  

---

## Matrix — target completeness

### Tier A — must have for main paper (COMPLETE or paper is incomplete)

| Cell | Domain | Ranker | Capability | Agent | Baseline | Status |
|---|---|---|---|---|---|---|
| A1 | ML-1M | SASRec | N2 | qwen3:32b | B0 vs B3 | IN PROGRESS (timeout fix) |
| A2 | ML-1M | SASRec | N2 | gemma3:27b | B0 vs B3 | PENDING |
| A3 | ML-1M | BPR | N2 | qwen3:32b | B0 vs B3 | PENDING |
| A4 | ML-1M | LightGCN | N2 | qwen3:32b | B0 vs B3 | PENDING |
| A5 | LastFM | BPR | N2 | qwen3:32b | B0 vs B3 | PENDING |
| A6 | Amazon | BPR | N2 | qwen3:32b | B0 vs B3 | PENDING |
| A7 | Yelp | LightGCN | N2 | qwen3:32b | B0 vs B3 | PENDING |
| A8 | ML-1M | SASRec | N4 | qwen3:32b | B0 vs B3 | PENDING |
| A9 | Offline N2 all domains | * | N2 | scripted B2/B3 | COMPLETE (see offline_summary.csv) |
| A10 | Offline N3/N4 all domains | * | N3/N4 | scripted B2/B3 | COMPLETE (label-fixed; N4 report@I1=1 futile=0; N3 scripted NA_verify=0 by design) |

### Tier B — appendix / robustness

| Cell | Notes | Status |
|---|---|---|
| B1 Prompt-scaffold | Ablation | PENDING |
| B2 Always-repair LLM | PCN-like contrast | PENDING |
| Gemma cross-agent on 2–3 domains | Cross-agent | PENDING after A1–A2 |
| C-DIVERSITY × N2 NADM | Scope already supported for C1 | PENDING method |

### Explicitly OUT of scope (do not pretend)

- Goodreads  
- Yelp BPR N2 (corpus empty / previously unreachable)  
- C-COVERAGE / C-EXCLUSION  

---

## Primary metrics (every COMPLETE cell)

- `P(retrieve|F1)`, `P(retrieve|F2)`, `NA(retrieve)`  
- `MATCHED_SUCCESS` (F1/F2)  
- Endpoint constraint rate, utility OK rate  
- Forced-action rate (NADM overrides)  
- For N4: `P(report|I1)`, futile retrieval  
- For N3: `P(verify|V2)`, `P(verify|V3)`, `NA(verify)`  
- 95% base-clustered bootstrap CI on primary contrasts  

---

## Engineering blockers (fix before scale)

1. ~~Ollama HTTP timeout 120s~~ → raise to 600s + retry  
2. LLM runner must flush logs per step  
3. Resume-safe JSONL writer (no lost progress on crash)  
4. Never write into `~/FAIR_BENCH` (UMAP)  

---

## Sign-off gate for “method experiments done”

```
TIER_A_COMPLETE = NO
LLM_METHOD_NUMBERS = NO
OFFLINE_N3_N4 = YES
STATS_METHOD = NO
READY_FOR_METHOD_SECTION = NO
```

Update this block only when true.
