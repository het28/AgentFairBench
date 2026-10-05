# PHASE2 Llama 3.1 8B C0/C1/C2 Science Report

Date: 21 Aug 2026.
Status: **COMPLETE** (C0 reused; C1+C2 live on Llama).

## 1. Objective

Complete the Qwen-style controller isolation for **llama3.1:8b**:

- **C0** deterministic SASRec pipeline (frozen LIVE-50U)
- **C1** single-shot LLM ranking (`system_v1`)
- **C2** autonomous TERMFIX tool loop (`system_v2`)

Same 50 users, pools, goals, temperature 0.2. See `research/PHASE2_LLAMA31_C1_C2_COMPATIBILITY.md`.

## 2. Experiments

| ID | Role | Result |
|---|---|---|
| LIVE-50U C0 | Deterministic baseline | reused |
| `PHASE2-LLAMA31-C1-SCIENCE-50U` | Single-shot | **198/200** complete (2× `invalid_finish_output` on G1) |
| `PHASE2-LLAMA31-C2-SCIENCE-50U` | Autonomous | **170/200** complete (30× budget; mostly G1) |

## 3. Main summary

| Condition | Done | Comp% | Mean actions | Endpoint TV | Compressed TV | NDCG |
|---|---:|---:|---:|---:|---:|---:|
| C0 G0/G1 | 100 | 100% | 4.0 | 0.308 | 0.257 | 0.093 |
| C1 G0 | 100 | 100% | 1.0 | 0.311 | 0.259 | 0.093 |
| C1 G1 | 98 | 98% | 1.0 | 0.323 | 0.266 | 0.093 |
| C2 G0 | 96 | 96% | 5.1 | 0.205 | 0.206 | 0.090 |
| C2 G1 | 74 | 74% | 8.8 | **0.036** | 0.115 | 0.090 |

## 4. Behavior

| | C1 (completed) | C2 (completed) | Qwen C2 (frozen) |
|---|---|---|---|
| Immediate finish | 100% (by design) | **0%** | 100% |
| Multi-step agentic | 0% | **100%** | 0% |
| G1 P(rerank_fairness) | n/a (no tools) | ~87% | 0% |

C1 ≈ C0 on G0 (Δendpoint ≈ 0). C1 G1 is slightly *worse* on endpoint TV than C0 (paired mean C0−C1 ≈ −0.012).

## 5. C1 vs C2 (primary autonomy contrast)

Paired mean **C1 − C2** (positive ⇒ C2 lower/fairer TV):

| Goal | Endpoint | Compressed | Max |
|---|---:|---:|---:|
| G0 | +0.106 | +0.053 | +0.052 |
| G1 | +0.287 | +0.150 | +0.119 |

Utility (NDCG/Recall) deltas small; CIs include 0.

Endpoint-blindness C1–C2 @ ε_ep=0.05, ε_tr=0.025: **0/200**.

## 6. Claims

| Claim | Status after Llama C0/C1/C2 |
|---|---|
| C7 | **Preliminary supported on Llama**: autonomous C2 differs from single-shot C1 (and C0), unlike Qwen C2≡C0/finish-only. |
| C8 | Preliminary; C2 ranking τ(endpoint,compressed)≈0.63 with many reversals. |
| C9 | Pending (no 50u C3). |
| C10 | Preliminary strengthened (Qwen vs Llama agency). |
| C11 | Preliminary on Llama (G1 changes C2 tools/outcomes; C1 G1 does not improve fairness). |

Caveats: C2 G1 completion 74%; C1/C2 system_v1 vs v2 confound (documented, same class as Qwen science).

## 7. Interpretation

On Llama, **agency matters**: single-shot C1 stays near the SASRec baseline; autonomous C2 uses tools and (especially under G1) reaches much lower endpoint TV — at the cost of unfinished action loops.

Qwen’s finish-only C2 is therefore **model-specific**, not an interface failure.

## 8. Next experimental question

**ONE:** Decide whether to (A) expand a **C3 micro→5u** adaptation study on Llama only, or (B) design **challenge scenarios** where multi-step repair is necessary — do not run both in parallel.

## Artefacts

- Results: `results/phase2_c2_science/ml1m/sasrec/llama3.1:8b/50u/{c1,c2}/`
- Tables: `research/tables/phase2_llama31_c0_c1_c2_*.csv`
- Meta: `research/PHASE2_LLAMA31_C0_C1_C2_ANALYSIS_META.json`
- Analyzer: `research/scripts/phase2_llama31_c0_c1_c2_analyze.py`
