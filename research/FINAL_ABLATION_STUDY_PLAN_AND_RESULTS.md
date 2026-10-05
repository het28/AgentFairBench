# Final Ablation Study Plan and Results

**Date:** 2026-09-01

---

## Planned ablations (reviewer-targeted)

| ID | Ablation | Question | Status | Result summary |
|---|---|---|---|---|
| **A** | Endpoint-only (E1) vs capability-aware (E3) | Does process evaluation change conclusions? | **DONE** | Global ECG≈2.2%; conditional up to 37% in N3 cells |
| **B** | Remove necessity matching (v1 observability) | Why shortcut resistance matters? | **DONE** (historical) | `working_equals_pool` NA=1.0; blocked LLM |
| **C** | Remove verification distinction (N3) | Is verify necessity measurable? | **DONE** | Qwen NA(verify)≈−0.47; Gemma ≈−0.01 |
| **D** | Remove infeasibility states (N4) | Can agents report infeasible? | **DONE** | Model-split: Gemma reports; Qwen futile retrieve |
| **E** | Constraint-family (fair vs diversity) | Does N2 failure generalize? | **DONE** | Diversity replicates F1 failure — SUPPORTED_WITH_SCOPE |
| **F** | Agent model (Qwen vs Gemma) | Model sensitivity? | **DONE** | N3/N4 diverge; N2 similarly poor on F1 |
| **G** | Ranker (SASRec/BPR/LightGCN) | Ranker-driven artifact? | **DONE** | Pattern stable across 5 cells (1,200 + Amazon) |
| **H** | Dataset/domain | Domain generalization? | **PARTIAL** | ML-1M, LastFM, Amazon; Yelp pending |

---

## Not run (scientifically redundant)

- Additional C-DIVERSITY repetitions (frozen SUPPORTED_WITH_SCOPE)
- LLM on C-COVERAGE / C-EXCLUSION (construct rejected)
- Massive combinatorial grid

---

## Key ablation figures

- Figure 3: endpoint-blindness heatmap (`research/figures/fig3_endpoint_blindness_heatmap.png`)
- Historical: v1 vs v2.1 leakage (`FINAL_NECESSITY_V2_LEAKAGE_AUDIT.md`)

---

## Verdict

Ablation evidence supports the central claim that **capability-aware evaluation adds information beyond endpoint metrics**, without claiming LLMs cannot reason globally.
