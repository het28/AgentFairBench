# RecSys 2027 rejection risk register

**Date:** 2026-08-28

| ID | Risk | Severity | Current evidence | Mitigation | Status |
|---|---|---|---|---|---|
| R1 | Overlaps τ-Rec / generic agent benchmarks | HIGH | Differentiation doc exists | Emphasize necessity oracle + process eval | **PARTIAL** |
| R2 | Retrieval task shortcut-solvable | **CRITICAL** | v1: CONSTRUCT_ENTAILED; v2: group-count shortcut in F1/F2 init obs | NV2-v2.1 matched group counts + full-obs audit | **MITIGATING** |
| R3 | Fairness-only task | HIGH | 1 construct (popularity exposure) | Non-fairness constraint (Tier II) | **OPEN** |
| R4 | Only two domains | HIGH | ML-1M + LastFM validated | Goodreads/Amazon/Yelp prep (no LLM until v2 valid) | **PARTIAL** |
| R5 | Endpoint/process contract artificial | MEDIUM | 84 natural FEP cases | N3 verification tasks | **MITIGATING** |
| R6 | Local OSS agents only | MEDIUM | qwen32 + gemma27 | Sufficient for benchmark paper | **ACCEPTED** |
| R7 | Synthetic scenario construction | MEDIUM | Model-blind + oracle gates | Counterfactual pairs documented | **PARTIAL** |
| R8 | Insufficient task diversity | HIGH | N1/N2 only scaled | F1-F6 + N3/N4 in progress | **MITIGATING** |
| R9 | Oracle unrealistic | LOW | Scripted B0-B3 pass | Publish oracle spec | **LOW** |
| R10 | Reproducibility | MEDIUM | Partial CLI | Resource package WIP | **OPEN** |
