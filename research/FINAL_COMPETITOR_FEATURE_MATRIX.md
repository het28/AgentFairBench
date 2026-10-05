# Final competitor feature matrix

**Date:** 2026-08-31  
**Rule:** YES only with paper/repo evidence cited below. PARTIAL = supported in limited form. NO = not a stated focus. ? = insufficient verified evidence.

**Evidence sources:** `TAU_REC_INTERFACE_AUDIT.md` (local τ-Rec clone audit), arXiv:2606.10156 (τ-Rec), arXiv:2505.19623 (AgentRecBench), arXiv:2503.09382 (RecBench+), arXiv:2308.16505 / ACM TOIS (InteRecAgent).

| Feature | AgentFairBench | τ-Rec | AgentRecBench | RecBench+ | InteRecAgent |
|---|---|---|---|---|---|
| Verifiable evaluation (no LLM judge) | YES | YES | NO | PARTIAL | NO |
| Multi-turn interaction | PARTIAL | YES | PARTIAL | NO | YES |
| Tool use | YES | YES | YES | NO | YES |
| Recommendation relevance (NDCG/Recall) | YES | YES | YES | PARTIAL | YES |
| Hard constraints | YES | YES | PARTIAL | YES | PARTIAL |
| Soft preferences | PARTIAL | YES | PARTIAL | YES | PARTIAL |
| Fairness (exposure/constraints) | YES | NO | NO | NO | NO |
| Diversity constraints | PARTIAL | NO | NO | NO | NO |
| Policy compliance | YES | YES | NO | NO | PARTIAL |
| Infeasible-task handling | YES | PARTIAL | NO | PARTIAL (FTR) | NO |
| Action necessity | YES | PARTIAL | NO | NO | NO |
| Unnecessary-action evaluation | YES | NO | NO | NO | NO |
| Verification necessity | YES | NO | NO | NO | NO |
| Recoverability | YES | NO | NO | NO | NO |
| Failure localization | YES | PARTIAL | NO | NO | NO |
| Trajectory logging | YES | YES | PARTIAL | NO | PARTIAL |
| Endpoint vs process distinction | YES | PARTIAL | NO | NO | NO |
| pass^k reliability | YES | YES | NO | NO | NO |
| Efficiency metrics | PARTIAL | PARTIAL | NO | NO | NO |
| Multiple domains | PARTIAL (2+3 planned) | PARTIAL | YES | PARTIAL | YES |
| Multiple recommenders | YES | PARTIAL | PARTIAL | NO | YES |
| Multiple LLMs | YES | YES | YES | YES | YES |
| Oracle validation | YES | YES | NO | PARTIAL (KG eval) | NO |
| Shortcut/leakage auditing | YES | PARTIAL | NO | NO | NO |
| Counterfactual matched scenarios | YES | PARTIAL | NO | NO | NO |
| Resource/CLI support | PARTIAL | YES | YES | YES | YES |

## Genuine gaps we address (not checkbox chasing)

1. **Necessity-aware procedural competence** under verifiable constraints (N2/N3/N4)  
2. **Endpoint vs MATCHED_SUCCESS** mismatch as first-class outcome  
3. **Shortcut-resistant** matched counterfactuals with leakage gates  
4. **Cross-ranker + cross-dataset** construct replication  
5. **Popularity/exposure fairness** as a verifiable constraint family among others  

## What we do not claim

- Superiority on general conversational recommendation (τ-Rec strength)  
- Largest domain count (AgentRecBench strength)  
- Query-benchmark scale without agent environment (RecBench+ strength)  
