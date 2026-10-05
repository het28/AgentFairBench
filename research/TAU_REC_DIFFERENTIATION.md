# τ-Rec differentiation

**Date:** 2026-08-27

## What AgentFairBench is

A **verifiable** evaluation protocol for **fairness-constrained agentic recommendation**:

- Oracle-validated A/B structural prerequisite (rerank-recoverable vs retrieval-required)
- Matched ordinary/fairness arms under frozen I3-neutral interface
- MATCHED_SUCCESS ≠ endpoint fairness alone
- Capability-chain failure localization

## What it is not

- Generic tool-use / agent OS benchmark  
- Fairness-improvement algorithm paper  
- New universal fairness scalar (AFD rejected)  
- LLM prompting method paper  

## Differentiation from τ-Rec / AgentRecBench-style work

| Axis | Typical agent-rec benchmark | AgentFairBench |
|---|---|---|
| Success | Often endpoint / ranking metrics | Protocol success + endpoint + process |
| Fairness | Optional / absent | First-class constrained objective |
| Necessity | Rarely oracle-validated | A/B D_min necessity contracts |
| Controls | Prompt variants | Matched ordinary/fairness I3 arms |
| Generalization | Model leaderboards | Cross-ranker + cross-dataset construct |

Update literature matrix only with verified citations (no fabricated refs).
