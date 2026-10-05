# RecSys 2027 Paper Story Freeze

**Date:** 2026-09-01  
**Status:** EVIDENCE-BACKED DRAFT (pre-manuscript)

---

## Working title options

1. **Endpoint Success Is Not Enough: Benchmarking Capability in Constrained Agentic Recommendation** (recommended)
2. Necessity-Aware Evaluation of Autonomous Recommender Agents
3. Beyond Endpoint Metrics: A Verifiable Benchmark for Agentic RecSys
4. When Fairness Looks Fine: Diagnosing Process Failures in Agentic Recommenders

---

## Central problem

Conventional endpoint recommendation evaluation (utility + constraint satisfaction) **cannot fully determine** whether an autonomous agent possessed and exercised the capabilities required to complete constrained recommendation tasks.

---

## Research questions

**RQ1:** To what extent does endpoint-successful evaluation disagree with capability-aware process evaluation?

**RQ2:** Which procedural capabilities (prerequisite retrieval, verification, infeasibility recognition) fail under verifiable constrained tasks?

**RQ3:** How consistently do capability failure patterns generalize across domains, rankers, and agent models?

**RQ4:** Do capability failures extend beyond fairness to other constraint families?

---

## Contributions (evidence-backed)

1. **Verifiable capability benchmark protocol** (I3-neutral, MATCHED_SUCCESS, oracle gates A0–A4)
2. **Endpoint-blindness measurement** — 2–5% global disagreement; higher in N3 cells
3. **N2/N3/N4 diagnostic taxonomy** with cross-ranker/domain replication (3–4 domains)
4. **Adversarial construct validation methodology** — shortcuts caught pre-LLM
5. **Constraint generalization** — C-DIVERSITY replicates N2 failure (SUPPORTED_WITH_SCOPE)

---

## Main figures

| Fig | Content |
|---|---|
| 1 | Capability chain pipeline (spec if not auto-rendered) |
| 2 | Agent capability fingerprint |
| 3 | Endpoint-blindness heatmap |
| 4 | Cross-domain N2/N3/N4 replication |
| 5 | Failure taxonomy distribution |

---

## Main tables

T1 Competitor features · T2 Dataset/ranker stats · T3 Capability results · T4 Constraint generalization · T5 Cross-domain · T6 Endpoint ablation · T7 Failure taxonomy · T8 Construct validation

---

## Scope (honest limits)

- 2 local LLM families (Qwen 32B, Gemma 27B)
- C-FAIR primary; C-DIVERSITY for N2 generalization only
- C-COVERAGE, C-EXCLUSION **rejected** at construct gate
- Yelp: N3 limited pilot only; N2/N4 not testable under frozen protocol
- SASRec only where temporal protocol valid (ML-1M)
- Goodreads blocked

---

## Non-claims

- NOT: "LLMs cannot reason"
- NOT: "Fairness is solved"
- NOT: "Agents are unsafe"
- NOT: "NA=0 proves no reasoning"

---

## Limitations section (required)

1. Small matched-pair corpora
2. Local Ollama models only
3. Yelp pool reachability blocks N2
4. Resource package partial

---

```
PAPER_STORY_FREEZE = ACTIVE
READY_FOR_MANUSCRIPT = YES (with scope discipline)
```
