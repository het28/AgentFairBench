# Final RecSys 2027 Senior PC Readiness Review

**Date:** 2026-09-01  
**Method:** Simulated four strict RecSys reviewers + synthesis

---

## Reviewer 1 — Benchmark novelty / related work

**Strengths**
- Clear positioning vs τ-Rec / AgentRecBench: necessity-aware procedural competence (N2/N3/N4) under verifiable constraints
- Adversarial construct validation history is a methodological contribution
- Endpoint-blindness analysis addresses a real evaluation gap

**Weaknesses**
- Name "AgentFairBench" still sounds fairness-only despite broader scope
- Competitor matrix relies on partial evidence for some cells (RecBench+, InteRecAgent)
- Only two constraint families with validated LLM N2 evidence (fair + diversity)

**Questions**
- How is this not "τ-Rec + fairness"?
- What is the minimal benchmark slice a practitioner can run in <1 hour?

**Missing evidence**
- Published resource package with one-command reproduction
- Broader constraint families beyond diversity

**Likely score:** 6 (weak accept)  
**Confidence:** Medium  
**Fatal risk:** Low

---

## Reviewer 2 — Construct validity / leakage / oracle

**Strengths**
- A0–A4 gate ladder with pre-LLM stopping on coverage/exclusion
- NV2.1 counterfactual matching is rigorous
- Solvability proven before attributing agent failure

**Weaknesses**
- C-COVERAGE and C-EXCLUSION rejected — constraint generalization incomplete
- v1 `working_equals_pool` leakage in historical stratum must stay clearly separated in paper
- Only 10 matched pairs per micro construct

**Questions**
- Can agents learn from repeated pair IDs across trials?
- Are 3 pilot trials per pair enough for pass^k claims?

**Missing evidence**
- Successful third constraint family at gate-valid level
- Larger matched-pair corpora for diversity

**Likely score:** 5 (borderline)  
**Confidence:** High  
**Fatal risk:** Medium (construct scope)

---

## Reviewer 3 — Experimental completeness / statistics

**Strengths**
- 3,432 trials in master table; 1,200 frozen cross-ranker consolidation
- Scenario-level clustering acknowledged
- Model comparison (Qwen vs Gemma) shows divergent N3/N4 profiles

**Weaknesses**
- Global ECG 2.2% is small — conditional cells more informative but noisy (n=30)
- No Yelp/Goodreads capability results yet
- pass^k not fully tabulated across all cells

**Questions**
- Independence: how many unique scenario bases?
- Why not more trials on highest-variance cells only?

**Missing evidence**
- Bootstrap CIs on all headline rates
- Third domain with capability pilots

**Likely score:** 6 (weak accept)  
**Confidence:** Medium  
**Fatal risk:** Low

---

## Reviewer 4 — RecSys usefulness / resource reproducibility

**Strengths**
- RecBole integration, dataset cards, CLI validate/run/report
- Mock-agent smoke tests without 32B model
- Ranker quality gates with popularity/random baselines

**Weaknesses**
- CLI `build`/`audit` incomplete vs promised pipeline
- Heavy dependence on local Ollama 32B/27B — not portable
- Documentation sprawl across 50+ research markdown files

**Questions**
- Can I benchmark my agent without Ollama?
- What is the license for redistributed scenarios?

**Missing evidence**
- PyPI/docker one-liner reproduction
- HuggingFace dataset card for scenario corpora

**Likely score:** 5 (borderline)  
**Confidence:** Medium  
**Fatal risk:** Medium (resource story)

---

## Synthesis

| Dimension | Rating |
|---|---|
| BENCHMARK_CONSTRUCT_VALIDITY | **MODERATE** (strong for C-FAIR/diversity; two families rejected) |
| CAPABILITY_GENERALIZATION | **STRONG** (N2/N3/N4 replicated across domains/rankers) |
| CONSTRAINT_GENERALIZATION | **MODERATE** (fair + diversity only) |
| DOMAIN_GENERALIZATION | **MODERATE** (3 domains validated; Yelp pending) |
| RESOURCE_READINESS | **PARTIAL** |
| RECSYS_RESEARCH_STORY | **STRONG** |
| RECSYS_RESOURCE_STORY | **PROMISING** |

**Estimated meta-score:** 5.5–6.0 (borderline weak accept)

**Biggest rejection risk:** Incomplete constraint generalization (coverage/exclusion rejected) + resource packaging not submission-ready.

**READY_FOR_PAPER_WRITING:** YES (with scope discipline)  
**READY_FOR_RESOURCE_RELEASE:** PARTIAL  
**READY_FOR_RECSYS2027_SUBMISSION:** YES with honest scope limits

---

## Required before camera-ready

1. Single QUICKSTART with mock-agent path
2. Headline table: constraint × capability matrix
3. Conditional endpoint-blindness figure in paper
4. Explicit "rejected constructs" subsection (scientific strength)
5. Do not overclaim "LLMs cannot reason"
