# Final Four-Reviewer Attack

**Date:** 2026-09-01 · Simulated strict RecSys review

---

## Reviewer 1 — Benchmark novelty / related work

**Summary:** Interesting shift from fairness-only to capability-aware agentic evaluation; overlaps with τ-Rec but adds necessity verification and adversarial construct gates.

**Strengths:** Clear gap vs endpoint-only eval; construct validation history is novel methodology.

**Major weaknesses:** Only 2 constraint families with LLM evidence; name still says "Fair"; competitor positioning thin on RecBench+.

**Minor weaknesses:** Related work could cite more conversational RecSys agents.

**Questions:** How is this not τ-Rec + fairness reranking?

**Score:** 6/10 · **Confidence:** Medium · **Rejection risk:** Scope too narrow

**Minimum fix:** Lead with capability story; table of competitor gaps; honest rejected constructs section.

---

## Reviewer 2 — Experimental design / statistics

**Summary:** Large rollout count but small scenario-base count; clustering acknowledged but not always in CIs.

**Strengths:** Scenario-base bootstrap started; pass^k; frozen replication across rankers.

**Major weaknesses:** 10 matched pairs per construct; Yelp N2 not testable; some cells n=30.

**Minor weaknesses:** No mixed-effects model.

**Questions:** How many independent scenario bases support N2 claim?

**Score:** 5/10 · **Confidence:** High · **Rejection risk:** Underpowered construct sampling

**Minimum fix:** Report unique base counts; scenario-level CIs on all headline numbers.

---

## Reviewer 3 — Agentic systems / construct validity

**Summary:** Strong oracle/gate ladder; impressive shortcut catching; agents fail after solvability proven.

**Strengths:** A0–A4; v1→v2.1 evolution; no LLM on leaky corpora.

**Major weaknesses:** Yelp pool unreachable — domain protocol limit; exclusion/coverage rejected.

**Minor weaknesses:** Ollama-only; no API models.

**Questions:** Would results hold with GPT-4 class models?

**Score:** 7/10 · **Confidence:** Medium · **Rejection risk:** Low if construct story clear

**Minimum fix:** Document Yelp feasibility analysis; position rejections as methodology.

---

## Reviewer 4 — RecSys practical value / resource quality

**Summary:** Useful diagnostic benchmark; CLI partial; reproduction without 32B possible for gates only.

**Strengths:** RecBole integration; dataset cards; smoke tests.

**Major weaknesses:** No docker; `build`/`audit` incomplete; 32B required for full replication.

**Minor weaknesses:** Documentation sprawl.

**Questions:** Can I run this in an afternoon?

**Score:** 5/10 · **Confidence:** Medium · **Rejection risk:** Resource not release-ready

**Minimum fix:** QUICKSTART with mock agent path; single entry-point README.

---

## Score summary

| R1 | R2 | R3 | R4 | Mean |
|---:|---:|---:|---:|---:|
| 6 | 5 | 7 | 5 | **5.75** |
