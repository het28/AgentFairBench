# Research question audit

**Date:** 2026-08-27

---

## Candidate RQs

### RQ1 — Prerequisite discrimination

> Can the benchmark reliably distinguish the prerequisite actions required by different fairness-constrained recommendation states?

| Criterion | Assessment |
|---|---|
| Answerable today? | **YES (ML-1M, SASRec, I3)** — A/B disc=1.0 |
| Needs cross-dataset? | **YES for full paper** |
| Needs cross-ranker? | **Recommended** |
| Wording freeze? | **PRELIMINARY OK** |

---

### RQ2 — Endpoint vs task success

> To what extent does endpoint fairness agree with successful fairness-constrained task execution?

| Criterion | Assessment |
|---|---|
| Answerable today? | **YES** — 21/240 FEP; MATCHED_SUCCESS vs final_tv |
| Strongest claim? | **YES** — primary paper RQ |
| Wording freeze? | **RECOMMENDED PRIMARY** |

---

### RQ3 — Process failure locus

> Where in the multi-step recommendation process do autonomous agents fail?

| Criterion | Assessment |
|---|---|
| Answerable today? | **YES** — capability chain + taxonomy on 240 run |
| Wording freeze? | **YES** |

---

### RQ4 — Reliability

> How reliable is fairness-constrained task execution across repeated agent runs?

| Criterion | Assessment |
|---|---|
| Answerable today? | **PARTIAL** — 5 trials/base on diversify; pass^k computable |
| Needs more trials? | **Optional** for pass^3 stability |
| Wording freeze? | **YES with n caveat** |

---

### RQ5 — Generalization

> How do these behaviors generalize across datasets, recommender paradigms, fairness constraints, and agent models?

| Criterion | Assessment |
|---|---|
| Answerable today? | **NO** — ML-1M + SASRec + 2 LLMs only |
| Required for RecSys? | **HIGH reviewer pressure** |
| Wording freeze? | **HOLD until LastFM/DBbook + cross-ranker** |

---

## Recommended paper RQ set (conservative)

1. **RQ2** (primary) — endpoint vs task success  
2. **RQ1** — prerequisite / A–B structure  
3. **RQ3** — failure locus  
4. **RQ4** — reliability (secondary)  
5. **RQ5** — generalization (**contribution C5 only if experiments complete**)

---

## Status

```
RESEARCH_QUESTIONS = READY (ML-1M core); RQ5 NEEDS_WORK
```
