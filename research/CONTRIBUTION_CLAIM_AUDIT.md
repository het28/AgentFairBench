# Contribution claim audit

**Date:** 2026-08-27

---

## Candidate contributions

### C1 — Verifiable benchmark protocol

**Claim:** A verifiable evaluation protocol for fairness-constrained agentic recommendation combining deterministic success, tool trajectories, matched controls, and oracle validation.

| Status | **DEFENSIBLE TODAY** |
|---|---|
| Evidence | I3 spec, 240 diversify, oracle 80/80, `BENCHMARK_FORMAL_SPECIFICATION.md` |
| Risk | Single dataset so far |

---

### C2 — Oracle-validated scenario families

**Claim:** Scenario families isolating retrieve, repair, verify, terminate, tradeoffs, infeasibility.

| Status | **PARTIAL** |
|---|---|
| Evidence | A/B **STRONG**; C/D/E prototype |
| Risk | C/D/E not scaled |

---

### C3 — Multidimensional evaluation framework

**Claim:** Framework combining endpoint fairness, utility, trajectory process, task success, reliability, failure attribution.

| Status | **DEFENSIBLE TODAY** |
|---|---|
| Evidence | 240 run metrics, capability chain, pass^k infra |
| Risk | Do not claim AFD |

---

### C4 — Empirical endpoint/process mismatch

**Claim:** Fair endpoints do and do not correspond to successful task execution — with classified failure modes.

| Status | **DEFENSIBLE TODAY** |
|---|---|
| Evidence | 21 FEP, u1702, C24/C27/C33 |
| Risk | Model-specific nuances (Gemma verify loops) |

---

### C5 — Cross-dataset / cross-ranker / cross-agent evidence

| Status | **NOT DEFENSIBLE YET** |
|---|---|
| Blocker | LastFM/DBbook not integrated; cross-ranker not tested |

---

## Negative contributions (preserve)

- AFD **not** a novel metric (r=0.9996 with compressed TV)  
- CRC/M3 **not** paper contributions  
- Fairness framing does **not** uniformly lower competence (C22, C29)  

---

## Conservative paper package today

**C1 + C3 + C4 + partial C2 (A/B)** on ML-1M — benchmark/evaluation paper.

**Full RecSys resource story** requires C5 evidence.

---

## Status

```
PAPER_CONTRIBUTIONS_DEFENSIBLE = C1, C3, C4, C2-partial(A/B)
CLAIMS_NOT_YET = C5
```
