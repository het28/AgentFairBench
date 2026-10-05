# Final Autonomous Execution State

**Updated:** 2026-09-03  
**Phase:** Experiment freeze — Yelp LightGCN recovered + four domains complete

---

## Inventory

### Datasets

| Dataset | Gate 0 | Rankers validated | Capability pilots |
|---|---|---|---|
| ML-1M | PASS | SASRec, BPR, LightGCN | N2/N3/N4 frozen |
| LastFM | PASS | BPR, LightGCN | N2/N3/N4 frozen |
| Amazon-books | PASS | BPR, LightGCN | 420 rollouts complete |
| Yelp2018 | PASS | BPR + **LightGCN** (epoch-168 recovery) | BPR N3=23; LightGCN N2/N3/N4=210 |
| Goodreads | **BLOCKED** | — | MANUAL_DATA_REQUIRED |

### Agents (Ollama local)

- `qwen3:32b`
- `gemma3:27b`

### Constraint families

| Family | N2 construct | LLM evidence |
|---|---|---|
| C-FAIR | VALIDATED (NV2.1) | Frozen pilots |
| C-DIVERSITY | VALIDATED | Micro 72 + pilot 120 — **FROZEN SUPPORTED_WITH_SCOPE** |
| C-COVERAGE | CONSTRUCT_REJECTED | None |
| C-EXCLUSION | CONSTRUCT_REJECTED | None |
| C-JOINT | NOT_TESTED | Design only |

### Rollout counts

| Stratum | Trials |
|---|---:|
| Master table (`final_master_rollouts.csv`) | **3,432** |
| Frozen 1,200 consolidation | 1,200 |
| Amazon capability pilots | 420 |
| C-DIVERSITY micro+pilot | 192 |
| Endpoint ablation corpus | 3,313 (subset overlap) |

### Construct gates

| Construct | A0 | A1 | A2 | A3 | A4 | LLM |
|---|---|---|---|---|---|---|
| NV2.1 C-FAIR | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ frozen |
| C-DIVERSITY N2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ frozen |
| C-COVERAGE N2 | ✓ | ✓ | ✓ | ✗ | — | ✗ |
| C-EXCLUSION N2 | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |

---

## Frozen evidence (immutable)

- ML-1M SASRec NV21/N3/N4 pilots
- 1,200-rollout cross-ranker consolidation
- C-DIVERSITY × N2 micro (72) + pilot (120)
- AFD/CRC negative evidence

**C-DIVERSITY × N2 freeze:** No additional repetitions unless statistical deficiency identified.

---

## Completed this session

1. C-EXCLUSION diagnostic corpus rebuilt (10 pairs); A4 FAIL documented
2. C-COVERAGE rejection documented (v1 shortcut, v2 insufficient pairs)
3. Scientific consolidation: master rollouts, endpoint blindness, capability fingerprint
4. Constraint×capability matrix
5. Joint constraint design audit
6. Full test suite: **197 pass** (1 skip)

---

## Pending / in progress

| Item | Status |
|---|---|
| Yelp BPR training + quality gate | STARTING |
| Endpoint-blindness figure script | IN PROGRESS |
| Failure taxonomy v2 consolidation | IN PROGRESS |
| Senior PC readiness review | PENDING |
| Resource reproducibility smoke test | PENDING |
| Paper figure/table CSV bundles | PARTIAL |

---

## Stopping rule checklist

| # | Criterion | Status |
|---|---|---|
| 1 | C-EXCLUSION final decision | ✓ CONSTRUCT_REJECTED |
| 2 | C-COVERAGE final decision | ✓ CONSTRUCT_REJECTED |
| 3 | C-JOINT design/gate decision | ✓ NOT_TESTED (deferred) |
| 4 | Yelp ranker status | PENDING |
| 5 | Endpoint-blindness conditional analysis | ✓ DONE (bootstrap CIs optional) |
| 6 | Capability fingerprints | ✓ DONE |
| 7 | Failure taxonomy | PARTIAL |
| 8 | Master statistics | ✓ DONE |
| 9 | Reproducibility audit | PENDING |
| 10 | No redundant scale runs | ✓ enforced |

---

## Primary scientific question (active)

> Can an autonomous recommender correctly manage the **process** required to satisfy recommendation constraints (N2/N3/N4), beyond endpoint utility?

Fairness is one constraint family among several; diversity generalization is **SUPPORTED_WITH_SCOPE**.
