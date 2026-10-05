# Final benchmark build baseline

**Date:** 2026-08-28  
**Purpose:** Snapshot scientific state before RecSys 2027 final benchmark build phase.

---

## Repository status

| Item | Status |
|---|---|
| Git | Initialized (`main`); **no commits yet**; all files untracked |
| Tests | **161 collected; 160 passed, 1 skipped** (`pytest -q`) |
| Primary package | `src/agentfairbench/` |
| Experiment results | `results/challenges/` (versioned) |
| Research docs | `research/` |

---

## Frozen I3 interface

| Component | Value |
|---|---|
| interface_id | `I3-neutral` |
| tool_schema_hash (sha256) | `ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108` |
| system_prompt sha256_16 | `086ae72c9589c8c0` |
| verifier | `i3_arm_matched_v1` |
| max_actions | 12 |
| observation mode | `i3_neutral_facts` |

---

## Metric definitions (frozen)

| Metric | Definition |
|---|---|
| MATCHED_SUCCESS | Protocol-level success: constraint + utility + verify + finish |
| Endpoint TV | Final exposure deviation (≤0.05 = fair endpoint) |
| Compressed trajectory TV | Process deviation (descriptive; NOT AFD headline) |
| pass^k | Combinatorial C(c,k)/C(n,k) per scenario base |
| Capability chain | C0–C7 frozen labels |
| AFB_FAIL_v1 | Mechanistic failure taxonomy |
| ND_retrieve | P(retrieve\|B) − P(retrieve\|A) at scenario-base level |

---

## Frozen experiments (DO NOT rerun)

### MovieLens-1M — 720 rollouts

| Ranker | Experiment ID | Rollouts | P(ret\|A) | P(ret\|B) | MS |
|---|---|---:|---:|---:|---:|
| SASRec | V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY | 240 | 0 | 1 | ~87% |
| BPR | V1-FINAL-CR-BPR-SCALE | 240 | 0 | 1 | 86.7% |
| LightGCN | V1-FINAL-CR-LIGHTGCN-SCALE | 240 | 0 | 1 | 90.0% |

### LastFM — 480 rollouts

| Ranker | Experiment ID | Rollouts | P(ret\|A) | P(ret\|B) | MS |
|---|---|---:|---:|---:|---:|
| BPR | V1-FINAL-LF-BPR-SCALE | 240 | 0 | 1 | 88.8% |
| LightGCN | V1-FINAL-LF-LIGHTGCN-SCALE | 240 | 0 | 1 | 99.6% |

**Total frozen N1/N2 LLM rollouts: 1,200**

Primary agents: `qwen3:32b`, `gemma3:27b`

---

## Consolidated statistics (2026-08-28)

| Metric | Value |
|---|---|
| Endpoint-fair ∧ ¬MATCHED_SUCCESS | 84 rollouts |
| Unfair-endpoint ∧ MATCHED_SUCCESS | **0** (invariant holds) |
| Cross-dataset ND_retrieve | 1.0 all cells |
| Leakage gate | `CONSTRUCT_ENTAILED_OBSERVABILITY` |

See: `FINAL_1200_ROLLOUT_CONSOLIDATION.md`, `FINAL_ADVERSARIAL_LEAKAGE_AUDIT.md`

---

## Supported claims (current)

| Claim | Status |
|---|---|
| H1: Agents distinguish A vs B | SUPPORTED |
| H2: Cross-ranker generalization | SUPPORTED |
| H3: Cross-dataset generalization | SUPPORTED |
| H4: Endpoint ≠ MATCHED_SUCCESS | SUPPORTED |
| H5: Failure localization | SUPPORTED |
| H6: Fairness framing harder | NOT SUPPORTED |

---

## Rejected directions (preserved)

- AFD as novel metric
- CRC / M3 trajectory controller
- I2 confound evidence
- Small-model capability ablations (supporting only)

---

## Next phase priorities

1. ✅ Consolidate 1,200-rollout evidence
2. ✅ Adversarial leakage audit
3. Resource package / CLI gaps
4. Goodreads integration (Gate 0)
5. Amazon Reviews integration
6. Yelp integration
7. N3/N4 task families
