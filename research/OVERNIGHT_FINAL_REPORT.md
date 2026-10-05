# Overnight Final Report

**Completed:** 2026-09-01 (overnight autonomous run)

---

TEST_STATUS = **197 pass, 1 skip**

YELP_BPR_STATUS = **FROZEN VALIDATED** (NDCG@10=0.0147, Recall@10=0.0273, QUALITY_PASS, 200597 candidates M=100)

YELP_LIGHTGCN_STATUS = **IN_PROGRESS** (epoch 2+ training on CPU; eval ~200k users/epoch — multi-hour)

YELP_N2_CONSTRUCT = **CONSTRUCT_REJECTED** (pool_min_reachable: 0/10000 users with M=100)

YELP_N3_CONSTRUCT = **CONSTRUCT_VALID LIMITED** (V2=2, V3=2 scenarios; A0–A3 pass)

YELP_N4_CONSTRUCT = **CONSTRUCT_REJECTED** (no NV21 pairs for I2/I3)

YELP_BPR_LLM = **N3 ONLY COMPLETE** (23 rollouts; no N2/N4 authorized)

YELP_LIGHTGCN_LLM = **NOT_RUN** (awaiting ranker training)

TOTAL_VALID_ROLLOUTS = **3,455**

VALIDATED_DATASETS = **4** (ML-1M, LastFM, Amazon-books, Yelp2018 partial)

VALIDATED_DOMAINS = **4** (movies, music, books, local/POI)

VALIDATED_RANKERS = **6 cells** (ML-1M×3, LastFM×2, Amazon×2, Yelp BPR×1)

VALIDATED_AGENTS = **2** (qwen3:32b, gemma3:27b)

VALIDATED_CONSTRAINT_FAMILIES = **2** (C-FAIR full; C-DIVERSITY N2 only)

VALIDATED_CAPABILITIES = **N2, N3, N4** (3 domains full; Yelp N3 limited)

N2_FINAL_FINDING = Agents fail prerequisite retrieval identification (MS(F1)≈0, NA(retrieve)≈0) across 3 domains; replicates under C-DIVERSITY; **Yelp not testable** under frozen C-FAIR protocol.

N3_FINAL_FINDING = Verification selectivity is **model-dependent**; Gemma over-verifies; Qwen shows poor/inverted selectivity with **domain variation** on Yelp.

N4_FINAL_FINDING = Infeasibility recognition splits models: Gemma reports infeasible; Qwen futile retrieval; stable on 3 full domains.

ENDPOINT_BLINDNESS_OVERALL = **P(E3 fail | E1 success) ≈ 2.2%**

ENDPOINT_BLINDNESS_MAX_CELL = **≈ 37%** (N3 / Amazon LightGCN / Gemma)

CROSS_DATASET_GENERALIZATION = **MODERATE** (3 full + Yelp N3 limited)

CROSS_RANKER_GENERALIZATION = **STRONG** (5 cells replicate)

CROSS_AGENT_GENERALIZATION = **MIXED** (Qwen vs Gemma diverge on N3/N4)

CROSS_CONSTRAINT_GENERALIZATION = **MODERATE** (fair + diversity only)

RESOURCE_REPRODUCIBILITY = **PARTIAL_PASS** (smoke tests pass; full LLM needs Ollama 32B)

BENCHMARK_CONSTRUCT_VALIDITY = **MODERATE**

CAPABILITY_GENERALIZATION = **STRONG**

DOMAIN_GENERALIZATION = **MODERATE**

CONSTRAINT_GENERALIZATION = **MODERATE**

RESOURCE_READINESS = **PARTIAL**

BIGGEST_REJECTION_RISK = Incomplete constraint breadth + scenario-base sample size + resource packaging

REVIEWER_1_SCORE = **6**

REVIEWER_2_SCORE = **5**

REVIEWER_3_SCORE = **7**

REVIEWER_4_SCORE = **5**

SENIOR_PC_SCORE = **5.8**

READY_FOR_EXPERIMENT_FREEZE = **YES**

READY_FOR_PAPER_WRITING = **YES**

READY_FOR_RESOURCE_RELEASE = **PARTIAL**

READY_FOR_RECSYS2027_SUBMISSION = **YES** (with scope discipline)

EXACT_REMAINING_EXPERIMENTS = Yelp LightGCN train→gate→construct→N3 pilot (if valid); no further LLM scaling on frozen cells

EXACT_REMAINING_ENGINEERING = CLI build/audit/report integration; QUICKSTART; docker optional

EXACT_REMAINING_PAPER_WORK = Manuscript draft; figure 1 spec; table formatting; appendix construct-validation history

RECOMMENDED_NEXT_ACTION = **Let LightGCN finish → gate → document; begin manuscript with frozen evidence package in `research/tables/final_submission/`**

---

## Key artifacts created overnight

| Artifact | Path |
|---|---|
| Overnight log | `research/OVERNIGHT_FINALIZATION_LOG.md` |
| Yelp construct report | `research/YELP_CONSTRUCT_VALIDATION_REPORT.md` |
| Yelp N3 pilot | `research/YELP_CAPABILITY_PILOT_N3_RESULTS.md` |
| Submission tables | `research/tables/final_submission/` |
| Statistical analysis | `research/FINAL_STATISTICAL_ANALYSIS.md` |
| Claim audit | `research/FINAL_PAPER_CLAIM_EVIDENCE_AUDIT.md` |
| Paper story freeze | `research/RECSYS2027_PAPER_STORY_FREEZE.md` |
| Reviewer attack | `research/FINAL_FOUR_REVIEWER_ATTACK.md` |
| Senior PC synthesis | `research/FINAL_SENIOR_PC_SYNTHESIS.md` |

---

## Code changes (implementation, not science)

- `v1_final_capability_cell_build.py`: `--max-users`, `--max-user-scan`, per-family gate flags
- `v1_final_capability_cell_pilot.py`: partial-family execution when constructs valid
- `final_submission_consolidation.py`: four-domain table bundle
- `final_yelp_bpr_integrity_and_gate.py`: Yelp BPR quality gate (prior session)
