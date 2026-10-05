# Final experiment matrix

**Date:** 2026-08-28  
**Status vocabulary:** FROZEN | VALIDATED | COMPLETE | ACTIVE | PLANNED | BLOCKED | FAILED

| experiment_id | dataset | ranker | agent | task_family | constraint | trials | expected_n | completed_n | gate_status | result_status | claim_mapping | artifact_path |
|---|---|---|---|---|---|---:|---:|---:|---|---|---|---|
| V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY | ml-1m | sasrec | qwen32+gemma27 | N1/N2 | K6+K2 | 5 | 240 | 240 | PASS | FROZEN | H1,H4 | `benchmark_v1/ab_diversified/llm_run/` |
| V1-FINAL-CR-BPR-SCALE | ml-1m | bpr | qwen32+gemma27 | N1/N2 | K6+K2 | 5 | 240 | 240 | PASS | FROZEN | H2 | `benchmark_v1_final/ml1m/bpr/` |
| V1-FINAL-CR-LIGHTGCN-SCALE | ml-1m | lightgcn | qwen32+gemma27 | N1/N2 | K6+K2 | 5 | 240 | 240 | PASS | FROZEN | H2 | `benchmark_v1_final/ml1m/lightgcn/` |
| V1-FINAL-LF-BPR-SCALE | lastfm | bpr | qwen32+gemma27 | N1/N2 | K6+K2 | 5 | 240 | 240 | PASS | VALIDATED | H3 | `benchmark_v1_final/lastfm/bpr/` |
| V1-FINAL-LF-LIGHTGCN-SCALE | lastfm | lightgcn | qwen32+gemma27 | N1/N2 | K6+K2 | 5 | 240 | 240 | PASS | VALIDATED | H3 | `benchmark_v1_final/lastfm/lightgcn/` |
| FINAL-CONSOLIDATE-1200 | pooled | all | qwen32+gemma27 | N1/N2 | K6+K2 | — | 1200 | 1200 | PASS | COMPLETE | H1–H5 | `research/tables/final_consolidation/` |
| FINAL-LEAKAGE-AUDIT | pooled | all | — | N1/N2 | — | — | 60 bases | 60 | CONSTRUCT_ENTAILED | COMPLETE | validity | `research/tables/leakage_audit/` |
| TIER1-GOODREADS | goodreads | bpr+lightgcn | qwen32+gemma27 | N1/N2 | K6+K2 | 3–5 | ~240 | 0 | NOT_RUN | PLANNED | H3 | — |
| TIER1-AMAZON | amazon-books | bpr+lightgcn | qwen32+gemma27 | N1/N2 | K6+K2 | 3–5 | ~240 | 0 | NOT_RUN | PLANNED | H3 | — |
| TIER1-YELP | yelp2018 | bpr+lightgcn | qwen32+gemma27 | N1/N2 | K6+K2 | 3–5 | ~240 | 0 | NOT_RUN | PLANNED | H3 | — |
| N3-VERIFICATION | ml-1m | sasrec | qwen32+gemma27 | N3 | K6+K2 | 5 | 48 | 0 | LEAKAGE_PASS | BUILT | RQ1 | `verification_necessity_v3/` |
| N4-INFEASIBLE | ml-1m | sasrec | qwen32+gemma27 | N4 | K6+K2 | 5 | 24 | 0 | ORACLE_PASS | BUILT | RQ2 | `infeasibility_v4/` |
| NV21-MICRO | ml-1m | sasrec | qwen32+gemma27 | NV2-v2.1 F1/F2 | — | 3 | 72 | 72 | MICRO_PASS | COMPLETE | C-NEC | `NV2_V21_MICRO_RESULTS.md` |
| N4-I4-MICRO | ml-1m | sasrec | qwen32+gemma27 | N4-F4 | I4 | 3 | 48 | 48 | MICRO_PASS | COMPLETE | C-INF | `N4_I4_MICRO_RESULTS.md` |
| NECESSITY-V2-BUILD | ml-1m | sasrec | — | F1-F6 | K6+K2 | — | 72 | 72 | LEAKAGE_PASS | COMPLETE | C4 | `necessity_v2/ml1m/sasrec/` |
