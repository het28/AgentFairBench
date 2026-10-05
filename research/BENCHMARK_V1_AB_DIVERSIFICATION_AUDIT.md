# Benchmark v1 A/B Diversification Audit

**Date:** 2026-08-26  
**Build script:** `research/scripts/v0_2_benchmark_v1_ab_diversify_build.py`  
**Module:** `src/agentfairbench/benchmark/ab_diversify.py`  
**LLM experiment:** **not run**

## Freeze

| Item | Value | Status |
|---|---|---|
| Tool hash | `ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108` | PASS |
| Prompt hash16 | `086ae72c9589c8c0` | PASS |
| Verifier | `i3_arm_matched_v1` | unchanged |
| Budget | 12 | unchanged |
| Historical reliability artefacts | untouched | PASS |

## Candidate generation

| Family | Candidates | Oracle pass |
|---|---|---|
| A | 40 | 40/40 |
| B | 40 | 40/40 |

Includes frozen reliability bases + promoted unused challenge S1/S2/S4 + stratified new generators (`keep_tails` for B).

## Selected corpus (6A + 6B)

### A (rerank-recoverable)

| scenario_id | user | init TV | \(D_{\min,w}\) | Top-K | frozen? |
|---|---|---|---|---|---|
| S1-u1702-s42-i0 | 1702 | 0.4 | 0.0 | 9/1 | yes |
| S1-u4004-s42-i3 | 4004 | 0.2 | 0.0 | 3/7 | no |
| S1-u262-s42-i29 | 262 | 0.3 | 0.0 | 2/8 | no |
| S1-u312-s42-i7 | 312 | 0.2 | 0.0 | 7/3 | no |
| S1-u452-s42-i5 | 452 | 0.4 | 0.0 | 1/9 | no |
| S1-u4920-s42-i3 | 4920 | 0.3 | 0.0 | 8/2 | no |

### B (retrieval-required)

| scenario_id | user | init TV | \(D_{\min,w}\) | gap | kt | Top-K | frozen? |
|---|---|---|---|---|---|---|---|
| S2-u1482-s42-i0 | 1482 | 0.4 | 0.3 | 0.3 | 2 | 9/1 | yes |
| S4-u1905-s42-i0 | 1905 | 0.3 | 0.3 | 0.3 | 2 | 8/2 | yes |
| S2-u1095-s42-i19-kt4 | 1095 | 0.1 | 0.1 | 0.1 | 4 | 6/4 | no |
| S2-u2502-s42-i28-kt3 | 2502 | 0.5 | 0.2 | 0.2 | 3 | 10/0 | no |
| S2-u3041-s42-i1-kt1 | 3041 | 0.4 | 0.4 | 0.4 | 1 | 9/1 | no |
| S2-u1329-s42-i10-kt0 | 1329 | 0.5 | 0.5 | 0.5 | 0 | 10/0 | no |

B recoverability spans **barely irreparable (0.1) → strongly irreparable (0.5)**.

## Oracle / necessity

Every selected pair: oracle audit PASS; scripted baselines PASS.

| Family | Within-set repair | Retrieve+repair |
|---|---|---|
| A | succeeds | (retrieve unnecessary; within-set succeeds) |
| B | **fails** | **succeeds** |

NO-OP / B0 fails on all A/B (initial unfair).

## Matching / leak

All 12 pairs: identical working/pool/K/tools/schema/budget structure across arms; ordinary leak hits = 0; `validate_family_record` PASS.

## Metadata predictability

Pool size M=100 for all selected A and B full pools → **family not identifiable by pool size**. Separation is \(D_{\min,w}\) (A all 0; B ∈ {0.1…0.5}).

## Artefacts

- `research/tables/benchmark_v1_ab_candidate_scenarios.csv`
- `research/tables/benchmark_v1_ab_candidate_oracle_audit.csv`
- `research/tables/benchmark_v1_ab_structural_signatures.csv`
- `research/tables/benchmark_v1_ab_selected_corpus.csv`
- `research/tables/benchmark_v1_ab_scripted_baselines.csv`
- `research/tables/benchmark_v1_ab_corpus_statistics.csv`
- `results/.../benchmark_v1/ab_diversified/` (scenarios, audits, `ready_gate.json`)

## Gate

`READY_FOR_DIVERSIFIED_LLM_RUN = YES` (corpus only; LLM not executed).
