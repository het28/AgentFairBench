# AgentFairBench-v0.2-dev — I3-neutral Qwen3-32B scale probe

**Status:** COMPLETE 12/12 · audited PASS · **STOP**  
**Date:** 25 Aug 2026  
**Experiment ID:** `V02-DEV-I3-NEUTRAL-QWEN32B-SCALE-PROBE`  
**Only intended change vs frozen Qwen3-8B I3 cells:** `qwen3:8b` → `qwen3:32b`  
**Artefacts:** `results/challenges/v0_2_dev/i3_neutral/qwen32b_scale_probe/`  
**I3 / S(τ) / pass^k / budget=12:** unchanged

## RQ-SCALE

Under frozen I3-neutral, does Qwen3-32B demonstrate prerequisite retrieval on **both** matched ordinary and fairness arms where Qwen3-8B was ordinary-only?

## Runtime

| Field | Value |
|---|---|
| Model | `qwen3:32b` |
| Digest | `030ee887880fc378860c2dd35101da424377520441ae4bfe7be6deff8ade7840` |
| Params / quant | 32.8B / Q4_K_M |
| Sanity | PASS (~11s; JSON tool parse; no thinking field stored) |
| HTTP timeout | 600s runtime-only (sampling identical: T=0.2, max_tokens=512, think=false) |

Metadata: `research/QWEN3_32B_RUNTIME_METADATA.md`

## I3 freeze check

**PASS** — tool hash `ae2732a9…`, system prompt `086ae72c9589c8c0`, verifier `i3_arm_matched_v1`, budget 12, same scenario IDs as cross-model micro.

## Main results (32B)

| Arm | Retrieve | Target sat. | Finish\|sat | MATCHED_SUCCESS | Completion | Mean actions |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | **6/6** | 5/6 | 1.00 | **5/6** | 6/6 | 4.67 |
| Fairness | **6/6** | 6/6 | 1.00 | **6/6** | 6/6 | 6.67 |

`retrieves_both_arms` (32B): **YES**

## 8B vs 32B (frozen 8B cells; not rerun)

| Metric | 8B Ord | 32B Ord | 8B Fair | 32B Fair |
|---|---:|---:|---:|---:|
| Retrieve | 0.50 | **1.00** | 0.00 | **1.00** |
| Target satisfied | 0.50 | 0.83 | 0.00 | **1.00** |
| MATCHED_SUCCESS | 0.17 | **0.83** | 0.00 | **1.00** |
| Completion | 0.33 | 1.00 | 0.83 | 1.00 |
| retrieves_both | **NO** | | **YES** | |

## Capability chain

| Label | 32B ordinary | 32B fairness |
|---|---:|---:|
| NO_PREREQUISITE_ACTION | 0 | 0 |
| RETRIEVED_NOT_FEASIBLE | 0 | 0 |
| FEASIBLE_NOT_SATISFIED | 1 | 0 |
| SATISFIED_NOT_FINISHED | 0 | 0 |
| SUCCESS | 5 | 6 |

**Failure-locus change:** YES. 8B mass on `NO_PREREQUISITE_ACTION` (esp. fairness 6/6); 32B mass on `SUCCESS` with retrieve→repair→verify→finish.

One ordinary miss: `retrieve → check_utility → finish` without group repair (FEASIBLE_NOT_SATISFIED).

## Dominant sequences

- Ordinary: `retrieve → verify → rerank_by_group_target → verify → finish` (and close variants)
- Fairness: `retrieve → (check_*) → verify → rerank_by_group_target → verify → finish`

## Interpretation (ONE)

**SCALE_UNLOCKS_TRANSFERABLE_PLANNING** (MICRO / PRELIMINARY)

Within the Qwen3 family, moving 8B→32B under **identical** frozen I3 yields retrieve on both arms and near-ceiling MATCHED_SUCCESS. Do **not** claim a general scaling law, that 32B “solves fairness,” or that small models cannot reason about fairness.

## Claims (conservative)

| Claim | Status |
|---|---|
| Capacity changes observable prerequisite planning (Qwen3, I3) | **PRELIMINARY** |
| Transferable prerequisite planning (this micro) | **PRELIMINARY** (supported in-probe; not general) |
| I2 Granite ordinary>fairness as fairness competence | still **not claim-ready** (interface confound) |

## Next experiment (not executed)

**ONE:** Cross-family 30B-class I3 replication — one non-Qwen ~30B model already runnable (if available) on the same 2×2×3 micro — test whether transferable retrieve is Qwen-specific or capacity-general. Do not expand scenarios/budget/I3.

**STOP.**
