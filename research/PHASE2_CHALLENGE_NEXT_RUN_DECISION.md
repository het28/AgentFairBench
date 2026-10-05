# Phase 2 challenge — next run decision (post-micro)

Date: 21 Aug 2026.

## Micro result (completed)

`PHASE2-CHALLENGE-MICRO-QWEN-LLAMA-C2`: Qwen repair **0/10**; Llama repair **2/10**.
Qwen: all `FINISH_INITIAL_STATE`. Llama: mixed; fails S2/S4 retrieve necessity.

Report: `research/PHASE2_CHALLENGE_MICRO_QWEN_LLAMA_REPORT.md`

## Decision

**READY TO SCALE CHALLENGE LLM MATRIX: NO**

**READY FOR LLAMA C3: NO** (not until repair trajectories are better understood on C2)

## Why

1. Llama is not robust on oracle-feasible challenges (20% micro success).
2. Multi-step S2/S4 never triggered `retrieve_candidates`.
3. Scaling would amplify an unresolved behavioral failure mode, not confirm repair competence.
4. Qwen confirms finish-dominated pathology under forced violation.

## Preferred next (choose explicitly)

- Diagnose retrieve omission on S2/S4, or
- Small S1/S3-only extension micro, or
- Stop LLM challenge scaling and fold findings into paper as controlled negative/mechanistic evidence.
