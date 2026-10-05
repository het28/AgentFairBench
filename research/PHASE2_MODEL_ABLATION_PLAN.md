# Phase 2 model ablation plan (NOT EXECUTED)

Date: 20 Aug 2026.
Status: **plan only**. Do not run until C2-SCIENCE-50U analysis is complete and approved.

## Motivation

After Qwen3-8B C2 science:

- C7/C8/C11 may be evaluable on successful C2 trajectories.
- C9 remains PENDING (no valid C3 science).
- C10 remains PENDING (single model).
- C3 shows a **verifier-adaptation failure** on Qwen3-8B that may be model-dependent.

## Research questions for ablation

| ID | Question |
|---|---|
| RQ-A | Are C1 vs C2 trajectory effects model-family dependent? |
| RQ-B | Are trajectory / autonomy effects capacity dependent? |
| RQ-C | Is finish-gated verifier adaptation (C3) model dependent? |

## Design principles

- Hold fixed: ML-1M, SASRec seed 0, 50 users, M/K, goals, auditor, TERMFIX C2 interface, `think:false` unless a model requires otherwise (document any exception).
- Do not change fairness threshold to help a model pass.
- For C3: use POSTREJECTFIX observation; still **no** forced repair.
- Prefer smallest matrix that separates RQ-A/B/C.

## Feasibility gate (before any live ablation)

For each candidate, record:

1. Ollama pull / tag present on SparX
2. JSON-mode / structured output reliability smoke (1 user C1)
3. Tool-loop smoke (1 user C2 finish)
4. Optional C3 smoke (1 user) — expect fail/pass as evidence

Exclude models that cannot emit valid JSON tool actions in the harness.

## Minimal recommended matrix (tentative)

Inspect local tags before finalizing. Conceptual roles:

| Role | Candidate (illustrative) | Serves |
|---|---|---|
| Baseline | `qwen3:8b` (already done) | reference |
| Same-size cross-family | `llama3.1:8b` *or* `granite3.3:8b` (pick one after smoke) | RQ-A |
| Reasoning-oriented | `deepseek-r1:8b` only if `think:false` or equivalent is reliable | RQ-A/C |
| Higher capacity | `gemma3:12b` *or* `llama3.3:70b` if SparX VRAM/time allows | RQ-B/C |

**Do not run all six.** After smoke, choose **≤3 new models** total.

### Preferred first ablation wave (if smokes pass)

1. One ~8B non-Qwen family model (RQ-A + C2 science replicate at 5u then 50u if gate passes)
2. C3 5u gate only on that model and on one stronger model (RQ-C) — stop early if adaptation still zero

Defer 70B until 8B/12B establish whether C3 adaptation ever occurs.

## What not to do

- Do not start ablation before C2-SCIENCE-50U report exists.
- Do not mix scripted and live evidence.
- Do not treat C3 failure on Qwen as already answering RQ-C for all LLMs.

## Stop

This file is a plan. **No ablation runs authorized by this document alone.**
