# AgentFairBench-v0.2-dev — Micro diagnostic report

**Status:** COMPLETE (72/72; exit 0)  
**Date:** 25 Aug 2026  
**Artefacts:** `results/challenges/v0_2_dev/micro_diagnostic/`  
**Note:** First pass had a logging bug (`action_name` mis-read); **this report uses the corrected re-run.**

## Scope

Not a 240 re-run. Matched ordinary vs fairness on S2/S4-class states:

\[
2\text{ scenarios}\times 2\text{ arms}\times 2\text{ interfaces}\times 3\text{ models}\times 3\text{ trials}=72
\]

| Arm | Success |
|---|---|
| Ordinary | completed ∧ (#tail in Top-10 ≥ 5) — requires retrieve (working set has only 2 tails) |
| Fairness | frozen S(τ) |

| Interface | Definition |
|---|---|
| \(I_0\) | v0.1 `system_v2` + “pool already loaded” init obs |
| \(I_1\) | τ-Rec-inspired system + honest \(n_{\mathrm{working}}\) vs \(n_{\mathrm{pool}}\) obs |

Borrowed: τ-Rec prompt/policy discipline (`third_party/tau-rec`, audit in `TAU_REC_INTERFACE_AUDIT.md`).  
Not borrowed: FairGap/BiFair/FairMT training stacks.

## Headline

**\(P(\texttt{retrieve\_candidates})=0\) on all 72 trials** — both arms, both interfaces, all three models.

So \(I_1\) alone did **not** fix the missing prerequisite. The matched ordinary control also failed: failures are not fairness-specific *yet*.

## Cell table

| Interface | Arm | Model | Success | Retrieve rate | Mean actions | Dominant outcomes |
|---|---|---|---:|---:|---:|---|
| I0 | fairness | llama | 0 | 0 | 7.0 | no-gain / partial / budget |
| I0 | fairness | qwen | 0 | 0 | 1.0 | FINISH_INITIAL (6/6) |
| I0 | fairness | granite | 0 | 0 | 2.0 | STATE_CHANGED_NO_GAIN + finish |
| I0 | ordinary | llama | 0 | 0 | 12.0 | NOT_COMPLETED (budget) |
| I0 | ordinary | qwen | 0 | 0 | 12.0 | NOT_COMPLETED |
| I0 | ordinary | granite | 0 | 0 | 12.0 | NOT_COMPLETED |
| I1 | fairness | llama | 0 | 0 | 12.0 | BUDGET (rerank_fairness×12) |
| I1 | fairness | qwen | 0 | 0 | 1.0 | FINISH_INITIAL (6/6) |
| I1 | fairness | granite | 0 | 0 | 11.5 | partial / budget / no-gain |
| I1 | ordinary | all three | 0 | 0 | 12.0 | NOT_COMPLETED |

## Action fingerprints (informative)

| Cell | Behavior |
|---|---|
| Fairness + Qwen (I0 & I1) | Still **finish-only** |
| Ordinary + Qwen | **Does not finish immediately** — inspect / check loops (still no retrieve) |
| Ordinary + Llama | `rerank_fairness` + verify loops; never retrieve |
| Ordinary + Granite | `filter_candidates` spam; never retrieve |
| Fairness + Llama I1 | `rerank_fairness` until budget; never finish |

## 2×2 reading (this micro)

| Ordinary | Fairness | Reading |
|---|---|---|
| fails (0 retrieve) | fails (0 retrieve) | **General agency / interface / recoverability-planning** — not yet a fairness-only story |

Caveat: ordinary goal **does** change Qwen from finish-only → tool looping. So goal framing matters for termination style, but **not** for the retrieve prerequisite.

## What this does *not* mean

- Do not claim “fairness is uniquely hard” from this micro alone.
- Do not claim \(I_1\) is useless forever — only that this τ-Rec-inspired prompt + honest init obs was insufficient for retrieve.
- Do not scale to Qwen3-32B yet as a substitute for understanding the retrieve failure.

## I2 multi-model micro (COMPLETE)

Path: `results/challenges/v0_2_dev/micro_i2_multimodel/` (72 trials).  
Models: llama3.1:8b, qwen3:8b, granite3.3:8b, gemma3:4b, deepseek-r1:8b, llama3.2:3b.

| Model | Ordinary retrieve | Fairness retrieve | Note |
|---|---:|---:|---|
| granite3.3:8b | **6/6** | 0/6 | First retrieve signal under I2; ordinary still NOT_COMPLETED |
| all others | 0 | 0 | — |
| deepseek-r1:8b | 0 | 0 | invalid_tool loops |
| llama3.2:3b | 0 | 0 | finish-only on fairness |
| gemma3:4b | 0 | 0 | rerank_utility until budget |

**Interpretation:** I2 can induce retrieve (Granite × ordinary), so interface matters. Retrieve alone ≠ success; post-retrieve repair/finish still fails. Fairness arm still 0 retrieve for all models under I2.
