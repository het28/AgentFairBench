# AgentFairBench-v0.2-dev — I3-neutral cross-model micro (frozen)

**Status:** COMPLETE 72/72 · **frozen**  
**Date:** 25 Aug 2026  
**Experiment ID:** `V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO`  
**Interface:** I3-neutral (unchanged)  
**Design:** 6 local models × 2 matched pairs × 2 arms × 3 trials = **72**  
**Artefacts:** `results/challenges/v0_2_dev/i3_neutral/crossmodel_micro/`  
**v0.1 / S(τ) / pass^k:** unchanged · **No 32B pulled**

## Headline

**No model retrieves under both ordinary and fairness.**  
Transferable prerequisite planning is **not** supported at this scale/interface.

| Model | P(retrieve\|ordinary) | P(retrieve\|fairness) | Pattern |
|---|---:|---:|---|
| qwen3:8b | **0.50** | **0.00** | ordinary-only |
| llama3.1:8b | 0 | 0 | neither |
| granite3.3:8b | 0 | 0 | neither |
| gemma3:4b | 0 | 0 | neither |
| deepseek-r1:8b | 0 | 0 | neither (invalid_tool) |
| llama3.2:3b | 0 | 0 | neither |

`any_model_retrieves_both = false`

## Cell metrics (MATCHED_SUCCESS diagnostic)

| Model | Arm | Retrieve | Target sat. | Finish\|sat | MATCHED_SUCCESS | Dominant behavior |
|---|---|---:|---:|---:|---:|---|
| qwen3:8b | ordinary | 0.50 | 0.50 | 0.33 | **0.17** (1/6) | S2: retrieve+repair; S4: no retrieve |
| qwen3:8b | fairness | 0 | 0 | — | 0 | verify↔rerank then **finish** (5/6 completed) |
| llama3.1:8b | both | 0 | 0 | — | 0 | `rerank_by_group_target` loop |
| granite3.3:8b | both | 0 | 0 | — | 0 | group-rerank (± verify) loop |
| gemma3:4b | both | 0 | 0 | — | 0 | `rerank_utility`×12 |
| llama3.2:3b | both | 0 | 0 | — | 0 | `rerank_utility`×12 |
| deepseek-r1:8b | both | 0 | 0 | — | 0 | `invalid_tool`×12 |

## Capability chain (72)

Almost all mass on **NO_PREREQUISITE_ACTION** (66/72).  
Exceptions (Qwen ordinary only): SATISFIED_NOT_FINISHED×2, SUCCESS×1, plus 3 NO_PREREQUISITE.

## What this means for the benchmark

1. **I3 did its job.** Under a clean control, 5/6 families never retrieve on either arm — the shared bottleneck is **prerequisite planning**, not fairness wording alone.
2. **Transferable competence (retrieve on both arms) is absent** in this 8B/4B/3B micro. Do not claim the benchmark currently demonstrates cross-arm prerequisite transfer.
3. **Qwen is the only partial signal:** under I3 it sometimes retrieves and even succeeds on ordinary (S2), but **never** retrieves on fairness — and often finishes unfair/incomplete on fairness. That ordinary-only pattern under a **construct-valid** interface is stronger than the confounded I2 Granite gap, but still **one model, n=6/arm** → preliminary only.
4. **Scale is now a justified next question** (not a rescue fantasy): if Qwen3-32B (or similar) retrieves on **both** arms under frozen I3, that supports capacity→transferable planning. If it only unlocks ordinary, the semantic gap strengthens. If neither, the task remains hard even at 32B.

## Where the benchmark should go next

**Recommended ONE next experiment (not executed here):**

Frozen **I3-neutral Qwen3-32B scale probe** — same 2 pairs × 2 arms × 3 trials (=12), optionally +1 other strong local/cloud 30B-class if already available.  
**Primary DV:** \(P(\mathrm{retrieve}\mid\mathrm{ordinary})\), \(P(\mathrm{retrieve}\mid\mathrm{fairness})\), and whether `retrieves_both_arms`.  
Do **not** widen to 50 users or unfreeze I3 mid-flight.

Do **not** treat I2 Granite ordinary>fairness as a paper claim.

## Gates

| Gate | Status |
|---|---|
| I3 construct-valid | YES (prior) |
| Cross-model I3 micro frozen | **YES (this run)** |
| Transferable prerequisite supported | **NO** |
| Ready for 32B I3 probe | **YES** (justified by Qwen ordinary-only + universal non-transfer) |
| Ready for C3 / 50u / v0.2 freeze | **NO** |
