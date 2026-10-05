# Real trajectory D_min reconstruction audit

**Date:** 2026-08-27  
**Method:** Replay `action_sequence` through frozen I3 tools on stored `ChallengeScenario`; compute D_t via `ranking_tv` and D_min,t via `d_min_from_working_set` at each consequential step.

---

## Corpus coverage

| Experiment | Total | Replayed OK | Excluded | Failed |
|---|---|---|---|---|
| I3 cross-model micro | 72 | 0 | 0 | 72 (scenario files not co-located) |
| Qwen32 scale probe | 12 | 0 | 0 | 12 (scenario files not co-located) |
| Large crossmodel probe | 36 | 0 | 0 | 36 (scenario files not co-located) |
| Benchmark v1 Gate3 | 20 | 20 | 0 | 0 |
| Benchmark v1 Gate4 | 48 | 48 | 0 | 0 |
| Benchmark v1 reliability | 120 | 120 | 0 | 0 |
| **AB diversify 240** | **240** | **240** | **0** | **0** |

**Primary AFD validation corpus:** 428 I3 benchmark v1 trajectories (Gate3+4+reliability+diversify).

Early I3 micro/scale/large probes **excluded from primary analysis** — scenario JSONL paths not available at experiment directories; replay requires scenario objects.

Phase 2 `trajectory.jsonl` (Qwen8/Llama8/Granite8, TERMFIX interface) **excluded** — incompatible interface (C2/TERMFIX, not I3-neutral); stratification required for any future audit.

---

## Reconstruction validity

| Check | Result |
|---|---|
| Replayed D_t vs logged `fairness_deviation_sequence` | **100% match** (428/428) |
| D_min from working bag only (no future leakage) | **YES** — computed from `current_item_ids` after each action |
| B-family pre-retrieve masking | **2 steps masked** across 120 B diversify trajectories (retrieve immediate) |
| Oracle pool D_min | Fixed from initial scenario `recoverability_snapshot` |

---

## Critical finding

On real I3 benchmark trajectories, **D_min,t ≈ 0** after the first repair/retrieve step for nearly all successful rollouts. Therefore:

\[
R_t = \max(0, D_t - D_{\min,t}) \approx D_t
\]

and **compressed AFD ≈ compressed trajectory TV** (Pearson r = **0.9996** on primary corpus).

Reachability adjustment is **operationally valid** but **empirically inactive** on this corpus because agents quickly reach states where full rerank repair is reachable.

---

## Exclusion policy

- **Invalid-tool-only trajectories:** excluded from replay when 12/12 invalid_tool and zero retrieve
- **Crossmodel micro / scale / large probe:** excluded until scenario paths restored
- **Phase 2:** separate interface stratum; not mixed with I3

---

## Verdict

**D_min reconstruction: VALID** for benchmark v1 corpus.  
**Reachability adjustment: VALID but MOSTLY INACTIVE** on observed LLM behavior.
