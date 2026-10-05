# Trajectory method decision gate

**Date:** 2026-08-27  
**Phase:** Real-trajectory validation + M2/M3 falsification

---

## Gate A — Metric

| Criterion | Result |
|---|---|
| Not endpoint-TV redundant | **PASS** (r=0.31) |
| Not compressed-TV redundant | **FAIL** (r=0.9996) |
| Not action-count confounded | **PASS** (r=−0.14) |
| Not pure family identity | **MIXED** (A/B means differ but tracks TV) |
| D_min reconstruction valid | **PASS** (100% replay match) |
| Same-endpoint separation | **PASS** (6 pairs) |
| B pre-retrieve not penalized | **PASS** (2 masked steps; valid but rare) |

**METRIC_GATE = FAIL**

**COMPRESSED_AFD = PROMISING_BUT_UNVALIDATED**

---

## Gate B — Controller

| Criterion | Result |
|---|---|
| Scripted P0/P1 no over-intervention | **PASS** |
| Scripted P2/P3 detection | **PASS** |
| M3 vs M2 on P3 | **PASS** (M3 reconsideration, M2 allow) |
| Live smoke | **NOT RUN** |

**CONTROLLER_GATE = PASS (simulation only) / NOT VALIDATED LIVE**

---

## Gate C — Utility

**NOT APPLICABLE** (no live run)

---

## Gate D — Autonomy

**PASS** — controller never prescribes repair tools

---

## Gate E — CRC

**CRC_REJECTED_FOR_CURRENT_CONTROLLER** (monotonicity fail on λ sweep)

**CRC_GATE = REJECTED** (independent of metric gate)

---

## Overall decision

| Outcome | Classification |
|---|---|
| Metric + controller for method paper | **NO** |
| Metric alone for method paper | **NO** (redundant with compressed TV on real data) |
| Benchmark + evaluation paper | **YES** (existing A/B evidence preserved) |
| Controller without metric revision | **KEEP_METRIC_DROP_CONTROLLER** (simulation only) |

```
STRONGER_METHOD_PAPER = NO
READY_FOR_THREE_DATASET_SCALE = NO
READY_FOR_THREE_DATASET_METRIC_VALIDATION = NO
```

---

## Valid conclusion (Outcome D variant)

**METRIC weakens on real trajectories; controller unvalidated live; benchmark survives.**

Reachability adjustment is correct but **inactive** when agents quickly reach D_min=0 states. The interesting scientific finding is **negative**: endpoint-equivalent and trajectory-level signals collapse because repair is reachable early.

---

## Biggest remaining rejection risk

Publishing AFD as novel when it equals compressed trajectory TV on all practical I3 rollouts.

---

## Exact next experiment

1. **Do not** scale to three datasets  
2. **Do not** run M2/M3 live smoke without metric revision  
3. **Optional:** construct synthetic/stress corpus where D_min,t > 0 persists across multiple steps; re-audit  
4. **Optional:** scoped Gemma u1702 termination probe (process failure, not AFD controller)

---

## Paper falsification answers

| Q | Answer |
|---|---|
| Q1 AFD vs longer trajectories? | **NO** — r(actions)=−0.14; but AFD ≈ compressed TV |
| Q2 B-family penalty removed? | **YES but rarely needed** (2/120 B steps masked) |
| Q3 Same-endpoint LLM separation? | **WEAK** — 6 pairs; separation via TV path mostly |
| Q4 M3 beyond M2 live? | **NOT TESTED** |
| Q5 Autonomy preserved? | **YES** (design) |
| Q6 Selective intervention live? | **NOT TESTED** |
| Q7 Protocol success live? | **NOT TESTED** |
| Q8 Utility live? | **NOT TESTED** |
| Q9 Interesting if CRC fails? | **YES** — benchmark paper remains |
| Q10 Justify three datasets? | **NO** |
