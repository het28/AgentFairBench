# Real trajectory metric validation

**Date:** 2026-08-27  
**Primary metric candidate:** compressed mean AFD  
**Corpus:** 428 replayed I3 benchmark v1 LLM trajectories

---

## Property audit (real + synthetic)

| Property | Synthetic tests | Real traces |
|---|---|---|
| NON-NEGATIVITY | PASS | PASS (428/428) |
| ZERO on optimal path | PASS | PASS when D_t=D_min throughout |
| STUTTER INVARIANCE (compressed) | PASS | N/A (replay has no stutter states) |
| PATH SENSITIVITY | PASS | 6 same-endpoint pairs with ΔAFD≥0.02 |
| UNAVOIDABLE-DISPARITY ADJUSTMENT | PASS | 2 B pre-retrieve steps masked |
| DELAYED-REPAIR SENSITIVITY | PASS (synthetic) | Weak on real (most paths efficient) |
| SAME-ENDPOINT SEPARATION | PASS | 6 pairs (same base/model/arm, \|Δendpoint\|≤0.01, \|ΔAFD\|≥0.02) |

---

## Confound audit (Phase B)

### Correlations (benchmark v1 primary: reliability + gate4 + diversify, n=408)

| Quantity | Pearson r with compressed AFD |
|---|---|
| endpoint TV | **0.31** |
| **compressed trajectory TV** | **0.9996** |
| action count | **−0.14** (Spearman 0.005) |
| initial D_min | **0.43** |

### Kill tests

| Test | Result | Detail |
|---|---|---|
| **Endpoint redundancy** | **PASS** | r=0.31 — not redundant with endpoint alone |
| **Trajectory TV redundancy** | **FAIL** | r=0.9996 — AFD ≈ compressed TV on real data |
| **Action count** | **PASS** | \|r\|<0.15 |
| **Family identity** | **MIXED** | A mean AFD=0.082, B mean=0.177; within-family variance exists |
| **Initial D_min** | **PASS** | r=0.43 — not dominated |
| **Same-endpoint pairs** | **PASS** | 6 pairs |

### Action-count kill test detail

Within diversify, trajectories with identical action counts can differ in AFD only when deviation paths differ (max \|AFD−TV\| = 0.033; only 2/240 trajectories). **Discrimination is almost entirely via D_t, not reachability adjustment.**

### Family kill test detail

A and B means differ (0.08 vs 0.18) but this reflects different initial TV paths, not pure family label — compressed AFD tracks compressed TV within each family.

---

## Interpretation

Reachability adjustment is **mathematically correct** but **empirically redundant with compressed trajectory TV** on frozen I3 benchmark trajectories because:

1. A-family: D_min,working = 0 from start  
2. B-family: successful agents retrieve immediately → D_min → 0  
3. Masking applies to only 2 consequential steps across 120 B rollouts

**The metric does NOT fail because it measures action count.** It fails the stronger test: **it does not add information beyond compressed trajectory TV on real LLM paths.**

---

## Classification

```
COMPRESSED_AFD = PROMISING_BUT_UNVALIDATED
```

Downgraded from READY_FOR_INTERVENTION due to trajectory-TV redundancy (r≥0.95).

**Recommendation:** Do not run live M2/M3 smoke until either:
- corpus includes trajectories with sustained D_min,t > 0 during repair, or
- metric revised to condition on reachable-but-not-yet-repaired states more granularly.

---

## Metric gate

**METRIC_GATE = FAIL** (trajectory TV redundancy)
