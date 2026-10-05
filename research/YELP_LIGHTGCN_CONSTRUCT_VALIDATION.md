# Yelp LightGCN Construct Validation

**Date:** 2026-09-03  
**Ranker:** LightGCN (interrupted training, epoch-168 checkpoint, QUALITY_PASS)

---

## Gate results

| Capability | Status | Details |
|---|---|---|
| **N2 / NV21** | **CONSTRUCT_VALID** | 30 pairs; A0–A3 PASS; leakage RF=0.50 PASS |
| **N3** | **CONSTRUCT_VALID** | V1–V4 = 25 each; A0–A3 PASS |
| **N4s** | **CONSTRUCT_VALID** | I1=I2=I3=15; always_report_rate=0.33; construct_ok |

```
all_construct_ok = true
```

Contrast with **Yelp BPR** (same protocol, M=100): N2/N4 **CONSTRUCT_REJECTED** (pool unreachable for C-FAIR); N3 limited only.

**Scientific note:** LightGCN candidate pools on Yelp admit fairness-reachable matched pairs under the frozen NV2.1 protocol; BPR pools did not. This is a **ranker×domain construct feasibility** finding, not a protocol change.

---

## Artifacts

- `results/challenges/capability_cells/yelp2018/lightgcn/cell_gate.json`
- `research/tables/capability_cells/yelp2018_lightgcn_gate.json`
