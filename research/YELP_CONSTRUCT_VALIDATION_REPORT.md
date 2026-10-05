# Yelp Construct Validation Report

**Date:** 2026-09-01  
**Dataset:** Yelp2018  
**Ranker:** BPR (seed 0, M=100)

---

## N2 / NV2.1 — CONSTRUCT_REJECTED

**Root cause:** `pool_min_reachable > ε` for **100%** of scanned users (8,000–15,000).

With M=100 BPR candidates and 20% head popularity groups, no user pool can achieve the C-FAIR exposure target (TV ≤ 0.05). This is a **domain/ranker feasibility** issue, not an implementation bug.

**Implication:** N2 LLM pilots **not authorized** on Yelp BPR under current C-FAIR protocol.

**Possible future work:** Larger M, relaxed target, or domain-specific constraint — not pursued overnight (would change protocol).

---

## N3 — CONSTRUCT_VALID (LIMITED)

| Gate | Result |
|---|---|
| A0–A3 | PASS |
| Scenarios | V2=2, V3=2 (subsampled 10k users) |

Compact N3 pilot authorized with `--per-state 2`.

---

## N4s — CONSTRUCT_REJECTED

I2/I3 require NV21 F1/F2 pairs; **0 pairs** available.

I1 only: 4 scenarios; `construct_ok=false` (insufficient I2/I3, always_report_rate=1.0).

N4 LLM pilots **not authorized**.

---

## Artifacts

- `results/challenges/capability_cells/yelp2018/bpr/cell_gate.json`
- `research/tables/capability_cells/yelp2018_bpr_gate.json`
