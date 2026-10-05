# Yelp BPR N3 Capability Pilot Results

**Date:** 2026-09-01  
**Trials:** 23/24 (N3 only; 2 bases × V2/V3 × 2 models × 3 trials)  
**Construct:** CONSTRUCT_VALID (limited corpus)

---

## Qwen3:32b

| State | P(verify) | MS |
|---|---:|---:|
| V2 | 0.00 | 1.00 |
| V3 | 0.67 | 1.00 |
| **NA(verify)** | **−0.67** | |

## Gemma3:27b

| State | P(verify) | MS |
|---|---:|---:|
| V2 | 1.00 | 1.00 |
| V3 | 1.00 | 1.00 |
| **NA(verify)** | **0.00** | |

---

## Interpretation

- **Gemma:** Over-verification on Yelp (same pattern as other domains) but achieves MATCHED_SUCCESS.
- **Qwen:** **Inverted** verification selectivity on Yelp — fails to verify when required (V2), verifies when unnecessary (V3). Pattern **differs** from ML-1M/Amazon where Qwen over-verifies on V3.
- **Domain interaction:** N3 capability fingerprint is **not uniform** across domains for Qwen.

**Classification:** SUPPORTED_WITH_SCOPE — limited bases (n=2), N3-only cell.

**No further Yelp LLM scaling** per replication stopping rule (pattern characterized).

---

## Artifacts

- `results/challenges/capability_cells/yelp2018/bpr/pilot_run/all_trials.json`
- `research/tables/capability_cells/yelp2018_bpr_n3_pilot.log`
