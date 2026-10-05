# LastFM A/B construct audit

**Date:** 2026-08-27  
**Ranker:** BPR (numpy_bpr_v1)

## Population

| Metric | Value |
|---|---|
| Exported users | 1892 |
| A cheap gate | 94 |
| B pool gate | 99 |
| Note | Far scarcer A/B mass than ML-1M — expected for denser head share (~80% interactions in head) |

## Oracle

| Step | Result |
|---|---|
| Candidate generation | 48 A + 80 B |
| Oracle pass | 128/128 |
| Selected | **6A + 6B** |
| Arm match | PASS |
| Scripted baselines | PASS |
| I3 freeze | PASS |

## Gate

`LASTFM_CR_R1 = PASS` (BPR)

Corpus: `results/challenges/benchmark_v1_final/lastfm/bpr/ab_diversified/`
