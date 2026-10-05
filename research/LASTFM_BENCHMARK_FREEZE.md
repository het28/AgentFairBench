# LastFM benchmark freeze

**Date:** 2026-08-27  
**Machine-readable:** `LASTFM_BENCHMARK_FREEZE.json`

## Frozen

- Dataset: HetRec 2011 LastFM-2k (checksums in freeze JSON)
- Fairness: artist-popularity exposure, head 20%, target 50/50, ε=0.05, K=10
- I3: identical hashes to ML-1M frozen interface
- BPR CR-R1: **PASS** (6A+6B)
- Agents: qwen3:32b, gemma3:27b
- SASRec: **not authorized**

## After freeze

No scenario replacement based on LLM performance.  
Infrastructure bugfixes only → version + rerun pilot.

## CR-R2 pre-registered criteria

1. Zero (or explainable negligible) infrastructure failures  
2. Trajectory sequences present  
3. No MATCHED_SUCCESS with unfair endpoint  
4. A/B oracle remains valid  
5. Nontrivial retrieval discrimination (not required to be perfect 0/1)

If imperfect but interpretable → preserve; may still scale.
