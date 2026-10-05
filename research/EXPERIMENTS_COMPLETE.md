# Experiments complete — RecSys 2027 capability benchmark

**Date:** 2026-08-31  
**Status:** `EXPERIMENTS_COMPLETE`

## Stop criteria (A–H)

| Criterion | Status |
|---|---|
| A N2/N3/N4 ML-1M SASRec finalized | ✓ FROZEN |
| B ≥2 rankers cross-ranker replication | ✓ SASRec + BPR + LightGCN |
| C ≥2 domains | ✓ ML-1M + LastFM |
| D Both agents | ✓ qwen3:32b + gemma3:27b |
| E Leakage/shallow gates | ✓ all cells CONSTRUCT_VALID |
| F Scenario-level stats | ✓ `RECSYS2027_FINAL_STATISTICAL_ANALYSIS.md` |
| G Endpoint vs procedural ablation | ✓ `FINAL_ABLATION_REPORT.md` |
| H Resource pipeline | ✓ `QUICKSTART_CAPABILITY.md` + CLI audit |

**No further large LLM experiments authorized.**

## Total capability rollouts (final matrix)

| Experiment | Rollouts |
|---|---:|
| NV21 SASRec pilot (frozen) | 880 |
| N3 SASRec pilot (frozen) | 740 |
| N4s SASRec pilot (frozen) | 216 |
| Cell pilots ×4 (BPR/LGCN × ML/LF) | 840 |
| **Capability total** | **2,676** |

## Generalization verdict

**CROSS_RANKER = SUPPORTED** (3 paradigms, same N2 failure + N3/N4 model split)  
**CROSS_DATASET = SUPPORTED** (LastFM BPR + LightGCN replicate ML-1M pilots)

## Paper readiness

`READY_FOR_PAPER_WRITING = YES`  
`READY_FOR_RECSYS2027_SUBMISSION = PROMISING` (figures/tables draft; prose pending)
