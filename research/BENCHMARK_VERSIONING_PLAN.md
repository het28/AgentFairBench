# Benchmark versioning plan

**Date:** 2026-08-27

---

## Principle

**Never overwrite frozen historical experiments.** Version namespaces explicitly.

---

## Existing frozen lines (preserve)

| Version | Contents | Mutability |
|---|---|---|
| **AgentFairBench-v0.1** | S(τ), pass^k, challenge S1–S4 | FROZEN |
| **v0.2-dev / I3-neutral** | Interface spec, tool hash, prompts | FROZEN |
| **benchmark_v1 (I3)** | A–E prototype, reliability 120, **diversify 240** | FROZEN results |
| **Phase 1 BASE-v1** | ML-1M deterministic pipelines | FROZEN |
| **Trajectory risk (negative)** | AFD, M2/M3 cancelled | FROZEN diagnostic |

---

## Paper candidate release line

| Namespace | Purpose |
|---|---|
| `benchmark_v1_final/` | Multi-dataset, cross-ranker paper benchmark |
| `configs/benchmark_v1_final/` | Dataset-specific scenario configs |
| `src/agentfairbench/benchmark/v1_final/` | New generators (copy/adapt from `ab_diversify.py`, do not mutate frozen) |

**Interface:** I3-neutral tools/verifier until explicitly versioned as I3.1 with new hash + manifest.

---

## Code organization

```
src/agentfairbench/benchmark/
  ab_diversify.py          # frozen diversify logic (reference)
  challenges/              # historical S1–S4
  v1_final/                # NEW — paper benchmark (to implement)

results/challenges/
  v0_2_dev/i3_neutral/benchmark_v1/   # FROZEN
  benchmark_v1_final/                 # NEW active results root
```

---

## Migration rules

1. New scenario IDs must include dataset + ranker + version tag  
2. Repro commands document exact git commit + manifest hash  
3. Historical scripts in `research/scripts/v0_2_*` — **do not refactor** for aesthetics  
4. New launchers: `research/scripts/v1_final_*`

---

## Status

Implementation of `v1_final/` code: **NOT STARTED** (planning complete).
