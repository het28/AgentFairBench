# Repository cleanup manifest

**Date:** 2026-08-27  
**Policy:** Non-destructive classification only — **no deletions performed**

---

## Classification

| Class | Examples | Action |
|---|---|---|
| **ACTIVE_FINAL_BENCHMARK** | `src/agentfairbench/benchmark/`, I3 spec, `ab_diversify.py`, diversify 240 results | Keep; index in `research/current/` |
| **HISTORICAL_EVIDENCE** | Phase 2 Qwen/Llama 50u, I2/I2.1, crossmodel micro | Keep frozen |
| **NEGATIVE_RESULT** | AFD (`fairness/risk.py`), M2/M3 docs, CRC feasibility | Keep; cite in direction freeze |
| **DEPRECATED_PROTOTYPE** | I0/I1 micro, v0.1 TERMFIX paths | Keep; label superseded |
| **TEMPORARY_SAFE_TO_ARCHIVE** | `__pycache__`, `.pytest_cache`, `asus3@172.16.23.148/` duplicate | Cache deleted; duplicate **manual review** |
| **UNKNOWN** | `third_party/tau-rec/` (gitignored) | Keep read-only reference |

---

## Do NOT move (provenance)

- `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/`  
- `results/ml1m/`, `results/perturbations/`  
- Any path referenced in `EXPERIMENT_INDEX.md` manifests  

---

## Recommended later cleanup (not executed)

1. Move `asus3@172.16.23.148/` to `research/archive/duplicate_mirror/` after hash compare  
2. Index `research/scripts/v0_1_*` as deprecated in `research/archive/README.md`  
3. Add `research/negative_results/` symlink index to AFD/M3 docs  

---

## Script proliferation note

36 scripts in `research/scripts/` — **keep all**. New paper launchers go to `v1_final_*` prefix per versioning plan.

Reusable logic target modules (no refactor of frozen scripts):

- scenario generation → `benchmark/v1_final/`  
- oracle validation → already in `ab_diversify.py`  
- integrity audit → pattern from diversify scripts  
- trajectory replay → `fairness/trajectory_replay.py` (diagnostic; not paper metric)
