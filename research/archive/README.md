# Research archive (index only)

This directory is reserved for **explicitly superseded** scripts and reports moved out of active paths.

**Current policy (2026-08-26):** No files were moved during initial consolidation. Historical artefacts remain at their original paths to preserve reproduction commands, manifests, and provenance.

## When to archive

Move here only if ALL hold:

1. Not referenced by an active manifest or experiment index entry marked FROZEN/ACTIVE
2. Not required by a documented reproduction command
3. No current script imports or hardcodes the path
4. Moving does not invalidate a frozen experiment hash or count
5. Provenance note added to `research/EXPERIMENT_INDEX.md`

## Likely future archive candidates (NOT moved yet)

| Path | Reason | Blocker |
|---|---|---|
| `research/scripts/v0_1_*.py` | Superseded by v0.2 / I3 | Still cited in v0.1 validation reports |
| `results/challenges/v0_1_crossmodel_validation/` | Pre-I3 diagnostic | Referenced in PHASE2_V01 report |
| `asus3@172.16.23.148/` | Accidental partial remote copy (~480K) | Manual review before delete |

Do not archive anything under `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/`.
