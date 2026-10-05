# Repository storage audit

**Date:** 2026-10-05

## GitHub package (private)

https://github.com/het28/AgentFairBench

Tracks: `src/`, `configs/`, `tests/`, lean `research/` (canonical docs + final tables/scripts), `pyproject.toml`, `README.md`, `results/.gitkeep`.

## Not in git (local/server)

| Path | Size | Why |
|---|---|---|
| `data/` | ~9.9G | datasets |
| `results/` | ~8.7G | frozen run artefacts / checkpoints |
| `.venv*` | ~1.6G | environments |

## Research cleanup

- **Before:** ~237 markdown reports  
- **After:** ~64 canonical docs (paper + final evidence + specs)  
- Removed: PHASE2 process dumps, overnight logs, interim/duplicate claim docs, AFD process CSVs, obsolete v0 analysis scripts  
- Kept: `final_*`, `v1_final_*`, `paper_*` scripts; `tables/final_submission/`; construct/leakage evidence tables
