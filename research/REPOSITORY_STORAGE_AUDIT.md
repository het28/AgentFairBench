# Repository storage audit

**Date:** 2026-08-26

## Largest directories

| Path | Size | Class | Regenerable? |
|---|---|---|---|
| `results/ml1m/` | ~4.0 GB | FROZEN Phase 1 + checkpoints | partial (retrain) |
| `results/perturbations/` | ~2.8 GB | FROZEN perturbation runs | no |
| `research/` | ~17 MB | docs + tables | n/a |
| `results/challenges/` | ~14 MB | frozen + active challenge results | no |
| `results/phase2_c2_science/` | ~6.4 MB | FROZEN Llama/Qwen science | no |
| `src/` | ~548 KB | code | yes from git |
| `log/`, `log_tensorboard/` | variable | RecBole training logs | yes |
| `.venv/` | large | Python env | yes |

## Largest individual files

Top files are **Phase 1 trajectory JSONL** (~69 MB each) under `results/ml1m/*/seed_*/p2|p3/trajectories.jsonl`. These are frozen scientific artefacts.

## Duplicate / suspicious items

| Item | Size | Assessment |
|---|---|---|
| `asus3@172.16.23.148/` | ~480 KB | Accidental partial copy; not referenced by manifests |
| RecBole checkpoints × models × seeds | ~GB | Intentional matrix; needed for candidate regen |
| `third_party/tau-rec/` | gitignored | Reference clone |

## Ollama-related artefacts

Model weights live outside repo (Ollama blob store). In-repo: rollout traces only (`llm_run/traces/*.json`).

## SAFE_DELETION_CANDIDATES (listed only — NOT deleted)

| Path | Reason | Risk if deleted |
|---|---|---|
| `__pycache__/` (any) | Python cache | none — **deleted 2026-08-26** |
| `.pytest_cache/` | test cache | none — **deleted 2026-08-26** |
| `.DS_Store` | OS junk | none — **deleted 2026-08-26** |
| `log_tensorboard/model-Aug-17-*` | old training TB | low if checkpoints kept |
| `asus3@172.16.23.148/` | accidental duplicate | low — **manual review required** |

## NOT safe to delete

- Any `results/**/*.jsonl` with experiment data
- `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/llm_run/`
- `research/tables/benchmark_v1_ab_*.csv`
- `research/*.md` reports
- RecBole `candidates.jsonl` / checkpoints under `results/ml1m/sasrec/seed_0/`

## Disk before/after cache cleanup

Before/after total: **7.8G → 7.8G** (cache negligible vs scientific artefacts).
