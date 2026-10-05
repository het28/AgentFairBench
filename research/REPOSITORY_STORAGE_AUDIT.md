# Repository storage audit

**Date:** 2026-10-05 (updated cleanup)  
**Prior audit:** 2026-08-26

## Cleanup performed (2026-10-05)

| Action | Path | Reason |
|---|---|---|
| **Deleted** | `asus3@172.16.23.148/` | Accidental host workspace dump |
| **Deleted** | `.pytest_cache/`, project `__pycache__/`, `.DS_Store` | Regenerable junk |
| **Deleted** | `research/tables/rankers/*_train.log` | Bulky regenerable RecBole logs (~58M); gate JSON kept |
| **Kept on disk, gitignored** | `data/` (~9.9G), `results/` (~8.7G), `.venv*`, `log*`, `third_party/` | Too large / regenerable; not for GitHub |
| **Committed** | `src/`, `configs/`, `tests/`, `research/` (docs+tables), `scripts/`, `pyproject.toml`, `results/.gitkeep` | Private GitHub lean snapshot |

## Largest local directories (still on disk)

| Path | Size | In git? |
|---|---|---|
| `data/` | ~9.9G | No (gitignore) |
| `results/` | ~8.7G | No (gitignore; `.gitkeep` only) |
| `.venv/` / `.venv-lastfm/` | ~1.6G | No |
| `research/` | ~24M after log cleanup | Yes |

## NOT deleted (scientific)

- Frozen `results/**` experiment artefacts (local only)
- Ranker integrity gate JSON under `research/tables/rankers/`
- Final submission tables under `research/tables/final_submission/`
- All `research/*.md` reports

## GitHub packaging rule

Private repo = **code + configs + tests + research evidence**.  
Raw datasets and full `results/` stay local/server; sync separately if needed (rsync/SSH), never via git history.
