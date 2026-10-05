# Final Resource Reproducibility Audit

**Date:** 2026-09-01

---

## Smoke test (no 32B model)

| Test | Command | Result |
|---|---|---|
| E2E validate smoke | `pytest tests/test_e2e_smoke.py` | **PASS** |
| CLI smoke | `pytest tests/test_cli.py` | **PASS** |
| Full unit suite | `pytest tests/ -q` | **197 pass**, 1 skip |

---

## Minimal workflow (documented)

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Prepare dataset (example: ml-1m)
agentfairbench prepare --dataset ml-1m --dataset-config configs/datasets/ml-1m.yaml

# 3. Validate scenarios (no LLM)
agentfairbench validate --scenarios results/challenges/challenge_scenarios.jsonl

# 4. Run with mock/deterministic agent (see tests/test_e2e_smoke.py)

# 5. Construct gates (no LLM)
PYTHONPATH=src python3 research/scripts/final_n2_constraint_family_gates.py \
  --corpus research/necessity_v21_ml1m_diversity/scenarios.jsonl --family C-DIVERSITY
```

---

## CLI coverage

| Command | Status |
|---|---|
| `prepare` | **SUPPORTED** |
| `train` | **SUPPORTED** (RecBole) |
| `validate` | **SUPPORTED** |
| `run` | **SUPPORTED** (requires Ollama for LLM) |
| `report` | **PARTIAL** (consolidation scripts in research/) |
| `build` | **PARTIAL** (pointer to scripts) |
| `audit` | **PARTIAL** (gate scripts) |

---

## Artifacts produced by consolidation

- `research/tables/final_master_rollouts.csv`
- `research/tables/endpoint_blindness/endpoint_blindness_heatmap.csv`
- `research/tables/agent_capability_fingerprint.csv`
- `research/figures/fig3_endpoint_blindness_heatmap.png`

---

## Verdict

```
REPRODUCIBILITY_STATUS = PARTIAL_PASS
```

Core library tests and validate path are reproducible without GPU or 32B models. Full paper numbers require frozen result JSON under `results/challenges/` and local Ollama.

---

## Gaps

- No docker image
- `build`/`audit` not fully integrated into CLI
- Goodreads blocked on manual data
