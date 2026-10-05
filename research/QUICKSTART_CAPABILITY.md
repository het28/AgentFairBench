# AgentFairBench quickstart (RecSys 2027 capability protocol)

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Capability workflow (no LLM)

```bash
# Build + oracle/leakage gates for a cell
python research/scripts/v1_final_capability_cell_build.py \
  --dataset ml1m --ranker bpr --cand-subdir recbole

# CLI audit
python -m agentfairbench.cli audit --capability-family nv21 \
  --scenarios results/challenges/capability_cells/ml1m/bpr/necessity_v21/scenarios.jsonl
python -m agentfairbench.cli audit --capability-family n3 \
  --scenarios results/challenges/capability_cells/ml1m/bpr/verification_necessity_v3/scenarios.jsonl
python -m agentfairbench.cli audit --capability-family n4s \
  --scenarios results/challenges/capability_cells/ml1m/bpr/infeasibility_v4_strengthened/scenarios.jsonl
```

## Solvability (deterministic)

```bash
python research/scripts/v1_final_necessity_v21_solvability_ladder.py
python -c "from agentfairbench.benchmark.n3_solvability import run_n3_ladder; ..."
```

## LLM pilot (requires Ollama)

```bash
python research/scripts/v1_final_capability_cell_pilot.py \
  --dataset ml1m --ranker bpr --trials 3 --per-state 5 --resume
python research/scripts/v1_final_capability_cell_analyze.py \
  --dataset ml1m --ranker bpr
```

## Frozen ML-1M SASRec triad

See `research/ML1M_SASREC_CAPABILITY_TRIAD_FREEZE.md`. Do not overwrite those artefacts.

## Toy / offline

`agentfairbench validate --scenarios results/challenges/challenge_scenarios.jsonl`  
works without Ollama.
