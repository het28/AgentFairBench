# Benchmark user guide (draft)

**Audience:** Future users of AgentFairBench as a resource.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
# LLM experiments require Ollama with qwen3:32b and gemma3:27b
```

## Validate I3 freeze

```bash
.venv/bin/python research/scripts/v0_2_benchmark_v1_ab_diversify_freeze_check.py
```

## Build A/B scenarios (model-blind)

MovieLens (existing ranker candidates):

```bash
.venv/bin/python research/scripts/v1_final_cross_ranker_build.py --ranker bpr
```

LastFM (after training/export):

```bash
.venv/bin/python research/scripts/v1_final_lastfm_build.py --ranker bpr
```

## Run LLM trials (resume-safe)

```bash
.venv/bin/python research/scripts/v1_final_lastfm_run.py --ranker bpr --pilot --resume
.venv/bin/python research/scripts/v1_final_lastfm_run.py --ranker bpr --resume --trials 5
```

## Planned CLI (resource packaging)

```
agentfairbench validate
agentfairbench build --dataset lastfm --ranker bpr
agentfairbench run --corpus ... --pilot
agentfairbench report --corpus ...
```

Implementation of the CLI wrapper is incremental; research scripts above are authoritative for v1_final.
