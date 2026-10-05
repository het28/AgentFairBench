# PHASE2-LLAMA31-C2-SCIENCE-50U runbook

Expected: **200** C2 rollouts (50 users × 2 goals × 2 rollouts).
Same users as frozen Qwen C2-SCIENCE-50U. TERMFIX `system_v2`. Do **not** run C3. Do **not** overwrite Qwen results.

## Local run (current host)

```bash
cd /Users/Shared/Het/PhD/FAIR_BENCH
mkdir -p results/phase2_c2_science/logs
PYTHONPATH=src .venv/bin/python -m agentfairbench.benchmark.phase2 \
  --config configs/phase2/c2_science_ollama_local_llama31_8b_50u.yaml \
  2>&1 | tee results/phase2_c2_science/logs/llama31_c2_science_50u.log
```

## Progress

```bash
python scripts/watch_phase2_progress.py \
  --root results/phase2_c2_science/ml1m/sasrec/llama3.1:8b/50u \
  --n-users 50 --n-cells 4 --interval 30
```

## After DONE

Analyze (do not start another model until report is approved):

```bash
PYTHONPATH=src .venv/bin/python research/scripts/phase2_llama31_c2_science_analyze.py
```
