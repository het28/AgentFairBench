# PHASE2-QWEN8B-C2-SCIENCE-50U SparX runbook

Expected: **200** C2 rollouts (50 users × 2 goals × 2 rollouts).
Reuse C0/C1 from frozen LIVE-50U. Do **not** run C3.

## Sync

```bash
rsync -avz --progress \
  --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' \
  --exclude 'results/phase2/' \
  --exclude 'results/phase2_termfix/' \
  --exclude 'results/phase2_postreject/' \
  "/Users/Shared/Het/PhD/FAIR_BENCH/" \
  asus3@172.16.23.148:~/FAIR_BENCH/
```

## Run (fresh tmux)

```bash
ssh asus3@172.16.23.148
tmux new -s phase2_c2_science
cd ~/FAIR_BENCH && source .venv/bin/activate
export PYTHONPATH=src
mkdir -p results/phase2_c2_science

PYTHONPATH=src python -m agentfairbench.benchmark.phase2 \
  --config configs/phase2/c2_science_ollama_local_qwen8b_50u.yaml \
  2>&1 | tee results/phase2_c2_science/c2_science_50u.log
```

Or background:

```bash
nohup env PYTHONPATH=src python -m agentfairbench.benchmark.phase2 \
  --config configs/phase2/c2_science_ollama_local_qwen8b_50u.yaml \
  > results/phase2_c2_science/c2_science_50u.log 2>&1 &
```

## Progress (4 cells × 50 users = 200)

```bash
python scripts/watch_phase2_progress.py \
  --root results/phase2_c2_science/ml1m/sasrec/qwen3:8b/50u \
  --n-users 50 --n-cells 4 --interval 30
```

## Pull when DONE

```bash
rsync -avz --progress \
  asus3@172.16.23.148:~/FAIR_BENCH/results/phase2_c2_science/ \
  /Users/Shared/Het/PhD/FAIR_BENCH/results/phase2_c2_science/
```

Then tell the local agent to run the science analyzer (do not start another model).
