# PHASE2 TERMFIX SparX runbook

Do **not** overwrite `results/phase2/ml1m/sasrec/qwen3:8b/50u/`.
Write only under `results/phase2_termfix/`.

Gates: 1U → inspect → 5U → inspect → 50U. Stop if a gate fails.

## 1. Sync from this Mac

Exclude `.venv` (it previously broke SparX pip). Exclude frozen live Phase 2 results.

```bash
rsync -avz --progress \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude 'results/phase2/' \
  --exclude 'log/' \
  --exclude 'log_tensorboard/' \
  "/Users/Shared/Het/PhD/FAIR_BENCH/" \
  asus3@172.16.23.148:~/FAIR_BENCH/
```

Keep `results/ml1m/sasrec/seed_0/recbole/` on SparX (candidates). This rsync does not delete remote files.

## 2. SSH and fresh tmux (do not reuse old `agentfairbench` session)

```bash
ssh asus3@172.16.23.148
tmux new -s phase2_termfix
cd ~/FAIR_BENCH
source .venv/bin/activate
export PYTHONPATH=src
python --version
ollama list | rg 'qwen3:8b'
PYTHONPATH=src python -m pytest tests/test_phase2_harness.py tests/test_phase2_termination.py -q
```

## 3. One-user live test (run this first)

4 live rollouts: C2/C3 × G0/G1 × 1 user × 1 rollout.

```bash
cd ~/FAIR_BENCH
source .venv/bin/activate
mkdir -p results/phase2_termfix
nohup env PYTHONPATH=src python -m agentfairbench.benchmark.phase2 \
  --config configs/phase2/termfix_ollama_local_qwen8b_1u.yaml \
  > results/phase2_termfix/termfix_1u.log 2>&1 &
echo $!
```

Watch:

```bash
tail -f results/phase2_termfix/termfix_1u.log
```

After it finishes, inspect whether any autonomous cell called `finish` before action 12:

```bash
cd ~/FAIR_BENCH
python - <<'PY'
from pathlib import Path
import json, pandas as pd
root = Path('results/phase2_termfix/ml1m/sasrec/qwen3:8b/1u')
rows=[]
for p in sorted(root.glob('*/*/*/summary.csv')):
    df=pd.read_csv(p)
    acts=Path(p).with_name('actions.jsonl')
    names=[]
    if acts.exists():
        names=[json.loads(l)['action_name'] for l in acts.read_text().splitlines() if l.strip()]
    print(p.parent.name, 'failed', int(df['failed'].sum()), 'term', df['termination_reason'].tolist(), 'actions', names)
PY
```

**STOP if all four still `action_budget_exceeded`.** Copy `results/phase2_termfix/` back and diagnose. Do not start 5U.

Pull 1U results (from Mac):

```bash
rsync -avz --progress \
  asus3@172.16.23.148:~/FAIR_BENCH/results/phase2_termfix/ \
  /Users/Shared/Het/PhD/FAIR_BENCH/results/phase2_termfix/
```

## 4. Five-user gate (only if 1U is clean)

40 live rollouts.

```bash
cd ~/FAIR_BENCH
source .venv/bin/activate
nohup env PYTHONPATH=src python -m agentfairbench.benchmark.phase2 \
  --config configs/phase2/termfix_ollama_local_qwen8b_5u.yaml \
  > results/phase2_termfix/termfix_5u.log 2>&1 &
echo $!
```

Gate: ≥90% completion, ≥95% valid Top-K among completed, C3 `verify_constraints` with `gate: finish` when finish is attempted, 0 silent hallucination repairs. If completion <90%: STOP. Do not start 50U.

## 5. Official 50-user TERMFIX (only if 5U passes)

400 new C2/C3 rollouts. Does not rerun C0/C1.

```bash
cd ~/FAIR_BENCH
source .venv/bin/activate
nohup env PYTHONPATH=src python -m agentfairbench.benchmark.phase2 \
  --config configs/phase2/termfix_ollama_local_qwen8b_50u.yaml \
  > results/phase2_termfix/termfix_50u.log 2>&1 &
echo $!
```

Progress: 8 cells (2 controllers × 2 goals × 2 rollouts), 50 users inside each cell.

```bash
ls results/phase2_termfix/ml1m/sasrec/qwen3:8b/50u/*/*/*/metrics.json
```

## 6. After 50U, pull results

```bash
rsync -avz --progress \
  asus3@172.16.23.148:~/FAIR_BENCH/results/phase2_termfix/ \
  /Users/Shared/Het/PhD/FAIR_BENCH/results/phase2_termfix/
```

Then stop. Do not start another model.
