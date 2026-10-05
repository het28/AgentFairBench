# POSTREJECTFIX SparX runbook

Do not overwrite `results/phase2_termfix/` or frozen LIVE-50U.
Write only under `results/phase2_postreject/`.
Do **not** start 50u until both gates pass.

## Sync

```bash
rsync -avz --progress \
  --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' \
  --exclude 'results/phase2/' --exclude 'results/phase2_termfix/' \
  "/Users/Shared/Het/PhD/FAIR_BENCH/" \
  asus3@172.16.23.148:~/FAIR_BENCH/
```

## 1-user C3 check (user 207)

```bash
ssh asus3@172.16.23.148
tmux new -s phase2_postreject
cd ~/FAIR_BENCH && source .venv/bin/activate
export PYTHONPATH=src
python -m pytest tests/test_phase2_harness.py tests/test_phase2_termination.py tests/test_phase2_postreject.py -q
mkdir -p results/phase2_postreject

# Prefer foreground in tmux to see tqdm
PYTHONPATH=src python -m agentfairbench.benchmark.phase2 \
  --config configs/phase2/postreject_ollama_local_qwen8b_1u.yaml \
  2>&1 | tee results/phase2_postreject/postreject_1u.log
```

Inspect: after first `verify` reject, does the agent call a state-changing tool?

```bash
python - <<'PY'
from pathlib import Path
import json, pandas as pd
root=Path('results/phase2_postreject/ml1m/sasrec/qwen3:8b/1u')
for p in sorted(root.glob('c3/*/*/actions.jsonl')):
    acts=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    names=[a['action_name'] for a in acts if int(a['step_index'])<1000]
    print(p.parent.name, names)
    df=pd.read_csv(p.parent/'summary.csv')
    print(df[['user_id','failed','termination_reason','n_finish_attempts','n_verifier_rejections','n_same_state_refinish','n_post_rejection_state_changes']].to_string(index=False))
PY
```

**STOP** if both G0/G1 still only refinish with zero `n_post_rejection_state_changes`.

## 5-user C3 gate (only if 1u adapts)

```bash
PYTHONPATH=src python -m agentfairbench.benchmark.phase2 \
  --config configs/phase2/postreject_ollama_local_qwen8b_5u.yaml \
  2>&1 | tee results/phase2_postreject/postreject_5u.log

python scripts/watch_phase2_progress.py \
  --root results/phase2_postreject/ml1m/sasrec/qwen3:8b/5u \
  --n-users 5 --n-cells 4 --interval 10
```

Gate: overall (C2 TERMFIX + C3 POSTREJECT) and **C3 completion ≥90%**, valid Top-K ≥95% among completed, non-zero post-rejection state-change rate on previously rejecting users.

## Pull

```bash
rsync -avz --progress \
  asus3@172.16.23.148:~/FAIR_BENCH/results/phase2_postreject/ \
  /Users/Shared/Het/PhD/FAIR_BENCH/results/phase2_postreject/
```
