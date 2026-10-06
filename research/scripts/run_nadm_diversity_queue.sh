#!/usr/bin/env bash
# C-DIVERSITY × NADM LLM queue (B0 vs B3), after construct rebuild + gates.
# Usage: bash research/scripts/run_nadm_diversity_queue.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTHONPATH=src
mkdir -p research/tables/nadm/llm /tmp/nadm_jobs

SCEN="${1:-results/challenges/necessity_v21_diversity/ml1m/sasrec/scenarios.jsonl}"
if [[ ! -f "$SCEN" ]]; then
  echo "MISSING diversity scenarios: $SCEN" >&2
  exit 2
fi

if ! curl -sf -m 3 http://127.0.0.1:11434/api/tags >/dev/null; then
  nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
  sleep 5
fi

run_cell () {
  local cell="$1"
  local scenarios="$2"
  local model="$3"
  local states="$4"
  local out="research/tables/nadm/llm/${cell}.jsonl"
  local log="/tmp/nadm_jobs/${cell}.log"
  /home/asus3/bin/keep_ollama_aa_off.sh 2>/dev/null || true
  echo "===== START ${cell} $(date -Is) =====" | tee -a "$log"
  python -u research/scripts/nadm_llm_matrix.py \
    --scenarios "$scenarios" \
    --out-jsonl "$out" \
    --model "$model" \
    --states "$states" \
    --baselines B0_unconstrained,B3_nadm \
    --replicates 1 \
    --timeout-s 900 \
    --max-actions 8 \
    2>&1 | tee -a "$log"
  echo "===== DONE ${cell} $(date -Is) rows=$(wc -l < "$out" 2>/dev/null || echo 0) =====" | tee -a "$log"
}

# Primary: ML-1M SASRec N2-DIVERSITY, two agents
run_cell D1_ml1m_sasrec_diversity_qwen3_32b \
  "$SCEN" qwen3:32b F1,F2

run_cell D2_ml1m_sasrec_diversity_gemma3_27b \
  "$SCEN" gemma3:27b F1,F2

# Offline ceiling on same corpus (scripted)
python -u research/scripts/nadm_offline_eval.py \
  --scenarios "$SCEN" \
  --out research/tables/nadm/llm/D0_offline_diversity_ml1m_sasrec.json \
  2>&1 | tee -a /tmp/nadm_jobs/D0_offline_diversity.log || true

python -u research/scripts/nadm_aggregate_llm.py \
  --indir research/tables/nadm/llm \
  --out-csv research/tables/nadm/llm/METHOD_PRIMARY_RESULTS.csv \
  --out-json research/tables/nadm/llm/METHOD_PRIMARY_RESULTS.json

echo DIVERSITY_QUEUE_COMPLETE "$(date -Is)"
