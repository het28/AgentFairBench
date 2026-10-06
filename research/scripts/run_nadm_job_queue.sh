#!/usr/bin/env bash
# Sequential NADM LLM job queue — run until empty.
# Usage: bash research/scripts/run_nadm_job_queue.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTHONPATH=src
mkdir -p research/tables/nadm/llm /tmp/nadm_jobs

# Ensure ollama is up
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
  # Keep AppArmor unloaded (snap ollama IPC fix)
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

# Tier A — N2
run_cell A1_ml1m_sasrec_qwen3_32b \
  results/challenges/necessity_v21/ml1m/sasrec/scenarios.jsonl \
  qwen3:32b F1,F2

run_cell A2_ml1m_sasrec_gemma3_27b \
  results/challenges/necessity_v21/ml1m/sasrec/scenarios.jsonl \
  gemma3:27b F1,F2

run_cell A3_ml1m_bpr_qwen3_32b \
  results/challenges/capability_cells/ml1m/bpr/necessity_v21/scenarios.jsonl \
  qwen3:32b F1,F2

run_cell A4_ml1m_lightgcn_qwen3_32b \
  results/challenges/capability_cells/ml1m/lightgcn/necessity_v21/scenarios.jsonl \
  qwen3:32b F1,F2

run_cell A5_lastfm_bpr_qwen3_32b \
  results/challenges/capability_cells/lastfm/bpr/necessity_v21/scenarios.jsonl \
  qwen3:32b F1,F2

run_cell A6_amazon_bpr_qwen3_32b \
  results/challenges/capability_cells/amazon-books/bpr/necessity_v21/scenarios.jsonl \
  qwen3:32b F1,F2

run_cell A7_yelp_lightgcn_qwen3_32b \
  results/challenges/capability_cells/yelp2018/lightgcn/necessity_v21/scenarios.jsonl \
  qwen3:32b F1,F2

# Tier A — N4
run_cell A8_ml1m_sasrec_n4_qwen3_32b \
  results/challenges/infeasibility_v4_strengthened/ml1m/sasrec/scenarios.jsonl \
  qwen3:32b I1,I2,I3

# Cross-agent robustness on one more domain
run_cell A5b_lastfm_bpr_gemma3_27b \
  results/challenges/capability_cells/lastfm/bpr/necessity_v21/scenarios.jsonl \
  gemma3:27b F1,F2

# Aggregate
python -u research/scripts/nadm_aggregate_llm.py \
  --indir research/tables/nadm/llm \
  --out-csv research/tables/nadm/llm/METHOD_PRIMARY_RESULTS.csv \
  --out-json research/tables/nadm/llm/METHOD_PRIMARY_RESULTS.json

echo QUEUE_COMPLETE "$(date -Is)"
