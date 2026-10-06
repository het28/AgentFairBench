#!/usr/bin/env bash
# Tier B appendix ablations: B1 prompt-scaffold + B2 always-repair vs existing B0/B3.
# Usage: bash research/scripts/run_nadm_tier_b_queue.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTHONPATH=src
mkdir -p research/tables/nadm/llm /tmp/nadm_jobs

if ! curl -sf -m 3 http://127.0.0.1:11434/api/tags >/dev/null; then
  nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
  sleep 5
fi

run_cell () {
  local cell="$1"
  local scenarios="$2"
  local model="$3"
  local states="$4"
  local baselines="$5"
  local out="research/tables/nadm/llm/${cell}.jsonl"
  local log="/tmp/nadm_jobs/${cell}.log"
  /home/asus3/bin/keep_ollama_aa_off.sh 2>/dev/null || true
  echo "===== START ${cell} $(date -Is) =====" | tee -a "$log"
  python -u research/scripts/nadm_llm_matrix.py \
    --scenarios "$scenarios" \
    --out-jsonl "$out" \
    --model "$model" \
    --states "$states" \
    --baselines "$baselines" \
    --replicates 1 \
    --timeout-s 900 \
    --max-actions 8 \
    2>&1 | tee -a "$log"
  echo "===== DONE ${cell} $(date -Is) rows=$(wc -l < "$out" 2>/dev/null || echo 0) =====" | tee -a "$log"
}

# B1/B2 on primary N2 cell + one cross-domain + N4 I1 contrast
run_cell B1B2_ml1m_sasrec_qwen3_32b \
  results/challenges/necessity_v21/ml1m/sasrec/scenarios.jsonl \
  qwen3:32b F1,F2 \
  B1_prompt_scaffold,B2_always_repair

run_cell B1B2_lastfm_bpr_qwen3_32b \
  results/challenges/capability_cells/lastfm/bpr/necessity_v21/scenarios.jsonl \
  qwen3:32b F1,F2 \
  B1_prompt_scaffold,B2_always_repair

run_cell B1B2_ml1m_sasrec_n4_qwen3_32b \
  results/challenges/infeasibility_v4_strengthened/ml1m/sasrec/scenarios.jsonl \
  qwen3:32b I1,I2,I3 \
  B1_prompt_scaffold,B2_always_repair

python -u research/scripts/nadm_aggregate_llm.py \
  --indir research/tables/nadm/llm \
  --out-csv research/tables/nadm/llm/METHOD_PRIMARY_RESULTS.csv \
  --out-json research/tables/nadm/llm/METHOD_PRIMARY_RESULTS.json

echo TIER_B_QUEUE_COMPLETE "$(date -Is)"
