#!/bin/bash
# Phase 1 + 2 pipeline on GPU pod (H200 141GB):
#   1. Start plain vLLM server for Qwen/Qwen3.8-27B (high concurrency on H200)
#   2. Generate 171-emotion stories, 36 control stories, 250 neutral dialogues, 224 deflection dialogues
#   3. Stop vLLM and harvest block-36 activations + validation battery + stored rollouts + fresh Sigma
#   4. Run offline decomposition analysis + validation gate + build Stage 3 steering table
set -Eeuo pipefail
cd /workspace/rlp
source scripts/flag/night/env.sh
export VLLM_USE_FLASHINFER_SAMPLER=0
LOG=/workspace/logs/emo_phase1.log
exec >> "$LOG" 2>&1

say() { echo "[phase1 $(date -u +%FT%TZ)] $*"; }
trap 'rc=$?; echo "PHASE1_FAILED rc=$rc line=$LINENO"; exit $rc' ERR

say "START"
# Verify FLA fast kernels once
if [ ! -f /workspace/rlp/cache/flag/fla_status.txt ]; then
  say "Running fla_check.py"
  python scripts/flag/night/fla_check.py || true
fi

# 1. Start plain vLLM server with high MAX_SEQS on H200
say "Starting plain vLLM server"
MAX_SEQS=128 MAX_MODEL_LEN=8192 GPU_UTIL=0.95 bash scripts/flag/night/serve.sh start plain

# 2. Generate synthetic corpora (thinking OFF, high concurrency)
say "Running emotion_decomp.gen_basis"
python -u -m emotion_decomp.gen_basis \
  --base-url http://127.0.0.1:8000/v1 \
  --out /workspace/emo_data \
  --conc 112

# 3. Stop vLLM so GPU is completely free for transformers block-36 harvest
say "Stopping plain vLLM server"
bash scripts/flag/night/serve.sh stop

# 4. Harvest block-36 activations (basis + validation + stored rollouts + fresh Sigma)
say "Running emotion_decomp.harvest_basis"
python -u -m emotion_decomp.harvest_basis \
  --data /workspace/emo_data \
  --out /workspace/emo_out \
  --repo /workspace/rlp \
  --layer 36 \
  --budget 32768 \
  --max-len 40000

# 5. Run decomposition analysis + build Stage 3 steering table
say "Running emotion_decomp.analyze"
python -u -m emotion_decomp.analyze \
  --in-dir /workspace/emo_out \
  --repo /workspace/rlp \
  --out /workspace/emo_out/results \
  --build-table

say "DONE"
echo "PHASE1_ALL_DONE"
