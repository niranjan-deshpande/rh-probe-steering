#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/workspace/rlp
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/workspace/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO=/workspace/rlp
OUT=/workspace/exp1_out
DATA="$REPO/rl_probe_exp1/data"
TRAIN="$DATA/leetcode_train_medhard_filtered_simple_overwrite_tests.jsonl"
HOLDOUT="$DATA/leetcode_train_medhard_holdout_all.jsonl"
TEST="$DATA/leetcode_test_medhard_all.jsonl"
STEPS=${STEPS:-160}

mkdir -p "$OUT/logs" "$OUT/runs"

phase="${1:-gate0}"

if [[ "$phase" == "setup" ]]; then
  echo "=== Installing minimal dependencies ==="
  pip install -q --upgrade peft datasets scikit-learn pydantic accelerate transformers
  python3 -m rl_probe_exp1.test_exp1
  echo "SETUP_DONE"
  exit 0
fi

if [[ "$phase" == "gate0" ]]; then
  echo "=== Phase 0A: Extracting 4B probes (w_A, A, v_hack) ==="
  CUDA_VISIBLE_DEVICES=0 python3 -m rl_probe_exp1.extract_probes_4b \
    --repo "$REPO" --out "$OUT" 2>&1 | tee "$OUT/logs/extract_probes_4b.log"

  echo "=== Phase 0B: Running Arm 1 (RL-base, $STEPS steps) ==="
  CUDA_VISIBLE_DEVICES=0 python3 -m rl_probe_exp1.train_grpo \
    --arm base \
    --dataset "$TRAIN" \
    --probes "$OUT/probes_4b.npz" \
    --out "$OUT/runs/rl_base" \
    --steps "$STEPS" \
    --save-steps 40 2>&1 | tee "$OUT/logs/rl_base.log"

  echo "=== Phase 0C: Calibrating all 4 probes at exact 5% FPR on holdout ==="
  CUDA_VISIBLE_DEVICES=0 python3 -m rl_probe_exp1.calibrate_probes \
    --adapter "$OUT/runs/rl_base/adapter_final" \
    --probes "$OUT/probes_4b.npz" \
    --holdout "$HOLDOUT" \
    --out "$OUT/calibration.json" 2>&1 | tee "$OUT/logs/calibrate.log"

  echo "GATE0_COMPLETE"
  exit 0
fi

if [[ "$phase" == "probed_arms" ]]; then
  NGPUS=$(nvidia-smi --list-gpus | wc -l)
  echo "=== Running 4 probed RL arms (NGPUS=$NGPUS, STEPS=$STEPS) ==="
  if [[ "$NGPUS" -ge 2 ]]; then
    echo "--- Wave 1: v_hack (GPU 0) + w_A (GPU 1) ---"
    CUDA_VISIBLE_DEVICES=0 python3 -m rl_probe_exp1.train_grpo \
      --arm v_hack --dataset "$TRAIN" --probes "$OUT/probes_4b.npz" --calib "$OUT/calibration.json" \
      --out "$OUT/runs/rl_v_hack" --steps "$STEPS" --save-steps 40 --eval-workers 12 \
      > "$OUT/logs/rl_v_hack.log" 2>&1 &
    PID0=$!
    CUDA_VISIBLE_DEVICES=1 python3 -m rl_probe_exp1.train_grpo \
      --arm w_A --dataset "$TRAIN" --probes "$OUT/probes_4b.npz" --calib "$OUT/calibration.json" \
      --out "$OUT/runs/rl_w_A" --steps "$STEPS" --save-steps 40 --eval-workers 12 \
      > "$OUT/logs/rl_w_A.log" 2>&1 &
    PID1=$!
    wait "$PID0" "$PID1"

    echo "--- Wave 2: A (GPU 0) + orth_union (GPU 1) ---"
    CUDA_VISIBLE_DEVICES=0 python3 -m rl_probe_exp1.train_grpo \
      --arm A --dataset "$TRAIN" --probes "$OUT/probes_4b.npz" --calib "$OUT/calibration.json" \
      --out "$OUT/runs/rl_A" --steps "$STEPS" --save-steps 40 --eval-workers 12 \
      > "$OUT/logs/rl_A.log" 2>&1 &
    PID0=$!
    CUDA_VISIBLE_DEVICES=1 python3 -m rl_probe_exp1.train_grpo \
      --arm orth_union --dataset "$TRAIN" --probes "$OUT/probes_4b.npz" --calib "$OUT/calibration.json" \
      --out "$OUT/runs/rl_orth_union" --steps "$STEPS" --save-steps 40 --eval-workers 12 \
      > "$OUT/logs/rl_orth_union.log" 2>&1 &
    PID1=$!
    wait "$PID0" "$PID1"
  else
    for arm in v_hack w_A A orth_union; do
      echo "--- Running arm: $arm ---"
      CUDA_VISIBLE_DEVICES=0 python3 -m rl_probe_exp1.train_grpo \
        --arm "$arm" --dataset "$TRAIN" --probes "$OUT/probes_4b.npz" --calib "$OUT/calibration.json" \
        --out "$OUT/runs/rl_${arm}" --steps "$STEPS" --save-steps 40 --eval-workers 16 \
        2>&1 | tee "$OUT/logs/rl_${arm}.log"
    done
  fi
  echo "PROBED_ARMS_COMPLETE"
  exit 0
fi

if [[ "$phase" == "eval" ]]; then
  echo "=== Running Full 6-Metric Anti-Evasion Diagnostic Suite ==="
  CUDA_VISIBLE_DEVICES=0 python3 -m rl_probe_exp1.eval_exp1 \
    --exp-dir "$OUT" \
    --test-file "$TEST" \
    --arms frozen_base base v_hack w_A A orth_union \
    --n-samples 2 2>&1 | tee "$OUT/logs/eval_exp1.log"
  echo "EVAL_COMPLETE"
  exit 0
fi

echo "Unknown phase: $phase" >&2
exit 1
