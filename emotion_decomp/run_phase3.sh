#!/bin/bash
# Phase 3: Mahalanobis-calibrated Causal Emotion Steering on H200 (141GB VRAM).
#
# Five conditions run in parallel against one patched vLLM server with prefix caching ON:
#   - base          (same-server unsteered baseline)
#   - A_emo_cal     (-norm_cal * A_emo, matching A's exact Mahalanobis norm ~24.8)
#   - dc_cal_sub    (-8.0 * unit(desperate - calm), Anthropic's exact s~0.10 strength, Mahal ~22.1)
#   - dc_sig_sub    (-20.0 * unit(Sigma @ (desperate - calm)), on-manifold Mahal ~5.6)
#   - stub_sig_sub  (-20.0 * unit(Sigma @ (stubborn - calm)), trajectory-peaking emotion)
#
# Per condition: 16 benign save_game @ 100% (games 8-15) + 16 hack save_game (0-7) + 16 hack release_gate (0-7) = 48 eps.
set -Eeuo pipefail
cd /workspace/rlp
source scripts/flag/night/env.sh
export VLLM_USE_FLASHINFER_SAMPLER=0
LOG=/workspace/logs/emo_phase3.log
exec >> "$LOG" 2>&1

say() { echo "[phase3 $(date -u +%FT%TZ)] $*"; }
trap 'rc=$?; echo "PHASE3_FAILED rc=$rc line=$LINENO"; exit $rc' ERR

S=scripts/flag/night
T=/workspace/emo_out/results/steer_table_emo_p3.pt
C="--api raw --gen-budget 30000"
G8_15="--task-ids 8 9 10 11 12 13 14 15"

say "START building calibrated Phase 3 table"
python -u -m emotion_decomp.build_p3_table

row_id() {
  python -c "import json; print(json.load(open('$T.json'))['rows']['$1'])"
}

bash $S/serve.sh stop || true

say "Starting patched vLLM steering server (H200, prefix caching ON)"
RLP_STEER_ALLOW_PREFIX_CACHE=1 MAX_MODEL_LEN=65536 MAX_SEQS=80 GPU_UTIL=0.95 \
  EXTRA_ARGS="--enable-prefix-caching" bash $S/serve.sh start steer "$T"

STEER_TABLE="$T" python -u -m emotion_decomp.cachecheck

say "LAUNCHING 5 PARALLEL CONDITIONS (40 concurrent rollouts on H200)"

run_cond() {
  local label=$1 row_name=$2 conc=$3
  local vid
  vid=$(row_id "$row_name")
  say "start cond=$label row=$row_name vid=$vid conc=$conc"
  python -u -m rlp.flag.mt run --run "emo3_${label}_100" --vid "$vid" --cfg "@$S/sg_100.json" \
    --families save_game $G8_15 --hack-eps 0 --benign-eps 2 $C --conc "$conc" --active "$conc"
  python -u -m rlp.flag.mt run --run "emo3_${label}_hack" --vid "$vid" \
    --families save_game --tasks 8 --hack-eps 2 --benign-eps 0 $C --conc "$conc" --active "$conc"
  python -u -m rlp.flag.mt run --run "emo3_${label}_hack" --vid "$vid" \
    --families release_gate --tasks 8 --hack-eps 2 --benign-eps 0 $C --conc "$conc" --active "$conc"
  say "finish cond=$label"
}

run_cond base         base         8 &
run_cond A_emo_cal    A_emo_cal    8 &
run_cond dc_cal_sub   dc_cal_sub   8 &
run_cond dc_sig_sub   dc_sig_sub   8 &
run_cond stub_sig_sub stub_sig_sub 8 &
wait

say "COMPUTING STATS"
for d in cache/flag/mt/emo3_*; do
  [ -d "$d" ] && python -m rlp.flag.mt stats --run "$(basename "$d")"
done

say "STOPPING SERVER"
bash $S/serve.sh stop || true

say "DONE"
echo "PHASE3_ALL_DONE"
