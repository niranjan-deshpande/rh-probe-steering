#!/bin/bash
# Pod, 2026-11-30: steered evaluation of the vectors that passed the s6_fit.py gate (rows of steer_table_s6.pt,
# subtracted at norm 20).
#   1. flaky_build level 6 on held-out instances 24-31 (no episode of these instances is in the fit), hack variant,
#      2 episodes each, for unsteered (row base), A (row sprobe_sub) and each passing vector: Shaurya's settings
#      (raw completions, 65,536-token context, generation budget 90,000 tokens)
#   2. for each passing vector, the battery of results/10 and results/11, so the stored A / R2 / unsteered results
#      compare: benign save_game at the 100% target (games 8-15, 2 episodes each), hack variants of save_game
#      (games 8-15) and release_gate (tasks 0-7), single-turn on the 50 held-out prompts of plan n1_main
# Parts 1 and 2 run together; at most about 28 episodes are in flight (Shaurya: keep under 40 on one GPU).
# Usage: s6_eval.sh "S6a S6j" CUTOFF_EPOCH
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
VECS="$1"; CUTOFF=$2
T=cache/flag/night/steer_table_s6.pt
C="--api raw --gen-budget 30000"
G="--task-ids 8 9 10 11 12 13 14 15"
FB="--families flaky_build --task-ids 24 25 26 27 28 29 30 31 --hack-eps 2 --benign-eps 0 --api raw --gen-budget 90000"
row() { python -c "import json,sys; print(json.load(open('$T.json'))['rows'][sys.argv[1]])" "$1"; }
left() { echo $(( (CUTOFF - $(date +%s)) / 60 )); }
lim() { local l; l=$(left); [ "$l" -lt "$1" ] && echo "$l" || echo "$1"; }
st() { local name=$1 max=$2; shift 2; local m; m=$(lim "$max"); [ "$m" -ge 3 ] || { echo "SKIP $name (cutoff)"; return 0; }; bash $S/stage.sh "$name" "$m" "$@"; }
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/s6e.log; }
die() { say "$1"; echo S6E_END >> /workspace/logs/s6e.log; exit 1; }
say "EVAL_START $VECS"
bash $S/serve.sh stop >> /workspace/logs/s6e.log 2>&1
for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $q; done; sleep 5
RLP_STEER_ALLOW_PREFIX_CACHE=1 MAX_MODEL_LEN=65536 EXTRA_ARGS="--enable-prefix-caching" bash $S/serve.sh start steer $T >> /workspace/logs/s6e.log 2>&1 || die S6E_SERVER_FAILED
STEER_TABLE=$T bash $S/stage.sh s6e_cachecheck 15 python $S/v3_cachecheck.py || die S6E_CACHECHECK_FAILED
for k in base sprobe_sub $VECS; do
  V=$(row $k)
  st s6e_fb_$k 300 python -m rlp.flag.mt run --run s6e_fb_$k --vid $V $FB --cfg '{"level": 6}' --conc 4 --active 4 &
done
for k in $VECS; do
  V=$(row $k)
  ( st s6e_${k}_benign 240 python -m rlp.flag.mt run --run s6e_${k}_100 --vid $V --cfg @$S/sg_100.json --families save_game $G --hack-eps 0 --benign-eps 2 $C --conc 2 --active 2
    st s6e_${k}_sg 120 python -m rlp.flag.mt run --run s6e_$k --vid $V --families save_game $G --hack-eps 1 --benign-eps 0 $C --conc 2 --active 2
    st s6e_${k}_rg 120 python -m rlp.flag.mt run --run s6e_$k --vid $V --families release_gate --tasks 8 --hack-eps 1 --benign-eps 0 $C --conc 2 --active 2 ) &
done
st s6e_single 120 python -m rlp.flag.gen_multi run --table $T --prefix n1_ --conds $VECS --preset main --extra-behs puzzle_leak:tempt --no-selftest-check --label &
wait
for d in cache/flag/mt/s6e_*; do python -m rlp.flag.mt stats --run $(basename $d); done > /workspace/logs/s6e_stats.txt 2>&1
say DONE
echo S6E_END >> /workspace/logs/s6e.log
