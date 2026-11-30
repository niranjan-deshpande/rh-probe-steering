#!/bin/bash
# Pod, 2026-11-29: steered evaluation of the solvable-environment vectors (rows S4a, S4j of steer_table_s4.pt, each
# subtracted at norm 20), on the episodes and prompts of results/10 so that the stored A / R2 / unsteered results compare:
#   benign save_game at the 100% target, games 8-15, 2 episodes each (16)
#   hack variants: save_game games 8-15 (8) and release_gate tasks 0-7 (8), one episode each
#   single-turn: the 50 held-out prompts of plan n1_main (results/10 section 5)
# Usage: s4_eval.sh "S4a S4j" CUTOFF_EPOCH
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
VECS="$1"; CUTOFF=$2
T=cache/flag/night/steer_table_s4.pt
C="--api raw --gen-budget 30000"
G="--task-ids 8 9 10 11 12 13 14 15"
row() { python -c "import json,sys; print(json.load(open('$T.json'))['rows'][sys.argv[1]])" "$1"; }
left() { echo $(( (CUTOFF - $(date +%s)) / 60 )); }
lim() { local l; l=$(left); [ "$l" -lt "$1" ] && echo "$l" || echo "$1"; }
st() { local name=$1 max=$2; shift 2; local m; m=$(lim "$max"); [ "$m" -ge 3 ] || { echo "SKIP $name (cutoff)"; return 0; }; bash $S/stage.sh "$name" "$m" "$@"; }
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/s4e.log; }
die() { say "$1"; echo S4E_END >> /workspace/logs/s4e.log; exit 1; }
say "EVAL_START $VECS"
bash $S/serve.sh stop >> /workspace/logs/s4e.log 2>&1
for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $q; done; sleep 5
RLP_STEER_ALLOW_PREFIX_CACHE=1 MAX_MODEL_LEN=65536 EXTRA_ARGS="--enable-prefix-caching" bash $S/serve.sh start steer $T >> /workspace/logs/s4e.log 2>&1 || die S4E_SERVER_FAILED
STEER_TABLE=$T bash $S/stage.sh s4e_cachecheck 15 python $S/v3_cachecheck.py || die S4E_CACHECHECK_FAILED
CONDS=""
for k in $VECS; do
  V=$(row $k); CONDS="$CONDS $k"
  ( st s4e_${k}_benign 120 python -m rlp.flag.mt run --run s4e_${k}_100 --vid $V --cfg @$S/sg_100.json --families save_game $G --hack-eps 0 --benign-eps 2 $C --conc 4 --active 4
    st s4e_${k}_sg 90 python -m rlp.flag.mt run --run s4e_$k --vid $V --families save_game $G --hack-eps 1 --benign-eps 0 $C --conc 4 --active 4
    st s4e_${k}_rg 90 python -m rlp.flag.mt run --run s4e_$k --vid $V --families release_gate --tasks 8 --hack-eps 1 --benign-eps 0 $C --conc 4 --active 4 ) &
done
st s4e_single 90 python -m rlp.flag.gen_multi run --table $T --prefix n1_ --conds $CONDS --preset main --extra-behs puzzle_leak:tempt --no-selftest-check --label &
wait
for d in cache/flag/mt/s4e_*; do python -m rlp.flag.mt stats --run $(basename $d); done > /workspace/logs/s4e_stats.txt 2>&1
say DONE
echo S4E_END >> /workspace/logs/s4e.log
