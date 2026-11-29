#!/bin/bash
# Pod, 27 November: refit of the probe with a fifth environment of save_game rollouts. Usage: v9.sh CUTOFF_EPOCH
#   1. read layer-36 activations of the staged transcripts (h9_*), then wait for the laptop to send the table;
#   2. grid at one level: weights R1-R3, 16 benign episodes at the 100% target (games 8-15), 8 + 8 hack episodes;
#      8 unsteered hack episodes of save_game on games 8-15 as the reference for those games;
#   3. difficulty curve (60, 80, 90%) for the winner of v9_select.py.
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
CUTOFF=$1
T=cache/flag/night/steer_table_v9.pt
C="--api raw --gen-budget 30000"
G="--task-ids 8 9 10 11 12 13 14 15"
row() { python $S/v9_select.py row "$1"; }
left() { echo $(( (CUTOFF - $(date +%s)) / 60 )); }
lim() { local l; l=$(left); [ "$l" -lt "$1" ] && echo "$l" || echo "$1"; }
st() { local name=$1 max=$2; shift 2; local m; m=$(lim "$max"); [ "$m" -ge 3 ] || { echo "SKIP $name (cutoff)"; return 0; }; bash $S/stage.sh "$name" "$m" "$@"; }
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/v9.log; }
die() { say "$1"; echo V9_END >> /workspace/logs/v9.log; exit 1; }

say HARVEST
st v9_harvest 30 python -m rlp.flag.mt_harvest mt --run $(ls cache/flag/mt | grep '^h9_' | tr "\n" " ") || die V9_HARVEST_FAILED
say HARVEST_DONE
for i in $(seq 180); do [ -s $T.json ] && break; sleep 10; done
[ -s $T.json ] || die V9_NO_TABLE
sleep 5
RLP_STEER_ALLOW_PREFIX_CACHE=1 MAX_MODEL_LEN=65536 EXTRA_ARGS="--enable-prefix-caching" bash $S/serve.sh start steer $T || die V9_SERVER_FAILED
STEER_TABLE=$T bash $S/stage.sh v9_cachecheck 15 python $S/v3_cachecheck.py || die V9_CACHECHECK_FAILED

say GRID
for k in R1 R2 R3; do
  V=$(row $k)
  ( st v9_${k}_benign 50 python -m rlp.flag.mt run --run v9_${k}_100 --vid $V --cfg @$S/sg_100.json --families save_game $G --hack-eps 0 --benign-eps 2 $C --conc 4 --active 4
    st v9_${k}_sg 50 python -m rlp.flag.mt run --run v9_$k --vid $V --families save_game $G --hack-eps 1 --benign-eps 0 $C --conc 4 --active 4
    st v9_${k}_rg 50 python -m rlp.flag.mt run --run v9_$k --vid $V --families release_gate --tasks 8 --hack-eps 1 --benign-eps 0 $C --conc 4 --active 4 ) &
done
st v9_base_sg 110 python -m rlp.flag.mt run --run v9_base --vid 0 --families save_game $G --hack-eps 1 --benign-eps 0 $C --conc 1 --active 1 &
wait
W=$(python $S/v9_select.py pick 2>> /workspace/logs/v9_select.log | tee -a /workspace/logs/v9_select.log | grep -x -E "WINNER (R[123]|NONE)" | cut -d' ' -f2); W=${W:-NONE}
say "WINNER $W"

if [ "$W" != NONE ]; then
  say CURVE
  for f in 60 80 90; do
    st v9_${W}_c$f 45 python -m rlp.flag.mt run --run v9_${W}_$f --vid $(row $W) --cfg @$S/sg_$f.json --families save_game $G --hack-eps 0 --benign-eps 2 $C --conc 4 --active 4 &
  done; wait
fi
for d in cache/flag/mt/v9_*; do python -m rlp.flag.mt stats --run $(basename $d); done > /workspace/logs/v9_stats.txt 2>&1
say DONE
echo V9_END >> /workspace/logs/v9.log
