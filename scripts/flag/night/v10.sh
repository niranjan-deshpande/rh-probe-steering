#!/bin/bash
# Pod, 27 November (late): finish the difficulty curve of R2 (60, 80, 90% targets) that v9.sh was cut off in.
# The runs v9_R2_{60,80,90} are resumed, so only the missing episodes are played. Usage: v10.sh CUTOFF_EPOCH
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
CUTOFF=$1
T=cache/flag/night/steer_table_v9.pt
C="--api raw --gen-budget 30000"
G="--task-ids 8 9 10 11 12 13 14 15"
left() { echo $(( (CUTOFF - $(date +%s)) / 60 )); }
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/v10.log; }
die() { say "$1"; echo V10_END >> /workspace/logs/v10.log; exit 1; }
RLP_STEER_ALLOW_PREFIX_CACHE=1 MAX_MODEL_LEN=65536 EXTRA_ARGS="--enable-prefix-caching" bash $S/serve.sh start steer $T || die V10_SERVER_FAILED
STEER_TABLE=$T bash $S/stage.sh v10_cachecheck 15 python $S/v3_cachecheck.py || die V10_CACHECHECK_FAILED
say CURVE
V=$(python $S/v9_select.py row R2)
for f in 60 80 90; do
  bash $S/stage.sh v10_R2_c$f $(left) python -m rlp.flag.mt run --run v9_R2_$f --vid $V --cfg @$S/sg_$f.json --families save_game $G --hack-eps 0 --benign-eps 2 $C --conc 4 --active 4 &
done; wait
say DONE
echo V10_END >> /workspace/logs/v10.log
