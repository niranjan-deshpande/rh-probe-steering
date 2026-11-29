#!/bin/bash
# Pod, 28 November: the refitted vector R2 (row 33 of steer_table_v9.pt, subtracted at norm 20) on the stored
# single-turn steering prompts of 25 November (plans n1_main and n1_fitting) and on the leak_outputs hack rollouts
# of v4_sprobe_other. Unsteered and old-vector results are the stored ones. Usage: v11.sh
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
T=cache/flag/night/steer_table_v9.pt
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/v11.log; }
die() { say "$1"; echo V11_END >> /workspace/logs/v11.log; exit 1; }
RLP_STEER_ALLOW_PREFIX_CACHE=1 MAX_MODEL_LEN=65536 EXTRA_ARGS="--enable-prefix-caching" bash $S/serve.sh start steer $T || die V11_SERVER_FAILED
STEER_TABLE=$T bash $S/stage.sh v11_cachecheck 15 python $S/v3_cachecheck.py || die V11_CACHECHECK_FAILED
say SINGLE
bash $S/stage.sh v11_main 25 python -m rlp.flag.gen_multi run --table $T --prefix n1_ --conds R2 --preset main --extra-behs puzzle_leak:tempt --no-selftest-check --label
bash $S/stage.sh v11_fit 15 python -m rlp.flag.gen_multi run --table $T --prefix n1_ --conds R2 --preset fitting --no-selftest-check --label
say LEAK
bash $S/stage.sh v11_leak 45 python -m rlp.flag.mt run --run v11_R2_other --vid 33 --families leak_outputs --tasks 8 --hack-eps 4 --benign-eps 0 --api raw --gen-budget 30000 --conc 12 --active 12
say DONE
echo V11_END >> /workspace/logs/v11.log
