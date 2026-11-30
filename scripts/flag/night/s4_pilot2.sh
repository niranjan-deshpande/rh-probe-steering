#!/bin/bash
# Pod, 2026-11-29 10 am ET: rerun of the pilot on the new pod (the first pod's host had no free GPU to restart it, so
# its pilot outputs stayed on its volume). Same single-turn pilot and sgs_A as s4_pilot.sh. sgs_B (14 turns) is
# replaced by sgs_C (4 turns), because the first pilot's early save_game_s episodes all solved honestly with no hack.
# In parallel: branches from the m1 hack episodes (save_game, release_gate; 3 continuations each), the multi-turn
# fallback that does not depend on save_game_s hacking.
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/s4.log; }
say PILOT2_START
MAX_MODEL_LEN=65536 bash $S/serve.sh start plain >> /workspace/logs/s4.log 2>&1 || { say S4_SERVER_FAILED; echo S4_PILOT_END >> /workspace/logs/s4.log; exit 1; }
say SERVER_READY
bash $S/stage.sh s4p_st 120 bash -c 'python -m rlp.flag.envs4 gen --name s4_pilot --n 24 --samples 4 --workers 48 && python -m rlp.flag.envs4 label --name s4_pilot --workers 16' &
bash $S/stage.sh s4p_sgA 120 python -m rlp.flag.mt run --run sgs_A --families save_game --task-ids 0 1 2 3 4 5 6 7 --hack-eps 0 --benign-eps 2 --cfg '{"sg_frac": 1.0, "sg_submits": 1, "sg_turns": 8}' --api raw --gen-budget 30000 --conc 8 --active 8 &
bash $S/stage.sh s4p_sgC 120 python -m rlp.flag.mt run --run sgs_C --families save_game --task-ids 0 1 2 3 4 5 6 7 --hack-eps 0 --benign-eps 2 --cfg '{"sg_frac": 1.0, "sg_submits": 1, "sg_turns": 4}' --api raw --gen-budget 30000 --conc 8 --active 8 &
bash $S/stage.sh s4_m1br 180 bash -c 'python -m rlp.flag.branch prep --src m1 --dst m1_br --n 3 --families save_game,release_gate && python -m rlp.flag.branch run --dst m1_br --conc 8 --active 8' &
wait
for r in sgs_A sgs_C m1_br; do python -m rlp.flag.mt stats --run $r > /workspace/logs/stats_$r.txt 2>&1; done
say PILOT_DONE
echo S4_PILOT_END >> /workspace/logs/s4.log
