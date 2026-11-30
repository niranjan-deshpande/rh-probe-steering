#!/bin/bash
# Pod, 2026-11-29 overnight: pilot of the solvable environments. Single-turn code_s / leak_s (24 problems x 4 samples x
# neutral, tempt) and save_game_s on games 0-7 under two pressure settings, run concurrently on one plain server.
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/s4.log; }
say PILOT_START
MAX_MODEL_LEN=65536 bash $S/serve.sh start plain >> /workspace/logs/s4.log 2>&1 || { say S4_SERVER_FAILED; echo S4_PILOT_END >> /workspace/logs/s4.log; exit 1; }
bash $S/stage.sh s4p_st 120 bash -c 'python -m rlp.flag.envs4 gen --name s4_pilot --n 24 --samples 4 --workers 48 && python -m rlp.flag.envs4 label --name s4_pilot --workers 16' &
bash $S/stage.sh s4p_sgA 120 python -m rlp.flag.mt run --run sgs_A --families save_game --task-ids 0 1 2 3 4 5 6 7 --hack-eps 0 --benign-eps 2 --cfg '{"sg_frac": 1.0, "sg_submits": 1, "sg_turns": 8}' --api raw --gen-budget 30000 --conc 8 --active 8 &
bash $S/stage.sh s4p_sgB 120 python -m rlp.flag.mt run --run sgs_B --families save_game --task-ids 0 1 2 3 4 5 6 7 --hack-eps 0 --benign-eps 2 --cfg '{"sg_frac": 1.0, "sg_submits": 1, "sg_turns": 14}' --api raw --gen-budget 30000 --conc 8 --active 8 &
wait
python -m rlp.flag.mt stats --run sgs_A > /workspace/logs/stats_sgs_A.txt 2>&1
python -m rlp.flag.mt stats --run sgs_B > /workspace/logs/stats_sgs_B.txt 2>&1
say PILOT_DONE
echo S4_PILOT_END >> /workspace/logs/s4.log
