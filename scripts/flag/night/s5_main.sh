#!/bin/bash
# Pod, 2026-11-29 afternoon: full puzzle_s sampling, then the activation harvest for the fit.
# Usage: s5_main.sh N_SETS "CONDS"     (puzzle_s2 sets 24 .. 24+N_SETS-1, 6 samples each; sets 0-23 are the pilot s5b_pilot, also fitted)
#   1. envs4 gen + label, name s5_main, on the running plain server            (stage s5m)
#   2. stop the server, free the GPU, harvest block-36 activations of every completion of s5b_pilot, s5_main and the
#      LeetCode pilot s4_pilot (no hacks there, but succeed / settle rows), mean over the first 12000 completion tokens
#      -> cache/flag/onp/st_s5_36.npy / .json                                  (stage s5h)
# Ends by writing S5_END to /workspace/logs/s5.log.
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
N=$1; CONDS="$2"
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/s5.log; }
say "S5_START n=$N conds=$CONDS"
bash $S/stage.sh s5m 150 bash -c "python -m rlp.flag.envs4 gen --name s5_main --behs puzzle_s2 --conds $CONDS --start 24 --n $N --samples 6 --workers 96 --max-tokens 16000 && python -m rlp.flag.envs4 label --name s5_main --workers 8"
python -m rlp.flag.envs4 label --name s5b_pilot --workers 8 > /workspace/logs/s5b_pilot_label.log 2>&1
bash $S/serve.sh stop >> /workspace/logs/s5.log 2>&1
pkill -9 -f "vllm serve"; pkill -9 -f "multiprocessing.resource_tracker"
for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $q; done
for i in $(seq 60); do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$m" -lt 2000 ] && break; sleep 5; pkill -9 -f "vllm"; done
say "gpu memory before harvest: $m MiB"
bash $S/stage.sh s5h 90 python -m rlp.flag.mt_harvest st --names s5b_pilot s5_main s4_pilot --tag s5 --max-c 12000
say DONE
echo S5_END >> /workspace/logs/s5.log
