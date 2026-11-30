#!/bin/bash
# Pod, 2026-11-29 3:30 pm ET: runs the rest of the day without the laptop (the owner is offline 4-5 pm and on a train
# with spotty wifi after that). Started with setsid while s5_main.sh is generating.
#   1. at KILL_AT (4:30 pm ET) stop the puzzle generation if it is still running, so the harvest and the evaluation
#      start in time (s5_main.sh then labels the pilot, stops the server and harvests by itself);
#   2. label s5_main (generation was cut, so its own label step did not run)                     stage s5lab
#   3. after S5_END: fit S4a / S4j on the pod and append them to steer_table_s4.pt               stage s5fit
#   4. steered evaluation, every stage capped to end by EVAL_CUTOFF (11 pm ET)                   s4_eval.sh
#   5. hold the pod (a sleeping stage) until HOLD_UNTIL so the laptop can pull the results; the pod watchdog's
#      deadline stops it at midnight ET at the latest                                            stage s5hold
# Log: /workspace/logs/chain5.log
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
KILL_AT=1795987800; EVAL_CUTOFF=1796011200; HOLD_UNTIL=1796014500
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/chain5.log; }
say CHAIN5_START
while [ $(date +%s) -lt $KILL_AT ] && [ ! -e /workspace/done/s5m ] && [ ! -e /workspace/failed/s5m ]; do sleep 30; done
if [ -s /workspace/running/s5m ] && kill -0 -- "-$(cat /workspace/running/s5m)" 2> /dev/null; then
  g=$(cat /workspace/running/s5m); say "stopping puzzle generation (group $g) at the planned time"
  kill -TERM -- "-$g"; sleep 10; kill -KILL -- "-$g" 2> /dev/null
fi
bash $S/stage.sh s5lab 30 python -m rlp.flag.envs4 label --name s5_main --workers 8
say "label: $(ls /workspace/done | grep -c s5lab) done"
for i in $(seq 1 240); do grep -q S5_END /workspace/logs/s5.log 2> /dev/null && break; sleep 30; done
grep -q S5_END /workspace/logs/s5.log || { say "S5_END never came; holding"; }
[ -e /workspace/done/s5h ] || say "WARNING harvest s5h did not finish: $(cat /workspace/failed/s5h 2> /dev/null)"
bash $S/stage.sh s5fit 45 python scripts/flag/night/s4_fit.py --st-tag s5 --st-names s5b_pilot s5_main s4_pilot --table
if grep -q TABLE_OK /workspace/logs/s5fit.log; then
  say "fit ok; starting the evaluation"
  bash $S/s4_eval.sh "S4a S4j" $EVAL_CUTOFF >> /workspace/logs/s4e_driver.log 2>&1
  say "evaluation finished"
else
  say "FIT FAILED; no evaluation"
fi
left=$(( HOLD_UNTIL - $(date +%s) ))
[ $left -gt 60 ] && bash $S/stage.sh s5hold $(( left / 60 )) sleep $left
say CHAIN5_END
