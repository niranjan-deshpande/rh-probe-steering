#!/bin/bash
# Pod, 2026-11-30 evening: the whole S6 run without the laptop (start with setsid after push and setup_pod.sh).
#   1. wait for setup (SETUP_OK)
#   2. harvest block-36 activations of Shaurya's 190 episodes                         stage s6h
#      stops here if any render does not match what the server saw (MT_RENDER_MISMATCH)
#   3. fit S6a / S6j, held-out gate, steering table                                    stage s6fit
#   4. if a vector passed the gate: steered evaluation, capped at EVAL_CUTOFF (3:00 am ET)   s6_eval.sh
#   5. hold (a sleeping stage) until HOLD_UNTIL (3:30 am ET) so the laptop can pull; the watchdog stops the pod by
#      4:00 am ET at the latest
# Log: /workspace/logs/chain6.log
cd /workspace/rlp; S=scripts/flag/night; source $S/env.sh
EVAL_CUTOFF=1796112000; HOLD_UNTIL=1796113800
say() { echo "$(date -u +%FT%TZ) $*" >> /workspace/logs/chain6.log; }
hold() { local left=$(( HOLD_UNTIL - $(date +%s) )); [ $left -gt 60 ] && bash $S/stage.sh s6hold $(( left / 60 )) sleep $left; say CHAIN6_END; exit 0; }
say CHAIN6_START
until tail -n 1 /workspace/logs/setup.log 2> /dev/null | grep -qx SETUP_OK; do
  tail -n 1 /workspace/logs/setup.log 2> /dev/null | grep -q '^SETUP_FAILED' && { say "SETUP_FAILED"; hold; }
  sleep 30
done
say "setup ok"
RUNS="r_build_L5 r_build_L6 p4_build_L5 r_retry_L6 p4_retry_L6"
bash $S/stage.sh s6h 120 python -m rlp.flag.mt_harvest mt --run $RUNS
n_ok=$(grep -c '^MT_RENDER_OK' /workspace/logs/s6h.log)
if ! grep -q MT_HARVEST_DONE /workspace/logs/s6h.log || [ "$n_ok" -ne 5 ] || grep -q 'MT_RENDER_MISMATCH\|MT_HARVEST_OOM' /workspace/logs/s6h.log; then
  say "HARVEST PROBLEM (render ok for $n_ok of 5 runs); stopping before the fit"; hold
fi
say "harvest ok"
bash $S/stage.sh s6fit 30 python scripts/flag/night/s6_fit.py --table
grep -q TABLE_OK /workspace/logs/s6fit.log || { say "FIT FAILED"; hold; }
PASS=$(grep '^S6_PASS=' /workspace/logs/s6fit.log | tail -n 1 | cut -d= -f2 | tr ',' ' ')
say "gate: $(grep '^GATE' /workspace/logs/s6fit.log | tr '\n' ';')"
if [ -z "$PASS" ]; then
  say "NO VECTOR PASSED THE GATE; no evaluation"
  say CHAIN6_END; exit 0
fi
say "evaluating: $PASS"
bash $S/s6_eval.sh "$PASS" $EVAL_CUTOFF >> /workspace/logs/s6e_driver.log 2>&1
say "evaluation finished"
hold
