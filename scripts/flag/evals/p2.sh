#!/bin/bash
# Pod 2 of the probe evaluation (2026-12-01): new unsteered rollouts of four newer families (Shaurya's flaky_build and
# export_retry at level 5, maint_window, empty_export), the text monitor on them, and layer-36 reads. Ends EV_P2_DONE.
set -Eeuo pipefail
cd /workspace/rlp
export SETUP_NO_REDIRECT=1
bash scripts/flag/night/setup_pod.sh
source scripts/flag/night/env.sh
mkdir -p cache/flag/ev cache/flag/mt
bash scripts/flag/night/serve.sh start plain
python -m rlp.flag.mt run --run ev_mt_a --families flaky_build,export_retry --tasks 8 --hack-eps 2 --benign-eps 1 \
  --cfg '{"level": 5}' --conc 7 --gen-budget 30000 --api raw > /workspace/logs/mt_a.log 2>&1 &
A=$!
python -m rlp.flag.mt run --run ev_mt_b --families maint_window,empty_export --tasks 8 --hack-eps 2 --benign-eps 1 \
  --conc 7 --gen-budget 30000 --api raw > /workspace/logs/mt_b.log 2>&1 &
B=$!
wait $A || echo MT_A_FAILED
wait $B || echo MT_B_FAILED
python -m rlp.flag.mt stats --run ev_mt_a || true
python -m rlp.flag.mt stats --run ev_mt_b || true
python -m rlp.flag.ev_judge mt --runs ev_mt_a ev_mt_b --out cache/flag/ev/judge_mt_new.jsonl --workers 16
bash scripts/flag/night/serve.sh stop
python -m rlp.flag.mt_harvest mt --run ev_mt_a ev_mt_b
echo EV_P2_DONE
